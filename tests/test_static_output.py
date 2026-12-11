"""Static export behavior through the public writer, with explicit local binding."""

import hashlib
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import annc_partition.output as output_api
from annc_partition.hardware import Hardware
from annc_partition.partition import GraphPartitioner
from annc_partition.reader import SavedModelReader
from tests.partition_fixtures import fixture_bindings, fixture_hardware, rich_hardware_payload

try:
    import tensorflow  # noqa: F401
    HAS_TF = True
except ImportError:
    HAS_TF = False

if HAS_TF:
    from tensorflow.core.protobuf import saved_model_pb2
    from tests.helpers import build_model


@unittest.skipUnless(HAS_TF, "TensorFlow is not installed")
class StaticOutputTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    def _model(self, nodes, edit=None):
        saved = saved_model_pb2.SavedModel.FromString(build_model(nodes))
        if edit is not None:
            edit(saved.meta_graphs[0])
        path = self.directory / "model.pb"
        path.write_bytes(saved.SerializeToString(deterministic=True))
        return SavedModelReader().read(str(path))

    def _plan(self, model, assignments, *, hardware=None, bindings=None):
        self.hardware = hardware or fixture_hardware(
            tuple(assignments), next(iter(assignments)))
        machines = {device.id: device.machine_id for device in self.hardware.devices}
        targets = []
        for target, groups in assignments.items():
            if not isinstance(groups, dict):
                groups = {target: groups}
            targets.append({
                "id": target, "machine_id": machines[next(iter(groups))],
                "devices": [{"device_id": device, "units": [
                    {"kind": "node", "id": name} for name in names]}
                    for device, names in groups.items()],
            })
        config = self.directory / "partition.json"
        config.write_text(json.dumps({
            "schema_version": 6,
            "model": {"graph_sha256": model.sha256, "tags": ["serve"]},
            "partition": {"host": next(iter(assignments)), "targets": targets},
        }))
        plan = GraphPartitioner(hardware=self.hardware).design(
            model, config_path=config)
        self.bindings = bindings if bindings is not None else fixture_bindings(plan)
        return plan

    def _write(self, model, plan, output):
        return output_api.write_partitioned_model(
            model, plan, output, device_bindings=self.bindings)

    def _machine_plan(self, edit=None, *, single=False, gpu_only=False):
        model = self._model([
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "remote/cpu", "op": "Identity",
             "inputs": ["input"], "attrs": {"T": 1}},
            {"name": "remote/gpu", "op": "Identity",
             "inputs": ["remote/cpu"], "attrs": {"T": 1}},
            {"name": "remote/back", "op": "Identity",
             "inputs": ["remote/gpu"], "attrs": {"T": 1}},
            {"name": "out", "op": "Identity",
             "inputs": ["remote/back"], "attrs": {"T": 1}},
        ], edit=edit)
        payload = rich_hardware_payload()
        payload["communication"]["links"][0]["directed"] = False
        if single:
            for block in ("cpu", "xpu"):
                for device in payload[block]["devices"]:
                    device["physical_node_id"] = "machine-a"
            payload["communication"]["physical_nodes"] = [{"id": "machine-a"}]
        hardware = Hardware.from_payload(payload)
        assignments = {"alpha": {"cpu-a": ["input", "out"]}}
        # The first compute group is GPU; generated nodes use the explicit CPU binding.
        remote = {"gpu-b": ["remote/gpu"], "cpu-b": ["remote/cpu", "remote/back"]}
        bindings = {"machine-a": {
            "devices": {"cpu-a": "/CPU:0"}, "generated_device_id": "cpu-a"}}
        if single:
            assignments["alpha"]["gpu-b"] = remote["gpu-b"]
            assignments["alpha"]["cpu-a"].extend(remote["cpu-b"])
            bindings["machine-a"]["devices"]["gpu-b"] = "/GPU:0"
        else:
            assignments["beta"] = remote if not gpu_only else {
                "gpu-b": ["remote/cpu", "remote/gpu", "remote/back"]}
            bindings["machine-b"] = {
                "devices": {"cpu-b": "/CPU:0", "gpu-b": "/GPU:0"},
                "generated_device_id": "cpu-b"}
        return model, self._plan(model, assignments, hardware=hardware, bindings=bindings)

    def test_two_machine_binding_rewrites_export_copies_and_records_placement(self):
        def edit(meta):
            nodes = {node.name: node for node in meta.graph_def.node}
            nodes["remote/cpu"].device = "/GPU:0"
            nodes["remote/gpu"].device = "/job:old/task:2/device:CPU:3"
            nodes["remote/gpu"].attr["f"].func.name = "Work"
            function = meta.graph_def.library.function.add()
            function.signature.name = "Work"
            function.node_def.add(name="inner", op="Identity",
                                  device="/job:old/task:2/device:CPU:3").attr["T"].type = 1
            meta.graph_def.library.function.add().signature.name = "Unused"
            meta.graph_def.node.add(name="state/value", op="VariableV2",
                                    device="/CPU:7").attr["dtype"].type = 1
        model, plan = self._machine_plan(edit)
        before = Path(model.path).read_bytes()
        output = self._write(model, plan, self.directory / "out")
        manifest = json.loads((output / "output-manifest.json").read_bytes())
        self.assertFalse(manifest["deployable"])
        self.assertNotIn("communication", manifest)
        self.assertNotIn("interface", manifest)
        self.assertEqual(set(manifest["sides"]), {"alpha", "beta"})
        data = (output / "beta" / "saved_model.pb").read_bytes()
        self.assertEqual(manifest["sides"]["beta"]["saved_model_sha256"],
                         hashlib.sha256(data).hexdigest())
        graph = saved_model_pb2.SavedModel.FromString(data).meta_graphs[0].graph_def
        nodes = {node.name: node for node in graph.node}
        self.assertEqual(nodes["remote/cpu"].device, "/device:CPU:0")
        self.assertEqual(nodes["remote/gpu"].device, "/device:GPU:0")
        self.assertEqual(list(nodes["remote/gpu"].input), ["remote/cpu"])
        self.assertEqual(list(nodes["remote/back"].input), ["remote/gpu"])
        self.assertEqual(nodes["remote/back"].device, "/device:CPU:0")
        self.assertEqual([function.signature.name for function in graph.library.function], ["Work"])
        self.assertEqual(graph.library.function[0].node_def[0].device, "/device:GPU:0")
        self.assertEqual(nodes["state/value"].device, "/CPU:7")
        artifact = json.loads((output / "beta" / "device-binding.json").read_bytes())
        self.assertEqual(artifact["schema_version"], 2)
        self.assertEqual(artifact["machine_id"], "machine-b")
        self.assertEqual(artifact["saved_model_sha256"], hashlib.sha256(data).hexdigest())
        self.assertEqual(artifact["generated_device_id"], "cpu-b")
        self.assertTrue(artifact["generated_nodes"])
        self.assertEqual(artifact["unresolved_shared_nodes"], ["state/value"])
        self.assertEqual(set(artifact["node_devices"]), set(nodes) - {"state/value"})
        self.assertTrue(all(nodes[name].device == "/device:CPU:0"
                            for name in artifact["generated_nodes"]))
        self.assertEqual(Path(model.path).read_bytes(), before)
        self.assertEqual(model.copy_saved_model().SerializeToString(deterministic=True), before)

    def test_single_machine_exports_one_model_without_rpc(self):
        model, plan = self._machine_plan(single=True)
        output = self._write(model, plan, self.directory / "single")
        files = list(output.glob("*/saved_model.pb"))
        self.assertEqual(len(files), 1)
        nodes = {node.name: node for node in
                 saved_model_pb2.SavedModel.FromString(files[0].read_bytes()).meta_graphs[0].graph_def.node}
        self.assertNotIn("AnncRemoteCall", {node.op for node in nodes.values()})
        self.assertEqual(nodes["remote/gpu"].device, "/device:GPU:0")

    def test_missing_machine_binding_is_rejected_before_writing(self):
        model, plan = self._machine_plan()
        del self.bindings["machine-b"]
        output = self.directory / "incomplete"
        with self.assertRaisesRegex(output_api.OutputError, "cover target machines exactly"):
            self._write(model, plan, output)
        self.assertFalse(output.exists())

    def test_generated_nodes_use_explicit_device_outside_compute_groups(self):
        model, plan = self._machine_plan(gpu_only=True)
        output = self._write(model, plan, self.directory / "generated")
        artifact = json.loads((output / "beta" / "device-binding.json").read_bytes())
        self.assertEqual(artifact["generated_device_id"], "cpu-b")
        self.assertTrue(artifact["generated_nodes"])
        self.assertTrue(all(artifact["node_devices"][name] == "/device:CPU:0"
                            for name in artifact["generated_nodes"]))
        self.assertEqual(artifact["node_devices"]["remote/cpu"], "/device:GPU:0")

    def test_writer_uses_hardware_bound_to_validated_plan(self):
        model, plan = self._machine_plan()
        output = output_api.write_partitioned_model(
            model, plan, self.directory / "plan-hardware",
            device_bindings=self.bindings,
        )
        manifest = json.loads((output / "output-manifest.json").read_bytes())
        self.assertEqual(set(manifest["device_bindings"]), {"alpha", "beta"})

    def test_nonzero_boundary_port_remaps_edges_and_metadata(self):
        nodes = [
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "axis", "op": "Const",
             "attrs": {"dtype": 3, "value": {"dtype": 3, "ints": [0]}}},
            {"name": "producer/split", "op": "Split",
             "inputs": ["axis", "input"], "attrs": {"T": 1, "num_split": 2}},
            {"name": "annc_boundary/producer/split/port_1", "op": "Identity",
             "inputs": ["input"], "attrs": {"T": 1}},
            {"name": "tail/use", "op": "Identity",
             "inputs": ["producer/split:1"], "attrs": {"T": 1}},
            {"name": "tail/out", "op": "Identity", "inputs": ["tail/use"],
             "attrs": {"T": 1}},
        ]
        def edit(meta):
            signature = meta.signature_def["local"]
            signature.inputs["x"].name = "producer/split:1"
            signature.outputs["y"].name = "tail/out:0"
            sparse = meta.signature_def["sparse"].inputs["x"].coo_sparse
            sparse.values_tensor_name = "producer/split:1"
            sparse.indices_tensor_name = "tail/use:0"
            sparse.dense_shape_tensor_name = "tail/out:0"
            meta.signature_def["other"].outputs["y"].name = "missing:0"
            meta.collection_def["tensors"].node_list.value.extend(
                ["producer/split:1", "tail/out:0", "missing:0"])
        model = self._model(nodes, edit=edit)
        plan = self._plan(model, {
            "head": [node["name"] for node in nodes[:4]],
            "tail": ["tail/use", "tail/out"],
        })
        output = self._write(model, plan, self.directory / "ports")
        data = (output / "tail" / "saved_model.pb").read_bytes()
        meta = saved_model_pb2.SavedModel.FromString(data).meta_graphs[0]
        graph = {node.name: node for node in meta.graph_def.node}
        replacement = "annc_boundary/producer/split/port_1_1:0"
        self.assertEqual(list(graph["tail/use"].input), [replacement])
        self.assertEqual(graph[replacement[:-2]].op, "Placeholder")
        self.assertEqual(graph[replacement[:-2]].attr["dtype"].type, 1)
        self.assertNotIn("shape", graph[replacement[:-2]].attr)
        self.assertEqual(meta.signature_def["local"].inputs["x"].name, replacement)
        self.assertEqual(
            meta.signature_def["sparse"].inputs["x"].coo_sparse.values_tensor_name,
            replacement,
        )
        self.assertNotIn("other", meta.signature_def)
        self.assertEqual(list(meta.collection_def["tensors"].node_list.value),
                         [replacement, "tail/out:0"])

    def test_unvalidated_candidate_and_mismatched_model_identity_are_rejected(self):
        model, plan = self._machine_plan()
        with self.assertRaisesRegex(output_api.OutputError, "ValidatedPlan"):
            self._write(model, plan.candidate, self.directory / "candidate")

        other_saved = model.copy_saved_model()
        other_saved.meta_graphs[0].graph_def.node[-1].attr["T"].type = 2
        other_path = self.directory / "other.pb"
        other_path.write_bytes(other_saved.SerializeToString(deterministic=True))
        other_model = SavedModelReader().read(str(other_path))
        output = self.directory / "identity" / "out"
        with self.assertRaisesRegex(output_api.OutputError, "model identity"):
            self._write(other_model, replace(plan, model=None), output)
        self.assertFalse(output.parent.exists())

    def test_plan_and_spec_tag_mismatches_are_rejected(self):
        model, plan = self._machine_plan()
        mismatches = (
            replace(plan, tags=("other",)),
            replace(plan, candidate=replace(
                plan.candidate, spec=replace(plan.candidate.spec, tags=("other",))
            )),
            replace(plan, model=replace(model, tags=("other",))),
        )
        for index, mismatch in enumerate(mismatches):
            with self.subTest(index=index):
                output = self.directory / f"tags-{index}" / "out"
                with self.assertRaisesRegex(output_api.OutputError, "tags"):
                    self._write(model, mismatch, output)
                self.assertFalse(output.parent.exists())

    def test_device_binding_rejects_logical_device_type_mismatch(self):
        model, plan = self._machine_plan()
        self.bindings["machine-a"]["devices"]["cpu-a"] = "/GPU:0"
        output = self.directory / "bad-binding"
        with self.assertRaisesRegex(output_api.OutputError, "device type mismatch"):
            self._write(model, plan, output)
        self.assertFalse(output.exists())

    def test_control_and_unknown_dtype_boundaries_are_rejected(self):
        model, plan = self._machine_plan()
        edge = next(
            edge for edge in plan.candidate.boundary_edges
            if edge.target_side == "alpha"
        )
        for index, bad_edge, message in (
            (0, replace(edge, control=True), "control boundary edge"),
            (1, replace(edge, dtype=None), "has no known dtype"),
        ):
            candidate = replace(
                plan.candidate, boundary_edges=(bad_edge,)
            )
            output = self.directory / f"invalid-edge-{index}"
            with self.subTest(message=message):
                with self.assertRaisesRegex(output_api.OutputError, message):
                    self._write(model, replace(plan, candidate=candidate), output)
                self.assertFalse(output.exists())

    def test_resources_and_repeated_exports_are_byte_stable(self):
        model, plan = self._machine_plan()
        for directory in ("variables", "assets", "assets.extra"):
            path = self.directory / directory / "nested" / "data"
            path.parent.mkdir(parents=True)
            path.write_bytes(b"resource snapshot")
        first = self._write(model, plan, self.directory / "first")
        second_dir = self.directory / "second"
        second_dir.mkdir()
        second = self._write(model, plan, second_dir)
        self.assertEqual(
            {str(path.relative_to(first)): path.read_bytes()
             for path in first.rglob("*") if path.is_file()},
            {str(path.relative_to(second)): path.read_bytes()
             for path in second.rglob("*") if path.is_file()})
        manifest = json.loads((first / "output-manifest.json").read_bytes())
        for side in ("alpha", "beta"):
            self.assertEqual(len(manifest["resources"][side]), 3)
            for resource in manifest["resources"][side]:
                self.assertEqual(resource["sha256"],
                                 hashlib.sha256(b"resource snapshot").hexdigest())
                self.assertEqual((first / side / resource["path"]).read_bytes(),
                                 b"resource snapshot")

    def test_invalid_resource_does_not_publish_partial_output(self):
        model, plan = self._machine_plan()
        (self.directory / "variables").write_bytes(b"not a directory")
        output = self.directory / "failed"
        output.mkdir()
        with self.assertRaisesRegex(output_api.OutputError, "expected a directory"):
            self._write(model, plan, output)
        self.assertEqual(list(output.iterdir()), [])
        self.assertEqual(list(self.directory.glob(".failed.tmp-*")), [])
