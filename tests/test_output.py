"""Materialized connected SavedModel output checks."""

import hashlib
import json
import os
import stat
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from annc_partition.communication import CommunicationInserter
from annc_partition.communication.target import (
    TargetCallConnectedValidator,
    TargetCallTransformer,
)
from annc_partition.granularity import SplitGranularity
from annc_partition.output import OutputError, write_communication_plan, write_partitioned_model
from annc_partition.partition import GraphPartitioner, ScopeHeuristic
from annc_partition.reader import SavedModelReader
from tests.partition_fixtures import fixture_hardware, gpu_fixture_hardware

try:
    import tensorflow  # noqa: F401

    HAS_TF = True
except ImportError:
    HAS_TF = False

if HAS_TF:
    from tensorflow.core.protobuf import saved_model_pb2

    try:
        from tests.helpers import (
            ACYCLIC_PIPELINE,
            build_model,
            write_inference_model,
            write_model,
        )
        from tests.op_spec_fixture import SYNTHETIC_TARGET, write_call_op_spec
        from tests.target_fixtures import (
            SINGLE_TARGET,
            SINGLE_TARGET_SIGNATURE,
            cut,
            options,
            target_plan,
        )
    except ImportError:
        from helpers import ACYCLIC_PIPELINE, build_model, write_inference_model, write_model
        from op_spec_fixture import SYNTHETIC_TARGET, write_call_op_spec
        from target_fixtures import (
            SINGLE_TARGET,
            SINGLE_TARGET_SIGNATURE,
            cut,
            options,
            target_plan,
        )


def _nodes(path: Path) -> dict:
    saved_model = saved_model_pb2.SavedModel()
    saved_model.ParseFromString(path.read_bytes())
    return {node.name: node for node in saved_model.meta_graphs[0].graph_def.node}


def _write_connected(model, plan, output):
    connected = CommunicationInserter().insert(model, plan)
    return write_partitioned_model(model, plan, output, connected=connected)


@unittest.skipUnless(HAS_TF, "TensorFlow is not installed")
class OutputTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.directory = Path(self._tmp.name)

    def test_writes_two_connected_saved_models(self):
        model = SavedModelReader().read(
            write_inference_model(self.directory, ACYCLIC_PIPELINE)
        )
        plan = GraphPartitioner().design(model, heuristic=ScopeHeuristic("gpu", hardware=gpu_fixture_hardware()))
        output = _write_connected(model, plan, self.directory / "out")

        cpu = _nodes(output / "cpu" / "saved_model.pb")
        gpu = _nodes(output / "gpu" / "saved_model.pb")
        self.assertIn("cpu/out", cpu)
        self.assertNotIn("gpu/gemm", cpu)
        self.assertIn("gpu/gemm", gpu)
        self.assertIn("gpu/out", gpu)
        self.assertEqual(
            [node.op for node in cpu.values() if node.op == "AnncRemoteCall"],
            ["AnncRemoteCall"],
        )
        self.assertTrue(
            any(node.op == "Placeholder" for node in gpu.values())
        )
        for nodes in (cpu, gpu):
            names = set(nodes)
            for node in nodes.values():
                for ref in node.input:
                    self.assertIn(ref.lstrip("^").rsplit(":", 1)[0], names)

        manifest = json.loads((output / "output-manifest.json").read_text())
        self.assertFalse(manifest["deployable"])
        self.assertTrue(manifest["communication"]["validated"])
        self.assertEqual(manifest["communication"]["call_count"], 1)
        self.assertEqual(manifest["sides"]["cpu"]["boundary_inputs"], [])
        self.assertEqual(len(manifest["sides"]["gpu"]["boundary_inputs"]), 1)
        self.assertTrue((output / "communication-plan.json").is_file())
        self.assertTrue((output / "partition-spec.json").is_file())
        self.assertTrue((output / "validation-report.json").is_file())
        graph_path = output / "partition-graph.json"
        graph = json.loads(graph_path.read_text())
        self.assertEqual(len(graph["nodes"]), 4)
        self.assertEqual(len(graph["edges"]), 4)
        self.assertNotIn("remote_boundaries", graph)
        self.assertEqual(
            manifest["partition_graph_sha256"],
            hashlib.sha256(graph_path.read_bytes()).hexdigest(),
        )

    def test_writers_preserve_directories_matching_legacy_staging_name(self):
        for kind in ("region", "target"):
            with self.subTest(kind=kind):
                output = self.directory / kind
                source = self.directory / f".{kind}.tmp-{os.getpid()}"
                source.mkdir()
                model = SavedModelReader().read(write_inference_model(source, ACYCLIC_PIPELINE))
                before = Path(model.path).read_bytes()
                hardware = gpu_fixture_hardware()
                validated = GraphPartitioner(hardware=hardware).design(
                    model, heuristic=ScopeHeuristic("gpu", hardware=hardware)
                )
                if kind == "region":
                    _write_connected(model, validated, output)
                else:
                    comm = CommunicationInserter("target").plan(model, validated)
                    write_communication_plan(model, validated, output, communication=comm)
                self.assertEqual(Path(model.path).read_bytes(), before)
                self.assertTrue((output / "output-manifest.json").is_file())
                self.assertEqual(list(self.directory.glob(f".{kind}.tmp-*")), [source])

    def test_connected_writer_preserves_model_bytes_without_static_bindings(self):
        model = SavedModelReader().read(
            write_inference_model(self.directory, ACYCLIC_PIPELINE)
        )
        plan = GraphPartitioner().design(
            model, heuristic=ScopeHeuristic("gpu", hardware=gpu_fixture_hardware())
        )
        connected = CommunicationInserter().insert(model, plan)
        output = write_partitioned_model(
            model, plan, self.directory / "connected-bytes", connected=connected
        )

        manifest = json.loads((output / "output-manifest.json").read_text())
        self.assertNotIn("device_bindings", manifest)
        for item in connected.models:
            side = output / item.target
            self.assertEqual((side / "saved_model.pb").read_bytes(), item.saved_model_bytes)
            self.assertFalse((side / "device-binding.json").exists())

    def test_shared_infrastructure_is_kept_on_both_sides(self):
        nodes = [
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "gpu/v", "op": "VariableV2",
             "attrs": {"dtype": 1, "_class": [b"loc:@gpu/v"]}},
            {"name": "gpu/v/init", "op": "Const", "attrs": {"dtype": 1}},
            {"name": "gpu/v/Assign", "op": "Assign",
             "inputs": ["gpu/v", "gpu/v/init"],
             "attrs": {"T": 1, "_class": [b"loc:@gpu/v"]}},
            {"name": "gpu/v/read", "op": "Identity", "inputs": ["gpu/v"],
             "attrs": {"T": 1, "_class": [b"loc:@gpu/v"]}},
            {"name": "gpu/mm", "op": "MatMul",
             "inputs": ["gpu/v/read", "gpu/v/read"], "attrs": {"T": 1}},
            {"name": "cpu/out", "op": "Identity", "inputs": ["input"],
             "attrs": {"T": 1}},
        ]
        model = SavedModelReader().read(
            write_inference_model(self.directory, nodes, name="infra.pb")
        )
        plan = GraphPartitioner().design(model, heuristic=ScopeHeuristic("gpu", hardware=gpu_fixture_hardware()))
        output = _write_connected(model, plan, self.directory / "infra-out")

        cpu = _nodes(output / "cpu" / "saved_model.pb")
        gpu = _nodes(output / "gpu" / "saved_model.pb")
        infrastructure = {"gpu/v", "gpu/v/init", "gpu/v/Assign", "gpu/v/read"}
        self.assertTrue(infrastructure <= set(cpu))
        self.assertTrue(infrastructure <= set(gpu))
        self.assertNotIn("gpu/mm", cpu)
        self.assertIn("gpu/mm", gpu)

    def test_callee_signature_and_collection_removals_are_reported(self):
        saved_model = saved_model_pb2.SavedModel()
        saved_model.ParseFromString(build_model(ACYCLIC_PIPELINE))
        meta = saved_model.meta_graphs[0]
        signature = meta.signature_def["serving_default"]
        signature.inputs["x"].name = "input:0"
        signature.inputs["x"].dtype = 1
        signature.outputs["y"].name = "cpu/out:0"
        signature.outputs["y"].dtype = 1
        signature.outputs["score"].name = "gpu/out:0"
        signature.outputs["score"].dtype = 1
        meta.collection_def["dangling"].node_list.value.append("missing:0")
        path = self.directory / "signature.pb"
        path.write_bytes(saved_model.SerializeToString())

        model = SavedModelReader().read(str(path))
        plan = GraphPartitioner().design(model, heuristic=ScopeHeuristic("gpu", hardware=gpu_fixture_hardware()))
        with self.assertLogs("annc_partition.output", level="WARNING") as captured:
            output = _write_connected(model, plan, self.directory / "signature-out")

        manifest = json.loads((output / "output-manifest.json").read_text())
        self.assertEqual(manifest["sides"]["cpu"]["signatures_removed"], [])
        self.assertEqual(
            manifest["sides"]["gpu"]["signatures_removed"], ["serving_default"]
        )
        self.assertEqual(manifest["sides"]["cpu"]["collections_removed"], ["dangling"])
        messages = "\n".join(captured.output)
        self.assertIn("SignatureDef", messages)
        self.assertIn("collection", messages)

    def test_pruned_plan_uses_its_bound_model(self):
        nodes = [
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "cpu/prep", "op": "Identity", "inputs": ["input"],
             "attrs": {"T": 1}},
            {"name": "gpu/out", "op": "Identity", "inputs": ["cpu/prep"],
             "attrs": {"T": 1}},
            {"name": "dead/out", "op": "Identity", "inputs": ["input"],
             "attrs": {"T": 1}},
        ]
        signature = {
            "inputs": {"x": ("input:0", 1)},
            "outputs": {"y": ("gpu/out:0", 1)},
        }
        model = SavedModelReader().read(
            write_inference_model(
                self.directory, nodes, name="pruned-output.pb", signature=signature
            )
        )
        config = self.directory / "pruned-output.json"
        config.write_text(
            json.dumps(
                {
                    "schema_version": 6,
                    "model": {"graph_sha256": model.sha256, "tags": ["serve"]},
                    "partition": {
                        "targets": [
                            {"id": "cpu", "machine_id": "cpu", "devices": [{"device_id": "cpu", "units": [{"kind": "node", "id": "input"}, {"kind": "scope", "id": "cpu"}]}]},
                            {"id": "gpu", "machine_id": "gpu", "devices": [{"device_id": "gpu", "units": [
                                {"kind": "node", "id": "gpu/out"},
                            ]}]},
                        ],
                        "host": "cpu",
                    },
                }
            )
        )
        plan = GraphPartitioner(hardware=gpu_fixture_hardware()).design(model, config_path=config, prune_dead=True)
        output = _write_connected(model, plan, self.directory / "pruned-output")
        cpu = _nodes(output / "cpu" / "saved_model.pb")
        gpu = _nodes(output / "gpu" / "saved_model.pb")
        self.assertIn("input", cpu)
        self.assertIn("gpu/out", gpu)
        self.assertNotIn("dead/out", cpu)
        self.assertNotIn("dead/out", gpu)

    def test_repeated_writes_are_byte_stable(self):
        model = SavedModelReader().read(
            write_inference_model(self.directory, ACYCLIC_PIPELINE, name="stable.pb")
        )
        first_plan = GraphPartitioner().design(model, heuristic=ScopeHeuristic("gpu", hardware=gpu_fixture_hardware()))
        second_plan = GraphPartitioner().design(model, heuristic=ScopeHeuristic("gpu", hardware=gpu_fixture_hardware()))
        first = _write_connected(model, first_plan, self.directory / "stable-one")
        second = _write_connected(model, second_plan, self.directory / "stable-two")
        for name in (
            "communication-plan.json",
            "partition-spec.json",
            "validation-report.json",
            "partition-graph.json",
            "output-manifest.json",
        ):
            self.assertEqual((first / name).read_bytes(), (second / name).read_bytes(), name)
        for target in ("cpu", "gpu"):
            self.assertEqual(
                (first / target / "saved_model.pb").read_bytes(),
                (second / target / "saved_model.pb").read_bytes(),
                target,
            )

    def test_unsafe_target_id_is_rejected_before_writing(self):
        model = SavedModelReader().read(
            write_inference_model(self.directory, ACYCLIC_PIPELINE, name="unsafe.pb")
        )
        plan = GraphPartitioner().design(model, heuristic=ScopeHeuristic("gpu", hardware=gpu_fixture_hardware()))
        connected = CommunicationInserter().insert(model, plan)
        unsafe = replace(connected.models[0], target="../escape")
        connected = replace(
            connected, models=(unsafe,) + tuple(connected.models[1:])
        )
        with self.assertRaisesRegex(OutputError, "safe output"):
            write_partitioned_model(
                model, plan, self.directory / "unsafe-out", connected=connected
            )
        self.assertFalse((self.directory / "unsafe-out").exists())

    def test_write_communication_plan_writes_plan_only_artifacts(self):
        nodes = list(ACYCLIC_PIPELINE) + [
            {"name": "dead/out", "op": "Identity", "inputs": ["input"], "attrs": {"T": 1}},
        ]
        sig = {
            "name": "serving_default",
            "inputs": {"x": ("input:0", 1)},
            "outputs": {"y1": ("cpu/out:0", 1), "y2": ("gpu/out:0", 1)},
        }
        model = SavedModelReader().read(
            write_inference_model(self.directory, nodes, name="planonly.pb", signature=sig)
        )
        hardware = gpu_fixture_hardware()
        draft = GraphPartitioner(hardware=hardware).plan(
            model,
            heuristic=ScopeHeuristic("gpu", hardware=hardware),
            prune_dead=True,
        )
        from annc_partition.validate import PartitionValidator

        report = PartitionValidator().validate(
            draft.candidate,
            draft.view,
            draft.model.graph_def,
            draft.model.meta_graph,
            hardware=hardware,
        )
        validated = draft.validated(report)
        comm_plan = CommunicationInserter(SplitGranularity.TARGET).plan(
            validated.model, validated
        )
        out_dir = self.directory / "plan-only"
        write_communication_plan(
            validated.model,
            validated,
            out_dir,
            communication=comm_plan,
            granularity=SplitGranularity.TARGET,
        )
        self.assertEqual(
            sorted(path.name for path in out_dir.iterdir()),
            [
                "communication-plan.json",
                "output-manifest.json",
                "partition-graph.json",
                "partition-spec.json",
                "validation-report.json",
            ],
        )
        manifest = json.loads((out_dir / "output-manifest.json").read_text())
        self.assertEqual(manifest["split_granularity"], "target")
        self.assertEqual(manifest["communication"]["kind"], "target")
        self.assertEqual(manifest["communication"]["plan_sha256"], comm_plan.sha256())
        self.assertEqual((out_dir / "communication-plan.json").read_bytes(), comm_plan.serialize())
        invalid = self.directory / "bad-plan"
        with self.assertRaisesRegex(OutputError, "graph SHA256"):
            write_communication_plan(
                model, validated, invalid, communication=replace(comm_plan, graph_sha256="0" * 64)
            )
        self.assertFalse(invalid.exists())
        self.assertFalse(manifest["deployable"])
        self.assertFalse(manifest["states"]["models_generated"])
        self.assertEqual(manifest["pruning"]["dead_node_count"], 1)
        self.assertNotIn("sides", manifest)

    def test_existing_non_empty_output_is_rejected(self):
        model = SavedModelReader().read(
            write_inference_model(self.directory, ACYCLIC_PIPELINE, name="occupied.pb")
        )
        plan = GraphPartitioner().design(model, heuristic=ScopeHeuristic("gpu", hardware=gpu_fixture_hardware()))
        connected = CommunicationInserter().insert(model, plan)
        output = self.directory / "occupied-out"
        output.mkdir()
        (output / "keep").write_text("keep")
        with self.assertRaisesRegex(OutputError, "non-empty"):
            write_partitioned_model(model, plan, output, connected=connected)
        self.assertEqual((output / "keep").read_text(), "keep")

    def _connected(self, name):
        model = SavedModelReader().read(
            write_inference_model(self.directory, ACYCLIC_PIPELINE, name=name)
        )
        plan = GraphPartitioner().design(model, heuristic=ScopeHeuristic("gpu", hardware=gpu_fixture_hardware()))
        return model, plan, CommunicationInserter().insert(model, plan)

    def test_a_described_io_file_is_written_next_to_its_model(self):
        model, plan, connected = self._connected(name="io.pb")
        content = b'{"feed": ["input:0"], "fetch": ["unit/call:0"]}\n'
        marked = tuple(
            replace(item, io_file=("io.json", content)) if item.target == "gpu" else item
            for item in connected.models
        )
        output = self.directory / "out"
        write_partitioned_model(model, plan, output, connected=replace(connected, models=marked))

        self.assertEqual((output / "gpu" / "io.json").read_bytes(), content)
        self.assertFalse((output / "cpu" / "io.json").exists())
        models = json.loads((output / "output-manifest.json").read_text())["communication"]["models"]
        self.assertEqual(
            (models["gpu"]["io_file_name"], models["gpu"]["io_file_sha256"]),
            ("io.json", hashlib.sha256(content).hexdigest()),
        )
        self.assertNotIn("io_file_name", models["cpu"])

    def test_an_io_file_name_that_leaves_its_side_is_refused(self):
        model, plan, connected = self._connected(name="escape.pb")
        caller, callee = connected.models
        for index, name in enumerate(("../escape.json", "sub/io.json", "", ".")):
            with self.subTest(name=name):
                escaping = replace(callee, io_file=(name, b"{}"))
                output = self.directory / f"escape-out-{index}"
                with self.assertRaisesRegex(OutputError, "safe file name"):
                    write_partitioned_model(
                        model, plan, output, connected=replace(connected, models=(caller, escaping))
                    )
                self.assertFalse(output.exists())

    def test_an_io_file_named_like_the_model_s_own_files_is_refused(self):
        model, plan, connected = self._connected(name="reserved.pb")
        # A SavedModel keeps its resources next to the model.
        (self.directory / "variables").mkdir()
        (self.directory / "variables" / "part-0").write_bytes(b"weights")
        caller, callee = connected.models
        for index, name in enumerate(
            ("saved_model.pb", "device-binding.json", "variables", "assets", "assets.extra")
        ):
            with self.subTest(name=name):
                clashing = replace(callee, io_file=(name, b"{}"))
                output = self.directory / f"reserved-out-{index}"
                with self.assertRaisesRegex(OutputError, "keeps for the model"):
                    write_partitioned_model(
                        model, plan, output, connected=replace(connected, models=(caller, clashing))
                    )
                self.assertFalse(output.exists())

    def test_a_target_call_plan_is_written_with_its_own_summary(self):
        # The description sits next to the model, where the rewrite looks for it.
        write_call_op_spec(self.directory)
        model = SavedModelReader().read(
            write_model(
                self.directory, SINGLE_TARGET, name="target.pb", signature=SINGLE_TARGET_SIGNATURE
            )
        )
        validated = cut(model)
        plan = target_plan(model, validated)
        connected = TargetCallTransformer().connect(model, validated, plan, options=options(plan))
        # The writer publishes a rewrite only once it has been rechecked.
        connected = replace(
            connected,
            report=TargetCallConnectedValidator().validate(
                model, validated, connected, options=options(plan)
            ),
        )

        output = self.directory / "out"
        write_partitioned_model(model, validated, output, connected=connected)

        call_node = connected.model("cpu").call_nodes[0]
        self.assertEqual(
            (output / "communication-plan.json").read_bytes(), plan.serialize()
        )
        for side in ("cpu", "gpu"):
            self.assertTrue((output / side / "saved_model.pb").is_file())
            self.assertTrue((output / side / "io.json").is_file())
        manifest = json.loads((output / "output-manifest.json").read_text())
        communication = manifest["communication"]
        self.assertEqual(communication["kind"], "target")
        self.assertEqual(communication["call_ids"], [call.id for call in plan.calls])
        self.assertEqual(communication["op_names"], [call_node])
        self.assertEqual(
            communication["callees"],
            [{"target": "gpu", "model_sha256": connected.model("gpu").sha256}],
        )
        self.assertEqual(communication["models"]["cpu"]["call_nodes"], [call_node])
        self.assertEqual(communication["models"]["gpu"]["io_file_name"], "io.json")
        self.assertTrue(communication["states"]["communication_validated"])
        self.assertFalse(manifest["deployable"])
        self.assertIn(
            "call nodes written from the operator description replace "
            "cross-target Placeholder inputs",
            manifest["notes"],
        )
        self.assertNotIn(
            "AnncRemoteCall nodes replace cross-target Placeholder inputs", manifest["notes"]
        )

    def test_a_connected_plan_is_written_only_with_its_own_cut(self):
        # The models are opaque bytes to the writer; the identity recorded on
        # their own plan is what ties them to the cut handed in beside them.
        model, plan, connected = self._connected(name="cut.pb")
        other_pipeline = [dict(node) for node in ACYCLIC_PIPELINE]
        other_pipeline[3] = {**other_pipeline[3], "name": "cpu/result"}
        other = SavedModelReader().read(
            write_inference_model(self.directory, other_pipeline, name="other.pb")
        )
        other_plan = GraphPartitioner().design(
            other, heuristic=ScopeHeuristic("gpu", hardware=gpu_fixture_hardware())
        )
        output = self.directory / "mixed"
        with self.assertRaisesRegex(OutputError, "another model or cut"):
            write_partitioned_model(other, other_plan, output, connected=connected)
        self.assertFalse(output.exists())

    def test_a_connected_plan_is_written_only_with_the_plan_s_model(self):
        # A plan may carry no bound model; the model handed in beside it is
        # then what the export is published from, so it has to be the one cut.
        model, plan, connected = self._connected(name="bound.pb")
        unbound = replace(plan, model=None)
        output = self.directory / "unbound"
        write_partitioned_model(model, unbound, output, connected=connected)
        manifest = json.loads((output / "output-manifest.json").read_text())
        self.assertEqual(manifest["source"]["sha256"], model.sha256)

        # Same node names, another graph: nothing else in the writer would notice.
        foreign_pipeline = [dict(node) for node in ACYCLIC_PIPELINE]
        foreign_pipeline[1]["device"] = "/device:GPU:1"
        foreign = SavedModelReader().read(
            write_inference_model(self.directory, foreign_pipeline, name="foreign.pb")
        )
        output = self.directory / "foreign"
        with self.assertRaisesRegex(OutputError, "connected export model identity"):
            write_partitioned_model(foreign, unbound, output, connected=connected)
        self.assertFalse(output.exists())

    def test_a_connected_plan_is_written_only_once_rechecked_clean(self):
        model, plan, connected = self._connected(name="rechecked.pb")
        for index, report in enumerate((None, SimpleNamespace(errors=(object(),)))):
            with self.subTest(report=report):
                output = self.directory / f"unrechecked-out-{index}"
                with self.assertRaisesRegex(OutputError, "not rechecked clean"):
                    write_partitioned_model(
                        model, plan, output, connected=replace(connected, report=report)
                    )
                self.assertFalse(output.exists())

    def test_a_side_whose_digest_does_not_describe_its_bytes_is_refused(self):
        model, plan, connected = self._connected(name="digest.pb")
        for index, side in enumerate(connected.models):
            with self.subTest(target=side.target):
                marked = replace(side, sha256="0" * 64)
                models = tuple(
                    marked if item.target == side.target else item
                    for item in connected.models
                )
                output = self.directory / f"digest-out-{index}"
                with self.assertRaisesRegex(
                    OutputError, "saved_model_sha256 does not describe"
                ):
                    write_partitioned_model(
                        model, plan, output, connected=replace(connected, models=models)
                    )
                self.assertFalse(output.exists())

    def test_a_target_written_twice_is_refused(self):
        model, plan, connected = self._connected(name="twice.pb")
        doubled = replace(connected, models=connected.models + connected.models[:1])
        output = self.directory / "twice-out"
        with self.assertRaisesRegex(OutputError, "appears more than once"):
            write_partitioned_model(model, plan, output, connected=doubled)
        self.assertFalse(output.exists())

    def test_the_published_directory_follows_the_umask(self):
        model, plan, connected = self._connected(name="umask.pb")
        previous = os.umask(0o027)
        self.addCleanup(os.umask, previous)
        output = self.directory / "umask-out"
        write_partitioned_model(model, plan, output, connected=connected)
        self.assertEqual(stat.S_IMODE(output.stat().st_mode), 0o750)
        self.assertEqual(stat.S_IMODE((output / "cpu").stat().st_mode), 0o750)

    def test_a_graph_node_outside_every_side_is_an_output_fault(self):
        model, plan, connected = self._connected(name="uncovered.pb")
        cpu, gpu = plan.candidate.sides
        starved = replace(
            plan, candidate=replace(plan.candidate, sides=(replace(cpu, nodes=()), gpu))
        )
        output = self.directory / "uncovered-out"
        with self.assertRaisesRegex(OutputError, "does not cover"):
            write_partitioned_model(model, starved, output, connected=connected)
        self.assertFalse(output.exists())
        self.assertEqual(list(self.directory.glob(".uncovered-out.tmp-*")), [])
