"""Synthetic graph composition: independent of private models and services."""

import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from annc_partition.cli import Cli
from annc_partition.merge import MergeError, merge_models
from annc_partition.reader import SavedModelReader
from tensorflow.core.protobuf import saved_model_pb2

try:
    from tests.helpers import write_merge_pair
except ImportError:
    from helpers import write_merge_pair


class MergeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.sources = self.root / "sources"
        self.sources.mkdir()
        self.primary, self.secondary, self.config = write_merge_pair(self.sources)
        self.contract = self.root / "merge.json"
        self.output = self.root / "merged"

    def merge(self, output=None):
        self.contract.write_text(json.dumps(self.config), encoding="utf-8")
        return merge_models(self.primary, self.secondary, str(self.contract), str(output or self.output))

    def change(self, alias, fn):
        path = self.primary if alias == "primary" else self.secondary
        sm = saved_model_pb2.SavedModel.FromString(Path(path).read_bytes())
        fn(sm.meta_graphs[0])
        Path(path).write_bytes(sm.SerializeToString(deterministic=True))

    def assert_failure(self, code, subject=None):
        with self.assertRaises(MergeError) as caught:
            self.merge()
        message = str(caught.exception)
        self.assertTrue(message.startswith(code + ":"), message)
        self.assertGreater(len(message.split(": ")), 2)
        if subject:
            self.assertIn(subject, message)
        self.assertFalse(self.output.exists())

    def test_determinism_immutability_and_signature(self):
        before = [Path(p).read_bytes() for p in (self.primary, self.secondary)]
        path = self.merge()
        model = SavedModelReader().read(path)
        self.assertEqual(model.meta_graph.signature_def["serving_default"].outputs["y"].name, "gpu/out:0")
        second = self.merge(self.root / "again")
        self.assertEqual(Path(path).read_bytes(), Path(second).read_bytes())
        self.assertEqual(before, [Path(p).read_bytes() for p in (self.primary, self.secondary)])
        report = json.loads((self.output / "merge-report.json").read_text())
        self.assertEqual(report["node_count"], 4)
        self.assertNotIn("control_bindings", report["contract"])
        self.assertNotIn("control_consumer_counts", report)
        self.assertFalse(report["states"]["deployable"])
        self.assertEqual(report["sha256"], hashlib.sha256(Path(path).read_bytes()).hexdigest())

    def test_explicit_nonzero_output(self):
        def edit(meta):
            n = meta.graph_def.node.add(name="split", op="IdentityN", input=["gin", "gin"])
            n.attr["T"].list.type.extend([1, 1])
        self.change("secondary", edit)
        self.config["secondary_output"] = "split:1"
        path = self.merge()
        self.assertEqual(SavedModelReader().read(path).meta_graph.signature_def["serving_default"].outputs["y"].name, "split:1")

    def test_unknown_observations_require_consent(self):
        self.config["allow_unknown_signatures"] = False
        self.assert_failure("merge_unknown_signature", "gin:0")

    def test_dtype_mismatch(self):
        self.change("secondary", lambda m: m.graph_def.node[0].attr["T"].list.type.__setitem__(0, 9))
        self.assert_failure("merge_dtype", "gin:0")

    def test_shape_mismatch(self):
        self.change("secondary", lambda m: m.graph_def.node[0].attr["_output_shapes"].list.shape.add().dim.add(size=3))
        self.change("primary", lambda m: m.graph_def.node[1].attr["_output_shapes"].list.shape.add().dim.add(size=2))
        self.assert_failure("merge_shape", "gin:0")

    def test_invalid_port(self):
        self.config["secondary_output"] = "gpu/out:2"
        self.assert_failure("merge_port", "gpu/out:2")

    def test_missing_node(self):
        self.config["secondary_output"] = "absent:0"
        self.assert_failure("merge_binding", "absent")

    def test_duplicate_fields_rejected(self):
        self.change("primary", lambda m: m.graph_def.node[2].attr["NameList"].list.s.extend([b"feature"]))
        self.assert_failure("merge_boundary", "unique")

    def test_unknown_config_field(self):
        self.config["typo"] = True
        self.assert_failure("merge_config", "unknown keys")

    def test_deleted_source(self):
        self.change("primary", lambda m: m.graph_def.node[2].input.__setitem__(0, "stub:0"))
        self.assert_failure("merge_binding", "scheduled for deletion")

    def test_invalid_boundary_output_port_rejected(self):
        self.change("secondary", lambda m: m.graph_def.node[2].input.append("gin:1"))
        self.assert_failure("merge_port", "gin:1")

    def test_collision(self):
        self.change("secondary", lambda m: m.graph_def.node.add(name="input", op="NoOp"))
        self.assert_failure("merge_name_collision", "input")

    def test_new_cycle(self):
        self.change("primary", lambda m: m.graph_def.node[1].input.__setitem__(0, "stub:0"))
        self.assert_failure("merge_cycle")

    def test_boundary_control_reference_rejected(self):
        self.change("secondary", lambda m: m.graph_def.node[1].input.append("^gin"))
        self.assert_failure("merge_unmapped", "control")

    def test_unrelated_control_reference_preserved(self):
        self.change("secondary", lambda m: m.graph_def.node[2].input.append("^gpu/body"))
        model = SavedModelReader().read(self.merge())
        nodes = {n.name: n for n in model.graph_def.node}
        self.assertIn("^gpu/body", nodes["gpu/out"].input)

    def test_colocation_requires_policy_and_preserves_other_classes(self):
        self.change("secondary", lambda m: m.graph_def.node[1].attr["_class"].list.s.extend([b"loc:@gin", b"custom-class"]))
        self.assert_failure("merge_colocation", "gpu/body")
        self.config["colocation_policy"] = "drop_deleted"
        path = self.merge()
        nodes = {n.name: n for n in SavedModelReader().read(path).graph_def.node}
        self.assertEqual(list(nodes["gpu/body"].attr["_class"].list.s), [b"custom-class"])

    def test_deleted_colocation_must_not_capture_other_model_same_name(self):
        def edit(meta):
            meta.graph_def.node[0].name = "input"
            meta.graph_def.node[1].input[0] = "input"
            meta.graph_def.node[1].attr["_class"].list.s.append(b"loc:@input")
        self.change("secondary", edit)
        self.config["secondary_inputs"] = "input"
        self.assert_failure("merge_colocation", "gpu/body")
        self.config["colocation_policy"] = "drop_deleted"
        path = self.merge()
        self.assertFalse({n.name: n for n in SavedModelReader().read(path).graph_def.node}["gpu/body"].attr["_class"].list.s)

    def test_metadata_requires_explicit_discard(self):
        self.change("secondary", lambda m: m.collection_def["notes"].bytes_list.value.append(b"opaque"))
        self.assert_failure("merge_metadata", "secondary")
        self.config["non_owner_metadata"] = "discard"
        self.merge()
        self.assertIn("collection_def", json.loads((self.output / "merge-report.json").read_text())["metadata"]["discarded_non_owner_metadata"])

    def test_object_graph_is_explicitly_unsupported(self):
        self.change("secondary", lambda m: m.object_graph_def.nodes.add())
        self.assert_failure("merge_object_graph", "secondary")

    def test_resources_require_policy(self):
        self.change("secondary", lambda m: m.graph_def.node.add(name="var", op="VariableV2").attr["dtype"].__setattr__("type", 1))
        self.assert_failure("merge_resources", "secondary")
        self.config["resources"] = "graph_only"
        self.merge()

    def test_single_owner_resource_copy(self):
        other = self.root / "second-source"
        other.mkdir()
        new_path = other / "b.pb"
        new_path.write_bytes(Path(self.secondary).read_bytes())
        self.secondary = str(new_path)
        (self.sources / "assets").mkdir()
        (self.sources / "assets" / "vocab.txt").write_text("sample")
        self.config["resources"] = "primary"
        self.merge()
        self.assertEqual((self.output / "assets" / "vocab.txt").read_text(), "sample")

    def test_existing_output_is_never_overwritten(self):
        self.output.mkdir()
        sentinel = self.output / "keep"
        sentinel.write_text("keep")
        with self.assertRaisesRegex(MergeError, "merge_output"):
            self.merge()
        self.assertEqual(sentinel.read_text(), "keep")

    def test_input_ancestor_output_rejected(self):
        with self.assertRaisesRegex(MergeError, "merge_output"):
            self.merge(self.sources / "nested")

    def test_cli_option_dependencies(self):
        with self.assertRaises(SystemExit) as exc:
            Cli().parse([self.primary, "--merge", "-g", "scope", "-o", "out"])
        self.assertEqual(exc.exception.code, 2)
        with self.assertRaises(SystemExit):
            Cli().parse([self.primary, "--merge-model", self.secondary, "-g", "scope", "-o", "out"])
        self.assertIsNone(Cli().parse([self.primary, "-g", "scope", "-o", "out"]).get_merge_options())

    def test_function_union_and_conflict(self):
        def function(meta, name, stateful=False):
            fn = meta.graph_def.library.function.add()
            fn.signature.name = name
            fn.signature.is_stateful = stateful
        self.change("primary", lambda m: function(m, "Shared"))
        self.change("secondary", lambda m: function(m, "Shared"))
        self.change("secondary", lambda m: function(m, "Extra"))
        path = self.merge()
        self.assertEqual({f.signature.name for f in SavedModelReader().read(path).graph_def.library.function}, {"Shared", "Extra"})
        self.output = self.root / "conflict"
        self.change("secondary", lambda m: setattr(m.graph_def.library.function[0].signature, "is_stateful", True))
        self.assert_failure("merge_function_conflict", "Shared")

    def test_embedded_private_opdefs(self):
        def add(meta, output_type):
            op = meta.meta_info_def.stripped_op_list.op.add(name="PrivateIdentity")
            op.output_arg.add(name="output", type=output_type)
        self.change("secondary", lambda m: add(m, 1))
        self.change("secondary", lambda m: setattr(m.graph_def.node[2], "op", "PrivateIdentity"))
        self.merge()
        self.output = self.root / "op-conflict"
        self.change("primary", lambda m: add(m, 9))
        self.assert_failure("merge_op_conflict", "PrivateIdentity")

    def test_unregistered_op_unknown_type_kept_unknown(self):
        self.change("secondary", lambda m: setattr(m.graph_def.node[2], "op", "UnregisteredExample"))
        self.merge()
        report = json.loads((self.output / "merge-report.json").read_text())
        self.assertIsNone(report["bindings"][1]["dtype"][1])
        self.assertTrue(report["bindings"][1]["unknown"])

    def test_existing_cycle_preserved_without_claiming_execution(self):
        def add(meta):
            meta.graph_def.node.add(name="cycle_a", op="NoOp", input=["^cycle_b"])
            meta.graph_def.node.add(name="cycle_b", op="NoOp", input=["^cycle_a"])
        self.change("secondary", add)
        self.merge()
        self.assertFalse(json.loads((self.output / "merge-report.json").read_text())["states"]["runtime_ready"])

    def test_return_source_scheduled_for_deletion_rejected(self):
        self.config["secondary_output"] = "gin:0"
        self.assert_failure("merge_binding", "scheduled for deletion")

    def test_cycle_validator_rejects_new_self_cycle(self):
        # Exercise the independent validator directly: the supported cross-model
        # boundary protocol cannot create a one-node cycle after name checks.
        from annc_partition.merge.facts import check_new_cycles
        from tensorflow.core.framework import node_def_pb2

        original = node_def_pb2.NodeDef(name="result", op="Identity")
        merged = copy.deepcopy(original)
        merged.input.append("result:0")
        with self.assertRaisesRegex(MergeError, "merge_cycle: result: .*self cycle"):
            check_new_cycles([merged], {"primary": [original]},
                             {"result": ("primary", "result")})

    def test_owner_collection_reference_rewritten_and_dangling_rejected(self):
        self.change("primary", lambda m: m.collection_def["results"].node_list.value.append("stub:0"))
        path = self.merge()
        self.assertEqual(list(SavedModelReader().read(path).meta_graph.collection_def["results"].node_list.value), ["gpu/out:0"])
        self.output = self.root / "bad-collection"
        self.change("primary", lambda m: m.collection_def["results"].node_list.value.append("missing"))
        self.assert_failure("merge_collection", "results")

    def test_collection_preserves_operation_tensor_and_unchanged_references(self):
        self.change("primary", lambda m: m.collection_def["results"].node_list.value.extend(["stub", "stub:0", "cpu/prep"]))
        meta = SavedModelReader().read(self.merge()).meta_graph
        self.assertEqual(list(meta.collection_def["results"].node_list.value),
                         ["gpu/out", "gpu/out:0", "cpu/prep"])

    def test_collection_preserves_nonzero_tensor_port(self):
        def edit(meta):
            node = meta.graph_def.node.add(name="multi", op="IdentityN", input=["gin", "gin"])
            node.attr["T"].list.type.extend([1, 1])
        self.change("secondary", edit)
        self.change("primary", lambda m: m.collection_def["results"].node_list.value.extend(["stub", "stub:0"]))
        self.config["secondary_output"] = "multi:1"
        meta = SavedModelReader().read(self.merge()).meta_graph
        self.assertEqual(list(meta.collection_def["results"].node_list.value), ["multi", "multi:1"])

    def test_operation_reference_with_multiple_targets_rejected(self):
        def caller(meta):
            node = meta.graph_def.node[2]
            node.input.append("input:0")
            node.attr["NameList"].list.s.append(b"another")
        def callee(meta):
            node = meta.graph_def.node[0]
            node.attr["NameList"].list.s.append(b"another:0")
            node.attr["T"].list.type.append(1)
            meta.collection_def["results"].node_list.value.append("gin")
        self.change("primary", caller)
        self.change("secondary", callee)
        self.config["metadata_owner"] = "secondary"
        self.assert_failure("merge_metadata_reference", "ambiguous replacement operations")

    def test_operation_reference_multiple_ports_of_one_target_preserved(self):
        def caller(meta):
            node = meta.graph_def.node.add(name="features", op="IdentityN", input=["input", "input"])
            node.attr["T"].list.type.extend([1, 1])
            meta.graph_def.node[2].input[:] = ["features:0", "features:1"]
            meta.graph_def.node[2].attr["NameList"].list.s.append(b"another")
        def callee(meta):
            node = meta.graph_def.node[0]
            node.attr["NameList"].list.s.append(b"another:0")
            node.attr["T"].list.type.append(1)
            meta.collection_def["results"].node_list.value.append("gin")
        self.change("primary", caller)
        self.change("secondary", callee)
        self.config["metadata_owner"] = "secondary"
        meta = SavedModelReader().read(self.merge()).meta_graph
        self.assertEqual(list(meta.collection_def["results"].node_list.value), ["features"])

    def test_ref_dtype_preserved_for_registered_and_type_list_outputs(self):
        from annc_partition.merge.facts import outputs
        from tensorflow.core.framework import node_def_pb2, op_def_pb2

        variable = node_def_pb2.NodeDef(name="variable", op="VariableV2")
        variable.attr["dtype"].type = 1
        self.assertEqual(outputs(variable, {}), [101])
        op = op_def_pb2.OpDef(name="ReferenceList")
        op.output_arg.add(name="values", type_list_attr="T", is_ref=True)
        node = node_def_pb2.NodeDef(name="refs", op="ReferenceList")
        node.attr["T"].list.type.extend([1, 9, 0, 101])
        self.assertEqual(outputs(node, {op.name: op}), [101, 109, None, 101])

    def test_ref_tensor_boundary_rejected_even_in_graph_only_mode(self):
        def caller(meta):
            node = meta.graph_def.node[1]
            node.op = "VariableV2"
            node.ClearField("input")
            node.ClearField("attr")
            node.attr["dtype"].type = 1
            node.attr["shape"].shape.SetInParent()
        def callee(meta):
            meta.meta_info_def.stripped_op_list.op[0].output_arg[0].is_ref = True
        self.change("primary", caller)
        self.change("secondary", callee)
        self.config["resources"] = "graph_only"
        self.assert_failure("merge_resource_binding", "reference tensor seams")

    def test_initialization_and_training_operation_signatures_preserved(self):
        def edit(meta):
            for kind in ("init", "train"):
                key = f"__saved_model_{kind}_op"
                meta.graph_def.node.add(name=kind, op="NoOp")
                meta.signature_def[key].outputs[key].name = kind
                if kind == "init":
                    meta.signature_def[key].outputs[key].tensor_shape.unknown_rank = True
        self.change("primary", edit)
        meta = SavedModelReader().read(self.merge()).meta_graph
        for kind in ("init", "train"):
            key = f"__saved_model_{kind}_op"
            self.assertEqual(meta.signature_def[key].outputs[key].name, kind)
        observations = json.loads((self.output / "merge-report.json").read_text())["metadata"]["signature_observations"]
        self.assertEqual({o["operation"] for o in observations if o["kind"] == "operation"}, {"init", "train"})

    def test_operation_signature_references_rewritten(self):
        key = "__saved_model_init_op"
        self.change("primary", lambda m: setattr(m.signature_def[key].outputs[key], "name", "stub"))
        meta = SavedModelReader().read(self.merge()).meta_graph
        self.assertEqual(meta.signature_def[key].outputs[key].name, "gpu/out")

    def test_reserved_signature_tensor_reference_preserves_port(self):
        key = "__saved_model_train_op"
        def edit(meta):
            info = meta.signature_def[key].outputs[key]
            info.name = "stub:0"
            info.tensor_shape.unknown_rank = True
        self.change("primary", edit)
        meta = SavedModelReader().read(self.merge()).meta_graph
        self.assertEqual(meta.signature_def[key].outputs[key].name, "gpu/out:0")

    def test_operation_signature_schema_and_reference_checked(self):
        key = "__saved_model_init_op"
        self.change("primary", lambda m: m.graph_def.node.add(name="initialize", op="NoOp"))
        before = Path(self.primary).read_bytes()
        cases = [
            (lambda s: setattr(s.outputs["wrong"], "name", "initialize"), "merge_signature", "reserved output key"),
            (lambda s: setattr(s.outputs[key], "name", "initialize:0"), "merge_port", "0 outputs"),
            (lambda s: setattr(s.outputs[key], "dtype", 1), "merge_signature", "cannot declare"),
            (lambda s: s.outputs[key].tensor_shape.SetInParent(), "merge_signature", "cannot declare"),
            (lambda s: setattr(s.outputs[key], "name", "missing"), "merge_signature", "removed operation"),
        ]
        for edit, code, message in cases:
            with self.subTest(message=message):
                def change(meta):
                    sig = meta.signature_def[key]
                    sig.outputs[key].name = "initialize"
                    edit(sig)
                self.change("primary", change)
                self.assert_failure(code, message)
                Path(self.primary).write_bytes(before)

    def test_malformed_signature_references_have_domain_diagnostics(self):
        for tensor in ("input:bad", "input:-1", "input:", "^input", "input:0:1", "input: 0", "input:" + "1" * 5000):
            with self.subTest(tensor=tensor[:30]):
                self.change("primary", lambda m: setattr(m.signature_def["serving_default"].outputs["y"], "name", tensor))
                self.assert_failure("merge_reference")

    def test_primary_signature_independent_of_metadata_owner(self):
        self.config["metadata_owner"] = "secondary"
        self.change("secondary", lambda m: m.signature_def["g_only"].outputs["z"].__setattr__("name", "gpu/body:0"))
        path = self.merge()
        signatures = SavedModelReader().read(path).meta_graph.signature_def
        self.assertEqual(set(signatures), {"serving_default"})
        self.assertEqual(signatures["serving_default"].outputs["y"].name, "gpu/out:0")

    def test_saver_dangling_rejected(self):
        self.change("primary", lambda m: setattr(m.saver_def, "restore_op_name", "stub"))
        self.assert_failure("merge_saver", "stub")

    def test_resource_owner_mismatch_and_multiple_state_sources(self):
        self.config["resources"] = "secondary"
        self.assert_failure("merge_resources", "secondary")
        self.config["resources"] = "primary"
        self.change("secondary", lambda m: m.graph_def.node.add(name="variable", op="VarHandleOp").attr["dtype"].__setattr__("type", 1))
        self.assert_failure("merge_resources", "secondary")

    def test_partition_output_must_be_separate(self):
        self.contract.write_text(json.dumps(self.config))
        with self.assertRaisesRegex(MergeError, "merge_output.*disjoint"):
            merge_models(self.primary, self.secondary, str(self.contract), str(self.output), partition_output=str(self.output / "split"))
        self.assertFalse(self.output.exists())

    def test_strict_contract_variants(self):
        for key in tuple(self.config):
            with self.subTest(missing=key):
                old = self.config.pop(key)
                self.assert_failure("merge_config", "required keys")
                self.config[key] = old
        for key, value in [("metadata_owner", "third"), ("allow_unknown_signatures", "yes"),
                           ("primary_call", "stub:0"), ("secondary_output", "gpu/out"), ("resources", [])]:
            with self.subTest(key=key):
                original = copy.deepcopy(self.config)
                self.config[key] = value
                self.assert_failure("merge_config" if key != "secondary_output" else "merge_reference")
                self.config = original

    def test_duplicate_json_key_and_malformed_json(self):
        for text in ['{"schema_version":1,"schema_version":1}', '{broken']:
            self.contract.write_text(text)
            with self.assertRaisesRegex(MergeError, "merge_config"):
                merge_models(self.primary, self.secondary, str(self.contract), str(self.output))
        self.assertFalse(self.output.exists())

    def test_no_primary_signature_never_uses_secondary(self):
        self.config["metadata_owner"] = "secondary"
        self.change("primary", lambda m: m.ClearField("signature_def"))
        self.change("secondary", lambda m: m.signature_def["g"].outputs["z"].__setattr__("name", "gpu/out:0"))
        self.assertFalse(SavedModelReader().read(self.merge()).meta_graph.signature_def)

    def test_signature_unknown_is_audited(self):
        self.merge()
        audit = json.loads((self.output / "merge-report.json").read_text())["metadata"]
        self.assertEqual(audit["signature_source"], "primary")
        self.assertTrue(all(o["unknown"] for o in audit["signature_observations"]))

    def test_signature_dtype_conflict_rejected(self):
        self.change("primary", lambda m: setattr(m.signature_def["serving_default"].outputs["y"], "dtype", 9))
        self.assert_failure("merge_signature", "dtype")

    def test_signature_shape_conflict_rejected(self):
        self.change("primary", lambda m: m.signature_def["serving_default"].outputs["y"].tensor_shape.dim.add(size=3))
        self.change("secondary", lambda m: m.graph_def.node[2].attr["_output_shapes"].list.shape.add().dim.add(size=2))
        self.assert_failure("merge_signature", "shape")

    def test_signature_known_shape_preserved(self):
        self.change("primary", lambda m: m.signature_def["serving_default"].outputs["y"].tensor_shape.dim.add(size=2))
        self.change("secondary", lambda m: m.graph_def.node[2].attr["_output_shapes"].list.shape.add().dim.add(size=2))
        self.merge()
        obs = json.loads((self.output / "merge-report.json").read_text())["metadata"]["signature_observations"]
        self.assertFalse(next(o for o in obs if o["direction"] == "outputs")["unknown"])

    def test_signature_missing_reference_rejected(self):
        self.change("primary", lambda m: setattr(m.signature_def["serving_default"].outputs["y"], "name", "absent:0"))
        self.assert_failure("merge_signature", "removed")

    def test_signature_deleted_unmapped_port_rejected(self):
        self.change("primary", lambda m: setattr(m.signature_def["serving_default"].outputs["y"], "name", "stub:1"))
        self.assert_failure("merge_signature", "without a replacement")

    def test_sparse_signature_rejected_without_silent_clear(self):
        self.change("primary", lambda m: m.signature_def["serving_default"].outputs["y"].coo_sparse.__setattr__("values_tensor_name", "stub:0"))
        self.assert_failure("merge_signature", "dense")

    def test_multiple_metagraphs_rejected(self):
        model = saved_model_pb2.SavedModel.FromString(Path(self.primary).read_bytes())
        model.meta_graphs.add().CopyFrom(model.meta_graphs[0])
        Path(self.primary).write_bytes(model.SerializeToString())
        from annc_partition.reader import ModelReadError
        with self.assertRaises(ModelReadError):
            self.merge()
        self.assertFalse(self.output.exists())

    def test_operation_names_do_not_determine_boundary_support(self):
        def rename(meta):
            for node in meta.graph_def.node:
                if node.name in {"stub", "gin"}:
                    old = node.op
                    node.op = "Renamed" + old
                    for op in meta.meta_info_def.stripped_op_list.op:
                        if op.name == old:
                            op.name = node.op
        self.change("primary", rename)
        self.change("secondary", rename)
        path = self.merge()
        self.assertEqual(SavedModelReader().read(path).meta_graph.signature_def["serving_default"].outputs["y"].name, "gpu/out:0")
        report = json.loads((self.output / "merge-report.json").read_text())
        self.assertEqual(report["contract"]["boundary_evidence"]["field_matching"], "typed_annotations")

    def test_boundary_without_field_evidence_rejected(self):
        self.change("primary", lambda m: m.graph_def.node[2].attr.__delitem__("NameList"))
        self.assert_failure("merge_boundary", "NameList")

    def test_exact_field_ids_are_not_reinterpreted_as_annotations(self):
        self.change("primary", lambda m: m.graph_def.node[2].attr["NameList"].list.s.__setitem__(0, b"feature:1"))
        self.change("secondary", lambda m: m.graph_def.node[0].attr["NameList"].list.s.__setitem__(0, b"feature:1"))
        self.merge()
        evidence = json.loads((self.output / "merge-report.json").read_text())["contract"]["boundary_evidence"]
        self.assertEqual(evidence["field_matching"], "exact")
        self.assertEqual(evidence["fields"][0]["field"], "feature:1")

    def test_type_attribute_evidence_without_embedded_opdefs(self):
        for alias in ("primary", "secondary"):
            self.change(alias, lambda m: m.meta_info_def.ClearField("stripped_op_list"))
        self.merge()
        evidence = json.loads((self.output / "merge-report.json").read_text())["contract"]["boundary_evidence"]
        self.assertEqual(evidence["caller_output_types"], "OutputTypes")
        self.assertEqual(evidence["callee_output_types"], "T")

    def test_missing_output_arity_evidence_rejected(self):
        def edit(meta):
            meta.meta_info_def.ClearField("stripped_op_list")
            del meta.graph_def.node[2].attr["OutputTypes"]
        self.change("primary", edit)
        self.assert_failure("merge_boundary", "output arity")

    def test_missing_configured_boundary_rejected(self):
        for key in ("primary_call", "secondary_inputs"):
            original = self.config[key]
            self.config[key] = "missing"
            self.assert_failure("merge_boundary", "does not exist")
            self.config[key] = original

    def test_input_and_output_declaration_counts_checked(self):
        before = {alias: Path(path).read_bytes() for alias, path in (("primary", self.primary), ("secondary", self.secondary))}
        cases = [
            ("primary", lambda m: m.graph_def.node[2].input.append("input"), "every data input"),
            ("primary", lambda m: m.graph_def.node[2].attr["InputTypes"].list.type.extend([1, 1]), "InputTypes count"),
            ("secondary", lambda m: m.graph_def.node[0].attr["T"].list.type.append(1), "output type count"),
        ]
        for alias, edit, message in cases:
            with self.subTest(message=message):
                self.change(alias, edit)
                self.assert_failure("merge_boundary", message)
                Path(self.primary if alias == "primary" else self.secondary).write_bytes(before[alias])

    def test_caller_declared_type_must_agree_with_observed_input(self):
        self.change("primary", lambda m: m.graph_def.node[2].attr["InputTypes"].list.type.append(9))
        self.assert_failure("merge_dtype", "InputTypes disagrees")

    def test_annotations_need_known_types_or_caller_declarations(self):
        self.change("primary", lambda m: setattr(m.graph_def.node[1], "op", "UndescribedFeature"))
        self.assert_failure("merge_boundary", "known compatible field types")
        self.change("primary", lambda m: m.graph_def.node[2].attr["InputTypes"].list.type.append(1))
        self.merge()

    def test_exact_fields_allow_unknown_types_with_explicit_consent(self):
        self.change("primary", lambda m: setattr(m.graph_def.node[1], "op", "UndescribedFeature"))
        self.change("secondary", lambda m: m.graph_def.node[0].attr["NameList"].list.s.__setitem__(0, b"feature"))
        self.merge()
        report = json.loads((self.output / "merge-report.json").read_text())
        self.assertIsNone(report["contract"]["boundary_evidence"]["fields"][0]["caller_dtype"])
        self.assertTrue(report["bindings"][0]["unknown"])

    def test_annotation_collisions_and_unsupported_suffix_rejected(self):
        self.change("secondary", lambda m: m.graph_def.node[0].attr["NameList"].list.s.__setitem__(0, b"feature:7"))
        self.assert_failure("merge_boundary", "annotation evidence")
        def duplicate(meta):
            node = meta.graph_def.node[0]
            node.attr["NameList"].list.s[:] = [b"feature:0", b"feature:1"]
            node.attr["T"].list.type.append(1)
        self.change("secondary", duplicate)
        self.assert_failure("merge_boundary", "duplicate field names")

    def test_batch_size_name_alone_does_not_authorize_exclusion(self):
        def edit(meta):
            call = meta.graph_def.node[2]
            call.input.insert(0, "input:0")
            call.attr["NameList"].list.s.insert(0, b"batch_size")
        self.change("primary", edit)
        self.assert_failure("merge_boundary", "known scalar int32/int64")

    def test_extra_caller_field_is_not_silently_dropped(self):
        def edit(meta):
            call = meta.graph_def.node[2]
            call.input.append("input:0")
            call.attr["NameList"].list.s.append(b"extra")
        self.change("primary", edit)
        self.assert_failure("merge_boundary", "unmatched caller fields")

    def test_field_mismatch_rejected(self):
        self.change("secondary", lambda m: m.graph_def.node[0].attr["NameList"].list.s.__setitem__(0, b"other:0"))
        self.assert_failure("merge_boundary", "missing")

    def test_multi_return_rejected(self):
        self.change("primary", lambda m: m.graph_def.node[2].attr["OutputTypes"].list.type.append(1))
        self.assert_failure("merge_boundary", "single-return")

    def test_named_mapping_reorders_fields(self):
        def primary(meta):
            call = meta.graph_def.node[2]
            call.input.append("input:0")
            call.attr["NameList"].list.s.append(b"another")
        def secondary(meta):
            entry = meta.graph_def.node[0]
            entry.attr["NameList"].list.s[:] = [b"another:1", b"feature:0"]
            entry.attr["T"].list.type.append(1)
        self.change("primary", primary)
        self.change("secondary", secondary)
        self.merge()
        report = json.loads((self.output / "merge-report.json").read_text())
        self.assertEqual(report["bindings"][0]["with"], "primary::input:0")
        self.assertEqual(report["bindings"][1]["with"], "primary::cpu/prep:0")

    def test_batch_size_auxiliary_requires_known_integer_scalar(self):
        def edit(meta):
            batch = meta.graph_def.node.add(name="batch", op="Placeholder")
            batch.attr["dtype"].type = 3
            batch.attr["shape"].shape.SetInParent()
            call = meta.graph_def.node[2]
            call.input.insert(0, "batch:0")
            call.attr["NameList"].list.s.insert(0, b"batch_size")
        self.change("primary", edit)
        self.merge()
        report = json.loads((self.output / "merge-report.json").read_text())
        self.assertEqual(report["contract"]["auxiliary_fields"], ["batch_size"])
        self.assertEqual(report["contract"]["boundary_evidence"]["batch_size"], "known_integer_scalar")
        self.output = self.root / "bad-batch-declaration"
        self.change("primary", lambda m: m.graph_def.node[2].attr["InputTypes"].list.type.extend([9, 1]))
        self.assert_failure("merge_dtype", "batch_size")

    def test_exclusive_preparation_deleted_shared_preparation_retained(self):
        def edit(meta):
            meta.graph_def.node.add(name="transport", op="Placeholder").attr["dtype"].type = 1
            meta.graph_def.node.add(name="packed", op="Pack", input=["transport"]).attr["T"].type = 1
            meta.graph_def.node[0].input.append("packed")
        self.change("secondary", edit)
        self.merge()
        nodes = {n.name for n in SavedModelReader().read(str(self.output / "saved_model.pb")).graph_def.node}
        self.assertNotIn("transport", nodes)
        self.assertNotIn("packed", nodes)
        self.output = self.root / "shared"
        self.change("secondary", lambda m: m.graph_def.node.add(name="shared", op="Identity", input=["transport"]).attr["T"].__setattr__("type", 1))
        nodes = {n.name for n in SavedModelReader().read(self.merge()).graph_def.node}
        self.assertIn("transport", nodes)

    def test_boundary_incoming_control_rejected(self):
        self.change("primary", lambda m: m.graph_def.node[2].input.append("^input"))
        self.assert_failure("merge_control", "dependencies")

    def test_unsupported_configuration_keys_rejected(self):
        for key in ("schema_version", "tags", "control_bindings", "bindings", "drop_nodes", "expected_sha256", "signature_policy"):
            with self.subTest(key=key):
                self.config[key] = None
                self.assert_failure("merge_config", "unknown keys")
                del self.config[key]



if __name__ == "__main__":
    unittest.main()
