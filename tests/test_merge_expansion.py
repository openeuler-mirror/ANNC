"""Static multi-inline planning, resource decisions and reference regressions."""

import copy
import json
from pathlib import Path
import tempfile
import unittest

from tensorflow.core.protobuf import saved_model_pb2

from annc_partition.merge import MergeError, merge_models
from annc_partition.reader import SavedModelReader
from annc_partition.merge.namespace import isolate_resource_names, mapped_ref

try:
    from tests.helpers import add_merge_parameter, write_multi_merge_pair
except ImportError:
    from helpers import add_merge_parameter, write_multi_merge_pair


class ExpansionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.primary, self.secondary, self.config = write_multi_merge_pair(self.root / "sources")
        self.output = self.root / "merged"

    def change(self, side, fn):
        path = getattr(self, side)
        model = saved_model_pb2.SavedModel.FromString(Path(path).read_bytes())
        fn(model.meta_graphs[0])
        Path(path).write_bytes(model.SerializeToString(deterministic=True))

    def merge(self, output=None):
        config = self.root / "merge.json"
        config.write_text(json.dumps(self.config))
        return SavedModelReader().read(merge_models(self.primary, self.secondary, str(config), str(output or self.output)))

    def failure(self, code, subject):
        with self.assertRaisesRegex(MergeError, code + ":.*" + subject):
            self.merge()
        self.assertFalse(self.output.exists())

    def test_three_separate_bindings_and_no_business_inputs_added(self):
        before = [Path(p).read_bytes() for p in (self.primary, self.secondary)]
        model = self.merge()
        by = {n.name: n for n in model.graph_def.node}
        for i, call in enumerate(self.config["calls"]):
            source = "cpu/prep" + (f"_{i}" if i else "")
            self.assertEqual(by[f"g{i}/gpu/body"].input[0], source + ":0")
            output = "y" + (str(i) if i else "")
            self.assertEqual(model.meta_graph.signature_def["serving_default"].outputs[output].name, f"g{i}/gpu/out:0")
            self.assertFalse(any(n.startswith(f"g{i}/__call_gate") or n.startswith(f"g{i}/__argument_") or n == f"g{i}/__return" for n in by))
            self.assertNotIn(call["primary_call"], by)
        self.assertEqual(sorted(n.name for n in by.values() if n.op == "Placeholder"), ["input", "input_1", "input_2"])
        self.assertEqual(before, [Path(p).read_bytes() for p in (self.primary, self.secondary)])
        self.assertEqual(Path(model.path).read_bytes(), Path(self.merge(self.root / "again").path).read_bytes())
        report = json.loads((self.output / "merge-report.json").read_text())
        self.assertEqual(report["expansion"]["call_count"], 3)

    def test_one_call_uses_the_same_expansion_path(self):
        self.config["calls"] = self.config["calls"][:1]
        expanded = self.merge()
        self.assertIn("g0/gpu/body", {n.name for n in expanded.graph_def.node})
        legacy = {k: v for k, v in self.config.items() if k not in {"calls", "variable_policy", "external_resources"}}
        legacy["primary_call"] = "stub"
        self.config = legacy
        single = self.merge(self.root / "single")
        normalized = copy.deepcopy(expanded.graph_def)
        for node in normalized.node:
            node.name = node.name.removeprefix("g0/")
            node.input[:] = ["^" + r[4:] if r.startswith("^g0/") else r.removeprefix("g0/") for r in node.input]
        self.assertEqual(normalized, single.graph_def)

    def test_invalid_call_contracts(self):
        for patch, subject in [({"calls": []}, "calls"), ({"variable_policy": "guess"}, "variable_policy"),
                               ({"external_resources": True}, "external_resources"),
                               ({"primary_call": "stub"}, "required keys")]:
            with self.subTest(patch=patch):
                old = copy.deepcopy(self.config)
                self.config.update(patch)
                self.failure("merge_config", subject)
                self.config = old
        for calls in [[self.config["calls"][0]] * 2,
                      [{"primary_call": "stub", "namespace": "a"}, {"primary_call": "stub_1", "namespace": "a/b"}],
                      [{"primary_call": "stub", "namespace": "bad:0"}], [{"primary_call": "stub"}]]:
            with self.subTest(calls=calls):
                self.config["calls"] = calls
                self.failure("merge_config", ".*")

    def test_missing_call_and_namespaced_collision(self):
        self.config["calls"][0]["primary_call"] = "missing"
        self.failure("merge_boundary", "missing")
        self.config["calls"][0]["primary_call"] = "stub"
        self.change("primary", lambda m: m.graph_def.node.add(name="g0/gpu/body", op="NoOp"))
        self.failure("merge_name_collision", "g0/gpu/body")

    def test_auto_does_not_guess_variable_identity(self):
        self.change("secondary", add_merge_parameter)
        self.failure("merge_resource_policy", "weight")

    def test_shared_parameters_and_global_initialization(self):
        def edit(meta):
            add_merge_parameter(meta)
            meta.graph_def.node.add(name="main", op="NoOp", input=["^init"])
            meta.collection_def["saved_model_main_op"].node_list.value.append("main")

        self.change("secondary", edit)
        self.config.update(variable_policy="share", resources="secondary", metadata_owner="secondary")
        model = self.merge()
        by = {n.name: n for n in model.graph_def.node}
        self.assertEqual([n.name for n in by.values() if n.op == "VarHandleOp"], ["annc_shared_g/weight"])
        self.assertEqual(list(by["annc_shared_g/init"].input), ["annc_shared_g/weight", "annc_shared_g/initial"])
        self.assertEqual(list(model.meta_graph.collection_def["serving_init_op"].node_list.value), ["annc_shared_g/init"])
        self.assertEqual(list(model.meta_graph.collection_def["saved_model_main_op"].node_list.value), ["annc_shared_g/main"])
        self.assertEqual(list(by["annc_shared_g/main"].input), ["^annc_shared_g/init"])
        self.assertEqual(len(model.meta_graph.collection_def["variables"].bytes_list.value), 1)
        self.assertEqual(model.meta_graph.signature_def["serving_default"].outputs["y"].name, "g0/gpu/out:0")

    def test_invalid_saved_model_init_collection_is_rejected(self):
        self.change("secondary", lambda m: m.collection_def["saved_model_main_op"].node_list.value.extend(
            ["gpu/body", "gpu/out"]))
        self.failure("merge_resource_plan", "saved_model_main_op")

    def test_packaged_secondary_requires_one_init_entry(self):
        def edit(meta):
            meta.graph_def.node.add(name="main", op="NoOp")
            meta.collection_def["saved_model_main_op"].node_list.value.append("main")

        self.change("secondary", edit)
        self.config.update(resources="secondary", metadata_owner="secondary")
        self.failure("merge_resource_plan", "saved_model_main_op")

    def test_isolated_resources_rewrite_runtime_identity(self):
        self.change("secondary", add_merge_parameter)
        self.config.update(variable_policy="isolate", resources="graph_only", metadata_owner="secondary")
        by = {n.name: n for n in self.merge().graph_def.node}
        self.assertEqual([by[f"g{i}/weight"].attr["shared_name"].s for i in range(3)], [b"g0/weight", b"g1/weight", b"g2/weight"])

    def test_isolation_does_not_claim_checkpoint_packaging(self):
        self.change("secondary", add_merge_parameter)
        self.config.update(variable_policy="isolate", resources="secondary")
        self.failure("merge_resource_policy", "isolate")

    def test_custom_operation_requires_consent_and_static_mode(self):
        self.change("secondary", lambda m: setattr(m.graph_def.node[1], "op", "ExternalLookup"))
        self.failure("merge_external_resource", "gpu/body")
        self.config["external_resources"] = "preserve"
        self.failure("merge_external_resource", "graph_only")
        self.config["resources"] = "graph_only"
        model = self.merge()
        self.assertEqual(sum(n.op == "ExternalLookup" for n in model.graph_def.node), 3)

    def test_registered_random_state_is_not_assumed_invocation_local(self):
        def edit(meta):
            node = meta.graph_def.node[1]
            node.op = "RandomUniform"
            node.attr["dtype"].type = 1
        self.change("secondary", edit)
        self.failure("merge_external_resource", "gpu/body")

    def test_known_collection_and_explicit_opaque_discard(self):
        self.change("secondary", lambda m: m.collection_def["unknown"].bytes_list.value.append(b"opaque"))
        self.failure("merge_metadata", "unknown")
        self.config["non_owner_metadata"] = "discard"
        self.merge()
        report = json.loads((self.output / "merge-report.json").read_text())
        self.assertEqual(report["expansion"]["discarded_secondary_collections"], ["unknown"])
        self.config["metadata_owner"] = "secondary"
        self.output = self.root / "owner"
        self.failure("merge_metadata", "unknown")

    def test_reference_rewrite_preserves_ports_and_control_prefix(self):
        for old, new in [("node", "scope/node"), ("node:2", "scope/node:2"), ("^node", "^scope/node")]:
            self.assertEqual(mapped_ref(old, {"node": "scope/node"}), new)
        with self.assertRaisesRegex(MergeError, "merge_namespace: absent"):
            mapped_ref("absent:0", {})

    def test_conditional_context_and_loop_frame_references(self):
        from tensorflow.core.protobuf import control_flow_pb2
        def edit(meta):
            context = control_flow_pb2.WhileContextDef(context_name="loop", pivot_name="gpu/body")
            context.values_def.values.append("gpu/out:0")
            context.values_def.external_values["gin:0"] = "gpu/body:0"
            context.loop_exit_names.append("gpu/out:0")
            meta.collection_def["while_context"].bytes_list.value.append(context.SerializeToString())
            meta.graph_def.node[1].attr["frame_name"].s = b"loop/frame"
        self.change("secondary", edit)
        self.config.update(metadata_owner="secondary")
        model = self.merge()
        values = model.meta_graph.collection_def["while_context"].bytes_list.value
        self.assertEqual(len(values), 3)
        for i, raw in enumerate(values):
            context = control_flow_pb2.WhileContextDef.FromString(raw)
            self.assertEqual(context.context_name, f"g{i}/loop")
            self.assertEqual(context.values_def.external_values["cpu/prep" + (f"_{i}" if i else "") + ":0"], f"g{i}/gpu/body:0")
        by = {n.name: n for n in model.graph_def.node}
        self.assertEqual(by["g2/gpu/body"].attr["frame_name"].s, b"g2/loop/frame")

    def test_function_definitions_and_call_attributes(self):
        def edit(meta):
            fn = meta.graph_def.library.function.add()
            fn.signature.name = "Inner"
            fn.signature.input_arg.add(name="x", type=1)
            fn.signature.output_arg.add(name="y", type=1)
            node = fn.node_def.add(name="value", op="Identity", input=["x"])
            node.attr["T"].type = 1
            fn.ret["y"] = "value:output:0"
            node = meta.graph_def.node[1]
            node.op = "Inner"
            node.attr["f"].func.name = "Inner"
            node.attr["branches"].list.func.add(name="Inner")
        self.change("secondary", edit)
        model = self.merge()
        self.assertEqual([f.signature.name for f in model.graph_def.library.function], ["annc_6730__Inner", "annc_6731__Inner", "annc_6732__Inner"])
        node = next(n for n in model.graph_def.node if n.name == "g1/gpu/body")
        self.assertEqual(node.op, "annc_6731__Inner")
        self.assertEqual(node.attr["f"].func.name, "annc_6731__Inner")
        self.assertEqual(node.attr["branches"].list.func[0].name, "annc_6731__Inner")

    def test_resource_function_cannot_bypass_resource_analysis(self):
        def edit(meta):
            fn = meta.graph_def.library.function.add()
            fn.signature.name = "Stateful"
            node = fn.node_def.add(name="variable", op="VarHandleOp")
            node.attr["dtype"].type = 1
        self.change("secondary", edit)
        self.failure("merge_function_resource", "Stateful")

    def test_input_dependent_initializer_is_not_shared(self):
        def edit(meta):
            add_merge_parameter(meta)
            next(n for n in meta.graph_def.node if n.name == "init").input[1] = "gin:0"
        self.change("secondary", edit)
        self.config.update(variable_policy="share", resources="graph_only")
        self.failure("merge_resource_plan", "gin")

    def test_resource_identity_collision_preserves_aliases_and_reserved_names(self):
        from tensorflow.core.framework import node_def_pb2
        def resource(name, shared, container=b""):
            node = node_def_pb2.NodeDef(name=name, op="VarHandleOp")
            node.attr["shared_name"].s = shared
            node.attr["container"].s = container
            return node
        primary = [resource("c", b"state"), resource("reserved", b"state__annc_1")]
        secondary = [resource("g/one", b"state"), resource("g/alias", b"state"), resource("other", b"state", b"isolated")]
        before = [n.SerializeToString(deterministic=True) for n in primary]
        audit = isolate_resource_names(primary, secondary)
        self.assertEqual([n.attr["shared_name"].s for n in secondary], [b"state__annc_2", b"state__annc_2", b"state"])
        self.assertEqual(audit[0]["nodes"], ["g/alias", "g/one"])
        self.assertEqual(before, [n.SerializeToString(deterministic=True) for n in primary])
        self.assertEqual(isolate_resource_names(primary, secondary), [])
        for op in ("VariableV2", "HashTableV2"):
            implicit = resource("state", b"")
            implicit.op = op
            implicit.attr["use_node_name_sharing"].b = True
            self.assertTrue(isolate_resource_names(primary, [implicit]))
            self.assertEqual(implicit.attr["shared_name"].s, b"state__annc_2")
        self.assertEqual(isolate_resource_names(primary, [resource("state", b"")]), [])
