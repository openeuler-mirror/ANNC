"""Contract, region, transform and validator edge cases for communication."""

from __future__ import annotations
from tests.partition_fixtures import fixture_hardware, complete_spec


import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from annc_partition.common.errors import (
    CommunicationCapabilityError,
    CommunicationContractError,
    CommunicationTransformError,
)
from annc_partition.communication import (
    CommunicationGraphTransformer,
    CommunicationInserter,
    CommunicationPlanner,
    CommunicationValidator,
    ConnectedPlan,
)
from annc_partition.communication.plan import (
    CommunicationPlan,
    normalise_shape,
)
from annc_partition.communication.tensors import (
    canonical_tensor,
    node_defs,
    parse_tensor,
    tensor_signature,
)
from annc_partition.partition import (
    PartitionSpec,
    PartitionSpecResolver,
    PartitionUnitSpec,
    TargetSpec,
    ValidatedPlan,
)
from annc_partition.reader import SavedModelReader
from annc_partition.reader.graph import GraphView
from annc_partition.validate import PartitionValidator

try:
    import tensorflow  # noqa: F401

    HAS_TF = True
except ImportError:
    HAS_TF = False

if HAS_TF:
    try:
        from tests.helpers import inference_signature, write_inference_model, write_model
    except ImportError:
        from helpers import inference_signature, write_inference_model, write_model


def _validated(model, targets):
    spec = complete_spec(model, {
        target_id: tuple(PartitionUnitSpec("scope", scope) for scope in scopes)
        for target_id, scopes in targets})
    resolver = PartitionSpecResolver(model, hardware=fixture_hardware())
    candidate = resolver.resolve(spec)
    report = PartitionValidator().validate(
        candidate, resolver.view, model.graph_def, model.meta_graph, hardware=fixture_hardware()
    )
    if report.errors:
        raise AssertionError(report.serialize())
    return ValidatedPlan(
        candidate=candidate,
        report=report,
        graph_sha256=model.sha256,
        tags=model.tags,
    )


def _model(directory, nodes, name="model.pb"):
    return SavedModelReader().read(write_inference_model(directory, nodes, name=name))


@unittest.skipUnless(HAS_TF, "TensorFlow is not installed")
class TensorHelperTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.directory = Path(self._tmp.name)

    def test_parse_and_canonical_tensor_refs(self):
        self.assertEqual(parse_tensor("scope/node"), ("scope/node", 0))
        self.assertEqual(parse_tensor("scope/node:3"), ("scope/node", 3))
        self.assertEqual(parse_tensor("^scope/node:1"), ("scope/node", 1))
        self.assertEqual(canonical_tensor("scope/node"), "scope/node:0")
        self.assertEqual(canonical_tensor("^scope/node:1"), "scope/node:1")
        with self.assertRaises(CommunicationContractError):
            parse_tensor(":0")
        with self.assertRaises(CommunicationContractError):
            parse_tensor("scope/node:x")

    def test_cast_output_uses_dst_dtype(self):
        model = _model(
            self.directory,
            [
                {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
                {"name": "cast", "op": "Cast", "inputs": ["input"],
                 "attrs": {"T": 1, "DstT": 3}},
            ],
        )
        view = GraphView.from_graph_def(model.graph_def)
        dtype, shape, evidence = tensor_signature(
            view, node_defs(model.graph_def), "cast:0"
        )
        self.assertEqual(dtype, "int32")
        self.assertIsNone(shape)
        self.assertEqual(evidence, "observed")

    def test_placeholder_shape_keeps_unknown_dimensions(self):
        model = _model(
            self.directory,
            [
                {"name": "input", "op": "Placeholder",
                 "attrs": {"dtype": 1, "shape": [4, -1]}},
                {"name": "out", "op": "Identity", "inputs": ["input"],
                 "attrs": {"T": 1}},
            ],
        )
        view = GraphView.from_graph_def(model.graph_def)
        _, shape, _ = tensor_signature(
            view, node_defs(model.graph_def), "input:0"
        )
        self.assertEqual(shape, (4, None))

    def test_unknown_dtype_is_a_contract_error(self):
        model = _model(
            self.directory,
            [
                {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
                {"name": "custom", "op": "NotRegistered", "inputs": ["input"]},
            ],
        )
        view = GraphView.from_graph_def(model.graph_def)
        with self.assertRaisesRegex(
            CommunicationContractError, "no observable dtype"
        ):
            tensor_signature(view, node_defs(model.graph_def), "custom:0")

    def test_signature_fallback_preserves_port_validation(self):
        from annc_partition.communication import resolve_interface

        nodes = [
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "out", "op": "ExampleCustom", "inputs": ["input"]},
        ]
        model = _model(self.directory, nodes)
        view = GraphView.from_graph_def(model.graph_def)
        defs = node_defs(model.graph_def)
        signature = model.meta_graph.signature_def["serving_default"]
        signature.outputs["y"].dtype = 1
        self.assertEqual(resolve_interface(model, view, defs).outputs[0].dtype, "float32")
        signature.outputs["y"].name = "input:1"
        with self.assertRaisesRegex(CommunicationContractError, "requests port 1"):
            resolve_interface(model, view, defs)

    def test_opdef_default_dtype_is_observable(self):
        model = _model(
            self.directory,
            [
                {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
                {"name": "shape", "op": "Shape", "inputs": ["input"]},
            ],
        )
        view = GraphView.from_graph_def(model.graph_def)
        dtype, _, evidence = tensor_signature(
            view, node_defs(model.graph_def), "shape:0"
        )
        self.assertEqual(dtype, "int32")
        self.assertEqual(evidence, "observed")


@unittest.skipUnless(HAS_TF, "TensorFlow is not installed")
class PlanSerializationTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.directory = Path(self._tmp.name)
        model = _model(
            self.directory,
            [
                {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
                {"name": "cpu/prep", "op": "Identity", "inputs": ["input"],
                 "attrs": {"T": 1}},
                {"name": "gpu/out", "op": "Identity", "inputs": ["cpu/prep"],
                 "attrs": {"T": 1}},
            ],
        )
        validated = _validated(model, [("cpu", ()), ("gpu", ("gpu",))])
        self.connected = CommunicationInserter().insert(
            model,
            validated,
        )

    def test_plan_roundtrips_byte_stably(self):
        plan = self.connected.plan
        parsed = CommunicationPlan.from_bytes(plan.serialize())
        self.assertEqual(parsed, plan)
        self.assertEqual(parsed.serialize(), plan.serialize())
        self.assertEqual(parsed.sha256(), plan.sha256())
        self.assertNotIn(b"endpoint", plan.serialize())

    def test_plan_rejects_unknown_schema_and_missing_calls(self):
        payload = self.connected.plan.to_json_dict()
        payload["schema_version"] = 1
        with self.assertRaisesRegex(CommunicationContractError, "schema_version"):
            CommunicationPlan.from_json_dict(payload)
        payload = self.connected.plan.to_json_dict()
        payload["calls"] = "no"
        with self.assertRaisesRegex(CommunicationContractError, "calls"):
            CommunicationPlan.from_json_dict(payload)
        with self.assertRaisesRegex(CommunicationContractError, "valid JSON"):
            CommunicationPlan.from_bytes(b"{")

    def test_shape_normalisation_rejects_other_markers(self):
        self.assertEqual(normalise_shape([2, -1, "?"]), (2, None, None))
        with self.assertRaisesRegex(CommunicationContractError, "unknown marker"):
            normalise_shape(["many"])

    def test_shape_normalisation_accepts_existing_none_dimensions(self):
        self.assertEqual(
            normalise_shape((4, None, "?", -1)), (4, None, None, None)
        )

    def test_generated_origin_roundtrips_without_legacy_fields(self):
        from annc_partition.communication.plan import RemoteCallSpec

        call = self.connected.plan.calls[0]
        origin = call.to_json_dict()["origin"]
        self.assertEqual(set(origin), {"anchor"})
        parsed = RemoteCallSpec.from_json_dict(call.to_json_dict())
        self.assertEqual(parsed, call)


@unittest.skipUnless(HAS_TF, "TensorFlow is not installed")
class InterfaceResolutionTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.directory = Path(self._tmp.name)
        self.nodes = [
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "cpu/prep", "op": "Identity", "inputs": ["input"],
             "attrs": {"T": 1}},
            {"name": "gpu/out", "op": "Identity", "inputs": ["cpu/prep"],
             "attrs": {"T": 1}},
        ]

    def _plan(self, nodes=None, signature=None, with_signature=True, name="interface.pb"):
        nodes = self.nodes if nodes is None else nodes
        if with_signature:
            path = write_inference_model(
                self.directory, nodes, name=name, signature=signature
            )
        else:
            path = write_model(self.directory, nodes, name=name)
        model = SavedModelReader().read(path)
        validated = _validated(model, [("cpu", ()), ("gpu", ("gpu",))])
        return CommunicationPlanner().plan(model, validated)

    def test_default_signature_canonicalises_tensor_ports(self):
        plan = self._plan()
        self.assertEqual(plan.interface.signature_name, "serving_default")
        self.assertEqual(plan.interface.inputs[0].tensor, "input:0")
        self.assertEqual(plan.interface.outputs[0].tensor, "gpu/out:0")

    def test_single_non_default_signature_is_selected(self):
        signature = inference_signature(self.nodes, name="predict")
        plan = self._plan(signature=signature)
        self.assertEqual(plan.interface.signature_name, "predict")

    def test_missing_signature_is_rejected(self):
        with self.assertRaisesRegex(CommunicationContractError, "available=\[\]"):
            self._plan(with_signature=False)

    def test_ambiguous_signatures_are_rejected(self):
        path = self.directory / "ambiguous.pb"
        path.write_bytes(
            Path(
                write_inference_model(
                    self.directory, self.nodes, name="ambiguous-source.pb"
                )
            ).read_bytes()
        )
        from tensorflow.core.protobuf import saved_model_pb2

        saved = saved_model_pb2.SavedModel()
        saved.ParseFromString(path.read_bytes())
        meta = saved.meta_graphs[0]
        meta.signature_def["other"].CopyFrom(meta.signature_def["serving_default"])
        del meta.signature_def["serving_default"]
        meta.signature_def["third"].CopyFrom(meta.signature_def["other"])
        path.write_bytes(saved.SerializeToString())
        model = SavedModelReader().read(str(path))
        validated = _validated(model, [("cpu", ()), ("gpu", ("gpu",))])
        with self.assertRaisesRegex(CommunicationContractError, "exactly one"):
            CommunicationPlanner().plan(model, validated)

    def test_interface_input_must_be_a_placeholder(self):
        signature = {
            "inputs": {"x": ("cpu/prep:0", 1)},
            "outputs": {"y": ("gpu/out:0", 1)},
        }
        with self.assertRaisesRegex(CommunicationContractError, "placeholders"):
            self._plan(signature=signature)

    def test_signature_dtype_is_used_when_node_attr_is_missing(self):
        nodes = self.nodes + [
            {"name": "cpu/shape", "op": "Shape", "inputs": ["cpu/prep"]},
        ]
        signature = {
            "inputs": {"x": ("input:0", 1)},
            "outputs": {
                "y": ("cpu/shape:0", 3),
                "score": ("gpu/out:0", 1),
            },
        }
        plan = self._plan(nodes=nodes, signature=signature)
        self.assertEqual(plan.interface.output("y").dtype, "int32")


@unittest.skipUnless(HAS_TF, "TensorFlow is not installed")
class RegionEdgeTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.directory = Path(self._tmp.name)

    def test_callee_without_regions_is_rejected(self):
        model = _model(
            self.directory,
            [
                {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
                {"name": "cpu/out", "op": "Identity", "inputs": ["input"],
                 "attrs": {"T": 1}},
                {"name": "gpu/const", "op": "Const", "attrs": {"dtype": 1}},
            ],
            name="no-region.pb",
        )
        validated = _validated(model, [("cpu", ()), ("gpu", ("gpu",))])
        with self.assertRaisesRegex(
            CommunicationCapabilityError, "no invocation region"
        ):
            CommunicationPlanner().plan(
                model,
                validated,
            )

    def test_region_inputs_without_outputs_are_rejected(self):
        nodes = [
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "gpu/mm", "op": "MatMul",
             "inputs": ["input", "input"], "attrs": {"T": 1}},
        ]
        signature = {
            "inputs": {"x": ("input:0", 1)},
            "outputs": {"y": ("input:0", 1)},
        }
        model = SavedModelReader().read(
            write_inference_model(
                self.directory, nodes, name="no-output.pb", signature=signature
            )
        )
        validated = _validated(model, [("cpu", ()), ("gpu", ("gpu",))])
        with self.assertRaisesRegex(
            CommunicationCapabilityError, "no observable output"
        ):
            CommunicationPlanner().plan(
                model,
                validated,
            )

    def test_control_edge_between_regions_is_rejected(self):
        nodes = [
            {"name": "x1", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "x2", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "gpu/r1", "op": "Identity", "inputs": ["x1"],
             "attrs": {"T": 1}},
            {"name": "gpu/r2", "op": "Identity",
             "inputs": ["x2", "^gpu/r1"], "attrs": {"T": 1}},
        ]
        signature = {
            "inputs": {"a": ("x1:0", 1), "b": ("x2:0", 1)},
            "outputs": {"y1": ("gpu/r1:0", 1), "y2": ("gpu/r2:0", 1)},
        }
        model = SavedModelReader().read(
            write_inference_model(
                self.directory, nodes, name="control-region.pb", signature=signature
            )
        )
        validated = _validated(model, [("cpu", ()), ("gpu", ("gpu",))])
        with self.assertRaisesRegex(
            CommunicationCapabilityError, "between|invocation regions"
        ):
            CommunicationPlanner().plan(
                model,
                validated,
            )

    def test_unused_callee_placeholder_does_not_create_a_call(self):
        model = _model(
            self.directory,
            [
                {"name": "x1", "op": "Placeholder", "attrs": {"dtype": 1}},
                {"name": "x2", "op": "Placeholder", "attrs": {"dtype": 1}},
                {"name": "cpu/prep", "op": "Identity", "inputs": ["x1"],
                 "attrs": {"T": 1}},
                {"name": "gpu/out", "op": "Identity", "inputs": ["cpu/prep"],
                 "attrs": {"T": 1}},
            ],
            name="unused.pb",
        )
        validated = _validated(model, [("cpu", ()), ("gpu", ("gpu",))])
        plan = CommunicationPlanner().plan(
            model,
            validated,
        )
        self.assertEqual(len(plan.calls), 1)


@unittest.skipUnless(HAS_TF, "TensorFlow is not installed")
class TransformEdgeTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.directory = Path(self._tmp.name)
        nodes = [
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "cpu/prep", "op": "Identity", "inputs": ["input"],
             "attrs": {"T": 1}},
            {"name": "gpu/mm", "op": "MatMul",
             "inputs": ["cpu/prep", "cpu/prep"], "attrs": {"T": 1}},
            {"name": "gpu/out", "op": "Identity", "inputs": ["gpu/mm"],
             "attrs": {"T": 1}},
        ]
        self.model = _model(self.directory, nodes, name="transform.pb")
        self.validated = _validated(
            self.model, [("cpu", ()), ("gpu", ("gpu",))]
        )
        self.connected = CommunicationInserter().insert(
            self.model,
            self.validated,
        )

    def test_multiple_callers_are_rejected(self):
        call = self.connected.plan.calls[0]
        other = replace(call, caller="npu", id="call_other")
        plan = replace(self.connected.plan, calls=(call, other))
        with self.assertRaisesRegex(
            CommunicationTransformError, "exactly one caller"
        ):
            CommunicationGraphTransformer().connect(self.model, self.validated, plan)

    def test_caller_output_without_binding_is_rejected(self):
        interface = replace(
            self.connected.plan.interface,
            outputs=(
                replace(
                    self.connected.plan.interface.outputs[0],
                    tensor="gpu/mm:0",
                ),
            ),
        )
        plan = replace(self.connected.plan, interface=interface)
        with self.assertRaisesRegex(
            CommunicationTransformError, "no caller binding"
        ):
            CommunicationGraphTransformer().connect(self.model, self.validated, plan)

    def test_callee_output_alias_collision_is_rejected(self):
        call = self.connected.plan.calls[0]
        output = replace(call.outputs[0], callee_tensor="gpu/out")
        plan = replace(
            self.connected.plan,
            calls=(replace(call, outputs=(output,)),),
        )
        with self.assertRaisesRegex(
            CommunicationTransformError, "already exists"
        ):
            CommunicationGraphTransformer().connect(self.model, self.validated, plan)


@unittest.skipUnless(HAS_TF, "TensorFlow is not installed")
class ValidatorEdgeTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.directory = Path(self._tmp.name)
        nodes = [
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "cpu/prep", "op": "Identity", "inputs": ["input"],
             "attrs": {"T": 1}},
            {"name": "gpu/out", "op": "Identity", "inputs": ["cpu/prep"],
             "attrs": {"T": 1}},
            {"name": "cpu/post", "op": "Identity", "inputs": ["gpu/out"],
             "attrs": {"T": 1}},
        ]
        self.model = _model(self.directory, nodes, name="validator.pb")
        self.validated = _validated(
            self.model, [("cpu", ()), ("gpu", ("gpu",))]
        )
        self.connected = CommunicationInserter().insert(
            self.model,
            self.validated,
        )

    def _tampered(self, **changes):
        plan = replace(self.connected.plan, **changes)
        return ConnectedPlan(plan=plan, models=self.connected.models)

    def test_environment_keys_are_rejected(self):
        entries = []
        CommunicationValidator()._check_environment(
            {"calls": [{"endpoint": "dns:///gpu:1"}]}, entries
        )
        self.assertEqual(entries[0].code, "communication_plan_environment")

    def test_partition_hash_mismatch_is_reported(self):
        report = CommunicationValidator().validate(
            self.model,
            self.validated,
            self._tampered(partition_spec_sha256="0" * 64),
        )
        self.assertIn(
            "communication_graph_mismatch",
            {entry.code for entry in report.errors},
        )

    def test_duplicate_call_id_is_reported(self):
        call = self.connected.plan.calls[0]
        report = CommunicationValidator().validate(
            self.model, self.validated, self._tampered(calls=(call, call))
        )
        self.assertIn(
            "communication_call_id",
            {entry.code for entry in report.errors},
        )

    def test_missing_call_node_is_reported(self):
        call = self.connected.plan.calls[0]
        tampered = replace(call, call_node="annc/remote_call/missing")
        report = CommunicationValidator().validate(
            self.model,
            self.validated,
            self._tampered(calls=(tampered,)),
        )
        self.assertIn(
            "communication_call_node_mismatch",
            {entry.code for entry in report.errors},
        )

    def test_output_caller_binding_is_recomputed(self):
        call = self.connected.plan.calls[0]
        output = replace(call.outputs[0], caller_tensor="wrong:0")
        report = CommunicationValidator().validate(
            self.model,
            self.validated,
            self._tampered(calls=(replace(call, outputs=(output,)),)),
        )
        self.assertIn(
            "communication_contract_mismatch",
            {entry.code for entry in report.errors},
        )

    def test_region_dtype_is_recomputed(self):
        region = self.connected.plan.regions[0]
        input_item = replace(region.inputs[0], dtype="int32")
        tampered = replace(region, inputs=(input_item,))
        report = CommunicationValidator().validate(
            self.model,
            self.validated,
            self._tampered(regions=(tampered,)),
        )
        self.assertIn(
            "communication_contract_mismatch",
            {entry.code for entry in report.errors},
        )

    def test_callee_identity_is_recomputed(self):
        callee = replace(self.connected.plan.callees[0], model_sha256="0" * 64)
        report = CommunicationValidator().validate(
            self.model,
            self.validated,
            self._tampered(callees=(callee,)),
        )
        self.assertIn(
            "communication_callee_mismatch",
            {entry.code for entry in report.errors},
        )

    def test_callee_signature_tensor_is_recomputed(self):
        call = self.connected.plan.calls[0]
        output = replace(call.outputs[0], callee_tensor="gpu/out:0")
        report = CommunicationValidator().validate(
            self.model,
            self.validated,
            self._tampered(calls=(replace(call, outputs=(output,)),)),
        )
        self.assertIn(
            "communication_signature_mismatch",
            {entry.code for entry in report.errors},
        )

    def test_caller_signature_name_is_recomputed(self):
        interface = replace(
            self.connected.plan.interface, signature_name="other"
        )
        report = CommunicationValidator().validate(
            self.model, self.validated, self._tampered(interface=interface)
        )
        self.assertIn(
            "communication_signature_mismatch",
            {entry.code for entry in report.errors},
        )


if __name__ == "__main__":
    unittest.main()
