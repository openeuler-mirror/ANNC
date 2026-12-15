"""Regression checks for graph-bound Target planning and validation."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from annc_partition.common.errors import CommunicationCapabilityError, CommunicationContractError
from annc_partition.communication.target import TargetCommunicationPlanner, TargetCommunicationPlanValidator
from annc_partition.partition import ExplicitInterfaceSpec, ExplicitTensorSpec, PartitionSpecResolver, PartitionUnitSpec, ValidatedPlan
from annc_partition.reader import SavedModelReader
from annc_partition.reader.interface import resolve_explicit_interface
from annc_partition.validate import PartitionValidator
from tests.partition_fixtures import complete_spec, fixture_hardware

try:
    import tensorflow  # noqa: F401
except ImportError:
    HAS_TF = False
else:
    HAS_TF = True
    from tests.helpers import write_inference_model, write_model


def _validated(
    model, target_scopes, target_nodes=(), interface=None,
):
    selections = {}
    for target_id, scopes in target_scopes:
        units = [PartitionUnitSpec(kind="scope", id=scope) for scope in scopes]
        units.extend(
            PartitionUnitSpec(kind="node", id=node)
            for owner, node in target_nodes
            if owner == target_id
        )
        selections[target_id] = tuple(units)
    spec = complete_spec(model, selections)
    if interface is not None:
        spec = replace(spec, interface=interface)
    hardware = fixture_hardware(tuple(selections))
    resolver = PartitionSpecResolver(model, hardware=hardware)
    candidate = resolver.resolve(spec)
    report = PartitionValidator().validate(
        candidate, resolver.view, model.graph_def, model.meta_graph,
        hardware=hardware,
    )
    if report.errors:
        raise AssertionError(report.serialize())
    return ValidatedPlan(
        candidate=candidate,
        report=report,
        graph_sha256=model.sha256,
        tags=model.tags,
        model=model,
        hardware=hardware,
        resolved_interface=(
            resolve_explicit_interface(model, interface) if interface is not None else None
        ),
    )


@unittest.skipUnless(HAS_TF, "TensorFlow is not installed")
class TargetPlanValidationTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.directory = Path(self._tmp.name)
        self.nodes = [
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "cpu/prep", "op": "Identity", "inputs": ["input"], "attrs": {"T": 1}},
            {"name": "gpu/mm", "op": "Identity", "inputs": ["cpu/prep"], "attrs": {"T": 1}},
            {"name": "gpu/out", "op": "Identity", "inputs": ["gpu/mm"], "attrs": {"T": 1}},
        ]
        path = write_inference_model(self.directory, self.nodes)
        self.model = SavedModelReader().read(path)
        self.validated = _validated(self.model, (("cpu", ()), ("gpu", ("gpu",))))

    def test_public_signature_rejects_out_of_range_ports_and_invalid_dtype(self):
        for direction, tensor, dtype, message in (
            ("inputs", "input:1", 1, "requests port 1"),
            ("outputs", "gpu/out:1", 1, "requests port 1"),
            ("outputs", "gpu/out:0", 9999, "invalid dtype enum"),
        ):
            signature = {"inputs": {"x": ("input:0", 1)}, "outputs": {"y": ("gpu/out:0", 1)}}
            alias = "x" if direction == "inputs" else "y"
            signature[direction][alias] = (tensor, dtype)
            model = SavedModelReader().read(write_inference_model(
                self.directory, self.nodes, signature=signature
            ))
            validated = replace(
                self.validated, model=model, graph_sha256=model.sha256,
                candidate=replace(self.validated.candidate, spec=replace(
                    self.validated.candidate.spec, graph_sha256=model.sha256
                )),
            )
            with self.subTest(tensor=tensor, dtype=dtype), self.assertRaisesRegex(
                CommunicationContractError, message
            ):
                TargetCommunicationPlanner().plan(model, validated)

    def test_validator_rejects_non_placeholder_and_shared_public_inputs(self):
        plan = TargetCommunicationPlanner().plan(self.model, self.validated)
        model = self.model
        signature = model.meta_graph.signature_def["serving_default"]
        signature.inputs["x"].name = "cpu/prep:0"
        validator = TargetCommunicationPlanValidator()
        with self.assertRaisesRegex(CommunicationContractError, "must be placeholders"):
            validator.validate(model, self.validated, plan)
        signature.inputs["x"].name = "input:0"
        candidate = replace(self.validated.candidate, shared_infrastructure_nodes=("input",))
        with self.assertRaisesRegex(CommunicationCapabilityError, "shared infrastructure"):
            validator.validate(model, replace(self.validated, candidate=candidate), plan)

    def test_explicit_interface_is_recomputed_before_trusting_cache(self):
        model = SavedModelReader().read(write_model(self.directory, self.nodes))
        declaration = ExplicitInterfaceSpec(
            inputs=(ExplicitTensorSpec("x", "input:0", "float32", None),),
            outputs=(ExplicitTensorSpec("y", "gpu/out:0", "float32", None),),
        )
        validated = _validated(model, (("cpu", ()), ("gpu", ("gpu",))), interface=declaration)
        plan = TargetCommunicationPlanner().plan(model, validated)
        bound = validated.resolved_interface
        modified = replace(bound, outputs=(replace(bound.outputs[0], name="changed"),))
        with self.assertRaisesRegex(CommunicationContractError, "differs from model.interface"):
            TargetCommunicationPlanValidator().validate(
                model, replace(validated, resolved_interface=modified), plan
            )

    def test_validator_and_planner_reject_another_metagraph_with_same_file_hash(self):
        from tensorflow.core.protobuf import saved_model_pb2

        path = Path(self.model.path)
        saved = saved_model_pb2.SavedModel.FromString(path.read_bytes())
        other = saved.meta_graphs.add()
        other.CopyFrom(saved.meta_graphs[0])
        other.meta_info_def.tags[:] = ["train"]
        path.write_bytes(saved.SerializeToString())
        serve = SavedModelReader().read(str(path), tags=("serve",))
        train = SavedModelReader().read(str(path), tags=("train",))
        validated = _validated(serve, (("cpu", ()), ("gpu", ("gpu",))))
        plan = TargetCommunicationPlanner().plan(serve, validated)
        self.assertEqual(serve.sha256, train.sha256)
        with self.assertRaisesRegex(CommunicationContractError, "tags must match"):
            TargetCommunicationPlanner().plan(train, validated)
        with self.assertRaisesRegex(CommunicationContractError, "tags must match"):
            TargetCommunicationPlanValidator().validate(train, validated, plan)

    def test_target_shapes_keep_compatible_dimension_evidence(self):
        nodes = [
            {"name": "gpu/input", "op": "Placeholder", "attrs": {"dtype": 1, "shape": [-1, 4]}},
            {"name": "gpu/out", "op": "Identity", "inputs": ["gpu/input"], "attrs": {"T": 1}},
            {"name": "cpu/out", "op": "Identity", "inputs": ["gpu/out"], "attrs": {"T": 1}},
        ]
        model = SavedModelReader().read(write_model(self.directory, nodes))
        declaration = ExplicitInterfaceSpec(
            inputs=(ExplicitTensorSpec("x", "gpu/input:0", "float32", (8, 4)),),
            outputs=(ExplicitTensorSpec("y", "gpu/out:0", "float32", None),),
        )
        validated = _validated(model, (("cpu", ()), ("gpu", ("gpu",))), interface=declaration)
        plan = TargetCommunicationPlanner().plan(model, validated)
        self.assertEqual(plan.calls[0].inputs[0].shape, (8, 4))
        TargetCommunicationPlanValidator().validate(model, validated, plan)

    def test_target_boundary_rejects_handles_in_planning_and_revalidation(self):
        plan = TargetCommunicationPlanner().plan(self.model, self.validated)
        for dtype in (20, 21):
            # Identity presents an ordinary graph node even with a handle dtype.
            for node in self.model.graph_def.node:
                if node.name == "cpu/prep":
                    node.attr["T"].type = dtype
            with self.subTest(dtype=dtype), self.assertRaisesRegex(
                CommunicationContractError, "unsupported dtype"
            ):
                TargetCommunicationPlanValidator().validate(self.model, self.validated, plan)
            with self.subTest(dtype=dtype), self.assertRaisesRegex(
                CommunicationContractError, "unsupported dtype"
            ):
                candidate = self.validated.candidate
                edges = tuple(replace(edge, dtype=None) for edge in candidate.boundary_edges)
                TargetCommunicationPlanner().plan(
                    self.model, replace(self.validated, candidate=replace(candidate, boundary_edges=edges))
                )
