"""Contracts and graph-bound planning for the TargetCommunication backend."""

from __future__ import annotations

import hashlib
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from annc_partition.common.errors import (
    CommunicationCapabilityError,
    CommunicationContractError,
    stable_json_bytes,
)
from annc_partition.communication import (
    TargetCall,
    TargetCommunicationPlan,
    TargetCommunicationPlanValidator,
    BoundaryTensor,
    ControlEdgeRef,
    CommunicationInserter,
    TensorConsumerRef,
    plan_communication,
)
from tests.test_target_plan_contract import _sample_plan
from tests.test_target_plan_validation import _validated

from annc_partition.granularity import SplitGranularity
from annc_partition.communication.target import (
    TargetCommunicationPlanner,
)
from annc_partition.communication.target.transform import plan_call_node
from annc_partition.communication.target.planner import (
    _collect_control_edges,
)
from annc_partition.communication.target.validate import (
    _check_call_cycles,
    _validate_call,
)
from annc_partition.partition import (
    ExplicitInterfaceSpec,
    ExplicitTensorSpec,
)
from annc_partition.reader import SavedModelReader
from annc_partition.reader.graph import (
    FunctionCatalog,
    GraphEdge,
    GraphNode,
    GraphView,
    OpCategory,
)
from annc_partition.reader.interface import (
    InterfaceTensor,
    ModelInterfaceSpec,
)

try:
    import tensorflow  # noqa: F401

    HAS_TF = True
except ImportError:
    HAS_TF = False

if HAS_TF:
    try:
        from tests.helpers import write_inference_model, write_model
        from tests.op_spec_fixture import SYNTHETIC_TARGET, write_call_op_spec
        from tests.target_fixtures import (
            HEAD,
            SIZE,
            SPEC,
            SINGLE_TARGET,
            SINGLE_TARGET_SIGNATURE,
            cut,
            sides,
        )
    except ImportError:
        from helpers import write_inference_model, write_model
        from op_spec_fixture import SYNTHETIC_TARGET, write_call_op_spec
        from target_fixtures import (
            HEAD,
            SIZE,
            SPEC,
            SINGLE_TARGET,
            SINGLE_TARGET_SIGNATURE,
            cut,
            sides,
        )


class TargetCommunicationEntryPointTests(unittest.TestCase):
    def test_target_insert_needs_the_operator_description(self):
        # insert() rewrites both sides of a target call and never guesses
        # operator names: without a description it refuses before planning.
        for granularity in (SplitGranularity.TARGET, "target"):
            with self.subTest(granularity=granularity), self.assertRaisesRegex(
                CommunicationContractError,
                r"operator description is missing: expected .*callcontract/target.json",
            ):
                CommunicationInserter(granularity).insert(
                    SimpleNamespace(path="model/saved_model.pb"), None
                )

    def test_region_insert_refuses_the_description_arguments(self):
        for keywords in ({"op_spec": object()}, {"options": {"gpu": 8}}):
            with self.subTest(keywords=keywords), self.assertRaisesRegex(
                CommunicationContractError,
                "an operator description and options apply to target granularity only",
            ):
                CommunicationInserter().insert(None, None, **keywords)

    def test_unknown_granularity_is_rejected_at_the_public_entry_points(self):
        with self.assertRaisesRegex(CommunicationContractError, "unsupported granularity 'node'"):
            CommunicationInserter("node")
        with self.assertRaisesRegex(CommunicationContractError, "unsupported granularity 'node'"):
            plan_communication(None, None, granularity="node")


@unittest.skipUnless(HAS_TF, "TensorFlow is not installed")
class TargetInsertTests(unittest.TestCase):
    """insert() at target granularity: plan, rewrite from the description, recheck."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        # The description sits next to the model, where insert() looks for it.
        write_call_op_spec(directory.name)
        self.model = SavedModelReader().read(
            write_model(directory.name, SINGLE_TARGET, signature=SINGLE_TARGET_SIGNATURE)
        )
        self.validated = cut(self.model)

    def test_insert_rewrites_and_rechecks_both_sides(self):
        connected = CommunicationInserter(SplitGranularity.TARGET).insert(
            self.model, self.validated, options={"gpu": 8}
        )

        self.assertEqual(connected.report.errors, ())
        self.assertEqual(connected.targets(), ("cpu", "gpu"))
        call, = connected.plan.calls
        call_node = plan_call_node(SPEC, call)
        caller, _, callee, _ = sides(connected)
        self.assertEqual(caller[call_node].attr[SIZE].i, 8)
        self.assertEqual(connected.model("cpu").call_nodes, (call_node,))
        self.assertIn(HEAD, callee)
        self.assertIsNotNone(connected.model("gpu").io_file)

    def test_insert_checks_the_call_options(self):
        inserter = CommunicationInserter(SplitGranularity.TARGET)
        with self.assertRaisesRegex(
            CommunicationContractError, "target 'gpu' has no caller-supplied integer"
        ):
            inserter.insert(self.model, self.validated)
        with self.assertRaisesRegex(
            CommunicationContractError, "options name targets without a call: tpu"
        ):
            inserter.insert(self.model, self.validated, options={"gpu": 8, "tpu": 1})


def _boundary(source_side, target_side, source, target, *, control=False, index=0):
    return SimpleNamespace(
        source_side=source_side,
        target_side=target_side,
        source=source,
        target=target,
        control=control,
        index=index,
    )


class TargetCommunicationControlPlanningTests(unittest.TestCase):
    def setUp(self):
        self.boundaries = (
            _boundary("cpu", "gpu", "cpu/start", "gpu/work", control=True),
            _boundary("gpu", "cpu", "gpu/work", "cpu/end", control=True),
        )
        self.candidate = SimpleNamespace(
            host="cpu", boundary_edges=self.boundaries,
            side_nodes=lambda target: ("gpu/work",) if target == "gpu" else ("cpu/start", "cpu/end"),
            shared_infrastructure_nodes=(),
        )
        self.view = GraphView(
            label="synthetic control boundaries",
            nodes={name: GraphNode(name, "NoOp", OpCategory.STANDARD, None, "")
                   for name in ("cpu/start", "gpu/work", "cpu/end")},
            edges=tuple(
                GraphEdge(f"^{edge.source}", edge.source, edge.target, edge.index, True)
                for edge in self.boundaries
            ),
            functions=FunctionCatalog((), ()),
        )
        control_inputs, control_outputs = _collect_control_edges(self.candidate, "gpu")
        payload = {
            "caller": "cpu", "callee": "gpu", "nodes": ["gpu/work"],
            "inputs": [], "outputs": [],
            "control_inputs": [edge.to_json_dict() for edge in control_inputs],
            "control_outputs": [edge.to_json_dict() for edge in control_outputs],
        }
        call_id = "target_" + hashlib.sha256(stable_json_bytes(payload)).hexdigest()[:16]
        self.call = TargetCall(
            id=call_id, caller="cpu", callee="gpu",
            nodes=("gpu/work",),
            inputs=(), outputs=(),
            control_inputs=control_inputs, control_outputs=control_outputs,
        )
        self.interface = ModelInterfaceSpec("serving_default", (), (), "signature")

    def test_planner_collects_control_only_boundaries(self):
        self.assertEqual(self.call.control_inputs, (ControlEdgeRef("cpu/start", "gpu/work", 0),))
        self.assertEqual(self.call.control_outputs, (ControlEdgeRef("gpu/work", "cpu/end", 0),))
        _validate_call(self.call, self.candidate, self.view, {}, self.interface)

    def test_independent_check_uses_source_edges_when_candidate_omits_controls(self):
        self.candidate.boundary_edges = ()
        _validate_call(self.call, self.candidate, self.view, {}, self.interface)
        for call, message in (
            (replace(self.call, control_inputs=()), "control_inputs do not match"),
            (
                replace(self.call, control_outputs=(ControlEdgeRef("gpu/work", "cpu/end", 1),)),
                "control_outputs do not match",
            ),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(
                CommunicationContractError, message
            ):
                _validate_call(call, self.candidate, self.view, {}, self.interface)


class TargetCommunicationPlanCycleTests(unittest.TestCase):
    """The plan validator re-checks cycles on the plan, not on the cut."""

    def _candidate(self):
        return SimpleNamespace(host="cpu", shared_infrastructure_nodes=())

    def _view(self, edges):
        names = ("cpu/a", "cpu/b", "cpu/c", "gpu/a", "gpu/b")
        return GraphView(
            label="synthetic caller graph",
            nodes={
                name: GraphNode(name, "Identity", OpCategory.STANDARD, None, "")
                for name in names
            },
            edges=tuple(GraphEdge(*edge) for edge in edges),
            functions=FunctionCatalog((), ()),
        )

    def _plan(self, *, producers, consumers):
        call = _sample_plan().calls[0]
        call = replace(
            call,
            nodes=("gpu/a", "gpu/b", "gpu/out"),
            inputs=tuple(
                replace(call.inputs[0], name=producer, tensor=f"{producer}:0",
                        public_names=("x",) if producer == "gpu/b" else ())
                for producer in producers
            ),
            outputs=(
                replace(
                    call.outputs[0],
                    consumers=tuple(
                        TensorConsumerRef(node, index)
                        for index, node in enumerate(consumers)
                    ),
                ),
            ),
        )
        return SimpleNamespace(calls=(call,))

    def _check(self, plan, edges=()):
        _check_call_cycles(plan, self._candidate(), self._view(edges))

    def test_acyclic_plan_is_accepted(self):
        plan = self._plan(producers=("cpu/a",), consumers=("cpu/c",))
        self._check(plan, (("cpu/c:0", "cpu/c", "cpu/b", 0, False),))

    def test_caller_only_cycle_does_not_block_the_call(self):
        plan = self._plan(producers=("cpu/a",), consumers=("cpu/c",))
        self._check(
            plan,
            (
                ("cpu/a:0", "cpu/a", "cpu/b", 0, False),
                ("cpu/b:0", "cpu/b", "cpu/a", 0, False),
            ),
        )

    def test_direct_self_dependency_is_rejected(self):
        plan = self._plan(producers=("cpu/c",), consumers=("cpu/c",))
        with self.assertRaisesRegex(
            CommunicationCapabilityError, "depends on its own output"
        ):
            self._check(plan)

    def test_path_back_to_an_input_producer_is_rejected(self):
        plan = self._plan(producers=("cpu/a",), consumers=("cpu/c",))
        with self.assertRaisesRegex(
            CommunicationCapabilityError, "depends on its own output"
        ):
            self._check(
                plan,
                (
                    ("cpu/c:0", "cpu/c", "cpu/b", 0, False),
                    ("cpu/b:0", "cpu/b", "cpu/a", 0, False),
                ),
            )

    def test_public_input_producer_is_not_a_caller_dependency(self):
        plan = self._plan(producers=("gpu/b",), consumers=("cpu/c",))
        self._check(plan, (("cpu/c:0", "cpu/c", "cpu/b", 0, False),))


@unittest.skipUnless(HAS_TF, "TensorFlow is not installed")
class TargetCommunicationPlanningTests(unittest.TestCase):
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

    def test_plan_preserves_target_nodes_and_recomputes_typed_boundaries(self):
        graph_before = self.model.graph_def.SerializeToString(deterministic=True)
        plan = CommunicationInserter(SplitGranularity.TARGET).plan(
            self.model, self.validated
        )
        second_plan = plan_communication(
            self.model, self.validated, granularity=SplitGranularity.TARGET
        )
        call = plan.calls[0]
        self.assertEqual(call.nodes, ("gpu/mm", "gpu/out"))
        self.assertEqual(call.inputs[0].tensor, "cpu/prep:0")
        self.assertEqual(call.inputs[0].consumers, (TensorConsumerRef("gpu/mm", 0),))
        self.assertEqual(call.outputs[0].tensor, "gpu/out:0")
        self.assertEqual(call.outputs[0].public_names, ("y",))
        self.assertEqual(plan.serialize(), second_plan.serialize())
        self.assertEqual(
            self.model.graph_def.SerializeToString(deterministic=True), graph_before
        )
        TargetCommunicationPlanValidator().validate(self.model, self.validated, plan)

    def test_public_entry_points_accept_string_granularity(self):
        for granularity in SplitGranularity:
            with self.subTest(granularity=granularity):
                expected = plan_communication(
                    self.model, self.validated, granularity=granularity
                )
                actual = plan_communication(
                    self.model, self.validated, granularity=granularity.value
                )
                self.assertEqual(actual.serialize(), expected.serialize())
                inserter = CommunicationInserter(granularity.value)
                self.assertIs(inserter.granularity, granularity)
                self.assertEqual(
                    inserter.plan(self.model, self.validated).serialize(), expected.serialize()
                )
        connected = CommunicationInserter("region").insert(self.model, self.validated)
        self.assertEqual(len(connected.plan.calls), 1)

    def test_model_hash_must_match_the_validated_plan(self):
        with self.assertRaisesRegex(CommunicationContractError, "validated plan graph SHA256"):
            TargetCommunicationPlanner().plan(
                self.model,
                replace(self.validated, graph_sha256="0" * 64),
            )

    def test_validator_rejects_tampered_consumer_binding(self):
        plan = TargetCommunicationPlanner().plan(
            self.model, self.validated
        )
        call = plan.calls[0]
        bad_input = replace(
            call.inputs[0], consumers=(TensorConsumerRef("gpu/out", 1),)
        )
        bad_call = replace(call, inputs=(bad_input,))
        tampered = replace(plan, calls=(bad_call,))
        with self.assertRaisesRegex(CommunicationContractError, "inputs do not match"):
            TargetCommunicationPlanValidator().validate(
                self.model, self.validated, tampered
            )

    def test_validator_rejects_wrong_plan_identity_and_call_fields(self):
        plan = TargetCommunicationPlanner().plan(
            self.model, self.validated
        )
        call = plan.calls[0]
        invalid_plans = (
            (replace(plan, graph_sha256="0" * 64), "graph SHA256"),
            (replace(plan, tags=("train",)), "tags"),
            (replace(plan, partition_spec_sha256="0" * 64), "PartitionSpec SHA256"),
            (
                replace(
                    plan,
                    interface=replace(plan.interface, signature_name="other"),
                ),
                "plan interface",
            ),
            (replace(plan, calls=(replace(call, id="other"),)), "does not match its contract"),
            (replace(plan, calls=(replace(call, nodes=(*call.nodes, "gpu/z")),)), "original target node set"),
            (replace(plan, calls=(replace(call, outputs=(replace(call.outputs[0], evidence="declared"),)),)),
             "outputs do not match"),
        )
        validator = TargetCommunicationPlanValidator()
        for tampered, message in invalid_plans:
            with self.subTest(message=message), self.assertRaisesRegex(
                CommunicationContractError, message
            ):
                validator.validate(self.model, self.validated, tampered)

    def test_public_input_on_target_is_a_call_input(self):
        nodes = [
            {"name": "gpu/input", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "gpu/mm", "op": "Identity", "inputs": ["gpu/input"], "attrs": {"T": 1}},
            {"name": "gpu/out", "op": "Identity", "inputs": ["gpu/mm"], "attrs": {"T": 1}},
            {"name": "cpu/out", "op": "Identity", "inputs": ["gpu/out"], "attrs": {"T": 1}},
        ]
        path = write_inference_model(self.directory, nodes)
        model = SavedModelReader().read(path)
        validated = _validated(model, (("cpu", ()), ("gpu", ("gpu",))))
        plan = TargetCommunicationPlanner().plan(
            model, validated
        )
        call = plan.calls[0]
        self.assertEqual(call.inputs[0].tensor, "gpu/input:0")
        self.assertEqual(call.inputs[0].public_names, ("x",))
        self.assertEqual(call.inputs[0].consumers, (TensorConsumerRef("gpu/mm", 0),))
        self.assertEqual(call.outputs[0].consumers, (TensorConsumerRef("cpu/out", 0),))

    def test_shared_infrastructure_stays_outside_the_call_contract(self):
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
             "inputs": ["input", "gpu/v/read"], "attrs": {"T": 1}},
            {"name": "gpu/out", "op": "Identity", "inputs": ["gpu/mm"],
             "attrs": {"T": 1}},
        ]
        path = write_inference_model(self.directory, nodes)
        model = SavedModelReader().read(path)
        validated = _validated(
            model,
            (("cpu", ()), ("gpu", ("gpu",))),
        )
        plan = TargetCommunicationPlanner().plan(
            model, validated
        )
        call = plan.calls[0]
        self.assertIn(
            "gpu/v/read", validated.candidate.shared_infrastructure_nodes
        )
        self.assertEqual(call.nodes, ("gpu/mm", "gpu/out"))
        self.assertEqual([item.tensor for item in call.inputs], ["input:0"])
        self.assertEqual([item.tensor for item in call.outputs], ["gpu/out:0"])

    def test_explicit_interface_is_carried_into_the_plan(self):
        path = write_model(self.directory, self.nodes, name="explicit.pb")
        model = SavedModelReader().read(path)
        interface = ExplicitInterfaceSpec(
            inputs=(ExplicitTensorSpec("x", "input:0", "float32", None),),
            outputs=(ExplicitTensorSpec("y", "gpu/out:0", "float32", None),),
        )
        validated = _validated(
            model,
            (("cpu", ()), ("gpu", ("gpu",))),
            interface=interface,
        )
        plan = TargetCommunicationPlanner().plan(
            model, validated
        )
        self.assertEqual(plan.interface.source, "explicit")
        TargetCommunicationPlanValidator().validate(model, validated, plan)

    def test_target_without_observable_output_is_rejected(self):
        nodes = [
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "gpu/unused", "op": "Identity", "inputs": ["input"], "attrs": {"T": 1}},
            {"name": "cpu/out", "op": "Identity", "inputs": ["input"], "attrs": {"T": 1}},
        ]
        # Expose only the host output: the auto-derived signature would make the
        # dangling target node a public output and therefore observable.
        signature = {
            "name": "serving_default",
            "inputs": {"x": ("input:0", 1)},
            "outputs": {"y": ("cpu/out:0", 1)},
        }
        path = write_inference_model(self.directory, nodes, signature=signature)
        model = SavedModelReader().read(path)
        validated = _validated(model, (("cpu", ()), ("gpu", ("gpu",))))
        with self.assertRaisesRegex(CommunicationCapabilityError, "no observable output"):
            TargetCommunicationPlanner().plan(
                model, validated
            )

    def test_more_than_two_targets_are_rejected(self):
        nodes = [
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "cpu/prep", "op": "Identity", "inputs": ["input"], "attrs": {"T": 1}},
            {"name": "gpu/mm", "op": "Identity", "inputs": ["cpu/prep"], "attrs": {"T": 1}},
            {"name": "xpu/out", "op": "Identity", "inputs": ["gpu/mm"], "attrs": {"T": 1}},
        ]
        path = write_inference_model(self.directory, nodes)
        model = SavedModelReader().read(path)
        validated = _validated(
            model,
            (("cpu", ()), ("gpu", ("gpu",)), ("xpu", ("xpu",))),
        )
        with self.assertRaisesRegex(CommunicationCapabilityError, "exactly two targets"):
            TargetCommunicationPlanner().plan(
                model, validated
            )

    def test_plan_preserves_multiple_ports_from_one_producer(self):
        nodes = [
            {"name": "axis", "op": "Const", "attrs": {"value": {"dtype": 3, "ints": [0]}}},
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1, "shape": [2, 2]}},
            {"name": "cpu/split", "op": "Split", "inputs": ["axis", "input"], "attrs": {"T": 1, "num_split": 2}},
            {"name": "gpu/add", "op": "Add", "inputs": ["cpu/split:0", "cpu/split:1"], "attrs": {"T": 1}},
        ]
        path = write_inference_model(self.directory, nodes)
        model = SavedModelReader().read(path)
        validated = _validated(model, (("cpu", ()), ("gpu", ("gpu",))))
        plan = TargetCommunicationPlanner().plan(
            model, validated
        )
        call = plan.calls[0]
        self.assertEqual(
            tuple(item.tensor for item in call.inputs),
            ("cpu/split:0", "cpu/split:1"),
        )
        TargetCommunicationPlanValidator().validate(model, validated, plan)

    def test_target_plan_rejects_device_reentry_after_static_validation(self):
        nodes = [
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "cpu/a", "op": "Identity", "inputs": ["input"], "attrs": {"T": 1}},
            {"name": "gpu/a", "op": "Identity", "inputs": ["cpu/a"], "attrs": {"T": 1}},
            {"name": "cpu/b", "op": "Identity", "inputs": ["gpu/a"], "attrs": {"T": 1}},
            {"name": "gpu/b", "op": "Identity", "inputs": ["cpu/b"], "attrs": {"T": 1}},
        ]
        path = write_inference_model(self.directory, nodes)
        model = SavedModelReader().read(path)
        validated = _validated(model, (("cpu", ()), ("gpu", ("gpu",))))
        with self.assertRaisesRegex(
            CommunicationCapabilityError, "depends on its own output"
        ):
            TargetCommunicationPlanner().plan(
                model, validated
            )

    def test_unrelated_caller_cycle_does_not_block_call_planning(self):
        nodes = [
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "gpu/out", "op": "Identity", "inputs": ["input"], "attrs": {"T": 1}},
            {"name": "cpu/out", "op": "Identity", "inputs": ["gpu/out"], "attrs": {"T": 1}},
            {"name": "cpu/cycle_a", "op": "Identity", "inputs": ["cpu/cycle_b"], "attrs": {"T": 1}},
            {"name": "cpu/cycle_b", "op": "Identity", "inputs": ["cpu/cycle_a"], "attrs": {"T": 1}},
        ]
        path = write_inference_model(self.directory, nodes)
        model = SavedModelReader().read(path)
        validated = _validated(model, (("cpu", ()), ("gpu", ("gpu",))))

        plan = TargetCommunicationPlanner().plan(
            model, validated
        )

        self.assertEqual(len(plan.calls), 1)

    def test_call_carries_data_and_control_boundaries_in_both_directions(self):
        nodes = [
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "cpu/pre", "op": "Identity", "inputs": ["input"], "attrs": {"T": 1}},
            {"name": "cpu/flag", "op": "Identity", "inputs": ["input"], "attrs": {"T": 1}},
            {
                "name": "gpu/compute",
                "op": "Identity",
                "inputs": ["cpu/pre", "^cpu/flag"],
                "attrs": {"T": 1},
            },
            {
                "name": "gpu/next", "op": "Identity",
                "inputs": ["gpu/compute", "^cpu/flag"], "attrs": {"T": 1},
            },
            {
                "name": "cpu/post", "op": "Identity",
                "inputs": ["gpu/next", "^gpu/compute", "^gpu/next"], "attrs": {"T": 1},
            },
        ]
        path = write_inference_model(self.directory, nodes)
        model = SavedModelReader().read(path)
        validated = _validated(model, (("cpu", ()), ("gpu", ("gpu",))))

        plan = TargetCommunicationPlanner().plan(
            model, validated
        )

        call = plan.calls[0]
        self.assertEqual([item.tensor for item in call.inputs], ["cpu/pre:0"])
        self.assertEqual(call.control_inputs, (
            ControlEdgeRef("cpu/flag", "gpu/compute", 1),
            ControlEdgeRef("cpu/flag", "gpu/next", 1),
        ))
        self.assertEqual(call.control_outputs, (
            ControlEdgeRef("gpu/compute", "cpu/post", 1),
            ControlEdgeRef("gpu/next", "cpu/post", 2),
        ))
        self.assertEqual(call.outputs[0].consumers, (TensorConsumerRef("cpu/post", 0),))
        TargetCommunicationPlanValidator().validate(model, validated, plan)
        for field in ("control_inputs", "control_outputs"):
            tampered = replace(plan, calls=(replace(call, **{field: ()}),))
            with self.subTest(field=field), self.assertRaisesRegex(
                CommunicationContractError, field + " do not match"
            ):
                TargetCommunicationPlanValidator().validate(model, validated, tampered)

    def test_planner_preserves_a_control_only_output(self):
        nodes = [
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "gpu/work", "op": "Identity", "inputs": ["input"], "attrs": {"T": 1}},
            {
                "name": "cpu/out", "op": "Identity",
                "inputs": ["input", "^gpu/work"], "attrs": {"T": 1},
            },
        ]
        path = write_inference_model(self.directory, nodes)
        model = SavedModelReader().read(path)
        validated = _validated(
            model, (("cpu", ()), ("gpu", ("gpu",))),
        )
        plan = TargetCommunicationPlanner().plan(
            model, validated
        )
        call = plan.calls[0]
        self.assertEqual(call.outputs, ())
        self.assertEqual(call.control_outputs, (ControlEdgeRef("gpu/work", "cpu/out", 1),))
        TargetCommunicationPlanValidator().validate(model, validated, plan)
