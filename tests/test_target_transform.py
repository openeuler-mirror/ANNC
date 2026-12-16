"""Rewriting caller and callee of a target call from the operator description.

Every expected name and value comes from the all-synthetic description, and
the plan is the one the planner in the tree hands over.
"""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from annc_partition.common.errors import (
    CommunicationContractError,
    CommunicationTransformError,
)
from annc_partition.communication import CommunicationGraphTransformer, CommunicationPlanner
from annc_partition.communication.target.op_spec import CommunicationOpSpec
from annc_partition.communication.target.plan import BoundaryTensor, ControlEdgeRef, TensorConsumerRef
from annc_partition.communication.target.transform import (
    TargetCallTransformer,
    plan_call_node,
    plan_caller_retained_nodes,
    plan_node_inputs,
    plan_output_tensor,
)
from annc_partition.partition import PartitionUnitSpec
from annc_partition.reader import SavedModelReader

try:
    import tensorflow  # noqa: F401

    HAS_TF = True
except ImportError:
    HAS_TF = False

if HAS_TF:
    from tests.helpers import write_model
    from tests.op_spec_fixture import SYNTHETIC_TARGET, write_call_op_spec
    from tests.target_fixtures import (
        CALL_FIELDS,
        CALL_OP,
        GPU_UNITS,
        HEAD,
        HEAD_OP,
        IN_TYPES,
        MERGE,
        MERGE_DEVICE,
        MERGE_FIELDS,
        MERGE_OP,
        MODE,
        OUT_TYPES,
        PACK,
        PACK_DEVICE,
        PACK_OP,
        ROUTE,
        SINGLE_TARGET,
        SINGLE_TARGET_SIGNATURE,
        SIZE,
        SOURCE_ROUTE,
        SPEC,
        STRICT,
        SUFFIX,
        call_values,
        cut,
        options,
        side,
        sides,
        strings,
        suffixed,
        target_plan,
        types,
        unchecked,
        values,
    )


class _RewriteTestCase(unittest.TestCase):
    """A model next to the synthetic description, and the stage under test."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.directory = Path(self._tmp.name)
        # The description sits next to the model, where the stage looks for it.
        write_call_op_spec(self.directory, SYNTHETIC_TARGET)

    def _model(self, nodes, name="model.pb", signature=None):
        # Resolved at call time: the fixture needs TensorFlow, this class does not.
        signature = SINGLE_TARGET_SIGNATURE if signature is None else signature
        return SavedModelReader().read(
            write_model(self.directory, nodes, name=name, signature=signature)
        )

    def _connect(self, model, validated, plan, size=8, spec=None):
        # Resolved at call time, like the signature above.
        spec = SPEC if spec is None else spec
        return TargetCallTransformer().connect(
            model, validated, plan, op_spec=spec, options=options(plan, size, spec)
        )

    def _refused(self, model, validated, plan, message, **keywords):
        with self.assertRaisesRegex(CommunicationTransformError, message):
            self._connect(model, validated, plan, **keywords)

    def _assert_resolves(self, *node_maps):
        for nodes in node_maps:
            for node in nodes.values():
                for ref in node.input:
                    self.assertIn(ref.lstrip("^").rsplit(":", 1)[0], nodes)


@unittest.skipUnless(HAS_TF, "TensorFlow is not installed")
class TargetCallCallerTests(_RewriteTestCase):
    def test_caller_replaces_target_with_described_call_node_and_io_file(self):
        model = self._model(SINGLE_TARGET)
        validated = cut(model)
        plan = target_plan(model, validated)

        connected = self._connect(model, validated, plan)

        caller, meta = side(connected, "cpu")
        call = plan.calls[0]
        call_node = plan_call_node(SPEC, call)
        self.assertIs(connected.plan, plan)
        self.assertEqual(connected.targets(), ("cpu", "gpu"))
        self.assertEqual([name for name in caller if name.startswith("gpu/")], [])

        node = caller[call_node]
        self.assertEqual(node.op, CALL_OP)
        self.assertEqual(list(node.input), list(plan_node_inputs(call)))
        self.assertEqual(sorted(node.attr), sorted(item.name for item in SPEC.call_op.attributes))
        # Values, checked against the boundaries and the description by hand.
        self.assertEqual(types(node.attr[IN_TYPES]), [1, 1])
        self.assertEqual(types(node.attr[OUT_TYPES]), [1, 1])
        self.assertEqual(
            strings(node.attr[CALL_FIELDS.name]),
            [f"{tensor}{CALL_FIELDS.suffix}" for tensor in ("cpu/coef:0", "cpu/pre:0")],
        )
        self.assertEqual(node.attr[ROUTE].s, b"gpu_unit")
        self.assertEqual(node.attr[SOURCE_ROUTE].s, b"cpu")
        self.assertEqual(node.attr[SIZE].i, 8)
        self.assertEqual(node.attr[MODE].s, b"unit")
        self.assertEqual(values(node, SPEC.call_op.attributes), call_values(call))
        for index, output in enumerate(call.outputs):
            for consumer in output.consumers:
                self.assertEqual(
                    caller[consumer.node].input[consumer.index],
                    plan_output_tensor(call_node, index),
                )
        self._assert_resolves(caller)
        self.assertEqual(list(meta.signature_def), [])

        audit = connected.model("cpu")
        self.assertEqual(audit.signature_names, ())
        self.assertEqual(audit.signatures_removed, ("serving_default",))
        self.assertEqual(audit.call_ids, (call.id,))
        self.assertEqual(audit.call_nodes, (call_node,))
        self.assertEqual(audit.boundary_inputs, ())
        # The file is named and laid out as the description says, and lists
        # the public tensors with the call's output port in place of its tensor.
        self.assertEqual(audit.io_file[0], SPEC.io_file.filename)
        self.assertEqual(
            json.loads(audit.io_file[1].decode("utf-8")),
            {
                "format": 1,
                "model_tags": ["serve"],
                "feed": ["input:0"],
                "fetch": ["cpu/only:0", "cpu/post:0", f"{call_node}:1"],
            },
        )

    def test_caller_matches_remote_call_nodes_outside_call_node(self):
        model = self._model(SINGLE_TARGET)
        validated = cut(model)
        old_plan = CommunicationPlanner().plan(model, validated)
        new_plan = target_plan(model, validated)

        reference = CommunicationGraphTransformer().connect(model, validated, old_plan)
        exported = self._connect(model, validated, new_plan)

        old_nodes = side(reference, "cpu")[0]
        new_nodes, new_meta = side(exported, "cpu")
        old_call = old_plan.calls[0].call_node
        new_call = plan_call_node(SPEC, new_plan.calls[0])
        self.assertEqual(
            sorted(set(old_nodes) - {old_call}),
            sorted(set(new_nodes) - {new_call}),
        )
        for name in set(old_nodes) - {old_call, "cpu/post"}:
            self.assertEqual(
                new_nodes[name].SerializeToString(), old_nodes[name].SerializeToString()
            )
        self.assertEqual(list(new_meta.signature_def), [])
        self.assertIsNone(reference.model("cpu").io_file)
        self.assertIsNotNone(exported.model("cpu").io_file)

    def test_control_outputs_are_rewritten_once_per_consumer(self):
        # Two callee control sources (^gpu/a and ^gpu/out) feed the same caller
        # node cpu/post; after rewriting to ^call_node, cpu/post keeps only one
        # ^call_node control input.
        signature = {
            "name": "serving_default",
            "inputs": {"x": ("input:0", 1)},
            "outputs": {"y": ("cpu/post:0", 1)},
        }
        nodes = [
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1, "shape": [-1, 4]}},
            {"name": "cpu/pre", "op": "Identity", "inputs": ["input"], "attrs": {"T": 1}},
            {"name": "cpu/flag", "op": "Identity", "inputs": ["input"], "attrs": {"T": 1}},
            {"name": "gpu/a", "op": "Identity", "inputs": ["cpu/pre", "^cpu/flag"], "attrs": {"T": 1}},
            {"name": "gpu/out", "op": "Identity", "inputs": ["gpu/a", "^cpu/flag"], "attrs": {"T": 1}},
            {"name": "cpu/post", "op": "Identity",
             "inputs": ["gpu/out", "^gpu/a", "^gpu/out"], "attrs": {"T": 1}},
        ]
        model = self._model(nodes, "control.pb", signature)
        validated = cut(model)
        plan = target_plan(model, validated)

        connected = self._connect(model, validated, plan, size=4)

        call = plan.calls[0]
        self.assertEqual(len(call.control_inputs), 2)
        self.assertEqual(len(call.control_outputs), 2)
        caller, _, callee, _ = sides(connected)
        call_node = plan_call_node(SPEC, call)
        # Control sources reach the call node once, whatever their order.
        self.assertEqual(list(caller[call_node].input), ["cpu/pre:0", "^cpu/flag"])
        self.assertEqual(
            list(caller["cpu/post"].input),
            [f"{call_node}:0", f"^{call_node}"],
        )
        # On the callee the host's control inputs are gone and data reads the entry.
        self.assertEqual(list(callee["gpu/a"].input), [f"{MERGE}:0"])
        self.assertEqual(list(callee["gpu/out"].input), ["gpu/a"])
        self._assert_resolves(caller, callee)

    def test_public_input_on_the_callee_is_rebuilt_on_the_caller(self):
        # Two public input aliases pointing at the same callee Placeholder must
        # produce only one reconstructed host Placeholder.
        signature = {
            "name": "serving_default",
            "inputs": {"x1": ("gpu/in:0", 1), "x2": ("gpu/in:0", 1)},
            "outputs": {"y": ("cpu/post:0", 1)},
        }
        model = self._model(
            [
                {"name": "gpu/in", "op": "Placeholder", "attrs": {"dtype": 1, "shape": [-1, 4]}},
                {"name": "w", "op": "VariableV2", "attrs": {"dtype": 1, "shape": [4, 4]}},
                {"name": "w/read", "op": "ReadVariableOp", "inputs": ["w"], "attrs": {"dtype": 1}},
                {"name": "gpu/gemm", "op": "MatMul", "inputs": ["gpu/in", "w/read"], "attrs": {"T": 1}},
                {"name": "gpu/out", "op": "Identity", "inputs": ["gpu/gemm"], "attrs": {"T": 1}},
                {"name": "cpu/post", "op": "Identity", "inputs": ["gpu/out"], "attrs": {"T": 1}},
            ],
            name="callee_pub.pb",
            signature=signature,
        )
        validated = cut(model)
        plan = target_plan(model, validated)

        connected = self._connect(model, validated, plan, size=6)

        call = plan.calls[0]
        self.assertEqual(plan_caller_retained_nodes(call), ("gpu/in",))
        caller, caller_meta, callee, callee_meta = sides(connected)
        self.assertEqual(caller["gpu/in"].op, "Placeholder")
        self.assertEqual(
            [dim.size for dim in caller["gpu/in"].attr["shape"].shape.dim], [-1, 4]
        )
        self.assertEqual(list(caller[plan_call_node(SPEC, call)].input), ["gpu/in:0"])
        self.assertEqual(list(caller_meta.signature_def), [])
        self.assertEqual(connected.model("cpu").boundary_inputs, ("gpu/in:0",))
        # The callee receives it through the described entry chain.
        self.assertEqual(list(callee_meta.signature_def), [])
        self.assertEqual(callee[HEAD].op, HEAD_OP)
        self.assertEqual(callee[MERGE].op, MERGE_OP)
        self.assertEqual(list(callee["gpu/gemm"].input), [f"{MERGE}:0", "w/read"])
        self.assertEqual(connected.model("gpu").boundary_inputs, (HEAD,))
        self._assert_resolves(caller, callee)

    def test_rewrite_is_deterministic_and_leaves_input_untouched(self):
        model = self._model(SINGLE_TARGET)
        validated = cut(model)
        plan = target_plan(model, validated)
        original = Path(model.path).read_bytes()

        first = self._connect(model, validated, plan)
        second = self._connect(model, validated, plan)

        self.assertEqual(Path(model.path).read_bytes(), original)
        for target in first.targets():
            self.assertEqual(
                first.model(target).saved_model_bytes,
                second.model(target).saved_model_bytes,
            )
            self.assertEqual(first.model(target).io_file[1], second.model(target).io_file[1])
            self.assertEqual(
                first.model(target).sha256,
                hashlib.sha256(first.model(target).saved_model_bytes).hexdigest(),
            )

    def test_explicit_description_overrides_the_sidecar(self):
        model = self._model(SINGLE_TARGET)
        validated = cut(model)
        plan = target_plan(model, validated)
        # The sidecar is synthetic; a description passed explicitly wins.
        explicit = replace(SPEC, call_op=replace(SPEC.call_op, node_name_prefix="explicit/"))

        connected = self._connect(model, validated, plan, spec=explicit)

        caller = side(connected, "cpu")[0]
        call = plan.calls[0]
        self.assertEqual(
            sorted(caller[plan_call_node(explicit, call)].attr),
            sorted(item.name for item in explicit.call_op.attributes),
        )
        self.assertNotIn(plan_call_node(SPEC, call), caller)
        self.assertEqual(connected.model("cpu").call_nodes, (plan_call_node(explicit, call),))

    def test_missing_description_refuses_to_materialise(self):
        model = self._model(SINGLE_TARGET)
        validated = cut(model)
        plan = target_plan(model, validated)
        (self.directory / "callcontract" / "target.json").unlink()
        with self.assertRaisesRegex(
            CommunicationContractError,
            r"operator description is missing: expected .*callcontract/target.json",
        ):
            TargetCallTransformer().connect(model, validated, plan, options=options(plan))

    def test_options_have_no_default(self):
        model = self._model(SINGLE_TARGET)
        validated = cut(model)
        plan = target_plan(model, validated)
        for supplied in (None, {call.callee: {SIZE: "8"} for call in plan.calls}):
            with self.subTest(supplied=supplied), self.assertRaisesRegex(
                CommunicationContractError,
                f"option '{SIZE}' for target 'gpu' must be supplied as a 64-bit integer",
            ):
                TargetCallTransformer().connect(
                    model, validated, plan, op_spec=SPEC, options=supplied
                )
        # A description that sources nothing from options needs nothing.
        described = {
            name: item
            for name, item in SPEC.call_op.to_json_dict()["attributes"].items()
            if item.get("source") != "option"
        }
        without = CommunicationOpSpec.from_payload(
            {**SPEC.to_json_dict(), "call_op": {**SPEC.call_op.to_json_dict(), "attributes": described}}
        )
        connected = TargetCallTransformer().connect(model, validated, plan, op_spec=without)
        call_node = plan_call_node(SPEC, plan.calls[0])
        self.assertEqual(
            sorted(side(connected, "cpu")[0][call_node].attr), sorted(described)
        )

    def test_generated_node_name_must_be_a_tensorflow_node_name(self):
        model = self._model(SINGLE_TARGET)
        validated = cut(model)
        plan = target_plan(model, validated)
        for call_id in ("bad id", "x:y", "^x"):
            with self.subTest(call_id=call_id):
                renamed = replace(plan, calls=(replace(plan.calls[0], id=call_id),))
                name = re.escape(f"{SPEC.call_op.node_name_prefix}{call_id}")
                self._refused(
                    model, validated, renamed,
                    rf"generated node name '{name}' for call '{re.escape(call_id)}' is not "
                    "a valid TensorFlow node name",
                )

    def test_caller_refuses_calls_it_cannot_materialise(self):
        model = self._model(SINGLE_TARGET)
        validated = cut(model)
        plan = target_plan(model, validated)
        call = plan.calls[0]

        # The plan model refuses a call from another target itself; a plan that
        # reaches this stage without that check is still refused here.
        self._refused(
            model, validated, unchecked(plan, calls=(unchecked(call, caller="gpu"),)),
            r"every call must come from the host target 'cpu'; callers are \['gpu'\]",
        )
        self._refused(
            model, validated,
            replace(plan, calls=(replace(call, nodes=tuple(sorted(call.nodes + ("cpu/only",)))),)),
            r"replaces 1 node\(s\) kept on 'cpu', e.g. \['cpu/only'\]",
        )
        for call_id, prefix in (("pre", "cpu/"), ("gemm", "gpu/")):
            with self.subTest(call_id=call_id):
                collided = replace(
                    SPEC, call_op=replace(SPEC.call_op, node_name_prefix=prefix)
                )
                self._refused(
                    model, validated, replace(plan, calls=(replace(call, id=call_id),)),
                    rf"generated node '{prefix}{call_id}' collides with a source graph node",
                    spec=collided,
                )
        self._refused(
            model, validated, replace(plan, calls=(replace(
                call,
                inputs=(call.inputs[0], replace(call.inputs[1], name="nowhere", tensor="nowhere:0")),
            ),)),
            r"references unresolved input 'nowhere:0'",
        )
        self._refused(
            model, validated, replace(plan, calls=(replace(
                call, control_outputs=(ControlEdgeRef("gpu/out", "ghost", 0),),
            ),)),
            r"control edge 'gpu/out' -> 'ghost' of call '\w+' ends at a node that is not kept on 'cpu'",
        )
        self._refused(
            model, validated, replace(plan, calls=(replace(
                call, control_outputs=(ControlEdgeRef("gpu/out", "cpu/post", 3),),
            ),)),
            r"'cpu/post' input #3 is not the control edge \^gpu/out recorded by call",
        )
        self._refused(
            model, validated, replace(plan, interface=replace(
                plan.interface,
                outputs=(replace(plan.interface.outputs[0], tensor="ghost:0"),) + plan.interface.outputs[1:],
            )),
            r"caller output tensor 'ghost:0' has no caller binding",
        )


@unittest.skipUnless(HAS_TF, "TensorFlow is not installed")
class TargetCallCalleeTests(_RewriteTestCase):
    def test_callee_inserts_the_described_entry_chain_and_io_file(self):
        model = self._model(SINGLE_TARGET)
        validated = cut(model)
        plan = target_plan(model, validated)
        call = plan.calls[0]

        connected = self._connect(model, validated, plan)

        caller, _, callee, callee_meta = sides(connected)
        self.assertEqual([name for name in callee if name.startswith("cpu/")], [])
        self.assertEqual(list(callee_meta.signature_def), [])

        placeholder = callee[HEAD]
        self.assertEqual(
            (placeholder.op, list(placeholder.input), placeholder.device), (HEAD_OP, [], "")
        )
        self.assertEqual(sorted(placeholder.attr), sorted(["_output_shapes", "dtype"]))
        self.assertEqual(
            values(placeholder, SPEC.entry.head.attributes),
            {item.name: item.const for item in SPEC.entry.head.attributes},
        )
        self.assertEqual(placeholder.attr["dtype"].type, 9)
        self.assertTrue(placeholder.attr["_output_shapes"].list.shape[0].unknown_rank)

        pack = callee[PACK]
        self.assertEqual((pack.op, pack.device, list(pack.input)), (PACK_OP, PACK_DEVICE, [HEAD]))
        self.assertEqual(
            values(pack, SPEC.entry.nodes[1].attributes),
            {item.name: item.const for item in SPEC.entry.nodes[1].attributes},
        )
        self.assertEqual((pack.attr["N"].i, pack.attr["T"].type), (1, 9))

        merge = callee[MERGE]
        self.assertEqual(
            (merge.op, merge.device, list(merge.input)), (MERGE_OP, MERGE_DEVICE, [PACK])
        )
        self.assertEqual(
            sorted(merge.attr), sorted(item.name for item in SPEC.entry.fanout.attributes)
        )
        self.assertEqual(
            strings(merge.attr[MERGE_FIELDS.name]), suffixed("cpu/coef:0", "cpu/pre:0")
        )
        self.assertEqual(types(merge.attr["T"]), [1, 1])
        # cpu/pre carries _output_shapes=[[-1, 4]] and lands at index 1.
        self.assertEqual(
            [dim.size for dim in merge.attr["_output_shapes"].list.shape[1].dim], [-1, 4]
        )
        self.assertIs(merge.attr[STRICT].b, True)
        self.assertEqual(list(callee["gpu/gemm"].input), [f"{MERGE}:1", "w/read"])
        self.assertEqual(list(callee["gpu/mul"].input), ["gpu/gemm", f"{MERGE}:0"])
        self._assert_resolves(callee)

        audit = connected.model("gpu")
        self.assertEqual(audit.signature_names, ())
        self.assertEqual(audit.signatures_removed, ("serving_default",))
        self.assertEqual(audit.boundary_inputs, (HEAD,))
        self.assertEqual(audit.call_ids, (call.id,))
        self.assertEqual(audit.call_nodes, ())
        self.assertEqual(audit.io_file[0], SPEC.io_file.filename)
        # The callee's file names the entry head as its only feed.
        self.assertEqual(
            json.loads(audit.io_file[1].decode("utf-8")),
            {
                "format": 1,
                "model_tags": ["serve"],
                "feed": [f"{HEAD}:0"],
                "fetch": ["gpu/out:0", "gpu/pub:0"],
            },
        )
        # The entry chain exists on the callee only.
        self.assertEqual([name for name in caller if MERGE_OP in name], [])

    def test_name_list_annotation_preserves_each_source_output_port(self):
        nodes = [
            {"name": "axis", "op": "Const", "attrs": {"value": {"dtype": 3, "ints": [0]}}},
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1, "shape": [2, 2]}},
            {"name": "cpu/split", "op": "Split", "inputs": ["axis", "input"],
             "attrs": {"T": 1, "num_split": 2}},
            {"name": "gpu/add", "op": "Add", "inputs": ["cpu/split:0", "cpu/split:1"],
             "attrs": {"T": 1}},
        ]
        signature = {
            "name": "serving_default",
            "inputs": {"x": ("input:0", 1)},
            "outputs": {"y": ("gpu/add:0", 1)},
        }
        model = self._model(nodes, signature=signature)
        validated = cut(model)
        plan = target_plan(model, validated)

        connected = self._connect(model, validated, plan)

        caller, _, callee, _ = sides(connected)
        self.assertEqual(
            strings(callee[MERGE].attr[MERGE_FIELDS.name]),
            suffixed("cpu/split:0", "cpu/split:1"),
        )
        # The call node's own string list carries the call-level annotation.
        call_node = next(node for node in caller.values() if node.op == CALL_OP)
        self.assertEqual(
            strings(call_node.attr[CALL_FIELDS.name]),
            [f"{tensor}{CALL_FIELDS.suffix}" for tensor in ("cpu/split:0", "cpu/split:1")],
        )
        # The annotation follows the complete tensor reference, port included.
        self.assertEqual(f"feat{SUFFIX}", "feat:0")
        self.assertEqual(f"feat:1{SUFFIX}", "feat:1:0")

    def test_zero_input_call_omits_the_entry_chain(self):
        signature = {
            "name": "serving_default",
            "inputs": {"x": ("input:0", 1)},
            "outputs": {"y": ("cpu/add:0", 1)},
        }
        model = self._model(
            [
                {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1, "shape": [-1, 4]}},
                {"name": "gpu/c", "op": "Const",
                 "attrs": {"dtype": 1, "value": {"dtype": 1, "floats": [1.0]}}},
                {"name": "gpu/out", "op": "Identity", "inputs": ["gpu/c"], "attrs": {"T": 1}},
                {"name": "cpu/add", "op": "AddV2", "inputs": ["input", "gpu/out"], "attrs": {"T": 1}},
            ],
            name="const_callee.pb",
            signature=signature,
        )
        validated = cut(model)
        plan = target_plan(model, validated)
        self.assertEqual(plan.calls[0].inputs, ())

        connected = self._connect(model, validated, plan, size=0)

        caller, _, callee, callee_meta = sides(connected)
        self.assertNotIn(HEAD, callee)
        self.assertNotIn(MERGE, callee)
        self.assertEqual(list(callee_meta.signature_def), [])
        self.assertEqual(connected.model("gpu").boundary_inputs, ())
        self.assertEqual(
            json.loads(connected.model("gpu").io_file[1].decode("utf-8")),
            {"format": 1, "model_tags": ["serve"], "feed": [], "fetch": ["gpu/out:0"]},
        )
        # Empty boundary lists still occupy their declared field.
        call_node = next(node for node in caller.values() if node.op == CALL_OP)
        for name in (IN_TYPES, CALL_FIELDS.name):
            self.assertEqual(call_node.attr[name].WhichOneof("value"), "list")
        self._assert_resolves(caller, callee)

    def test_callee_refuses_calls_it_cannot_materialise(self):
        model = self._model(SINGLE_TARGET)
        validated = cut(model)
        plan = target_plan(model, validated)
        call = plan.calls[0]

        self._refused(
            model, validated,
            replace(plan, calls=(replace(call, nodes=tuple(sorted(call.nodes + ("ghost",)))),)),
            r"has 1 node\(s\) outside 'gpu', e.g. \['ghost'\]",
        )
        edged = replace(call, control_inputs=(ControlEdgeRef("cpu/pre", "gpu/gemm", 2),))
        self._refused(
            model, validated, replace(plan, calls=(edged,)),
            r"'gpu/gemm' input #2 is not the control edge \^cpu/pre recorded by call",
        )
        # A recorded control edge may name a node the callee does not keep;
        # the plan model refuses that edge itself, and the stage does not rely on it.
        stray = unchecked(call, control_inputs=(ControlEdgeRef("cpu/pre", "cpu/post", 0),))
        self._refused(
            model, validated, replace(plan, calls=(stray,)),
            r"control edge 'cpu/pre' -> 'cpu/post' of call '\w+' ends at a node "
            r"that is not kept on 'gpu'",
        )
        ghost = BoundaryTensor(
            "ghost", "ghost:0", "float32", None, "observed",
            consumers=(TensorConsumerRef("cpu/post", 5),),
        )
        # The plan model refuses an output produced outside the call itself;
        # the stage does not rely on that.
        bad_out = unchecked(call, outputs=(ghost,) + call.outputs)
        self._refused(
            model, validated, replace(plan, calls=(bad_out,)),
            r"callee output tensor 'ghost:0' is not in 'gpu'",
        )

    def test_callee_entry_node_collisions_are_refused(self):
        for colliding in (HEAD, PACK, MERGE):
            with self.subTest(colliding=colliding):
                nodes = [dict(node) for node in SINGLE_TARGET] + [
                    {"name": colliding, "op": "Identity", "inputs": ["gpu/gemm"], "attrs": {"T": 1}},
                ]
                model = self._model(nodes, f"col_{colliding.replace('/', '_')}.pb")
                validated = cut(model, GPU_UNITS + (PartitionUnitSpec("node", colliding),))
                plan = target_plan(model, validated)
                self._refused(
                    model, validated, plan,
                    rf"callee entry node '{colliding}' already exists",
                )


if __name__ == "__main__":
    unittest.main()
