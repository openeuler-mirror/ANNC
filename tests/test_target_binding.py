"""Synthetic protocol input layout, including auxiliary data and reordering."""
from __future__ import annotations

import copy
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from annc_partition.common.errors import CommunicationContractError, CommunicationTransformError
from annc_partition.communication.target import (
    CommunicationOpSpec, TargetCallConnectedValidator, TargetCallTransformer,
)
from annc_partition.reader import SavedModelReader

try:
    import tensorflow  # noqa: F401
except ImportError:
    tensorflow = None

if tensorflow:
    from tests.helpers import write_model
    from tests.target_fixtures import (
        SINGLE_TARGET, SINGLE_TARGET_SIGNATURE, cut, edited, side, strings, target_plan, types,
    )

FIXTURE = Path(__file__).parent / "fixtures/callcontract/derived-target.json"


def description():
    desc = json.loads(FIXTURE.read_bytes())
    desc["call_op"]["nodes"][0]["inputs"] = [{"binding": "cpu/pre:0"}]
    fields = desc["entry"]["nodes"][1]["attributes"]["Fields"]
    fields["suffix_overrides"] = {"cpu/pre:0": "@other"}
    return desc


@unittest.skipUnless(tensorflow, "TensorFlow is not installed")
class TargetBindingTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.prepare(SINGLE_TARGET)

    def prepare(self, nodes):
        self.model = SavedModelReader().read(write_model(
            self.directory, nodes, signature=SINGLE_TARGET_SIGNATURE
        ))
        self.cut = cut(self.model)
        self.plan = target_plan(self.model, self.cut)
        self.desc = description()

    def connect(self):
        self.spec = CommunicationOpSpec.from_payload(self.desc)
        return TargetCallTransformer().connect(
            self.model, self.cut, self.plan, op_spec=self.spec
        )

    def check(self, connected):
        return TargetCallConnectedValidator().validate(
            self.model, self.cut, connected, op_spec=self.spec
        ).errors

    def test_reordered_and_aliased(self):
        self.desc["input_order"] = ["cpu/pre:0", "cpu/coef:0"]
        self.desc["input_aliases"] = {
            "cpu/pre:0": {"call_name": "data"},
            "cpu/coef:0": {"entry_name": "factor:7"},
        }
        connected = self.connect()
        self.assertFalse(self.check(connected))
        self.assertEqual(self.spec.to_json_dict(), self.desc)
        self.assertEqual(CommunicationOpSpec.from_payload(self.spec.to_json_dict()), self.spec)
        self.assertIs(connected.plan, self.plan)
        self.assertEqual(self.plan.calls[0].inputs[0].tensor, "cpu/coef:0")
        caller, _ = side(connected, "cpu")
        callee, _ = side(connected, "gpu")
        call = caller[connected.model("cpu").call_nodes[0]]
        self.assertEqual(list(call.input), ["unit/select:0", "cpu/pre:0", "cpu/coef:0"])
        self.assertEqual(strings(call.attr["Fields"]), ["extent", "data", "cpu/coef_0"])
        self.assertEqual(strings(call.attr["Refs"]), list(call.input))
        self.assertEqual(types(call.attr["InTypes"]), [3, 1, 1])
        self.assertEqual(list(caller["unit/dims"].input), ["cpu/pre:0"])
        self.assertEqual(caller["unit/lo"].attr["value"].tensor.int_val[0], 0)
        self.assertEqual(caller["unit/select"].attr["shrink_axis_mask"].i, 1)
        self.assertNotIn("unit/select", callee)
        entry = callee["unit/read"]
        self.assertEqual(types(entry.attr["Types"]), [1, 1])
        self.assertEqual(strings(entry.attr["Fields"]), ["data@other", "factor:7"])
        self.assertEqual([d.size for d in entry.attr["Shapes"].list.shape[0].dim], [-1, 4])
        self.assertEqual(callee["gpu/gemm"].input[0], "unit/read:0")
        self.assertEqual(callee["gpu/mul"].input[1], "unit/read:1")

    def test_default_names_and_multiple_final_positions(self):
        call = self.desc["call_op"]
        call["extra_inputs"].insert(0, {"position": 3, "tensor": "unit/dims:0"})
        result = self.connect()
        self.assertFalse(self.check(result))
        caller, _ = side(result, "cpu")
        node = caller[result.model("cpu").call_nodes[0]]
        self.assertEqual(strings(node.attr["Fields"]),
                         ["extent", "cpu/coef_0", "cpu/pre_0", "unit/dims_0"])
        self.assertEqual(types(node.attr["InTypes"]), [3, 1, 1, 3])
        entry = side(result, "gpu")[0]["unit/read"]
        self.assertEqual(strings(entry.attr["Fields"]), ["cpu/coef_0@plain", "cpu/pre_0@other"])

    def test_optional_suffix_follows_the_actual_boundary(self):
        fields = self.desc["entry"]["nodes"][-1]["attributes"]["Fields"]
        fields["suffix_overrides"] = {"cpu/coef:0": {"suffix": "@other", "optional": True}}
        connected = self.connect()
        self.assertFalse(self.check(connected))
        self.assertEqual(self.spec.to_json_dict(), self.desc)
        entry = side(connected, "gpu")[0]["unit/read"]
        self.assertEqual(strings(entry.attr["Fields"]), ["cpu/coef_0@other", "cpu/pre_0@plain"])

        # Keep the identical description when the second producer stays local.
        desc, spec = self.desc, self.spec
        nodes = copy.deepcopy(SINGLE_TARGET)
        next(n for n in nodes if n["name"] == "gpu/mul")["inputs"][1] = "cpu/pre"
        self.prepare(nodes)
        self.desc = desc
        connected = self.connect()
        self.assertEqual(self.spec.sha256, spec.sha256)
        self.assertFalse(self.check(connected))
        cpu = side(connected, "cpu")[0]
        caller = cpu[connected.model("cpu").call_nodes[0]]
        gpu = side(connected, "gpu")[0]
        self.assertEqual(strings(caller.attr["Fields"]), ["extent", "cpu/pre_0"])
        self.assertEqual(strings(gpu["unit/read"].attr["Fields"]), ["cpu/pre_0@plain"])
        self.assertEqual(gpu["gpu/mul"].input[1], "unit/read:0")

    def test_optional_suffix_keeps_strict_validation(self):
        rules = self.desc["entry"]["nodes"][-1]["attributes"]["Fields"]["suffix_overrides"]
        for value, message in [
            ({"suffix": "@other", "optional": 1}, "boolean"),
            ({"suffix": "", "optional": True}, "non-empty"),
            ({"optional": True}, "missing"),
            ({"suffix": "@other", "optional": False}, "unknown suffix"),
        ]:
            with self.subTest(value=value), self.assertRaisesRegex(CommunicationContractError, message):
                rules["absent:0"] = value
                self.connect()

    def test_controls_follow_data_and_are_not_fields(self):
        nodes = copy.deepcopy(SINGLE_TARGET)
        next(n for n in nodes if n["name"] == "gpu/gemm")["inputs"].append("^cpu/only")
        self.prepare(nodes)
        self.desc["call_op"]["extra_inputs"][0]["position"] = 1
        connected = self.connect()
        self.assertFalse(self.check(connected))
        node = side(connected, "cpu")[0][connected.model("cpu").call_nodes[0]]
        self.assertEqual(list(node.input), ["cpu/coef:0", "unit/select:0", "cpu/pre:0", "^cpu/only"])
        self.assertEqual(strings(node.attr["Fields"]), ["cpu/coef_0", "extent", "cpu/pre_0"])

    def test_rejects_bad_description(self):
        cases = [
            ("input_order", ["cpu/pre:0"] * 2, "duplicate"),
            ("input_order", ["cpu/pre"], "canonical"),
            ("input_order", ["cpu/pre:0"], "cover exactly"),
            ("input_aliases", {"other:0": {"call_name": "x"}}, "unknown input_aliases"),
            ("input_aliases", {"cpu/pre:0": {}}, "needs call_name"),
            ("input_aliases", {"cpu/pre:0": {"call_name": "extent"}}, "duplicate field"),
            ("input_aliases", {"cpu/pre:0": {"entry_name": "x"}}, "conflicts"),
            ("input_aliases", {"cpu/coef:0": {"entry_name": "cpu/pre_0@other"}}, "duplicate field"),
        ]
        for key, value, message in cases:
            with self.subTest(value=value), self.assertRaisesRegex(CommunicationContractError, message):
                self.desc = description()
                self.desc[key] = value
                self.connect()

    def test_invalid_helpers_and_rules(self):
        cases = [
            (lambda h, x, a: h[0].update(inputs=[{"binding": "input:0"}]), "unknown binding"),
            (lambda h, x, a: h[0].update(inputs=["unit/select:0"]), "earlier caller"),
            (lambda h, x, a: h[0].update(op="NotRegisteredHere"), "stateless"),
            (lambda h, x, a: h[0]["attributes"].update(other={"proto": "int", "const": 0}), "unknown attributes"),
            (lambda h, x, a: h[0]["attributes"].update(T={"proto": "int", "const": 0}), "invalid attribute"),
            (lambda h, x, a: h[0].update(attributes={}), "missing attribute"),
            (lambda h, x, a: h[1].update(name="unit/dims"), "duplicate caller"),
            (lambda h, x, a: h[0]["attributes"]["T"].update(const="int64"), "inputs must match"),
            (lambda h, x, a: h[1]["attributes"]["dtype"].update(const="int64"), "differs from dtype"),
            (lambda h, x, a: h[2]["attributes"]["value"]["const"].update(values=[]), "length"),
            (lambda h, x, a: h[1]["attributes"]["value"]["const"].update(values=[2**31]), "integers"),
            (lambda h, x, a: h[1]["attributes"]["value"]["const"].update(shape=[True]), "shape"),
            (lambda h, x, a: h[1]["attributes"]["value"]["const"].update(dtype="string"), "int32"),
            (lambda h, x, a: x[0].update(tensor="unit/select:1"), "unsupported helper output"),
            (lambda h, x, a: x[0].update(position=4), "out of range"),
            (lambda h, x, a: x.append(x[0]), "unique"),
            (lambda h, x, a: x.clear(), "feeds no extra input"),
            (lambda h, x, a: a.update(suffix_overrides=[]), "requires an object"),
            (lambda h, x, a: a.update(suffix_overrides={"x:0": "+"}), "unknown suffix"),
            (lambda h, x, a: a.update(source="call_input_names", suffix_overrides={}), "suffix"),
        ]
        for mutate, msg in cases:
            with self.subTest(msg=msg), self.assertRaisesRegex(CommunicationContractError, msg):
                self.desc = description()
                call = self.desc["call_op"]
                mutate(call["nodes"], call["extra_inputs"],
                       self.desc["entry"]["nodes"][-1]["attributes"]["Fields"])
                self.connect()

    def test_collision_with_source(self):
        call = self.desc["call_op"]
        call["nodes"][-1]["name"] = "cpu/post"
        call["extra_inputs"][0]["tensor"] = "cpu/post:0"
        with self.assertRaisesRegex(CommunicationTransformError, "collides"):
            self.connect()

    def test_changed_nodes_are_detected(self):
        result = self.connect()
        key = result.model("cpu").call_nodes[0]
        for target, mutate, code, subject in [
            ("cpu", lambda n: n["unit/lo"].attr["value"].tensor.ClearField("int_val"),
             "communication_caller_graph", "unit/lo"),
            ("cpu", lambda n: n["unit/select"].input.reverse(),
             "communication_caller_graph", "unit/select"),
            ("cpu", lambda n: n[key].input.reverse(),
             "communication_call_node_mismatch", self.plan.calls[0].id),
            ("gpu", lambda n: n["unit/read"].attr["Fields"].list.s.reverse(),
             "communication_callee_graph", "unit/read"),
        ]:
            with self.subTest(subject=subject):
                altered = replace(result, models=tuple(
                    edited(m, lambda n, meta: mutate(n)) if m.target == target else m
                    for m in result.models
                ))
                self.assertTrue(any(e.code == code and e.subject == subject and "differ" in e.message
                                    for e in self.check(altered)))
