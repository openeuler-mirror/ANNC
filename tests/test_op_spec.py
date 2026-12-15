"""Operator description: vocabulary, model, value resolution and the AttrValue codec.

Every name and value in this module is synthetic; none of them mirrors a
deployed operator.
"""

from __future__ import annotations

import json
import re
import unittest
from dataclasses import replace
from types import SimpleNamespace

from tensorflow.core.framework import node_def_pb2

from annc_partition.common.errors import CommunicationContractError
from annc_partition.communication.target.op_spec import (
    BOOL,
    INT,
    LIST_SHAPE,
    LIST_STRING,
    LIST_TYPE,
    PROTOS,
    SCHEMA_VERSION,
    SPEC_KIND,
    STRING,
    TYPE,
    AttributeSpec,
    CallOpSpec,
    CommunicationOpSpec,
    EntryNodeSpec,
    EntrySpec,
    IoFileSpec,
    append_suffix,
    attribute_value,
    boundary_value,
    call_node_name,
    decode_standard_json,
    derived_value,
    is_node_name,
    option_values_from,
    read_attr,
    render_template,
    resolve_options,
    set_attr,
)

#: Attribute names of the synthetic call node, by the role they carry.
DTYPES, TENSORS, ROUTE, OPTION = "InTypes", "Fields", "RouteKey", "Size"
INPUTS = (("float32", "a:0", None), ("int32", "b:1", (-1, 4)))
OUTPUTS = (("float32", "c:0", None),)


def _described():
    """The call-node attributes of the synthetic description, one per way to get a value."""
    return (
        AttributeSpec(DTYPES, LIST_TYPE, source="input_dtypes"),
        AttributeSpec("OutTypes", LIST_TYPE, source="output_dtypes"),
        AttributeSpec(TENSORS, LIST_STRING, source="input_tensors", suffix="@1"),
        AttributeSpec("Shapes", LIST_SHAPE, source="input_shapes"),
        AttributeSpec(ROUTE, STRING, template="{callee}_unit"),
        AttributeSpec("SourceKey", STRING, template="{caller}"),
        AttributeSpec(OPTION, INT, source="option"),
        AttributeSpec("Mode", STRING, const="unit"),
    )


def _spec(*attributes):
    """A description built in memory around the given call-node attributes."""
    head = EntryNodeSpec(
        name="entry/request", op="Placeholder", device=None, inputs=(),
        outputs_per_input=False, attributes=(),
    )
    fanout = EntryNodeSpec(
        name="entry/unpack", op="ExampleMergeOp", device=None,
        inputs=("entry/request",), outputs_per_input=True, attributes=(),
    )
    return CommunicationOpSpec(
        kind=SPEC_KIND,
        call_op=CallOpSpec(
            op_type="UnitCallOp", node_name_prefix="unit/call/", attributes=attributes
        ),
        entry=EntrySpec(nodes=(head, fanout)),
        io_file=IoFileSpec(filename="io.json", document="{}"),
    )


def _by_name(spec, name):
    return next(item for item in spec.call_op.attributes if item.name == name)


def _call(inputs=(), outputs=(), caller="cpu", callee="gpu"):
    def tensor(item):
        return SimpleNamespace(dtype=item[0], tensor=item[1], shape=item[2])

    return SimpleNamespace(
        caller=caller,
        callee=callee,
        inputs=tuple(map(tensor, inputs)),
        outputs=tuple(map(tensor, outputs)),
    )


class OpSpecCodecTests(unittest.TestCase):
    """A value goes into a NodeDef attribute and comes back unchanged."""

    def _node(self):
        return node_def_pb2.NodeDef()

    def test_set_and_read_round_trip_per_proto(self):
        node = self._node()
        samples = {
            TYPE: "int64",
            INT: 8,
            BOOL: True,
            STRING: "unit-a",
            LIST_TYPE: ("float32", "int32", "string", "bfloat16"),
            LIST_STRING: ("x:0", "y:1"),
            LIST_SHAPE: (None, (None, 4), (), (2, 3)),
        }
        self.assertEqual(set(samples), set(PROTOS))
        for index, (proto, value) in enumerate(samples.items()):
            with self.subTest(proto=proto):
                set_attr(node.attr[f"a{index}"], proto, value)
                self.assertEqual(read_attr(node.attr[f"a{index}"], proto, label="a"), value)
        self.assertEqual(
            (node.attr["a0"].type, node.attr["a1"].i, node.attr["a2"].b, node.attr["a3"].s),
            (9, 8, True, b"unit-a"),
        )
        set_attr(node.attr["off"], BOOL, False)
        self.assertIs(read_attr(node.attr["off"], BOOL, label="off"), False)

    def test_empty_lists_keep_their_field_and_wrong_fields_are_reported(self):
        for proto in (LIST_TYPE, LIST_STRING, LIST_SHAPE):
            node = self._node()
            set_attr(node.attr["empty"], proto, ())
            self.assertEqual(node.attr["empty"].WhichOneof("value"), "list")
            self.assertEqual(read_attr(node.attr["empty"], proto, label="empty"), ())
        node = self._node()
        set_attr(node.attr["empty"], LIST_TYPE, ())
        with self.assertRaisesRegex(
            CommunicationContractError,
            "occupies AttrValue field 'list'; the description declares 's'",
        ):
            read_attr(node.attr["empty"], STRING, label="empty")
        with self.assertRaisesRegex(
            CommunicationContractError, "unsupported attribute proto 'bytes'"
        ):
            set_attr(node.attr["x"], "bytes", 1)

    def test_an_attribute_without_a_value_is_reported_by_its_label(self):
        node = self._node()
        with self.assertRaisesRegex(
            CommunicationContractError,
            "unit/attr occupies AttrValue field None; the description declares 'i'",
        ):
            read_attr(node.attr["unit/attr"], INT, label="unit/attr")

    def test_suffix_follows_the_tensor_port(self):
        self.assertEqual(append_suffix("feat", ":0"), "feat:0")
        self.assertEqual(append_suffix("feat:1", ":0"), "feat:1:0")
        self.assertEqual(append_suffix("feat:1", "@1"), "feat:1@1")
        self.assertEqual(append_suffix("feat", "#"), "feat#")

    def test_node_names_follow_tensorflow(self):
        for name in ("a", "a/b", ".a", "a-b_c.d/e", "x/", "a//b", "annc/call-1/x_y"):
            self.assertTrue(is_node_name(name), name)
        for name in ("", "_a", "-a", "a b", "a:b", "^a", "/a", "a\nb", "\u00e4"):
            self.assertFalse(is_node_name(name), name)
        self.assertFalse(is_node_name(3))

    def test_a_call_node_is_named_by_its_prefix_and_call_id(self):
        self.assertEqual(call_node_name("unit/call/", "c-1"), "unit/call/c-1")
        self.assertTrue(is_node_name(call_node_name("unit/call/", "c-1")))

    def test_placeholders_are_replaced_and_nothing_else_is_special(self):
        for written, rendered in (
            ("{caller}/{callee}", "cpu/gpu"),
            ("{callee}{callee}", "gpugpu"),
            ("unit/{callee}", "unit/gpu"),
            ("x{caller}y{callee}z", "xcpuygpuz"),
            ("{caller}%d_s", "cpu%d_s"),
        ):
            with self.subTest(template=written):
                self.assertEqual(
                    render_template(written, caller="cpu", callee="gpu"), rendered
                )


class OpSpecJsonTests(unittest.TestCase):
    """Only standard JSON is accepted."""

    def _refused(self, raw, message):
        with self.subTest(message=message), self.assertRaisesRegex(
            CommunicationContractError, re.escape(message)
        ):
            decode_standard_json(raw, "unit.json")

    def test_a_standard_document_decodes_as_written(self):
        document = {
            "schema_version": 4,
            "names": ["a", "b"],
            "nested": {"ratio": 1.5, "none": None, "flag": False},
        }
        raw = json.dumps(document).encode("utf-8")
        self.assertEqual(decode_standard_json(raw, "unit.json"), document)

    def test_a_repeated_key_is_refused_at_every_level(self):
        self._refused(
            b'{"a": 1, "a": 2}', "unit.json is not valid JSON (duplicate object key 'a')"
        )
        self._refused(
            b'{"outer": {"a": [{"x": 1, "x": 2}]}}', "duplicate object key 'x'"
        )

    def test_non_standard_numbers_are_refused(self):
        for literal in ("NaN", "Infinity", "-Infinity"):
            self._refused(
                f'{{"ratio": {literal}}}'.encode("utf-8"),
                f"{literal} is not standard JSON",
            )

    def test_malformed_text_is_refused(self):
        self._refused(b"{bad", "unit.json is not valid JSON")
        self._refused(b"\xff\xfe", "unit.json is not valid JSON")
        self._refused(b"\xef\xbb\xbf{}", "unit.json is not valid JSON")


class OpSpecModelTests(unittest.TestCase):
    """The description is an immutable value whose identity is its content."""

    def test_to_json_dict_is_keyed_by_attribute_name(self):
        payload = _spec(*_described()).to_json_dict()
        self.assertEqual(
            set(payload), {"schema_version", "kind", "call_op", "entry", "io_file"}
        )
        self.assertEqual((payload["schema_version"], payload["kind"]), (SCHEMA_VERSION, SPEC_KIND))
        attributes = payload["call_op"]["attributes"]
        self.assertEqual(
            attributes[TENSORS],
            {"proto": LIST_STRING, "source": "input_tensors", "suffix": "@1"},
        )
        self.assertEqual(attributes["Mode"], {"proto": STRING, "const": "unit"})
        self.assertEqual(attributes[ROUTE], {"proto": STRING, "template": "{callee}_unit"})
        self.assertEqual(
            [node["name"] for node in payload["entry"]["nodes"]],
            ["entry/request", "entry/unpack"],
        )
        self.assertEqual(payload["io_file"], {"filename": "io.json", "document": {}})

    def test_a_literal_keeps_its_presence_and_lists_become_json(self):
        spec = _spec(
            AttributeSpec("Rank", LIST_SHAPE, const=(None, (2,))),
            AttributeSpec("Names", LIST_STRING, const=()),
            AttributeSpec("Unit", STRING, const=""),
        )
        attributes = spec.to_json_dict()["call_op"]["attributes"]
        self.assertEqual(attributes["Rank"], {"proto": LIST_SHAPE, "const": [None, [2]]})
        self.assertEqual(attributes["Names"], {"proto": LIST_STRING, "const": []})
        self.assertEqual(attributes["Unit"], {"proto": STRING, "const": ""})

    def test_entry_chain_roles_and_optional_fields(self):
        spec = _spec()
        self.assertIs(spec.entry.head, spec.entry.nodes[0])
        self.assertIs(spec.entry.fanout, spec.entry.nodes[1])
        head, fanout = spec.to_json_dict()["entry"]["nodes"]
        self.assertEqual(head, {"name": "entry/request", "op": "Placeholder", "attributes": {}})
        self.assertEqual(
            fanout,
            {
                "name": "entry/unpack",
                "op": "ExampleMergeOp",
                "inputs": ["entry/request"],
                "outputs": {"per": "input"},
                "attributes": {},
            },
        )
        placed = EntryNodeSpec(
            name="entry/bundle",
            op="Pack",
            device="/job:unit/device:CPU:0",
            inputs=("entry/request",),
            outputs_per_input=False,
            attributes=(AttributeSpec("N", INT, const=1),),
        )
        self.assertEqual(
            placed.to_json_dict(),
            {
                "name": "entry/bundle",
                "op": "Pack",
                "device": "/job:unit/device:CPU:0",
                "inputs": ["entry/request"],
                "attributes": {"N": {"proto": INT, "const": 1}},
            },
        )
        self.assertEqual(
            IoFileSpec(filename="io.json", document='{"format": 1}').to_json_dict(),
            {"filename": "io.json", "document": {"format": 1}},
        )

    def test_sha256_is_the_identity_of_the_content_not_the_path(self):
        first = _spec(*_described())
        self.assertEqual(first.sha256, replace(first, path="elsewhere.json").sha256)
        self.assertEqual(first.sha256, _spec(*_described()).sha256)
        relabelled = tuple(
            replace(item, const="other") if item.is_literal else item for item in _described()
        )
        self.assertNotEqual(first.sha256, _spec(*relabelled).sha256)


class OpSpecValueTests(unittest.TestCase):
    """Each described attribute takes its value from the call it is written for."""

    def setUp(self):
        self.spec = _spec(*_described())
        self.size = _by_name(self.spec, OPTION)

    def _without_option(self):
        """The description with every option-sourced call attribute removed."""
        kept = tuple(item for item in self.spec.call_op.attributes if item.source != "option")
        return replace(self.spec, call_op=replace(self.spec.call_op, attributes=kept))

    def test_each_attribute_derives_its_value_from_the_call(self):
        call = _call(INPUTS, OUTPUTS)
        from_boundary = {
            "input_dtypes": ("float32", "int32"),
            "output_dtypes": ("float32",),
            "input_tensors": ("a:0", "b:1"),
            "input_shapes": (None, (-1, 4)),
        }
        for item in self.spec.call_op.attributes:
            with self.subTest(attribute=item.name):
                value = attribute_value(call, item, 8)
                if item.is_literal:
                    self.assertEqual(value, item.const)
                elif item.template is not None:
                    wanted = item.template.replace("{caller}", "cpu").replace("{callee}", "gpu")
                    self.assertEqual(value, wanted)
                elif item.source == "option":
                    self.assertEqual(value, 8)
                else:
                    wanted = from_boundary[item.source]
                    if item.suffix:
                        wanted = tuple(append_suffix(tensor, item.suffix) for tensor in wanted)
                    self.assertEqual(value, wanted)

    def test_the_option_value_must_be_a_64_bit_integer(self):
        for bad in (None, True, "8", 8.0, 2**63, -2**63 - 1):
            with self.subTest(value=bad), self.assertRaisesRegex(
                CommunicationContractError,
                f"option {self.size.name!r} for target 'gpu' must be supplied "
                "as a 64-bit integer",
            ):
                attribute_value(_call(), self.size, bad)
        self.assertEqual(attribute_value(_call(), self.size, -2**63), -2**63)

    def test_boundary_values(self):
        call = _call(INPUTS, OUTPUTS)
        self.assertEqual(boundary_value(call, "input_tensors"), ("a:0", "b:1"))
        self.assertEqual(derived_value(call, "input_tensors", "@1"), ("a:0@1", "b:1@1"))
        self.assertEqual(derived_value(call, "input_tensors", None), ("a:0", "b:1"))
        with self.assertRaisesRegex(
            CommunicationContractError, "unsupported boundary source 'mood'"
        ):
            boundary_value(call, "mood")

    def test_resolve_options_returns_exactly_what_is_declared(self):
        name = self.size.name
        call = _call()
        self.assertEqual(resolve_options(self.spec, call, {"gpu": {name: 8}}), {name: 8})
        for supplied, message in (
            (None, "must be supplied as a 64-bit integer"),
            ({"gpu": {name: True}}, "must be supplied as a 64-bit integer"),
            ({"gpu": {name: 2**63}}, "must be supplied as a 64-bit integer"),
            (
                {"gpu": {name: 8, "extra": 1}},
                "options for target 'gpu' contain attributes the description does not "
                "source from options: extra",
            ),
            ({"gpu": {name: 8}, "other": {name: 1}}, "options contain undeclared targets: other"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(
                CommunicationContractError, message
            ):
                resolve_options(self.spec, call, supplied)
        without = self._without_option()
        self.assertEqual(resolve_options(without, call, None), {})
        self.assertEqual(resolve_options(without, call, {"gpu": {}}), {})

    def test_one_integer_per_target_becomes_the_options(self):
        name = self.size.name
        calls = (SimpleNamespace(callee="gpu"), SimpleNamespace(callee="gpu"))
        self.assertEqual(option_values_from(self.spec, calls, {"gpu": 8}), {"gpu": {name: 8}})
        with self.assertRaisesRegex(
            CommunicationContractError, "target 'gpu' has no caller-supplied integer"
        ):
            option_values_from(self.spec, calls, {})
        self.assertEqual(option_values_from(self._without_option(), calls, {}), {"gpu": {}})


if __name__ == "__main__":
    unittest.main()
