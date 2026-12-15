"""Operator description: the vocabulary a description is written in.

Every name and value in this module is synthetic; none of them mirrors a
deployed operator.
"""

from __future__ import annotations

import json
import re
import unittest

from tensorflow.core.framework import node_def_pb2

from annc_partition.common.errors import CommunicationContractError
from annc_partition.communication.target.op_spec import (
    BOOL,
    INT,
    LIST_SHAPE,
    LIST_STRING,
    LIST_TYPE,
    PROTOS,
    STRING,
    TYPE,
    append_suffix,
    call_node_name,
    decode_standard_json,
    is_node_name,
    read_attr,
    render_template,
    set_attr,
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


if __name__ == "__main__":
    unittest.main()
