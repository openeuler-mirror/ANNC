"""Operator description: strict loading, value resolution, the I/O file and the AttrValue codec.

Every name and value here is synthetic. What the description is expected to
hold is read back from its JSON fixture, and rejection cases mutate that
fixture. Reading a description checks dtype names with TensorFlow, so only the
strict JSON cases run where TensorFlow is not installed.
"""

from __future__ import annotations

import copy
import json
import re
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from annc_partition.common.errors import CommunicationContractError, stable_json_bytes
from annc_partition.communication.target.op_spec import (
    BOOL,
    CALL_OP_SPEC_DIRNAME,
    CALL_OP_SPEC_FILENAME,
    INT,
    INT64_MAX,
    LIST_SHAPE,
    LIST_STRING,
    LIST_TYPE,
    PROTOS,
    SCHEMA_VERSION,
    SOURCES,
    SPEC_KIND,
    STRING,
    TYPE,
    TENSOR,
    TensorLiteral,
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
    io_file_bytes,
    io_file_document,
    is_node_name,
    option_values_from,
    read_attr,
    render_template,
    resolve_options,
    set_attr,
)
from tests.op_spec_fixture import (
    SYNTHETIC_TARGET,
    load_call_op_spec,
    write_call_op_spec,
)

try:
    import tensorflow  # noqa: F401

    HAS_TF = True
except ImportError:
    HAS_TF = False

if HAS_TF:
    from tensorflow.core.framework import node_def_pb2

#: Attribute names of the synthetic call node, by the role they carry.
DTYPES, TENSORS, ROUTE, OPTION = "InTypes", "Fields", "RouteKey", "Size"
INPUTS = (("float32", "a:0", None), ("int32", "b:1", (-1, 4)))
OUTPUTS = (("float32", "c:0", None),)
SYNTHETIC = json.loads(SYNTHETIC_TARGET.read_text(encoding="utf-8"))
CALL = "call_op"
HEAD, PACK, FANOUT = SYNTHETIC["entry"]["nodes"]


def _spec(*attributes):
    """The synthetic description loaded from its fixture, its call node replaced when given."""
    spec = replace(load_call_op_spec(), path=None)
    if not attributes:
        return spec
    return replace(spec, call_op=replace(spec.call_op, attributes=attributes))


def _attribute(node, name):
    return next(item for item in node.attributes if item.name == name)


def _by_name(spec, name):
    return _attribute(spec.call_op, name)


def _synthetic(mutator):
    """The synthetic description with ``mutator`` applied to a fresh copy."""
    payload = copy.deepcopy(SYNTHETIC)
    mutator(payload)
    return payload


def _call_op(mutator=lambda payload: None):
    """The synthetic call node, mutated, read back strictly."""
    return CallOpSpec.from_payload(_synthetic(mutator)[CALL], CALL)


def _call(inputs=(), outputs=(), caller="cpu", callee="gpu"):
    def tensor(item):
        return SimpleNamespace(dtype=item[0], tensor=item[1], shape=item[2])

    return SimpleNamespace(
        caller=caller,
        callee=callee,
        inputs=tuple(map(tensor, inputs)),
        outputs=tuple(map(tensor, outputs)),
    )


@unittest.skipUnless(HAS_TF, "TensorFlow is not installed")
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
            TENSOR: TensorLiteral("int32", (2,), (0, 1)),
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
            "schema_version": 5,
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

    def test_nesting_beyond_the_decoder_limit_is_refused(self):
        self._refused(b"[" * 100000 + b"]" * 100000, "unit.json is not valid JSON")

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


IO_DOCUMENT = SYNTHETIC["io_file"]["document"]


def _io(mutator, filename=SYNTHETIC["io_file"]["filename"]):
    """The synthetic description with its I/O file section replaced."""

    def edit(payload):
        section = copy.deepcopy(SYNTHETIC["io_file"])
        mutator(section)
        section["filename"] = filename
        payload["io_file"] = section

    return _synthetic(edit)


@unittest.skipUnless(HAS_TF, "TensorFlow is not installed")
class IoFileSpecTests(unittest.TestCase):
    """The file written next to each exported model is described, not spelled."""

    def _rejected(self, mutator, message, filename=SYNTHETIC["io_file"]["filename"]):
        with self.subTest(message=message), self.assertRaisesRegex(
            CommunicationContractError, re.escape(message)
        ):
            CommunicationOpSpec.from_payload(_io(mutator, filename))

    def test_the_synthetic_file_is_described_as_written(self):
        io_file = load_call_op_spec(SYNTHETIC_TARGET).io_file
        self.assertEqual(io_file.to_json_dict(), SYNTHETIC["io_file"])
        # The template lists plain names and carries a constant.
        self.assertNotIn("each", json.dumps(IO_DOCUMENT))
        self.assertEqual(IO_DOCUMENT["format"], 1)

    def test_section_holds_exactly_its_two_fields(self):
        self._rejected(
            lambda s: s.pop("document"),
            "io_file must hold exactly the fields filename, document: "
            "missing ['document'], unexpected []",
        )
        self._rejected(lambda s: s.__setitem__("note", 1), "unexpected ['note']")
        self._rejected(
            lambda s: s.__setitem__("document", []), "io_file.document must be a JSON object"
        )

    def test_filename_is_one_plain_path_component(self):
        for name in ("", ".", "..", ".hidden", "dir/io.json", "../escape.json", "a b.json", "x/y"):
            self._rejected(
                lambda s: None,
                f"io_file.filename {name!r} is not a plain file name",
                filename=name,
            )

    def test_slots(self):
        where = "io_file.document"
        feed = lambda s: s["document"]["feed"]
        tags = lambda s: s["document"]["model_tags"]
        one_of = "must be one of ['tags', 'inputs', 'outputs']"
        self._rejected(
            lambda s: feed(s).__setitem__("$", "input"), f"{where}.feed.$ {one_of}, got 'input'"
        )
        self._rejected(
            lambda s: feed(s).__setitem__("$", "tensor"),
            f"{where}.feed.$ {one_of}, got 'tensor'",
        )
        self._rejected(
            lambda s: feed(s).__setitem__("each", {"name": "fixed"}),
            f'{where}.feed.each must read the tensor with {{"$": "tensor"}}',
        )
        self._rejected(
            lambda s: feed(s).__setitem__("each", {"name": {"$": "tags"}}),
            f"{where}.feed.each.name is inside an 'each' template, where only "
            f'{{"$": "tensor"}} may appear, got \'tags\'',
        )
        self._rejected(
            lambda s: feed(s).__setitem__("each", {"$": "tensor", "x": 1}),
            f"{where}.feed.each must hold exactly the fields $: missing [], unexpected ['x']",
        )
        self._rejected(
            lambda s: tags(s).__setitem__("each", {}),
            f"{where}.model_tags must hold exactly the fields $: missing [], unexpected ['each']",
        )
        # The inputs and the outputs of the model must both be described.
        self._rejected(
            lambda s: s["document"].pop("feed"),
            f'{where} must describe the inputs of the model with {{"$": "inputs"}}',
        )
        self._rejected(
            lambda s: s["document"].pop("fetch"),
            f'{where} must describe the outputs of the model with {{"$": "outputs"}}',
        )
        # A tensor slot outside an each template names no model fact.
        self._rejected(
            lambda s: s["document"].__setitem__("solo", {"$": "tensor"}), one_of
        )

    def test_everything_else_in_the_template_is_literal_json(self):
        where = "io_file.document"
        self._rejected(
            lambda s: s["document"].__setitem__("tuple", ("a",)),
            f"{where}.tuple must be standard JSON",
        )
        self._rejected(
            lambda s: s["document"].__setitem__("nan", float("nan")),
            f"{where}.nan must be standard JSON",
        )
        # Decoded JSON only has string keys; a payload built in memory is held to the same rule.
        self._rejected(
            lambda s: s["document"].__setitem__(1, "x"),
            f"{where} must be JSON: object keys must be strings",
        )
        literal = {"none": None, "yes": True, "count": 3, "ratio": 1.5, "text": "x", "list": [1, "a"]}
        accepted = CommunicationOpSpec.from_payload(
            _io(lambda s: s["document"].__setitem__("literal", literal))
        ).io_file
        self.assertEqual(accepted.template["literal"], literal)

    def test_a_repeated_key_inside_the_template_is_refused(self):
        text = SYNTHETIC_TARGET.read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "repeated.json"
            path.write_text(
                text.replace(
                    '"feed": {"$": "inputs"}', '"feed": {"$": "inputs"}, "feed": {"$": "inputs"}'
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(
                CommunicationContractError,
                r"repeated.json: operator description is not valid JSON \(duplicate object key 'feed'\)",
            ):
                CommunicationOpSpec.load(path)


@unittest.skipUnless(HAS_TF, "TensorFlow is not installed")
class OpSpecLoadTests(unittest.TestCase):
    """A whole description reads back as written, whichever way it came in."""

    def test_the_synthetic_fixture_loads_with_its_content_and_path(self):
        spec = load_call_op_spec(SYNTHETIC_TARGET)
        self.assertEqual((spec.path, spec.kind), (str(SYNTHETIC_TARGET), SYNTHETIC["kind"]))
        self.assertEqual(spec.to_json_dict(), SYNTHETIC)
        again = CommunicationOpSpec.from_payload(spec.to_json_dict())
        self.assertEqual(again, replace(spec, path=None))
        self.assertEqual(again.sha256, spec.sha256)

    def test_synthetic_fixture_exercises_core_vocabulary(self):
        spec = load_call_op_spec(SYNTHETIC_TARGET)
        additional = load_call_op_spec(SYNTHETIC_TARGET.with_name("derived-target.json"))
        attributes = []
        for description in (spec, additional):
            attributes.extend(description.call_op.attributes)
            for node in description.call_op.nodes + description.entry.nodes:
                attributes.extend(node.attributes)
        self.assertEqual({item.proto for item in attributes}, set(PROTOS))
        self.assertEqual({item.source for item in attributes} - {None}, set(SOURCES))
        ways = {
            "const" if item.is_literal else "template" if item.template else "source"
            for item in spec.call_op.attributes
        }
        self.assertEqual(ways, {"const", "source", "template"})
        # Both placeholders may be used, each by its own attribute.
        self.assertEqual(
            sorted(item.template for item in spec.call_op.attributes if item.template),
            ["{callee}_unit", "{caller}"],
        )

    def test_sha256_is_the_content_identity_not_the_path(self):
        first = load_call_op_spec(SYNTHETIC_TARGET)
        with tempfile.TemporaryDirectory() as directory:
            copied = Path(directory) / "elsewhere.json"
            copied.write_text(SYNTHETIC_TARGET.read_text(encoding="utf-8"), encoding="utf-8")
            second = CommunicationOpSpec.load(copied)
        self.assertEqual(first.sha256, second.sha256)
        renamed = CommunicationOpSpec.from_payload(
            _synthetic(lambda p: p[CALL].__setitem__("op_type", "OtherCallOp"))
        )
        self.assertNotEqual(first.sha256, renamed.sha256)

    def test_entry_chain_roles_and_normalised_literals(self):
        spec = load_call_op_spec(SYNTHETIC_TARGET)
        self.assertEqual(spec.entry.head.name, HEAD["name"])
        self.assertEqual(spec.entry.fanout.name, FANOUT["name"])
        self.assertFalse(spec.entry.head.outputs_per_input)
        self.assertTrue(spec.entry.fanout.outputs_per_input)
        # TensorFlow's own placeholder and pack attribute names; values are neutral.
        self.assertEqual(
            {item.name: item.const for item in spec.entry.head.attributes},
            {"dtype": "int64", "_output_shapes": (None,)},
        )
        self.assertEqual(
            {item.name: item.const for item in spec.entry.nodes[1].attributes},
            {"N": 1, "T": "int64", "_output_shapes": (None,)},
        )
        fanout = {item.name: item for item in spec.entry.fanout.attributes}
        for name, described in FANOUT["attributes"].items():
            with self.subTest(attribute=name):
                self.assertEqual(fanout[name].source, described.get("source"))
                self.assertEqual(fanout[name].template, described.get("template"))
                self.assertEqual(fanout[name].suffix, described.get("suffix"))
        self.assertIs(fanout["Strict"].const, True)
        self.assertTrue(fanout["Strict"].is_literal)


@unittest.skipUnless(HAS_TF, "TensorFlow is not installed")
class OpSpecStructureTests(unittest.TestCase):
    """The root and the entry chain hold exactly their declared fields."""

    def _rejected(self, mutator, message):
        with self.subTest(message=message), self.assertRaisesRegex(
            CommunicationContractError, re.escape(message)
        ):
            CommunicationOpSpec.from_payload(_synthetic(mutator))

    def test_root_rejects_missing_and_unknown_fields(self):
        self._rejected(lambda p: p.__setitem__("comment", "x"), "unexpected ['comment']")
        self._rejected(lambda p: p.pop("entry"), "missing ['entry']")
        self._rejected(lambda p: p.pop("io_file"), "missing ['io_file']")
        self._rejected(
            lambda p: p.pop("call_op"),
            "operator description must hold exactly the fields schema_version, kind, "
            "call_op, entry, io_file, input_aliases?, input_order?: missing ['call_op'], unexpected []",
        )
        with self.assertRaisesRegex(
            CommunicationContractError, "operator description must be a JSON object"
        ):
            CommunicationOpSpec.from_payload([])

    def test_version_and_kind_are_exact(self):
        for version in (SCHEMA_VERSION - 1, float(SCHEMA_VERSION), True, str(SCHEMA_VERSION)):
            with self.subTest(version=version), self.assertRaisesRegex(
                CommunicationContractError,
                f"operator description.schema_version must be {SCHEMA_VERSION}, got {version!r}",
            ):
                CommunicationOpSpec.from_payload(
                    _synthetic(lambda p, v=version: p.__setitem__("schema_version", v))
                )
        self._rejected(
            lambda p: p.__setitem__("kind", "other"),
            "operator description.kind must be 'target_call', got 'other'",
        )

    def test_entry_topology(self):
        nodes = lambda p: p["entry"]["nodes"]
        self._rejected(
            lambda p: p["entry"].__setitem__("nodes", []),
            "entry.nodes must be a non-empty list of nodes",
        )
        self._rejected(
            lambda p: p["entry"].__setitem__("note", 1),
            "entry must hold exactly the fields nodes: missing [], unexpected ['note']",
        )
        self._rejected(
            lambda p: nodes(p).__setitem__(1, "bad"), "entry.nodes[1] must be a JSON object"
        )
        self._rejected(
            lambda p: nodes(p)[1].__setitem__("extra", 1),
            "entry.nodes[1] must hold exactly the fields name, op, device?, inputs?, "
            "outputs?, attributes?: missing [], unexpected ['extra']",
        )
        self._rejected(
            lambda p: nodes(p)[1].__setitem__("inputs", [FANOUT["name"]]),
            f"entry.nodes[1].inputs references {FANOUT['name']!r}, which is not an "
            "earlier entry node",
        )
        self._rejected(
            lambda p: nodes(p)[1].__setitem__("inputs", [HEAD["name"] + ":x"]),
            f"entry.nodes[1].inputs port {HEAD['name'] + ':x'!r} is not a non-negative integer",
        )
        self._rejected(
            lambda p: nodes(p)[1].__setitem__("inputs", HEAD["name"]),
            "entry.nodes[1].inputs must be a list of node references",
        )
        self._rejected(
            lambda p: nodes(p)[1].__setitem__("inputs", []),
            "entry must have exactly one node without inputs; got 2",
        )
        self._rejected(
            lambda p: nodes(p)[1].__setitem__("outputs", {"per": "input"}),
            "entry must have exactly one node with outputs.per=input; got 2",
        )
        self._rejected(
            lambda p: nodes(p)[2].pop("outputs"),
            "entry must have exactly one node with outputs.per=input; got 0",
        )
        self._rejected(
            lambda p: nodes(p)[2].__setitem__("outputs", {"per": "output"}),
            "entry.nodes[2].outputs must be",
        )
        self._rejected(
            lambda p: nodes(p)[2].__setitem__("name", PACK["name"]),
            f"entry declares entry node {PACK['name']!r} more than once",
        )
        self._rejected(
            lambda p: nodes(p)[2].__setitem__("name", "bad:name"),
            "entry.nodes[2].name 'bad:name' is not a valid TensorFlow node name",
        )
        self._rejected(
            lambda p: nodes(p)[0].__setitem__("op", ""),
            "entry.nodes[0].op must be a non-empty string",
        )
        self._rejected(
            lambda p: nodes(p)[0].__setitem__("device", ""),
            "entry.nodes[0].device must be a non-empty string when present",
        )
        self._rejected(
            lambda p: nodes(p)[0].__setitem__("attributes", []),
            "entry.nodes[0].attributes must be a JSON object",
        )
        self._rejected(
            lambda p: nodes(p)[0]["attributes"].__setitem__("dtype", "int64"),
            "entry.nodes[0].attributes.dtype must be a JSON object",
        )
        self._rejected(
            lambda p: p["entry"].__setitem__(
                "nodes", [{"name": "solo", "op": "Placeholder", "outputs": {"per": "input"}}]
            ),
            "entry fan-out node 'solo' must read another entry node",
        )

        # A longer chain is fine with one head and one fan-out; ports may be named.
        def longer(p):
            p["entry"]["nodes"].insert(
                2, {"name": "entry/middle", "op": "Identity", "inputs": [HEAD["name"] + ":0"]}
            )
            p["entry"]["nodes"][3]["inputs"] = ["entry/middle"]

        spec = CommunicationOpSpec.from_payload(_synthetic(longer))
        self.assertEqual(
            [(node.name, node.inputs) for node in spec.entry.nodes][1:],
            [
                (PACK["name"], (HEAD["name"],)),
                ("entry/middle", (HEAD["name"] + ":0",)),
                (FANOUT["name"], ("entry/middle",)),
            ],
        )

    def test_entry_attributes(self):
        merge = lambda p: p["entry"]["nodes"][2]["attributes"]
        head = lambda p: p["entry"]["nodes"][0]["attributes"]
        one = "takes exactly one of const, source and template"
        self._rejected(
            lambda p: merge(p)["T"].pop("proto"),
            "entry.nodes[2].attributes.T must hold exactly the fields proto, const?, "
            "source?, template?, suffix?, suffix_overrides?: missing ['proto'], unexpected []",
        )
        # An entry-chain node may not take a run-time option.
        self._rejected(
            lambda p: merge(p)["T"].__setitem__("source", "option"),
            "entry.nodes[2].attributes.T.source 'option' applies to the call node only",
        )
        self._rejected(
            lambda p: merge(p)["T"].__setitem__("source", "mood"),
            "entry.nodes[2].attributes.T.source must be one of",
        )
        self._rejected(
            lambda p: merge(p)["T"].__setitem__("proto", INT),
            "entry.nodes[2].attributes.T.proto must be 'list(type)' for source "
            "'input_dtypes', got 'int'",
        )
        self._rejected(
            lambda p: merge(p)["T"].__setitem__("const", 1),
            f"entry.nodes[2].attributes.T {one}",
        )
        self._rejected(
            lambda p: merge(p)["T"].pop("source"), f"entry.nodes[2].attributes.T {one}"
        )
        self._rejected(
            lambda p: merge(p)["Fields"].__setitem__("suffix", ""),
            "entry.nodes[2].attributes.Fields.suffix must be a non-empty string",
        )
        self._rejected(
            lambda p: merge(p)["T"].__setitem__("suffix", ":0"),
            "entry.nodes[2].attributes.T.suffix requires input_tensors or entry_output_names",
        )
        # The attribute name is the object key; it cannot be repeated inside.
        self._rejected(
            lambda p: head(p)["dtype"].__setitem__("name", "x"),
            "entry.nodes[0].attributes.dtype must hold exactly the fields proto, const?, "
            "source?, template?, suffix?, suffix_overrides?: missing [], unexpected ['name']",
        )
        self._rejected(
            lambda p: head(p)["dtype"].pop("const"),
            f"entry.nodes[0].attributes.dtype {one}",
        )
        # A template is as good on an entry node as on the call node.
        spec = CommunicationOpSpec.from_payload(
            _synthetic(
                lambda p: head(p).__setitem__("lit", {"proto": STRING, "template": "{caller}"})
            )
        )
        self.assertEqual(spec.entry.head.attributes[-1].template, "{caller}")
        spec = CommunicationOpSpec.from_payload(
            _synthetic(lambda p: merge(p)["Fields"].pop("suffix"))
        )
        self.assertIsNone(spec.entry.fanout.attributes[0].suffix)


@unittest.skipUnless(HAS_TF, "TensorFlow is not installed")
class OpSpecFileTests(unittest.TestCase):
    """A description file is read strictly, and its path leads every diagnostic."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = Path(self._tmp.name) / "description.json"

    def _load(self, text):
        self.path.write_text(text, encoding="utf-8")
        return CommunicationOpSpec.load(self.path)

    def _refused(self, text, message):
        with self.subTest(message=message), self.assertRaisesRegex(
            CommunicationContractError, re.escape(message)
        ):
            self._load(text)

    def test_a_repeated_key_is_refused_at_every_level(self):
        text = SYNTHETIC_TARGET.read_text(encoding="utf-8")
        self._refused(
            text.replace(
                f'"schema_version": {SCHEMA_VERSION}',
                f'"schema_version": 2, "schema_version": {SCHEMA_VERSION}',
            ),
            f"{self.path}: operator description is not valid JSON "
            "(duplicate object key 'schema_version')",
        )
        self._refused(
            text.replace('"const": 1}', '"const": 1, "const": 2}'),
            "duplicate object key 'const'",
        )
        # Two attributes of one node cannot share a name.
        self._refused(
            text.replace(
                '"OutTypes": {',
                '"InTypes": {"proto": "list(type)", "source": "input_dtypes"}, "OutTypes": {',
            ),
            "duplicate object key 'InTypes'",
        )
        # Without the repeat the very same content loads.
        self.assertEqual(self._load(text).kind, SYNTHETIC["kind"])

    def test_non_standard_numbers_are_refused(self):
        text = SYNTHETIC_TARGET.read_text(encoding="utf-8")
        for literal in ("NaN", "Infinity", "-Infinity"):
            self._refused(
                text.replace('"const": 1}', f'"const": {literal}}}'),
                f"{literal} is not standard JSON",
            )

    def test_malformed_files_are_contract_errors(self):
        self._refused("{bad", "operator description is not valid JSON")
        self._refused(
            "\ufeff" + SYNTHETIC_TARGET.read_text(encoding="utf-8"), "not valid JSON"
        )
        self._refused(
            json.dumps({"schema_version": SCHEMA_VERSION}),
            "missing ['call_op', 'entry', 'io_file', 'kind']",
        )
        with self.assertRaisesRegex(
            CommunicationContractError, "cannot read the operator description"
        ):
            CommunicationOpSpec.load(self.path.with_name("missing.json"))
        with self.assertRaisesRegex(
            CommunicationContractError, "cannot read the operator description"
        ):
            CommunicationOpSpec.load(self._tmp.name)
        self.path.write_bytes(b"\xff\xfe")
        with self.assertRaisesRegex(CommunicationContractError, "not valid JSON"):
            CommunicationOpSpec.load(self.path)


@unittest.skipUnless(HAS_TF, "TensorFlow is not installed")
class OpSpecDiscoveryTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.directory = Path(self._tmp.name)
        self.model = self.directory / "saved_model.pb"
        self.model.write_bytes(b"not read by discover")

    def test_sidecar_next_to_the_model_is_discovered(self):
        path = write_call_op_spec(self.directory)
        self.assertEqual(path.parent.name, CALL_OP_SPEC_DIRNAME)
        self.assertEqual(path.name, CALL_OP_SPEC_FILENAME)
        self.assertEqual(CommunicationOpSpec.expected_path(self.model), path)
        spec = CommunicationOpSpec.discover(self.model)
        self.assertEqual(spec.path, str(path))
        self.assertEqual(spec.sha256, load_call_op_spec().sha256)

    def test_explicit_path_or_object_wins(self):
        write_call_op_spec(self.directory)
        explicit = self.directory / "explicit.json"
        explicit.write_text(SYNTHETIC_TARGET.read_text(encoding="utf-8"), encoding="utf-8")
        discovered = CommunicationOpSpec.discover(self.model, explicit)
        self.assertEqual(discovered.path, str(explicit))
        loaded = load_call_op_spec(SYNTHETIC_TARGET)
        self.assertIs(CommunicationOpSpec.discover(self.model, loaded), loaded)
        with self.assertRaisesRegex(
            CommunicationContractError,
            "override must be a CommunicationOpSpec or a path, got int",
        ):
            CommunicationOpSpec.discover(self.model, 42)

    def test_absent_description_is_none_and_require_names_the_path(self):
        self.assertIsNone(CommunicationOpSpec.discover(self.model))
        with self.assertRaisesRegex(
            CommunicationContractError,
            r"operator description is missing: expected .*callcontract/target.json "
            r"next to .*saved_model\.pb",
        ):
            CommunicationOpSpec.require(SimpleNamespace(path=str(self.model)))

    def test_require_returns_the_description_found_next_to_the_model(self):
        path = write_call_op_spec(self.directory)
        spec = CommunicationOpSpec.require(SimpleNamespace(path=str(self.model)))
        self.assertEqual((spec.path, spec.sha256), (str(path), load_call_op_spec().sha256))


@unittest.skipUnless(HAS_TF, "TensorFlow is not installed")
class OpSpecCallNodeTests(unittest.TestCase):
    """The call node holds exactly its fields, and each attribute one way to get a value."""

    def _rejected(self, mutator, message):
        with self.subTest(message=message), self.assertRaisesRegex(
            CommunicationContractError, re.escape(message)
        ):
            _call_op(mutator)

    def test_the_synthetic_call_node_reads_back_as_written(self):
        call = _call_op()
        described = SYNTHETIC[CALL]
        self.assertEqual(
            (call.op_type, call.node_name_prefix),
            (described["op_type"], described["node_name_prefix"]),
        )
        self.assertEqual(call.to_json_dict(), described)

    def test_names_and_attribute_map(self):
        call = lambda p: p[CALL]
        attrs = lambda p: p[CALL]["attributes"]
        self._rejected(
            lambda p: call(p).__setitem__("id_prefix", "x_"),
            "call_op must hold exactly the fields op_type, node_name_prefix, attributes, nodes?, extra_inputs?: "
            "missing [], unexpected ['id_prefix']",
        )
        self._rejected(lambda p: call(p).pop("op_type"), "missing ['op_type']")
        self._rejected(
            lambda p: call(p).__setitem__("op_type", ""),
            "call_op.op_type must be a non-empty string",
        )
        # The prefix has to be able to begin a TensorFlow node name.
        for prefix in ("", "-call/", "call:1", "call x", "_call/"):
            self._rejected(
                lambda p, v=prefix: call(p).__setitem__("node_name_prefix", v),
                f"call_op.node_name_prefix {prefix!r} is not a valid TensorFlow node name",
            )
        self._rejected(
            lambda p: call(p).__setitem__("attributes", []),
            "call_op.attributes must be a JSON object",
        )
        self._rejected(
            lambda p: attrs(p).__setitem__("lit", "bad"),
            "call_op.attributes.lit must be a JSON object",
        )
        self._rejected(
            lambda p: attrs(p).__setitem__("", {"proto": STRING, "const": "x"}),
            "call_op.attributes key must be a non-empty string",
        )
        # An operator without attributes is describable.
        bare = _call_op(lambda p: call(p).__setitem__("attributes", {}))
        self.assertEqual(bare.attributes, ())

    def test_attribute_takes_exactly_one_way_to_get_its_value(self):
        attrs = lambda p: p[CALL]["attributes"]
        where = lambda name: f"call_op.attributes.{name}"
        one = "takes exactly one of const, source and template"
        self._rejected(lambda p: attrs(p)[DTYPES].pop("source"), f"{where(DTYPES)} {one}")
        self._rejected(lambda p: attrs(p)["Mode"].pop("const"), f"{where('Mode')} {one}")
        self._rejected(lambda p: attrs(p)[ROUTE].pop("template"), f"{where(ROUTE)} {one}")
        self._rejected(
            lambda p: attrs(p)[DTYPES].__setitem__("const", 1), f"{where(DTYPES)} {one}"
        )
        self._rejected(
            lambda p: attrs(p)[DTYPES].__setitem__("default", 1),
            f"{where(DTYPES)} must hold exactly the fields proto, const?, source?, "
            "template?, suffix?, suffix_overrides?: missing [], unexpected ['default']",
        )
        self._rejected(
            lambda p: attrs(p)["Mode"].__setitem__("suffix", ":0"),
            f"{where('Mode')}.suffix requires input_tensors or entry_output_names",
        )
        self._rejected(
            lambda p: attrs(p)["Mode"].__setitem__("proto", "float"),
            f"{where('Mode')}.proto must be one of {list(PROTOS)}, got 'float'",
        )
        self._rejected(
            lambda p: attrs(p)["Mode"].__setitem__("const", 3),
            f"{where('Mode')}.const must be a string",
        )

    def test_sourced_attributes_follow_the_fixed_proto(self):
        attrs = lambda p: p[CALL]["attributes"]
        self._rejected(
            lambda p: attrs(p)[DTYPES].__setitem__("source", "mood"),
            f"call_op.attributes.{DTYPES}.source must be one of",
        )
        self._rejected(
            lambda p: attrs(p)[DTYPES].__setitem__("proto", INT),
            f"call_op.attributes.{DTYPES}.proto must be 'list(type)' for source "
            "'input_dtypes', got 'int'",
        )
        # Sources repeat: two integers may both come from options.
        call = _call_op(
            lambda p: attrs(p).__setitem__("Second", {"proto": INT, "source": "option"})
        )
        self.assertEqual(
            [item.name for item in call.attributes if item.source == "option"],
            [OPTION, "Second"],
        )

    def test_templates(self):
        attrs = lambda p: p[CALL]["attributes"]
        where = f"call_op.attributes.{ROUTE}"
        template = lambda p, value: attrs(p)[ROUTE].__setitem__("template", value)
        self._rejected(lambda p: template(p, ""), f"{where}.template must be a non-empty string")
        self._rejected(
            lambda p: template(p, "fixed"),
            f"{where}.template must reference {{caller}} or {{callee}}; a fixed value is a const",
        )
        # Every brace has to belong to one of the two placeholders.
        for written, got in (
            ("{host}_x", "'{host}'"),
            ("{callee", "'{'"),
            ("}}", "'}'"),
            ("{{callee}}", "'{}'"),
        ):
            self._rejected(
                lambda p, v=written: template(p, v),
                f"{where}.template may reference ['caller', 'callee'] only, got {got}",
            )
        self._rejected(
            lambda p: attrs(p).__setitem__(ROUTE, {"proto": INT, "template": "{callee}"}),
            f"{where}.proto must be 'string' for a template, got 'int'",
        )
        # Placeholders are replaced literally; nothing else in a template is special.
        for written, rendered in (
            ("{caller}/{callee}", "cpu/gpu"),
            ("{callee}{callee}", "gpugpu"),
            ("unit/{callee}", "unit/gpu"),
            ("x{caller}y{callee}z", "xcpuygpuz"),
            ("{caller}%d_s", "cpu%d_s"),
        ):
            with self.subTest(template=written):
                described = _attribute(_call_op(lambda p, v=written: template(p, v)), ROUTE)
                self.assertEqual(
                    render_template(described.template, caller="cpu", callee="gpu"),
                    rendered,
                )

    def test_suffix(self):
        attrs = lambda p: p[CALL]["attributes"]
        where = lambda name: f"call_op.attributes.{name}"
        self._rejected(
            lambda p: attrs(p)[DTYPES].__setitem__("suffix", ":0"),
            f"{where(DTYPES)}.suffix requires input_tensors or entry_output_names",
        )
        for value in ("", 0):
            self._rejected(
                lambda p, v=value: attrs(p)[TENSORS].__setitem__("suffix", v),
                f"{where(TENSORS)}.suffix must be a non-empty string",
            )
        without = _call_op(lambda p: attrs(p)[TENSORS].pop("suffix"))
        self.assertIsNone(_attribute(without, TENSORS).suffix)
        # A single character is a whole suffix.
        sharp = _call_op(lambda p: attrs(p)[TENSORS].__setitem__("suffix", "#"))
        self.assertEqual(_attribute(sharp, TENSORS).suffix, "#")

    def test_consts_are_typed_by_proto(self):
        attrs = lambda p: p[CALL]["attributes"]
        where = "call_op.attributes"
        dtype, number, shapes, label = (
            f"{where}.Dtype.const",
            f"{where}.N.const",
            f"{where}.Shapes.const",
            f"{where}.lit",
        )

        def literal(proto, value):
            return lambda p: attrs(p).__setitem__("lit", {"proto": proto, "const": value})

        self._rejected(
            lambda p: attrs(p).__setitem__("Dtype", {"proto": TYPE, "const": "floa"}),
            f"{dtype} 'floa' is not a TensorFlow dtype name",
        )
        self._rejected(
            lambda p: attrs(p).__setitem__("Dtype", {"proto": TYPE, "const": 9}),
            f"{dtype} must be a TensorFlow dtype name",
        )
        self._rejected(
            lambda p: attrs(p).__setitem__("Dtype", {"proto": TYPE, "const": "float_ref"}),
            f"{dtype} 'float_ref' is a reference dtype; name the value dtype",
        )
        for value in (True, "1", 1.0, None, 2**63, -2**63 - 1):
            self._rejected(
                lambda p, v=value: attrs(p).__setitem__("N", {"proto": INT, "const": v}),
                f"{number} must be a 64-bit integer",
            )
        for value in ([[1, "x"]], [[-1]], [[True]], [3], "unknown"):
            self._rejected(
                lambda p, v=value: attrs(p).__setitem__(
                    "Shapes", {"proto": LIST_SHAPE, "const": v}
                ),
                shapes,
            )
        self._rejected(
            lambda p: attrs(p).__setitem__("Shapes", {"proto": LIST_SHAPE, "const": None}),
            f"{shapes} must be a list",
        )
        self._rejected(literal(STRING, 1), f"{label}.const must be a string")
        self._rejected(literal(BOOL, 1), f"{label}.const must be a boolean")
        self._rejected(literal(BOOL, "true"), f"{label}.const must be a boolean")
        self._rejected(
            literal(LIST_TYPE, ["nope"]),
            f"{label}.const[0] 'nope' is not a TensorFlow dtype name",
        )
        self._rejected(literal(LIST_TYPE, "float32"), f"{label}.const must be a list")
        self._rejected(
            literal(LIST_STRING, ["ok", 1]), f"{label}.const must be a list of strings"
        )
        self._rejected(
            literal(LIST_SHAPE, [3]),
            f"{label}.const[0] must be null or a list of non-negative integers",
        )
        self._rejected(
            literal("float", 1.5),
            f"{label}.proto must be one of {list(PROTOS)}, got 'float'",
        )
        # Dtypes read back by their canonical name; empty literals are values too.
        accepted = [
            ((TYPE, "float32"), "float32"),
            ((LIST_TYPE, ["float32", "string"]), ("float32", "string")),
            ((STRING, ""), ""),
            ((BOOL, False), False),
            ((INT, -2**63), -2**63),
            ((INT, INT64_MAX), INT64_MAX),
            ((LIST_STRING, []), ()),
            ((LIST_TYPE, []), ()),
            ((LIST_SHAPE, []), ()),
            ((LIST_SHAPE, [None, []]), (None, ())),
        ]
        for (proto, value), normalised in accepted:
            with self.subTest(proto=proto, value=value):
                described = _attribute(_call_op(literal(proto, value)), "lit")
                self.assertEqual(described.const, normalised)


@unittest.skipUnless(HAS_TF, "TensorFlow is not installed")
class OpSpecModelTests(unittest.TestCase):
    """The description is an immutable value whose identity is its content."""

    def test_to_json_dict_is_keyed_by_attribute_name(self):
        payload = _spec().to_json_dict()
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
            [HEAD["name"], PACK["name"], FANOUT["name"]],
        )
        self.assertEqual(payload["io_file"], SYNTHETIC["io_file"])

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
        self.assertIs(spec.entry.fanout, spec.entry.nodes[-1])
        # A node reads back as written; device, inputs and outputs appear only where described.
        self.assertEqual(spec.to_json_dict()["entry"], SYNTHETIC["entry"])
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
        first = _spec()
        self.assertEqual(first.sha256, replace(first, path="elsewhere.json").sha256)
        relabelled = tuple(
            replace(item, const="other") if item.is_literal else item
            for item in first.call_op.attributes
        )
        self.assertNotEqual(first.sha256, _spec(*relabelled).sha256)


@unittest.skipUnless(HAS_TF, "TensorFlow is not installed")
class OpSpecValueTests(unittest.TestCase):
    """Each described attribute takes its value from the call it is written for."""

    def setUp(self):
        self.spec = _spec()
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


@unittest.skipUnless(HAS_TF, "TensorFlow is not installed")
class IoFileRenderingTests(unittest.TestCase):
    """The I/O file of a model is its description's template with the slots filled."""

    FACTS = {"tags": ("serve",), "inputs": ("a:0", "b:1"), "outputs": ("c:0",)}

    def test_the_template_decides_the_bytes(self):
        io_file = load_call_op_spec(SYNTHETIC_TARGET).io_file
        document = io_file_document(io_file, **self.FACTS)
        self.assertEqual(
            document,
            {"format": 1, "model_tags": ["serve"], "feed": ["a:0", "b:1"], "fetch": ["c:0"]},
        )
        self.assertEqual(io_file_bytes(io_file, **self.FACTS), stable_json_bytes(document))
        # An empty list is an empty list, and the order of the tensors is kept.
        self.assertEqual(
            io_file_document(io_file, tags=(), inputs=("b:1", "a:0"), outputs=()),
            {"format": 1, "model_tags": [], "feed": ["b:1", "a:0"], "fetch": []},
        )

    def test_finerank_fields_apply_only_to_exact_caller_stream_outputs(self):
        def stream(section):
            section["document"] = {"tensor_stream": [{
                "inputs": {"$": "inputs"},
                "outputs": {"$": "outputs", "each": {"name": {"$": "tensor"}}},
            }]}

        spec = CommunicationOpSpec.from_payload(_io(stream, "tensor_stream.conf")).io_file
        score = "model_2/main_2/finerank_out"
        plain = io_file_document(spec, **self.FACTS)
        for source in ("other/finerank_out:0", score + ":1"):
            self.assertEqual(io_file_document(spec, **self.FACTS, caller_outputs=(source,)), plain)
        other = CommunicationOpSpec.from_payload(_io(stream, "other.json")).io_file
        self.assertEqual(io_file_document(other, **self.FACTS, caller_outputs=(score,)), plain)
        caller = io_file_document(spec, **self.FACTS, caller_outputs=(score,))
        self.assertEqual(caller["tensor_stream"][0]["outputs"], [{"name": "c:0", "rank_stage": 4}])

    def test_each_wraps_every_tensor_and_may_repeat_a_slot(self):
        def wrapped(section):
            section["document"]["feed"] = {
                "$": "inputs",
                "each": [{"n": {"$": "tensor"}}, {"$": "tensor"}],
            }

        io_file = CommunicationOpSpec.from_payload(_io(wrapped)).io_file
        self.assertEqual(
            io_file_document(io_file, tags=(), inputs=("a:0", "b:1"), outputs=()),
            {
                "format": 1,
                "model_tags": [],
                "feed": [[{"n": "a:0"}, "a:0"], [{"n": "b:1"}, "b:1"]],
                "fetch": [],
            },
        )

        def again(section):
            section["document"]["again"] = {"$": "tags"}

        io_file = CommunicationOpSpec.from_payload(_io(again)).io_file
        repeated = io_file_document(io_file, tags=("serve",), inputs=(), outputs=())
        self.assertEqual((repeated["model_tags"], repeated["again"]), (["serve"], ["serve"]))

    def test_another_layout_comes_out_of_its_own_template(self):
        # A layout that wraps every tensor in an object and nests the two lists
        # renders exactly as its template says.
        document = {
            "tags": {"$": "tags"},
            "streams": [
                {
                    "in": {"$": "inputs", "each": {"name": {"$": "tensor"}}},
                    "out": {"$": "outputs", "each": {"$": "tensor"}},
                }
            ],
        }
        io_file = CommunicationOpSpec.from_payload(
            _io(lambda s: s.__setitem__("document", document))
        ).io_file
        self.assertEqual(
            io_file_document(
                io_file, tags=("serve",), inputs=("input:0",), outputs=("cpu/only:0", "call:1")
            ),
            {
                "tags": ["serve"],
                "streams": [
                    {"in": [{"name": "input:0"}], "out": ["cpu/only:0", "call:1"]}
                ],
            },
        )

    def test_literals_pass_through_untouched(self):
        literal = {"none": None, "yes": True, "count": 3, "ratio": 1.5, "text": "x", "list": [1, "a"]}
        io_file = CommunicationOpSpec.from_payload(
            _io(lambda s: s["document"].__setitem__("literal", literal))
        ).io_file
        rendered = io_file_document(io_file, tags=(), inputs=(), outputs=())["literal"]
        self.assertEqual(rendered, literal)


if __name__ == "__main__":
    unittest.main()
