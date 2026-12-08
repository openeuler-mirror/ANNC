"""Custom operator contracts: loading and the node dtypes they supply."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from annc_partition.common import errors
from annc_partition.reader import GraphView, SavedModelReader
from annc_partition.spec import CUSTOM_OP_DIRNAME, CustomOpCatalog


try:
    import tensorflow  # noqa: F401

    HAS_TF = True
except ImportError:
    HAS_TF = False

if HAS_TF:
    try:
        from tests.helpers import write_inference_model, write_model
    except ImportError:  # discovered as top-level modules
        from helpers import write_inference_model, write_model


def _node(name, op, inputs=(), **attrs):
    """One fixture node; keyword arguments are its attributes."""
    return {"name": name, "op": op, "inputs": list(inputs), "attrs": attrs}


#: ``prep/decode`` is unregistered, ``side/scale`` demands float32 from it.
GRAPH = [
    _node("input", "Placeholder", dtype=1),
    _node("prep/decode", "ToyDecodeSparse", ["input"]),
    _node("side/scale", "Mul", ["prep/decode", "prep/decode"], T=1),
]


def _contract(op_type, dtypes=None, attr=None):
    """One customop contract; only the ``io`` facts the split reads are filled."""
    return {
        "schema_version": 1,
        "spec_kind": "custom_op",
        "op_type": op_type,
        "io": {"output_types_attr": attr, "output_dtypes": dtypes},
    }


def _catalog(*contracts):
    return CustomOpCatalog.from_payloads(list(contracts))


#: A fictional operator TensorFlow does not register; its node carries no dtype.
DECODE = _contract("ToyDecodeSparse", dtypes=["float32"])
#: A fictional operator whose nodes state their output type in ``out_type``.
CONVERT = _contract("ToyConvert", attr="out_type")


def _write(directory, *contracts):
    """Write each contract to ``<op_type>.json`` below ``directory``."""
    directory.mkdir(parents=True, exist_ok=True)
    for contract in contracts:
        (directory / f"{contract['op_type']}.json").write_text(json.dumps(contract))
    return directory


def _dtypes(view, *names):
    """The output dtypes of ``names`` in ``view``, in order."""
    return [view.node(name).output_dtypes for name in names]


class CustomOpCatalogTests(unittest.TestCase):
    def setUp(self):
        self._temp = tempfile.TemporaryDirectory()
        self.addCleanup(self._temp.cleanup)
        self.directory = Path(self._temp.name)

    def test_contracts_are_sorted_and_identified_by_what_the_split_reads(self):
        first = _contract("ToyConvert", dtypes=["float", "double"])
        second = _contract("AToyOp", attr="out_type")
        catalog = _catalog(first, second)
        self.assertEqual(
            [spec.op_type for spec in catalog.ops], ["AToyOp", "ToyConvert"]
        )
        self.assertEqual(
            catalog.get("ToyConvert").output_dtypes, ("float32", "float64")
        )
        typed = catalog.get("AToyOp")
        self.assertEqual(
            (typed.output_types_attr, typed.output_dtypes), ("out_type", ())
        )
        self.assertEqual(catalog.get("Identity"), None)
        self.assertEqual(_catalog(second, first).sha256, catalog.sha256)
        self.assertEqual(
            catalog.to_json_dict(),
            {"path": None, "sha256": catalog.sha256, "ops": ["AToyOp", "ToyConvert"]},
        )
        self.assertEqual(_catalog().ops, ())
        # Keys of the template the split does not read are left alone.
        grown = {**DECODE, "placement": {}, "io": {**DECODE["io"], "output_count": 1}}
        self.assertEqual(_catalog(grown).ops[0].output_dtypes, ("float32",))

    def test_one_contract_file_or_a_directory_of_them(self):
        directory = _write(self.directory / "customop", DECODE, CONVERT)
        (directory / "notes.txt").write_text("not a contract")
        from_directory = CustomOpCatalog.load(directory)
        from_file = CustomOpCatalog.load(directory / "ToyDecodeSparse.json")
        self.assertEqual(
            (from_directory.path, [spec.op_type for spec in from_directory.ops]),
            (str(directory), ["ToyConvert", "ToyDecodeSparse"]),
        )
        self.assertEqual(from_file.sha256, _catalog(DECODE).sha256)
        self.assertEqual(from_directory.sha256, _catalog(DECODE, CONVERT).sha256)

    def test_errors_name_the_offending_field(self):
        either = "io takes either output_dtypes or output_types_attr"
        names = "io.output_dtypes must list dtype names"
        attribute = "io.output_types_attr must be a non-empty attribute name"
        for payload, message in (
            ([], "contract must be a JSON object"),
            ({**DECODE, "schema_version": 2}, "schema_version must be 1"),
            ({**DECODE, "spec_kind": "hardware"}, "spec_kind must be 'custom_op'"),
            ({**DECODE, "op_type": " "}, "non-empty operator name"),
            ({**DECODE, "io": []}, "io must be a JSON object"),
            (_contract("X"), either),
            (_contract("X", dtypes=["int32"], attr="T"), either),
            (_contract("X", dtypes=[]), names),
            (_contract("X", dtypes=["int32", 7]), names),
            (_contract("X", dtypes=["floop"]), "TensorFlow dtype names"),
            (_contract("X", attr=" "), attribute),
        ):
            with self.subTest(message=message):
                with self.assertRaises(errors.PartitionSpecError) as caught:
                    _catalog(payload)
                self.assertIn(message, str(caught.exception))
        # Read from a file, the message starts with the file that is at fault.
        document = ("0.json", json.dumps(DECODE).encode())
        with self.assertRaises(errors.PartitionSpecError) as caught:
            CustomOpCatalog.from_documents((document, document))
        self.assertEqual(
            str(caught.exception),
            "0.json: contract describes 'ToyDecodeSparse' more than once",
        )

    def test_unreadable_or_empty_input_is_a_spec_error(self):
        with self.assertRaisesRegex(errors.PartitionSpecError, "cannot read JSON"):
            CustomOpCatalog.load(self.directory / "missing.json")
        broken = self.directory / "broken.json"
        broken.write_text("{not json")
        with self.assertRaisesRegex(errors.PartitionSpecError, "broken.json"):
            CustomOpCatalog.load(broken)
        (self.directory / "customop").mkdir()
        with self.assertRaisesRegex(errors.PartitionSpecError, "no custom op contract"):
            CustomOpCatalog.load(self.directory / "customop")

    def test_discover_prefers_the_explicit_path_then_the_sidecar(self):
        model = self.directory / "model.pb"
        model.write_bytes(b"not read by discover")
        self.assertIsNone(CustomOpCatalog.discover(model))
        self.assertEqual(CUSTOM_OP_DIRNAME, "customop")
        sidecar = _write(self.directory / CUSTOM_OP_DIRNAME, DECODE)
        found = CustomOpCatalog.discover(model)
        self.assertEqual(
            (found.path, [spec.op_type for spec in found.ops]),
            (str(sidecar), ["ToyDecodeSparse"]),
        )
        explicit = self.directory / "elsewhere.json"
        explicit.write_text(json.dumps(CONVERT))
        self.assertEqual(CustomOpCatalog.discover(model, explicit).path, str(explicit))
        (sidecar / "ToyDecodeSparse.json").unlink()
        self.assertIsNone(CustomOpCatalog.discover(model))


@unittest.skipUnless(HAS_TF, "TensorFlow is not installed")
class ContractTypingTests(unittest.TestCase):
    """How a contract turns into the output dtypes of a node."""

    def setUp(self):
        self._temp = tempfile.TemporaryDirectory()
        self.addCleanup(self._temp.cleanup)
        self.directory = Path(self._temp.name)
        model_path = write_inference_model(self.directory, GRAPH, name="model.pb")
        self.model = SavedModelReader().read(model_path)

    def _view(self, nodes, *contracts):
        """Read ``nodes`` with ``contracts`` in effect; the graph needs no signature."""
        path = write_model(self.directory, nodes, name="typed.pb")
        graph = SavedModelReader().read(path).graph_def
        return GraphView.from_graph_def(graph, custom_ops=_catalog(*contracts))

    def test_contracts_type_only_unregistered_ops(self):
        listed = _catalog(
            _contract("ToyDecodeSparse", dtypes=["float32", "int64"]),
            _contract("Identity", dtypes=["string"]),
        )
        view = GraphView.from_graph_def(self.model.graph_def, custom_ops=listed)
        decode, scale = view.node("prep/decode"), view.node("side/scale")
        self.assertEqual(
            (decode.described, decode.output_dtypes), (True, ("float32", "int64"))
        )
        self.assertEqual((scale.described, scale.output_dtypes), (False, ()))
        plain = GraphView.from_graph_def(self.model.graph_def).node("prep/decode")
        self.assertEqual((plain.described, plain.output_dtypes), (False, ()))

    def test_node_output_types_win_and_a_contradiction_is_an_error(self):
        nodes = [
            _node("input", "Placeholder", dtype=1),
            _node("prep/decode", "ToyDecodeSparse", ["input"], OutputTypes=[3]),
        ]
        agreeing = _contract("ToyDecodeSparse", dtypes=["int32"])
        view = self._view(nodes, agreeing)
        self.assertEqual(_dtypes(view, "prep/decode"), [("int32",)])
        with self.assertRaisesRegex(
            errors.PartitionSpecError,
            r"node 'prep/decode': OutputTypes \['int32'\] differ from the contract "
            r"\['float32'\]",
        ):
            self._view(nodes, DECODE)

    def test_output_types_attr_is_read_from_each_node(self):
        view = self._view(
            [
                _node("ids", "ToyConvert", out_type=9),
                _node("flags", "ToyConvert", out_type=10),
                _node("pair", "ToyPair", T=[9, 3]),
            ],
            CONVERT,
            _contract("ToyPair", attr="T"),
        )
        self.assertEqual(
            _dtypes(view, "ids", "flags", "pair"),
            [("int64",), ("bool",), ("int64", "int32")],
        )

    def test_output_types_attr_must_state_the_types(self):
        pair = _contract("ToyPair", attr="T")
        missing = "names an attribute the node does not carry"
        empty = "names an attribute that does not carry a dtype"
        for node, contract, message in (
            (_node("n", "ToyConvert"), CONVERT, missing),
            (_node("n", "ToyConvert", out_type=0), CONVERT, empty),
            (_node("n", "ToyPair", T=[]), pair, empty),
        ):
            with self.subTest(message=message):
                with self.assertRaisesRegex(
                    errors.PartitionSpecError,
                    f"custom op '{node['op']}' node 'n': "
                    f"io.output_types_attr '\\w+' {message}",
                ):
                    self._view([node], contract)


if __name__ == "__main__":
    unittest.main()
