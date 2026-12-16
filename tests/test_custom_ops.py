"""Custom operator contracts: loading, node dtypes, boundary evidence and CLI supply."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from annc_partition.cli import Cli
from annc_partition.common import errors
from annc_partition.communication import CommunicationInserter
from annc_partition.granularity import SplitGranularity
from annc_partition.output import OutputError, write_communication_plan, write_partitioned_model
from annc_partition.partition import (
    ExplicitInterfaceSpec,
    ExplicitTensorSpec,
    GraphPartitioner,
)
from annc_partition.hardware import Hardware
from annc_partition.reader import GraphView, SavedModelReader
from annc_partition.reader.interface import resolve_explicit_interface
from annc_partition.spec import CUSTOM_OP_DIRNAME, CustomOpCatalog, load_partition_spec
from annc_partition.validate import PartitionValidator

try:
    import tensorflow  # noqa: F401

    HAS_TF = True
except ImportError:
    HAS_TF = False

if HAS_TF:
    try:
        from tests.helpers import build_model, write_inference_model, write_model
    except ImportError:  # discovered as top-level modules
        from helpers import build_model, write_inference_model, write_model
    from tensorflow.core.framework import attr_value_pb2
    from tensorflow.core.protobuf import saved_model_pb2

#: What the validator tells the user to do about an operator without a contract.
HINT = "add a customop contract for the operator (--custom-ops)"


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


def _units(*names):
    return [{"kind": "node", "id": name} for name in names]


def _spec(path, model_sha, cpu_units=(), gpu_unit="side/scale"):
    """Write a v6 PartitionSpec with explicit machine/device ownership."""
    gpu_units = (gpu_unit,) if isinstance(gpu_unit, str) else gpu_unit
    cpu_members = {"input", *cpu_units}
    payload = {
        "schema_version": 6,
        "model": {"graph_sha256": model_sha, "tags": ["serve"]},
        "partition": {
            "host": "cpu",
            "targets": [
                {"id": "cpu", "machine_id": "cpu", "devices": [
                    {"device_id": "cpu", "units": _units(*sorted(cpu_members))}]},
                {"id": "gpu", "machine_id": "gpu", "devices": [
                    {"device_id": "gpu", "units": _units(*gpu_units)}]},
            ],
        },
    }
    Path(path).write_text(json.dumps(payload))
    return str(path)


def _hardware():
    """Rich hardware matching the test specs, with a CPU→GPU route."""
    return Hardware.from_payload({
        "schema_version": 1,
        "host_device_id": "cpu",
        "cpu": {"devices": [{"id": "cpu", "physical_node_id": "cpu"}]},
        "xpu": {"devices": [{"id": "gpu", "physical_node_id": "gpu", "kind": "gpu"}]},
        "communication": {
            "physical_nodes": [{"id": "cpu"}, {"id": "gpu"}],
            "links": [{"id": "cpu-gpu", "endpoint_device_ids": ["cpu", "gpu"], "directed": True}],
        },
    })


def _entry(report, severity, code):
    return next(item for item in getattr(report, severity) if item.code == code)


def _dtypes(view, *names):
    """The output dtypes of ``names`` in ``view``, in order."""
    return [view.node(name).output_dtypes for name in names]


def _call_inputs(plan):
    """``(tensor, dtype)`` of every call input of a communication plan."""
    return [
        (item.caller_tensor, item.dtype) for call in plan.calls for item in call.inputs
    ]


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
            ({**DECODE, "schema_version": True}, "schema_version must be 1, got True"),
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

class _FileHeuristic:
    """Propose the spec stored next to the model; enough for ``evaluate()``."""

    id = "file"

    def __init__(self, path):
        self.path = path

    def propose(self, model):
        return load_partition_spec(self.path)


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
        # The node's own type counts in the single-type form as well.
        single = build_model(
            GRAPH[:1] + [_node("prep/decode", "ToyDecodeSparse", ["input"])]
        )
        model = saved_model_pb2.SavedModel.FromString(single)
        node = next(
            n for n in model.meta_graphs[0].graph_def.node if n.name == "prep/decode"
        )
        node.attr["OutputTypes"].CopyFrom(attr_value_pb2.AttrValue(type=3))
        graph = model.meta_graphs[0].graph_def
        typed = GraphView.from_graph_def(graph, custom_ops=_catalog(agreeing))
        self.assertEqual(_dtypes(typed, "prep/decode"), [("int32",)])
        with self.assertRaisesRegex(
            errors.PartitionSpecError,
            "OutputTypes \\['int32'\\] differ from the contract",
        ):
            GraphView.from_graph_def(graph, custom_ops=_catalog(DECODE))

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
        for node, contract, message in (
            (_node("n", "ToyConvert"), CONVERT, missing),
            (_node("n", "ToyPair", T=[]), pair, "does not carry a dtype"),
            (_node("n", "ToyConvert", out_type=0), CONVERT, "stores [0], which are"),
            (
                _node("n", "ToyConvert", out_type=999),
                CONVERT,
                "stores [999], which are",
            ),
        ):
            with self.subTest(message=message):
                with self.assertRaisesRegex(
                    errors.PartitionSpecError,
                    f"custom op '{node['op']}' node 'n': "
                    f"io.output_types_attr '\\w+' {re.escape(message)}",
                ):
                    self._view([node], contract)


@unittest.skipUnless(HAS_TF, "TensorFlow is not installed")
class DescribedCustomOpTests(unittest.TestCase):
    def setUp(self):
        self._temp = tempfile.TemporaryDirectory()
        self.addCleanup(self._temp.cleanup)
        self.directory = Path(self._temp.name)
        model_path = write_inference_model(self.directory, GRAPH, name="model.pb")
        self.model = SavedModelReader().read(model_path)
        self.spec_path = _spec(
            self.directory / "spec.json", self.model.sha256, ("prep/decode",)
        )
        self.catalog = _catalog(DECODE)
        self.partitioner = GraphPartitioner(hardware=_hardware())

    def test_only_described_custom_ops_cross_a_boundary(self):
        with self.assertRaises(errors.PartitionValidationError) as caught:
            self.partitioner.design(
                self.model, config_path=self.spec_path, prune_dead=True
            )
        report = caught.exception.report
        self.assertEqual(
            {item.code for item in report.errors},
            {"custom_crossing", "boundary_dtype_unknown"},
        )
        self.assertIn(
            HINT, _entry(report, "errors", "custom_crossing").message
        )
        plan = self.partitioner.design(
            self.model,
            config_path=self.spec_path,
            prune_dead=True,
            custom_ops=self.catalog,
        )
        # Mul consumes the same tensor at two input ports: two edges, one tensor.
        self.assertEqual(
            {(edge.tensor, edge.dtype) for edge in plan.candidate.boundary_edges},
            {("prep/decode", "float32")},
        )
        info = [item for item in plan.report.info if item.code == "custom_op_described"]
        self.assertEqual([item.subject for item in info], ["prep/decode"] * 2)
        self.assertIn(
            "custom op 'ToyDecodeSparse' has a customop contract "
            "and produces boundary tensor 'prep/decode'",
            info[0].message,
        )
        self.assertEqual((plan.report.errors, plan.report.warnings), ((), ()))

    def test_contract_contradicting_the_consumer_is_rejected(self):
        wrong = _catalog(_contract("ToyDecodeSparse", dtypes=["int32"]))
        with self.assertRaises(errors.PartitionValidationError) as caught:
            self.partitioner.design(
                self.model,
                config_path=self.spec_path,
                prune_dead=True,
                custom_ops=wrong,
            )
        report = caught.exception.report
        self.assertEqual(
            {(item.code, item.subject, item.message) for item in report.errors},
            {
                (
                    "boundary_dtype_conflict",
                    "prep/decode",
                    "consumer 'side/scale' expects float32 at input "
                    f"{index}, but custom op 'ToyDecodeSparse' declares int32 "
                    "for boundary tensor 'prep/decode'",
                )
                for index in (0, 1)
            },
        )
        self.assertEqual([item.code for item in report.info], [])

    def test_independent_validation_checks_the_edge_dtype_against_the_contract(self):
        # A candidate changed after resolution must not pass on the contract's
        # say-so: its edge has to state the dtype the contract declares.
        path = write_inference_model(self.directory, GRAPH[:1] + [
            _node("cpu/decode", "ToyDecodeSparse", ["input"]),
            _node("gpu/sink", "ToyUnknown", ["cpu/decode"]),
        ], name="stated.pb")
        model = SavedModelReader().read(path)
        config = _spec(
            self.directory / "stated.json", model.sha256,
            cpu_units=("cpu/decode",), gpu_unit="gpu/sink",
        )
        for stated, code in ((None, "boundary_dtype_unknown"), ("int32", "boundary_dtype_conflict")):
            with self.subTest(stated=stated):
                plan = self.partitioner.plan(
                    model, config_path=config, prune_dead=True, custom_ops=self.catalog
                )
                edges = tuple(replace(edge, dtype=stated) for edge in plan.candidate.boundary_edges)
                resolved = replace(plan, candidate=replace(plan.candidate, boundary_edges=edges))
                with self.assertRaises(errors.PartitionValidationError) as caught:
                    self.partitioner.validate(model, resolved)
                report = caught.exception.report
                self.assertEqual(
                    [(item.code, item.subject, item.message) for item in report.info + report.errors],
                    [(code, "cpu/decode",
                      "custom op 'ToyDecodeSparse' declares float32 for boundary "
                      f"tensor 'cpu/decode', but the boundary edge states {stated}")],
                )

    def test_only_declared_data_outputs_are_evidence(self):
        cases = (
            (
                _node("gpu/pass", "Identity", ["input", "^prep/decode"], T=1),
                ("input", "prep/decode"),
                "gpu/pass",
                "custom op 'ToyDecodeSparse' has a control edge crossing to "
                "'gpu/pass'; keep the operator and what depends on it inside "
                "one target",
            ),
            (
                _node("side/scale", "Mul", ["prep/decode:1", "prep/decode:1"], T=1),
                ("input", "prep/decode"),
                "side/scale",
                "custom op 'ToyDecodeSparse' produces boundary tensor "
                "'prep/decode:1'; its contract declares 1 output(s), so port 1 "
                "has no dtype",
            ),
        )
        for consumer, cpu, gpu, message in cases:
            with self.subTest(message=message):
                producer = _node("prep/decode", "ToyDecodeSparse", ["input"], T=1)
                path = write_inference_model(
                    self.directory, GRAPH[:1] + [producer, consumer], name="evidence.pb"
                )
                model = SavedModelReader().read(path)
                config = _spec(self.directory / "evidence.json", model.sha256, cpu, gpu)
                with self.assertRaises(errors.PartitionValidationError) as caught:
                    self.partitioner.design(
                        model,
                        config_path=config,
                        prune_dead=True,
                        custom_ops=self.catalog,
                    )
                report = caught.exception.report
                # Mul consumes the same port twice: two edges, one message.
                self.assertEqual(
                    [(item.code, item.message) for item in report.errors],
                    [("custom_crossing", message)]
                    * (2 if "port 1" in message else 1),
                )
                self.assertEqual([item.code for item in report.info], [])

    def test_consumer_types_come_from_every_opdef_input_form(self):
        # Pack takes N inputs of T, Reshape a type attribute with a default,
        # IdentityN N inputs listed in T, and Assert a fixed bool.
        def nodes(ids_type):
            return GRAPH[:1] + [
                _node("cpu/ids", "ToyConvert", ["input"], out_type=ids_type),
                _node("cpu/values", "ToyConvert", ["input"], out_type=1),
                _node("cpu/flag", "ToyConvert", ["input"], out_type=10),
                _node("gpu/axis", "Const", value={"dtype": 3, "ints": [-1]}),
                _node("gpu/packed", "Pack", ["cpu/values", "gpu/axis"], N=1, T=1),
                _node("gpu/shaped", "Reshape", ["gpu/packed", "cpu/ids"], T=1),
                _node("gpu/assert", "Assert", ["cpu/flag", "cpu/ids"], T=3),
                _node(
                    "gpu/copies",
                    "IdentityN",
                    ["cpu/values", "cpu/values"],
                    N=2,
                    T=[1, 1],
                ),
                _node("gpu/copy_out", "Identity", ["gpu/copies:1"], T=1),
            ]

        def design(ids_type):
            path = write_inference_model(
                self.directory, nodes(ids_type), name=f"forms_{ids_type}.pb"
            )
            model = SavedModelReader().read(path)
            config = _spec(
                self.directory / f"forms_{ids_type}.json",
                model.sha256,
                ("input", "cpu/ids", "cpu/values", "cpu/flag"),
                (
                    "gpu/axis",
                    "gpu/packed",
                    "gpu/shaped",
                    "gpu/copies",
                    "gpu/copy_out",
                    "gpu/assert",
                ),
            )
            try:
                plan = self.partitioner.design(
                    model,
                    config_path=config,
                    prune_dead=True,
                    custom_ops=_catalog(CONVERT),
                )
                return plan, None
            except errors.PartitionValidationError as exc:
                return None, exc.report

        plan, report = design(ids_type=3)
        self.assertIsNone(report)
        self.assertEqual(
            {edge.tensor: edge.dtype for edge in plan.candidate.boundary_edges},
            {"cpu/flag": "bool", "cpu/ids": "int32", "cpu/values": "float32"}
        )
        plan, report = design(ids_type=1)
        self.assertEqual(
            [(item.code, item.message) for item in report.errors],
            [
                (
                    "boundary_dtype_conflict",
                    "consumer 'gpu/shaped' expects int32 at input 1, but custom op "
                    "'ToyConvert' declares float32 for boundary tensor 'cpu/ids'",
                )
            ],
        )

    def test_an_unregistered_consumer_cannot_be_checked(self):
        nodes = GRAPH[:1] + [
            _node("cpu/first", "ToyConvert", ["input"], out_type=3),
            _node("gpu/second", "ToyUnknown", ["cpu/first"]),
            _node("gpu/out", "Identity", ["gpu/second"], T=3),
        ]
        path = write_inference_model(self.directory, nodes, name="unchecked.pb")
        model = SavedModelReader().read(path)
        config = _spec(
            self.directory / "unchecked.json",
            model.sha256,
            ("input", "cpu/first"),
            ("gpu/second", "gpu/out"),
        )
        plan = self.partitioner.design(
            model, config_path=config, prune_dead=True, custom_ops=_catalog(CONVERT)
        )
        self.assertEqual((plan.report.errors, plan.report.warnings), ((), ()))
        self.assertEqual(
            [(item.code, item.subject) for item in plan.report.info],
            [("custom_op_described", "cpu/first")],
        )

    def test_plan_carries_its_contracts_to_later_stages(self):
        # The node's T describes its input; only the contract states the output.
        nodes = GRAPH[:1] + [
            _node("prep/decode", "ToyDecodeSparse", ["input"], T=1),
            _node("side/scale", "Mul", ["prep/decode", "prep/decode"], T=3),
        ]
        path = write_inference_model(self.directory, nodes, name="staged.pb")
        model = SavedModelReader().read(path)
        config = _spec(
            self.directory / "staged.json", model.sha256, ("prep/decode",), "side/scale"
        )
        catalog = _catalog(_contract("ToyDecodeSparse", dtypes=["int32"]))
        plan = self.partitioner.design(
            model, config_path=config, prune_dead=True, custom_ops=catalog
        )
        # Later stages take the contracts from the plan when none are given.
        connected = CommunicationInserter().insert(model, plan)
        self.assertEqual(connected.report.errors, ())
        self.assertEqual(_call_inputs(connected.plan), [("prep/decode:0", "int32")])
        out = self.directory / "out"
        write_partitioned_model(model, plan, out, connected=connected)
        manifest = json.loads((out / "output-manifest.json").read_bytes())
        self.assertEqual(manifest["custom_ops"]["sha256"], catalog.sha256)
        # Other contracts than the plan's own would let the stages disagree.
        with self.assertRaisesRegex(
            errors.CommunicationContractError, "differs from the contracts the plan"
        ):
            CommunicationInserter().insert(model, plan, custom_ops=_catalog(DECODE))

    def test_target_plan_and_validator_receive_custom_op_contracts(self):
        nodes = GRAPH[:1] + [
            _node("cpu/decode", "ToyDecodeSparse", ["input"]),
            _node("gpu/scale", "Mul", ["cpu/decode", "cpu/decode"], T=1),
        ]
        path = write_inference_model(self.directory, nodes, name="target_custom.pb")
        model = SavedModelReader().read(path)
        config = _spec(
            self.directory / "target_custom.json",
            model.sha256,
            ("cpu/decode",),
            "gpu/scale",
        )
        validated = self.partitioner.design(
            model, config_path=config, prune_dead=True, custom_ops=self.catalog
        )
        # Exercise the explicit argument path, as well as contracts retained
        # on a normal ValidatedPlan by the partition pipeline.
        without_attached_catalog = replace(validated, custom_ops=None)
        plan = CommunicationInserter(SplitGranularity.TARGET).plan(
            model,
            without_attached_catalog,
            custom_ops=self.catalog,
        )
        self.assertEqual(
            [(item.tensor, item.dtype) for item in plan.calls[0].inputs],
            [("cpu/decode:0", "float32")],
        )
        # The planner invokes this independently too; call it directly to
        # verify the validator can resolve dtype only from its passed catalog.
        from annc_partition.communication import TargetCommunicationPlanValidator

        TargetCommunicationPlanValidator().validate(
            model, without_attached_catalog, plan, custom_ops=self.catalog
        )
        with self.assertRaisesRegex(
            errors.CommunicationContractError, "no observable dtype"
        ):
            TargetCommunicationPlanValidator().validate(
                model, without_attached_catalog, plan
            )

        signature = model.meta_graph.signature_def["serving_default"]
        signature.outputs["invalid"].name = "cpu/decode:1"
        signature.outputs["invalid"].dtype = 1
        with self.assertRaisesRegex(errors.CommunicationContractError, "requests port 1"):
            CommunicationInserter("target").plan(
                model, without_attached_catalog, custom_ops=self.catalog
            )
        del signature.outputs["invalid"]

        out = self.directory / "target-explicit-catalog"
        write_communication_plan(
            model, without_attached_catalog, out, communication=plan, custom_ops=self.catalog
        )
        manifest = json.loads((out / "output-manifest.json").read_bytes())
        self.assertEqual(manifest["custom_ops"], self.catalog.to_json_dict())
        with self.assertRaisesRegex(OutputError, "differs from the contracts"):
            write_communication_plan(
                model, validated, self.directory / "mismatched-catalog",
                communication=plan, custom_ops=_catalog(DECODE, CONVERT),
            )

    def test_contract_reaches_the_call_contract_and_the_manifest(self):
        plan = self.partitioner.resolve(
            self.model, config_path=self.spec_path, custom_ops=self.catalog
        )
        report = PartitionValidator().validate(
            plan.candidate, plan.view, self.model.graph_def, self.model.meta_graph,
            hardware=self.partitioner.hardware,
        )
        self.assertEqual(report.errors, ())
        connected = CommunicationInserter().insert(
            self.model, plan.validated(report), custom_ops=self.catalog
        )
        self.assertEqual(_call_inputs(connected.plan), [("prep/decode:0", "float32")])
        out = self.directory / "out"
        write_partitioned_model(
            self.model,
            plan.validated(report),
            out,
            connected=connected,
            custom_ops=self.catalog,
        )
        manifest = json.loads((out / "output-manifest.json").read_bytes())
        self.assertEqual(
            manifest["custom_ops"],
            {"path": None, "sha256": self.catalog.sha256, "ops": ["ToyDecodeSparse"]},
        )
        self.assertIn(
            "1 custom op(s) are described by an in-memory description",
            " ".join(manifest["notes"]),
        )
        results = self.partitioner.evaluate(
            self.model,
            heuristics=[_FileHeuristic(self.spec_path)],
            prune_dead=True,
            custom_ops=self.catalog,
        )
        self.assertEqual((len(results), results[0].error), (1, None))
        self.assertEqual(
            results[0].plan.candidate.boundary_edges[0].dtype, "float32"
        )

    def test_declared_dtype_still_needs_transport_support(self):
        variant = _catalog(_contract("ToyDecodeSparse", dtypes=["variant"]))
        # The described output is the public output: nothing contradicts the
        # contract, only the transport matrix rejects it.
        path = write_model(
            self.directory,
            GRAPH[:2],
            name="variant.pb",
            signature={
                "inputs": {"x": ("input:0", 1)},
                "outputs": {"y": ("prep/decode:0", 21)},
            },
        )
        model = SavedModelReader().read(path)
        spec_path = _spec(
            self.directory / "variant.json", model.sha256, (), "prep/decode"
        )
        plan = self.partitioner.design(model, config_path=spec_path, custom_ops=variant)
        with self.assertRaisesRegex(
            errors.CommunicationCapabilityError, "dtype 'variant'"
        ):
            CommunicationInserter().insert(model, plan, custom_ops=variant)

    def test_node_attribute_types_reach_the_call_contract(self):
        nodes = [
            _node("input", "Placeholder", dtype=1),
            _node("cpu/ids", "ToyConvert", ["input"], out_type=9),
            _node("gpu/ids", "Identity", ["cpu/ids"], T=9),
        ]
        path = write_inference_model(self.directory, nodes, name="poly.pb")
        model = SavedModelReader().read(path)
        spec_path = _spec(
            self.directory / "poly.json", model.sha256, ("input", "cpu/ids"), "gpu/ids"
        )
        catalog = _catalog(CONVERT)
        plan = self.partitioner.design(
            model, config_path=spec_path, prune_dead=True, custom_ops=catalog
        )
        self.assertEqual((plan.report.errors, plan.report.warnings), ((), ()))
        self.assertEqual(
            {edge.tensor: edge.dtype for edge in plan.candidate.boundary_edges},
            {"cpu/ids": "int64"},
        )
        connected = CommunicationInserter().insert(model, plan, custom_ops=catalog)
        self.assertEqual(connected.report.errors, ())
        self.assertEqual(_call_inputs(connected.plan), [("cpu/ids:0", "int64")])

    def test_explicit_interface_binds_a_described_output(self):
        nodes = [
            _node("input", "Placeholder", dtype=1),
            _node("cpu/decode", "ToyDecodeSparse", ["input"]),
        ]
        path = write_model(self.directory, nodes, name="bind.pb")
        model = SavedModelReader().read(path)
        declared = ExplicitInterfaceSpec(
            inputs=(ExplicitTensorSpec("x", "input:0", "float32", None),),
            outputs=(ExplicitTensorSpec("y", "cpu/decode:0", "float32", None),),
        )
        with self.assertRaises(errors.PartitionResolveError):
            resolve_explicit_interface(model, declared)
        bound = resolve_explicit_interface(model, declared, custom_ops=self.catalog)
        self.assertEqual(
            [(item.tensor, item.dtype) for item in bound.outputs],
            [("cpu/decode:0", "float32")],
        )


class CustomOpsCliTests(unittest.TestCase):
    def setUp(self):
        self._temp = tempfile.TemporaryDirectory()
        self.addCleanup(self._temp.cleanup)
        self.directory = Path(self._temp.name)
        self.model = write_inference_model(self.directory, GRAPH, name="model.pb")
        sha = hashlib.sha256(Path(self.model).read_bytes()).hexdigest()
        self.spec = _spec(
            self.directory / "spec.json", sha, ("prep/decode",)
        )
        self.sidecar = self.directory / CUSTOM_OP_DIRNAME
        self.hardware_path = self.directory / "hardware.json"
        self.hardware_path.write_text(json.dumps({
            "schema_version": 1,
            "host_device_id": "cpu",
            "cpu": {"devices": [{"id": "cpu", "physical_node_id": "cpu"}]},
            "xpu": {"devices": [{"id": "gpu", "physical_node_id": "gpu", "kind": "gpu"}]},
            "communication": {
                "physical_nodes": [{"id": "cpu"}, {"id": "gpu"}],
                "links": [{"id": "cpu-gpu", "endpoint_device_ids": ["cpu", "gpu"], "directed": True}],
            },
        }))

    def cli(self, *args):
        return subprocess.run(
            [sys.executable, "-m", "annc_partition", self.model,
             "--hardware", str(self.hardware_path), *map(str, args)],
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
            env={**os.environ, "TF_CPP_MIN_LOG_LEVEL": "2", "CUDA_VISIBLE_DEVICES": ""},
        )

    def custom_ops(self, out):
        """The ``custom_ops`` record of the manifest written to ``out``."""
        manifest = json.loads((out / "output-manifest.json").read_bytes())
        return manifest["custom_ops"]

    def test_contracts_reach_the_cli_from_the_sidecar_or_an_explicit_path(self):
        _write(self.sidecar, DECODE, CONVERT)
        before = Path(self.model).read_bytes()
        # The directory next to the model is the default source.
        out = self.directory / "out"
        result = self.cli("-c", self.spec, "-o", out)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.custom_ops(out)["ops"], ["ToyConvert", "ToyDecodeSparse"])
        plan = json.loads((out / "communication-plan.json").read_bytes())
        item = plan["calls"][0]["inputs"][0]
        self.assertEqual(
            (item["caller_tensor"], item["dtype"]), ("prep/decode:0", "float32")
        )
        self.assertEqual(Path(self.model).read_bytes(), before)
        # An explicit file wins over that directory.
        explicit = self.sidecar / "ToyDecodeSparse.json"
        out = self.directory / "explicit"
        result = self.cli("-c", self.spec, "-o", out, "--custom-ops", explicit)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            self.custom_ops(out),
            {
                "path": str(explicit),
                "sha256": _catalog(DECODE).sha256,
                "ops": ["ToyDecodeSparse"],
            },
        )
        self.assertIn("--custom-ops PATH", self.cli("--help").stdout)
        options = ["model.pb", "-c", "s.json", "-o", "out", "--custom-ops", "customop"]
        self.assertEqual(Cli().parse(options).get_custom_ops(), "customop")

    def test_custom_op_contract_reaches_target_cli_planning(self):
        _write(self.sidecar, DECODE)
        out = self.directory / "target-out"
        result = self.cli(
            "-c", self.spec,
            "--granularity", "target", "--plan-only",
            "-o", out,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            self.custom_ops(out),
            {
                "path": str(self.sidecar),
                "sha256": _catalog(DECODE).sha256,
                "ops": ["ToyDecodeSparse"],
            },
        )
        plan = json.loads((out / "communication-plan.json").read_bytes())
        self.assertNotIn("custom_ops", plan)
        call = plan["calls"][0]
        self.assertEqual(
            [(item["tensor"], item["dtype"]) for item in call["inputs"]],
            [("prep/decode:0", "float32")],
        )

    def test_fetch_resolves_unregistered_output_from_custom_op_contract(self):
        self.model = write_model(self.directory, GRAPH, name="unsigned.pb")
        sha = hashlib.sha256(Path(self.model).read_bytes()).hexdigest()
        spec = _spec(
            self.directory / "unsigned.json", sha, ("prep/decode",)
        )
        _write(self.sidecar, DECODE)
        out = self.directory / "out"
        result = self.cli(
            "-c", spec, "--fetch", "decoded=prep/decode:0",
            "--fetch", "score=side/scale:0", "-o", out,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        interface = json.loads((out / "partition-spec.json").read_bytes())["model"]["interface"]
        self.assertEqual(
            {item["name"]: (item["tensor"], item["dtype"]) for item in interface["outputs"]},
            {"decoded": ("prep/decode:0", "float32"), "score": ("side/scale:0", "float32")},
        )

    def test_without_or_with_broken_contracts_the_cli_fails_before_any_output(self):
        untyped = {"schema_version": 1, "spec_kind": "custom_op", "op_type": "X"}
        for text, message in (
            (None, "custom_crossing: prep/decode"),
            (json.dumps(_contract("X", dtypes=["nonsense"])), "TensorFlow dtype names"),
            (json.dumps(untyped), "io must be a JSON object"),
            ("{broken", "cannot read JSON"),
        ):
            with self.subTest(message=message):
                if text is not None:
                    _write(self.sidecar, {"op_type": "x"})
                    (self.sidecar / "x.json").write_text(text)
                out = self.directory / "out"
                result = self.cli("-c", self.spec, "-o", out)
                self.assertEqual(
                    (result.returncode, result.stdout, out.exists()), (2, "", False)
                )
                self.assertIn(message, result.stderr)
        # A contract the consumer cannot accept fails before any output.
        (self.sidecar / "x.json").unlink()
        _write(self.sidecar, _contract("ToyDecodeSparse", dtypes=["int32"]))
        result = self.cli("-c", self.spec, "-o", self.directory / "out")
        self.assertEqual((result.returncode, result.stdout), (2, ""))
        self.assertFalse((self.directory / "out").exists())
        self.assertIn("boundary_dtype_conflict: prep/decode", result.stderr)


if __name__ == "__main__":
    unittest.main()
