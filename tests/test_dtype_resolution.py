"""Boundary dtype: a registered op is typed by its OpDef, never by an input attribute.

The expectations follow the OpDefs of the pinned TensorFlow 2.20.
"""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from annc_partition.common.errors import CommunicationCapabilityError, PartitionResolveError
from annc_partition.communication import CommunicationInserter, CommunicationPlanner
from annc_partition.output import write_partitioned_model
from annc_partition.partition import (
    PartitionSpecResolver,
    ValidatedPlan,
)
from annc_partition.reader import GraphView, SavedModelReader, interface_from_fetches
from annc_partition.reader.tensors import node_defs, observed_dtype
from annc_partition.validate import PartitionValidator
from tests.partition_fixtures import complete_spec, fixture_hardware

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
    from tensorflow.core.protobuf import saved_model_pb2

#: (op, attrs, port, dtype): what the OpDef determines. An attribute named
#: ``T``, ``dtype`` or ``out_type`` types the operands as often as the result,
#: so reading it as the output dtype answered wrongly, or not at all, here.
OPDEF_OUTPUTS = [
    # ``T`` types the operands; the OpDef fixes the result type.
    ("Equal", {"T": 1}, 0, "bool"),
    ("LogicalNot", {}, 0, "bool"),
    ("VarHandleOp", {"dtype": 1}, 0, "resource"),
    # A reference output keeps the reference type TensorFlow gives it.
    ("FIFOQueue", {"component_types": [1]}, 0, "string_ref"),
    # The result type lives in an attribute of the operator's own ...
    ("Cast", {"SrcT": 1, "DstT": 3}, 0, "int32"),
    ("Shape", {"T": 1, "out_type": 9}, 0, "int64"),
    ("GatherV2", {"Tparams": 9, "Tindices": 3}, 0, "int64"),
    # ... or in that attribute's OpDef default, which the node may omit.
    ("Shape", {"T": 1}, 0, "int32"),
    ("Shape", {}, 0, "int32"),
    ("ArgMax", {"T": 1}, 0, "int64"),
    ("Range", {}, 0, "int32"),
    # Later ports and repeated or listed outputs follow the output argument.
    ("TopKV2", {"T": 1}, 1, "int32"),
    ("Unpack", {"T": 1, "num": 2}, 1, "float32"),
    ("PartitionedCall", {"Tin": [1], "Tout": [1, 9], "f": "fn"}, 1, "int64"),
    # The attribute sizing an output may be absent: its type needs no width.
    ("Split", {"T": 1}, 0, "float32"),
    ("Split", {"T": 9}, 3, "int64"),
    # A sizing attribute the node omits takes its OpDef default, which may
    # leave an argument without outputs.
    ("ParseSequenceExample", {"Ncontext_dense": 1, "Tcontext_dense": [1]}, 0, "float32"),
    ("ParseSequenceExampleV2", {"Nfeature_list_dense": 1, "feature_list_dense_types": [1]}, 0, "float32"),
]

#: (op, attrs, port): nothing determines these. TensorFlow refuses a node that
#: lacks a required attribute, and the others name a port the operator does not
#: have. An attribute-name lookup answered the first two rows with the operand
#: type, and a rule that ignored OpDef defaults typed the last.
UNDETERMINED_OUTPUTS = [
    ("GatherV2", {"T": 1}, 0),
    ("Cast", {"SrcT": 1}, 0),
    ("Identity", {}, 0),
    ("TopKV2", {"T": 1}, 2),
    ("PartitionedCall", {"Tin": [1], "Tout": [1], "f": "fn"}, 1),
    ("PartitionedCall", {"Tin": [1], "f": "fn"}, 0),
    ("CudnnRNNParamsToCanonical", {"T": 1}, 0),
    ("ParseSequenceExample", {"Ncontext_dense": 1, "Tcontext_dense": [1]}, 9),
]

#: (attrs, port, dtype) of ``ToyKernel``, an op TensorFlow does not register.
#: Without ``OutputTypes`` or a customop contract, a type attribute is never
#: read as an output dtype.
UNREGISTERED_OUTPUTS = [
    ({"Tout": 3}, 0, None),
    ({"T": 1}, 0, None),
    ({"DstT": 3}, 0, None),
    ({"dtype": 1}, 0, None),
    ({"OutputTypes": [1, 9]}, 1, "int64"),
]

#: (op, attrs, operand dtype, port, dtype, inputs): producers whose boundary
#: tensor both stages must type alike. ``x`` is a placeholder of the operand
#: dtype and ``k`` an int32 scalar. Reading ``T`` as the output dtype answered
#: wrongly for every row but ``Cast``, which stayed unknown.
BOUNDARY_PRODUCERS = [
    ("Equal", {"T": 3}, 3, 0, "bool", ["x", "x"]),
    ("Cast", {"SrcT": 1, "DstT": 3}, 1, 0, "int32", ["x"]),
    ("Shape", {"T": 1}, 1, 0, "int32", ["x"]),
    ("ArgMax", {"T": 1}, 1, 0, "int64", ["x", "k"]),
    ("LogicalNot", {}, 10, 0, "bool", ["x"]),
    ("TopKV2", {"T": 1}, 1, 1, "int32", ["x", "k"]),
    ("Range", {}, 3, 0, "int32", ["k", "k", "k"]),
]

#: A comparison on the host feeds the condition of a select on the device.
EQUAL_GRAPH = [
    {"name": "x", "op": "Placeholder", "attrs": {"dtype": 3}},
    {"name": "y", "op": "Placeholder", "attrs": {"dtype": 3}},
    {"name": "a", "op": "Placeholder", "attrs": {"dtype": 1, "shape": [2, 3]}},
    {"name": "b", "op": "Placeholder", "attrs": {"dtype": 1, "shape": [2, 3]}},
    {"name": "cpu/eq", "op": "Equal", "inputs": ["x", "y"], "attrs": {"T": 3}},
    {"name": "gpu/sel", "op": "SelectV2", "inputs": ["cpu/eq", "a", "b"], "attrs": {"T": 1}},
]

UNKNOWN = "has no determinable output dtype; boundary dtype must be known"


def _named(cases):
    return [
        {"name": f"n{index}", "op": op, "attrs": attrs, "port": port}
        for index, (op, attrs, port, *_) in enumerate(cases)
    ]


def _dtype_enum(name):
    from tensorflow.python.framework import dtypes

    return dtypes.as_dtype(name).as_datatype_enum


def _two_targets(model):
    """``gpu/*`` is the non-host side; everything else stays on the host."""
    from annc_partition.partition import PartitionUnitSpec

    return complete_spec(
        model,
        {"cpu": (), "gpu": (PartitionUnitSpec(kind="scope", id="gpu"),)},
        host="cpu",
        tags=("serve",),
    )


@unittest.skipUnless(HAS_TF, "TensorFlow is not installed")
class OpDefOutputTests(unittest.TestCase):
    """``observed_dtype()``: the node's evidence, then the OpDef, then unknown."""

    def _resolve(self, nodes):
        """``{(node name, port): dtype}`` for every node spec that names a port."""
        model = saved_model_pb2.SavedModel.FromString(build_model(nodes))
        graph_def = model.meta_graphs[0].graph_def
        view = GraphView.from_graph_def(graph_def)
        defs = node_defs(graph_def)
        return {
            (spec["name"], spec["port"]): observed_dtype(
                view.node(spec["name"]), defs[spec["name"]], spec["port"]
            )
            for spec in nodes
        }

    def test_registered_ops_are_typed_by_their_opdef(self):
        nodes = _named(OPDEF_OUTPUTS)
        self.assertEqual(
            self._resolve(nodes),
            {
                (spec["name"], spec["port"]): dtype
                for spec, (*_, dtype) in zip(nodes, OPDEF_OUTPUTS)
            },
        )

    def test_undetermined_outputs_stay_unknown(self):
        resolved = self._resolve(_named(UNDETERMINED_OUTPUTS))
        self.assertEqual(len(resolved), len(UNDETERMINED_OUTPUTS))
        self.assertEqual(set(resolved.values()), {None})

    def test_unregistered_ops_do_not_guess_from_type_attributes(self):
        nodes = [
            {"name": f"k{index}", "op": "ToyKernel", "attrs": attrs, "port": port}
            for index, (attrs, port, _) in enumerate(UNREGISTERED_OUTPUTS)
        ]
        self.assertEqual(
            self._resolve(nodes),
            {
                (spec["name"], spec["port"]): dtype
                for spec, (_, port, dtype) in zip(nodes, UNREGISTERED_OUTPUTS)
            },
        )


@unittest.skipUnless(HAS_TF, "TensorFlow is not installed")
class BoundaryDtypeTests(unittest.TestCase):
    """The partition stage and the communication plan state the same boundary tensor."""

    def setUp(self):
        self._temp = tempfile.TemporaryDirectory()
        self.addCleanup(self._temp.cleanup)
        self.directory = Path(self._temp.name)
        self.hardware = fixture_hardware(("cpu", "gpu"))

    def _design(self, nodes):
        """Resolve and validate ``gpu/*`` as the non-host side of a two-target cut."""
        model = SavedModelReader().read(write_inference_model(self.directory, nodes))
        resolver = PartitionSpecResolver(model, self.hardware)
        candidate = resolver.resolve(_two_targets(model))
        report = PartitionValidator().validate(
            candidate, resolver.view, model.graph_def, model.meta_graph,
            hardware=self.hardware,
        )
        return model, candidate, report

    def _codes(self, model, candidate):
        view = GraphView.from_graph_def(model.graph_def)
        return {
            entry.code for entry in PartitionValidator().validate(
                candidate, view, model.graph_def, hardware=self.hardware
            ).errors
        }

    def _plan(self, model, candidate, report):
        self.assertEqual(report.errors, ())
        return ValidatedPlan(candidate=candidate, report=report, graph_sha256=model.sha256,
                             tags=model.tags, model=model)

    def test_both_stages_agree_with_the_opdef(self):
        for op, attrs, operand, port, dtype, inputs in BOUNDARY_PRODUCERS:
            with self.subTest(op=op, port=port):
                model, candidate, report = self._design([
                    {"name": "input", "op": "Placeholder", "attrs": {"dtype": operand}},
                    {"name": "k", "op": "Const", "attrs": {"dtype": 3, "value": {"dtype": 3, "ints": [1]}}},
                    {"name": "cpu/op", "op": op,
                     "inputs": ["input" if item == "x" else item for item in inputs],
                     "attrs": {**attrs, "_output_shapes": [[2]] * (port + 1)}},
                    {"name": "gpu/post", "op": "Identity", "inputs": [f"cpu/op:{port}"],
                     "attrs": {"T": _dtype_enum(dtype)}},
                ])
                self.assertEqual(report.errors, ())
                self.assertEqual(
                    [(edge.dtype, edge.shape, edge.evidence) for edge in candidate.boundary_edges],
                    [(dtype, (2,), "observed")],
                )
                region, = CommunicationPlanner().plan(
                    model, self._plan(model, candidate, report)
                ).regions
                self.assertEqual(
                    [(item.tensor, item.dtype, item.shape) for item in region.inputs],
                    [(f"cpu/op:{port}", dtype, (2,))],
                )

    def test_opdef_default_sizes_decide_which_ports_exist(self):
        # A sizing attribute the node omits takes its OpDef default. A port
        # beyond what the defaults leave does not exist, whatever the type of
        # a last repeated output, and a legal port after empty arguments binds.
        model = SavedModelReader().read(write_model(self.directory, [
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 7}},
            {"name": "parse", "op": "ParseSequenceExample", "inputs": ["input"] * 3,
             "attrs": {"Ncontext_sparse": 0, "context_sparse_types": [], "Ncontext_dense": 1,
                       "Tcontext_dense": [1], "Nfeature_list_sparse": 0,
                       "feature_list_sparse_types": [], "feature_list_dense_types": []}},
            {"name": "parsed", "op": "ParseSequenceExampleV2", "inputs": ["input"] * 3,
             "attrs": {"Nfeature_list_dense": 1, "feature_list_dense_types": [1]}},
        ], name="defaults.pb"))
        for tensor in ("y=parse:0", "good=parsed:0"):
            self.assertEqual(interface_from_fetches(model, (tensor,)).outputs[0].dtype, "float32")
        with self.assertRaisesRegex(PartitionResolveError, "requests port 9"):
            interface_from_fetches(model, ("bad=parse:9",))

    def test_resource_read_can_cross_but_handle_flow_and_variant_cannot(self):
        for ref, dtype in (("read", 1), ("read:0", 1), ("ta:0", 20), ("ta:1", 1), ("read", 21)):
            with self.subTest(ref=ref, dtype=dtype):
                element_type = dtype if ref.startswith("read") else 1
                model, candidate, report = self._design([
                    {"name": "size", "op": "Placeholder", "attrs": {"dtype": 3}},
                    {"name": "indices", "op": "Placeholder", "attrs": {"dtype": 3}},
                    {"name": "ta", "op": "TensorArrayV3", "inputs": ["size"], "attrs": {"dtype": element_type}},
                    {"name": "read", "op": "TensorArrayGatherV3", "inputs": ["ta", "indices", "ta:1"],
                     "attrs": {"dtype": element_type}},
                    {"name": "gpu/out", "op": "Identity", "inputs": [ref], "attrs": {"T": dtype}},
                ])
                if ref.startswith("read") and dtype == 1:
                    self.assertEqual(report.errors, ())
                    edge, = candidate.boundary_edges
                    for bad in (replace(edge, dtype="int32"), replace(edge, evidence="unknown")):
                        self.assertIn("resource_crossing", self._codes(
                            model, replace(candidate, boundary_edges=(bad,))
                        ))
                else:
                    error, = report.errors
                    self.assertEqual((error.code, error.subject), ("resource_crossing", ref.split(":")[0]))
                    self.assertIn(ref, error.message)

    def test_a_reference_handle_is_never_transferred(self):
        # A queue handle is a reference to a string, not a string: read as one
        # it crossed the boundary and wrote a callee TensorFlow cannot import.
        model, candidate, report = self._design([
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 3}},
            {"name": "cpu/queue", "op": "FIFOQueue", "attrs": {"component_types": [3]}},
            {"name": "gpu/size", "op": "QueueSize", "inputs": ["cpu/queue"]},
            {"name": "gpu/out", "op": "AddV2", "inputs": ["gpu/size", "input"], "attrs": {"T": 3}},
        ])
        handle, = (edge for edge in candidate.boundary_edges if edge.source == "cpu/queue")
        self.assertEqual((handle.dtype, handle.evidence), ("string_ref", "observed"))
        with self.assertRaisesRegex(CommunicationCapabilityError, "transfers dtype 'string_ref'"):
            CommunicationInserter().insert(model, self._plan(model, candidate, report))

    def test_a_shape_attribute_of_another_operator_is_not_an_output_shape(self):
        # collective_ops.all_gather records shape=[0] on CollectiveGather; the
        # output is shaped like the input, so the attribute states no evidence.
        model, candidate, report = self._design([
            {"name": "x", "op": "Placeholder", "attrs": {"dtype": 1, "shape": [2, 3]}},
            {"name": "cpu/gather", "op": "CollectiveGather", "inputs": ["x"],
             "attrs": {"T": 1, "group_size": 1, "group_key": 1, "instance_key": 1, "shape": [0]}},
            {"name": "gpu/post", "op": "Identity", "inputs": ["cpu/gather"], "attrs": {"T": 1}},
        ])
        edge, = candidate.boundary_edges
        self.assertEqual((edge.dtype, edge.shape), ("float32", None))
        self.assertEqual(
            (candidate.metrics.known_boundary_bytes, candidate.metrics.unknown_shape_count), (0, 1)
        )
        region, = CommunicationPlanner().plan(model, self._plan(model, candidate, report)).regions
        self.assertIsNone(region.inputs[0].shape)

    def test_comparison_result_crosses_as_bool(self):
        import tensorflow as tf
        from tensorflow.core.framework import types_pb2

        model, candidate, report = self._design(EQUAL_GRAPH)
        self.assertEqual(report.errors, ())
        # A placeholder states its shape in ``shape``; the comparison has none.
        self.assertEqual(
            {edge.tensor: (edge.dtype, edge.shape) for edge in candidate.boundary_edges},
            {"cpu/eq": ("bool", None), "a": ("float32", (2, 3)), "b": ("float32", (2, 3))},
        )
        plan = self._plan(model, candidate, report)
        connected = CommunicationInserter().insert(model, plan)
        call, = connected.plan.calls
        self.assertEqual(
            {item.caller_tensor: item.dtype for item in call.inputs},
            {"a:0": "float32", "b:0": "float32", "cpu/eq:0": "bool"},
        )
        out = self.directory / "out"
        write_partitioned_model(model, plan, out, connected=connected)
        caller = saved_model_pb2.SavedModel()
        caller.ParseFromString(connected.model("cpu").saved_model_bytes)
        node = next(item for item in caller.meta_graphs[0].graph_def.node if item.op == "AnncRemoteCall")
        self.assertEqual(list(node.attr["Tinputs"].list.type)[2], types_pb2.DT_BOOL)
        # TensorFlow itself accepts the rewritten callee: its type check demands
        # bool for the condition the plan used to declare with the operands' type.
        condition = next(item for item in call.inputs if item.caller_tensor == "cpu/eq:0")
        with tf.Graph().as_default() as graph:
            with tf.compat.v1.Session(graph=graph) as session:
                tf.compat.v1.saved_model.loader.load(session, ["serve"], str(out / "gpu"))
        self.assertEqual(graph.get_tensor_by_name(condition.callee_tensor + ":0").dtype, tf.bool)

    def test_an_input_attribute_is_not_an_output_dtype(self):
        model, candidate, report = self._design([
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "cpu/gather", "op": "GatherV2", "inputs": ["input"], "attrs": {"T": 1}},
            {"name": "gpu/post", "op": "Identity", "inputs": ["cpu/gather"], "attrs": {"T": 1}},
        ])
        gathered, = candidate.boundary_edges
        self.assertEqual((gathered.dtype, gathered.evidence), (None, "unknown"))
        self.assertEqual(
            [(entry.code, entry.subject, entry.message) for entry in report.errors],
            [("boundary_dtype_unknown", "cpu/gather", f"producer 'cpu/gather' {UNKNOWN}")],
        )

    def test_boundary_dtype_must_match_the_consumer_input(self):
        model, candidate, report = self._design([
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "cpu/flag", "op": "Identity", "inputs": ["input"], "attrs": {"T": 1}},
            {"name": "cpu/shape", "op": "Shape", "inputs": ["input"], "attrs": {"T": 1}},
            {"name": "gpu/a", "op": "Identity", "inputs": ["input"], "attrs": {"T": 1}},
            # The control input occupies NodeDef slot 0; the shape feeds data input 1.
            {"name": "gpu/mul", "op": "Mul", "inputs": ["^cpu/flag", "gpu/a", "cpu/shape"],
             "attrs": {"T": 1}},
        ])
        self.assertEqual(
            [(entry.code, entry.subject, entry.message) for entry in report.errors],
            [("boundary_dtype_conflict", "cpu/shape",
              "consumer 'gpu/mul' expects float32 at input 1, but producer "
              "'cpu/shape' exposes int32 for boundary tensor 'cpu/shape'")],
        )
        # A candidate claiming the control slot as a data edge is an edge
        # mismatch, not a dtype conflict: the slot types no input.
        control, = (edge for edge in candidate.boundary_edges if edge.control)
        claimed = replace(control, control=False, dtype="int32", evidence="observed")
        codes = self._codes(model, replace(candidate, boundary_edges=(claimed,)))
        self.assertEqual(codes, {"boundary_edge_mismatch"})

    def test_an_untypeable_consumer_side_is_not_a_conflict(self):
        # ToyKernel is not registered, this GatherV2 lacks ``Tparams`` and the
        # last Identity names a dtype this runtime does not know: none of them
        # states an input type, so nothing contradicts int32.
        _, candidate, report = self._design([
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "cpu/shape", "op": "Shape", "inputs": ["input"], "attrs": {"T": 1}},
            {"name": "gpu/kernel", "op": "ToyKernel", "inputs": ["cpu/shape"], "attrs": {"T": 1}},
            {"name": "gpu/gather", "op": "GatherV2", "inputs": ["cpu/shape"], "attrs": {"Tindices": 3}},
            {"name": "gpu/foreign", "op": "Identity", "inputs": ["cpu/shape"], "attrs": {"T": 0x7FFFFFFF}},
        ])
        self.assertEqual({edge.dtype for edge in candidate.boundary_edges}, {"int32"})
        self.assertEqual(report.errors, ())


if __name__ == "__main__":
    unittest.main()
