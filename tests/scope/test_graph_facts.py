"""Original graph ports provide the facts Scope decisions need."""
from types import SimpleNamespace
import unittest

from tensorflow.core.framework import graph_pb2, types_pb2

from annc_partition.reader.graph import GraphEdge, GraphNode, GraphView, OpCategory
from annc_partition.partition.scope.graph_facts import (
    _raw_edge, resource_owners, transferable_output,
)


def view(nodes, edges=()):
    return GraphView("test", {item.name: item for item in nodes}, tuple(edges),
                     SimpleNamespace(definitions=(), call_sites=()))


def fact_node(name, op, category, *, inputs=(), outputs=(), described=False, colocated=()):
    return GraphNode(name, op, category, None, "", tuple(inputs), tuple(outputs),
                     described=described, colocated_with=tuple(colocated))


class GraphFactsTests(unittest.TestCase):
    def test_colocation_and_registered_input_ports_are_read_from_graph_facts(self):
        graph_def = graph_pb2.GraphDef()
        placeholder = graph_def.node.add(name="x", op="Placeholder")
        placeholder.attr["dtype"].type = types_pb2.DT_FLOAT
        add = graph_def.node.add(name="sum", op="AddN", input=["x", "x", "x"])
        add.attr["T"].type = types_pb2.DT_FLOAT
        add.attr["N"].i = 3
        add.attr["_class"].list.s.extend([b"loc:@x", b"loc:@absent", b"other"])
        identity_n = graph_def.node.add(name="tuple", op="IdentityN", input=["x", "x"])
        identity_n.attr["T"].list.type.extend([types_pb2.DT_FLOAT, types_pb2.DT_INT32])
        defaulted = graph_def.node.add(name="defaulted", op="BroadcastGradientArgs", input=["x", "x"])

        graph = GraphView.from_graph_def(graph_def)
        self.assertEqual(graph.nodes["sum"].input_dtypes, ("float32",) * 3)
        self.assertEqual(graph.nodes["tuple"].input_dtypes, ("float32", "int32"))
        self.assertEqual(graph.nodes["defaulted"].input_dtypes, ("int32", "int32"))
        self.assertEqual(graph.nodes["sum"].colocated_with, ("absent", "x"))
        self.assertIsInstance(graph.nodes["sum"].colocated_with, tuple)

    def test_ref_and_resource_inputs_are_raw_but_numeric_dereference_is_not(self):
        graph_def = graph_pb2.GraphDef()
        ref = graph_def.node.add(name="ref", op="VariableV2")
        ref.attr["dtype"].type = types_pb2.DT_FLOAT
        assign = graph_def.node.add(name="assign", op="Assign", input=["ref", "value"])
        assign.attr["T"].type = types_pb2.DT_FLOAT
        value = graph_def.node.add(name="value", op="Placeholder")
        value.attr["dtype"].type = types_pb2.DT_FLOAT
        handle = graph_def.node.add(name="handle", op="VarHandleOp")
        handle.attr["dtype"].type = types_pb2.DT_FLOAT
        read = graph_def.node.add(name="read", op="ReadVariableOp", input=["handle"])
        read.attr["dtype"].type = types_pb2.DT_FLOAT
        numeric = graph_def.node.add(name="numeric", op="Identity", input=["^value", "ref"])
        numeric.attr["T"].type = types_pb2.DT_FLOAT
        graph = GraphView.from_graph_def(graph_def)

        assign_edge = next(edge for edge in graph.edges if edge.target == "assign" and edge.source == "ref")
        read_edge = next(edge for edge in graph.edges if edge.target == "read")
        self.assertEqual(graph.output_dtype("ref", 0), "float32_ref")
        self.assertEqual(graph.nodes["assign"].input_dtypes, ("float32_ref", "float32"))
        self.assertEqual(graph.output_dtype("handle", 0), "resource")
        self.assertEqual(graph.nodes["read"].input_dtypes, ("resource",))
        self.assertTrue(_raw_edge(graph, assign_edge))
        self.assertTrue(_raw_edge(graph, read_edge))
        self.assertFalse(_raw_edge(graph, next(edge for edge in graph.edges if edge.target == "numeric" and not edge.control)))
        self.assertFalse(_raw_edge(graph, next(edge for edge in graph.edges if edge.control)))

        source = fact_node("custom", "UnknownCustom", OpCategory.CUSTOM, outputs=("float32_ref",))
        numeric = fact_node("numeric", "UnknownConsumer", OpCategory.CUSTOM, inputs=("float32",))
        numeric_view = view((source, numeric), (GraphEdge("custom:0", "custom", "numeric", 0, False),))
        self.assertFalse(_raw_edge(numeric_view, numeric_view.edges[0]))

    def test_output_port_facts_preserve_explicit_facts_and_unknown_width_precision(self):
        graph_def = graph_pb2.GraphDef()
        split = graph_def.node.add(name="split", op="Split")
        split.attr["T"].type = types_pb2.DT_INT64
        graph_def.node.add(name="consumer", op="Identity", input=["split:3"]).attr["T"].type = types_pb2.DT_INT64
        graph_def.node.add(name="unknown", op="UndeclaredCustom").attr["T"].type = types_pb2.DT_FLOAT
        before = graph_def.SerializeToString(deterministic=True)
        graph = GraphView.from_graph_def(graph_def)
        self.assertEqual(graph.nodes["split"].output_dtypes, ())
        self.assertEqual(graph.output_dtype("split", 0), "int64")
        self.assertEqual(graph.output_dtype("split", 3), "int64")
        self.assertIsNone(graph.output_dtype("consumer", 1))
        self.assertIsNone(graph.output_dtype("unknown", 0))
        self.assertIsNone(graph.output_dtype("absent", 0))
        self.assertEqual(graph.output_dtype_facts("unknown"), ((0, None),))
        self.assertIsInstance(graph.output_dtype_facts("split"), tuple)
        self.assertEqual(graph_def.SerializeToString(deterministic=True), before)
        split.attr["T"].type = types_pb2.DT_RESOURCE
        self.assertEqual(graph.output_dtype("split", 3), "int64")

    def test_transferable_output_requires_known_value_fact(self):
        edge = GraphEdge("source:0", "source", "sink", 0, False)
        known = view((fact_node("source", "PublicCustom", OpCategory.CUSTOM,
                                outputs=("float32",), described=True),
                      fact_node("sink", "Identity", OpCategory.STANDARD)))
        unknown = view((fact_node("source", "PublicCustom", OpCategory.CUSTOM,
                                  outputs=("float32",)),
                        fact_node("sink", "Identity", OpCategory.STANDARD)))
        state = view((fact_node("source", "PublicCustom", OpCategory.CUSTOM,
                                outputs=("resource",), described=True),
                      fact_node("sink", "Identity", OpCategory.STANDARD)))
        self.assertTrue(transferable_output(known, edge))
        self.assertFalse(transferable_output(unknown, edge))
        self.assertFalse(transferable_output(state, edge))
        self.assertFalse(transferable_output(known, GraphEdge("^source", "source", "sink", 0, True)))
        self.assertFalse(transferable_output(known, GraphEdge("source:1", "source", "sink", 0, False)))
        for op, category, outputs, expected in (
            ("ReadVariableOp", OpCategory.RESOURCE, ("float32",), True),
            ("Assign", OpCategory.RESOURCE, ("float32",), False),
            ("Identity", OpCategory.STANDARD, ("float32",), False),
            ("PublicCustom", OpCategory.CUSTOM, (), False),
        ):
            with self.subTest(op=op):
                graph = view((fact_node("source", op, category, outputs=outputs, described=True),))
                self.assertEqual(transferable_output(graph, edge), expected)

    def test_shared_resource_ownership_is_derived_without_mutating_inputs(self):
        graph_def = graph_pb2.GraphDef()
        variable = graph_def.node.add(name="weight", op="VariableV2")
        variable.attr["dtype"].type = types_pb2.DT_FLOAT
        write = graph_def.node.add(name="writer", op="Assign", input=["weight", "value"])
        write.attr["T"].type = types_pb2.DT_FLOAT
        value = graph_def.node.add(name="value", op="Placeholder")
        value.attr["dtype"].type = types_pb2.DT_FLOAT
        graph = GraphView.from_graph_def(graph_def)
        infrastructure = {"weight"}
        node_devices = {"writer": "cpu0"}
        devices = {"cpu0": SimpleNamespace(id="cpu0", machine_id="machine0")}
        before = (set(infrastructure), dict(node_devices), dict(devices))

        owners = resource_owners(graph, infrastructure, node_devices, devices)

        self.assertEqual(owners, [{"node": "weight", "family_nodes": ["weight"],
                                  "consumer_nodes": ["writer"], "consumer_machines": ["machine0"],
                                  "consumer_devices": ["cpu0"], "owner_machine": "machine0",
                                  "owner_device": "cpu0"}])
        self.assertEqual((infrastructure, node_devices, devices), before)

    def test_numeric_reads_do_not_claim_state_and_multiple_raw_devices_are_unresolved(self):
        graph_def = graph_pb2.GraphDef()
        graph_def.node.add(name="weight", op="VariableV2").attr["dtype"].type = types_pb2.DT_FLOAT
        graph_def.node.add(name="read", op="Identity", input=["weight"]).attr["T"].type = types_pb2.DT_FLOAT
        graph_def.node.add(name="use", op="Identity", input=["read"]).attr["T"].type = types_pb2.DT_FLOAT
        devices = {"cpu0": SimpleNamespace(machine_id="host"), "gpu0": SimpleNamespace(machine_id="remote")}
        graph = GraphView.from_graph_def(graph_def)
        owners = resource_owners(graph, {"weight", "read"}, {"use": "gpu0"}, devices)
        self.assertEqual(owners[0]["family_nodes"], ["read", "weight"])
        self.assertEqual(owners[0]["consumer_nodes"], [])
        self.assertIsNone(owners[0]["owner_device"])
        for name in ("first", "second"):
            graph_def.node.add(name=name, op="Assign", input=["weight", "use"]).attr["T"].type = types_pb2.DT_FLOAT
        graph = GraphView.from_graph_def(graph_def)
        owners = resource_owners(graph, {"weight", "read"},
                                 {"first": "cpu0", "second": "gpu0"}, devices)
        self.assertEqual(owners[0]["consumer_nodes"], ["first", "second"])
        self.assertEqual(owners[0]["consumer_devices"], ["cpu0", "gpu0"])
        self.assertIsNone(owners[0]["owner_machine"])
        self.assertIsNone(owners[0]["owner_device"])
