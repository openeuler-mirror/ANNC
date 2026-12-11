"""SignatureDef-liveness pruning of dead inference nodes."""

from tests.partition_fixtures import target_spec

import tempfile
import unittest
from pathlib import Path

from annc_partition.partition import PartitionSpec, TargetSpec
from annc_partition.partition.prune import prune_dead_nodes
from annc_partition.reader import SavedModelReader
from annc_partition.reader.graph import GraphView, signature_live_nodes

try:
    import tensorflow  # noqa: F401

    HAS_TF = True
except ImportError:
    HAS_TF = False

if HAS_TF:
    try:
        from tests.helpers import build_model
    except ImportError:
        from helpers import build_model


def _spec(model):
    return PartitionSpec(
        graph_sha256=model.sha256,
        targets=(target_spec("cpu"), target_spec("gpu")),
        host="cpu",

        tags=("serve",),
    )


@unittest.skipUnless(HAS_TF, "TensorFlow is not installed")
class PruneTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.directory = Path(self._tmp.name)

    def _model(self, data, name="model.pb"):
        path = self.directory / name
        path.write_bytes(data)
        return SavedModelReader().read(str(path))

    @staticmethod
    def _bytes(nodes, signature=None, object_graph=False, extras=False):
        from tensorflow.core.protobuf import saved_model_pb2

        saved = saved_model_pb2.SavedModel()
        saved.ParseFromString(build_model(nodes, signature=signature))
        meta = saved.meta_graphs[0]
        if object_graph:
            meta.object_graph_def.SetInParent()
        if extras:
            from tensorflow.core.framework import variable_pb2
            from tensorflow.core.protobuf import control_flow_pb2

            meta.graph_def.library.SetInParent()
            meta.graph_def.versions.SetInParent()
            meta.collection_def["live"].node_list.value.append("input")
            meta.collection_def["dead"].node_list.value.append("dead/out")
            meta.collection_def["refs"].bytes_list.value.extend(
                [b"input:0", b"^input", b"dead/out:0"]
            )
            meta.collection_def["dead_refs"].bytes_list.value.append(
                b"dead/out:0"
            )
            variable = variable_pb2.VariableDef()
            variable.variable_name = "v"
            variable.initial_value_name = "v/initial_value"
            meta.collection_def["serialized_vars"].bytes_list.value.append(
                variable.SerializeToString()
            )
            cond = control_flow_pb2.CondContextDef()
            cond.context_name = "cond"
            meta.collection_def["cond_context"].bytes_list.value.append(
                cond.SerializeToString()
            )
            while_def = control_flow_pb2.WhileContextDef()
            while_def.context_name = "while"
            meta.collection_def["while_context"].bytes_list.value.append(
                while_def.SerializeToString()
            )
            meta.collection_def["empty"].SetInParent()
            meta.collection_def["ints"].int64_list.value.append(7)
            meta.collection_def["floats"].float_list.value.append(0.5)
        return saved.SerializeToString()

    @staticmethod
    def _nodes():
        return [
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "out", "op": "Identity", "inputs": ["input"],
             "attrs": {"T": 1}},
            {"name": "dead/out", "op": "Identity", "inputs": ["input"],
             "attrs": {"T": 1}},
        ]

    @staticmethod
    def _signature():
        return {
            "inputs": {"x": ("input:0", 1)},
            "outputs": {"y": ("out:0", 1)},
        }

    def test_no_signature_is_not_pruned(self):
        model = self._model(self._bytes(self._nodes()), "no-signature.pb")
        self.assertIsNone(
            signature_live_nodes(
                GraphView.from_graph_def(model.graph_def), model.meta_graph
            )
        )
        pruned, dropped = prune_dead_nodes(model, _spec(model))
        self.assertIs(pruned, model)
        self.assertEqual(dropped, ())

    def test_signature_without_outputs_is_not_pruned(self):
        signature = {"inputs": {"x": ("input:0", 1)}, "outputs": {}}
        model = self._model(
            self._bytes(self._nodes(), signature=signature),
            "input-only.pb",
        )
        self.assertIsNone(
            signature_live_nodes(
                GraphView.from_graph_def(model.graph_def), model.meta_graph
            )
        )
        pruned, dropped = prune_dead_nodes(model, _spec(model))
        self.assertIs(pruned, model)
        self.assertEqual(dropped, ())

    def test_object_graph_skips_pruning(self):
        model = self._model(
            self._bytes(
                self._nodes(),
                signature=self._signature(),
                object_graph=True,
            ),
            "object-graph.pb",
        )
        with self.assertLogs(
            "annc_partition.partition.prune", level="WARNING"
        ):
            pruned, dropped = prune_dead_nodes(model, _spec(model))
        self.assertIs(pruned, model)
        self.assertEqual(dropped, ())

    def test_all_live_nodes_return_original(self):
        nodes = [
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "out", "op": "Identity", "inputs": ["input"],
             "attrs": {"T": 1}},
        ]
        model = self._model(
            self._bytes(nodes, signature=self._signature()),
            "all-live.pb",
        )
        pruned, dropped = prune_dead_nodes(model, _spec(model))
        self.assertIs(pruned, model)
        self.assertEqual(dropped, ())

    def test_colocation_anchors_and_their_dependencies_are_retained(self):
        nodes = self._nodes() + [
            {"name": "anchor/input", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "anchor/control", "op": "NoOp"},
            {"name": "anchor", "op": "Identity",
             "inputs": ["anchor/input", "^anchor/control"],
             "attrs": {"T": 1, "_class": [b"loc:@anchor/next"]}},
            {"name": "anchor/next", "op": "NoOp",
             "attrs": {"_class": [b"loc:@anchor"]}},
        ]
        nodes[1]["attrs"]["_class"] = [b"loc:@anchor"]
        model = self._model(self._bytes(nodes, signature=self._signature()))
        original = model.copy_saved_model().SerializeToString(deterministic=True)

        pruned, dropped = prune_dead_nodes(model, _spec(model))

        self.assertEqual(dropped, ("dead/out",))
        self.assertEqual(
            {node.name for node in pruned.graph_def.node},
            {node["name"] for node in nodes} - {"dead/out"},
        )
        out = next(node for node in pruned.graph_def.node if node.name == "out")
        self.assertEqual(list(out.attr["_class"].list.s), [b"loc:@anchor"])
        self.assertEqual(
            model.copy_saved_model().SerializeToString(deterministic=True), original
        )
        repeated, repeated_dropped = prune_dead_nodes(pruned, _spec(pruned))
        self.assertIs(repeated, pruned)
        self.assertEqual(repeated_dropped, ())

    def test_collection_tensor_references_follow_their_retained_nodes(self):
        from tensorflow.core.protobuf import saved_model_pb2

        saved = saved_model_pb2.SavedModel()
        saved.ParseFromString(self._bytes(self._nodes(), signature=self._signature()))
        meta = saved.meta_graphs[0]
        meta.collection_def["tensors"].node_list.value.extend(
            ["input:0", "out:0", "dead/out:0"]
        )
        meta.collection_def["dead_tensors"].node_list.value.append("dead/out:0")
        model = self._model(saved.SerializeToString())

        pruned, dropped = prune_dead_nodes(model, _spec(model))

        self.assertEqual(dropped, ("dead/out",))
        self.assertEqual(
            list(pruned.meta_graph.collection_def["tensors"].node_list.value),
            ["input:0", "out:0"],
        )
        self.assertNotIn("dead_tensors", pruned.meta_graph.collection_def)
        self.assertEqual(
            list(model.meta_graph.collection_def["tensors"].node_list.value),
            ["input:0", "out:0", "dead/out:0"],
        )

    def test_dead_nodes_collections_and_library_are_pruned(self):
        model = self._model(
            self._bytes(
                self._nodes(),
                signature=self._signature(),
                extras=True,
            ),
            "dead.pb",
        )
        pruned, dropped = prune_dead_nodes(model, _spec(model))
        self.assertIsNot(pruned, model)
        self.assertEqual(dropped, ("dead/out",))
        names = {node.name for node in pruned.graph_def.node}
        self.assertIn("input", names)
        self.assertIn("out", names)
        self.assertNotIn("dead/out", names)
        self.assertTrue(pruned.graph_def.HasField("library"))
        self.assertTrue(pruned.graph_def.HasField("versions"))
        meta = pruned.meta_graph
        self.assertEqual(list(meta.collection_def["live"].node_list.value), [
            "input"
        ])
        self.assertEqual(
            list(meta.collection_def["refs"].bytes_list.value),
            [b"input:0", b"^input", b"dead/out:0"],
        )
        self.assertEqual(
            list(meta.collection_def["dead_refs"].bytes_list.value),
            [b"dead/out:0"],
        )
        self.assertTrue(
            meta.collection_def["serialized_vars"].bytes_list.value
        )
        self.assertTrue(
            meta.collection_def["cond_context"].bytes_list.value
        )
        self.assertTrue(
            meta.collection_def["while_context"].bytes_list.value
        )
        self.assertEqual(
            list(meta.collection_def["ints"].int64_list.value), [7]
        )
        self.assertEqual(
            list(meta.collection_def["floats"].float_list.value), [0.5]
        )
        self.assertNotIn("dead", meta.collection_def)
        self.assertNotIn("empty", meta.collection_def)
        self.assertEqual(
            meta.signature_def["serving_default"].outputs["y"].name, "out:0"
        )

        self.assertNotIn("dead/producer", dropped)


if __name__ == "__main__":
    unittest.main()
