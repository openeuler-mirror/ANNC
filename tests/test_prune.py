"""SignatureDef-liveness pruning of dead inference nodes."""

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
        targets=(TargetSpec("cpu", ()), TargetSpec("gpu", ())),
        host="cpu",
        unassigned="cpu",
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

    def test_live_loop_keeps_unused_exit_and_dead_loop_is_pruned(self):
        import tensorflow as tf
        from tensorflow.core.protobuf import saved_model_pb2

        saved = saved_model_pb2.SavedModel()
        meta = saved.meta_graphs.add()
        with tf.Graph().as_default():
            v2 = tf.compat.v1.control_flow_v2_enabled()
            tf.compat.v1.disable_control_flow_v2()
            try:
                x = tf.compat.v1.placeholder(tf.int32, shape=())

                def loop(name):
                    return tf.compat.v1.while_loop(
                        lambda i, y: i < 3, lambda i, y: (i + 1, y + 1),
                        (tf.constant(0), x), name=name,
                    )

                unused, output = loop("live")
                loop("dead")
                meta.CopyFrom(tf.compat.v1.train.export_meta_graph())
            finally:
                if v2:
                    tf.compat.v1.enable_control_flow_v2()
        meta.meta_info_def.tags.append("serve")
        signature = meta.signature_def["serving_default"]
        signature.inputs["x"].name = x.name
        signature.outputs["y"].name = output.name
        model = self._model(saved.SerializeToString())
        pruned, removed = prune_dead_nodes(model)
        self.assertNotIn(unused.op.name, removed)
        self.assertTrue(any(n.startswith("dead/") for n in removed))
        self.assertEqual(len(pruned.meta_graph.collection_def["while_context"].bytes_list.value), 1)
        with tf.Graph().as_default():
            tf.compat.v1.train.import_meta_graph(pruned.meta_graph)

        from annc_partition.communication.transform import (
            CommunicationTransformError, _filter_collections,
        )

        present = {n.name for n in pruned.graph_def.node}
        with self.assertRaisesRegex(CommunicationTransformError, unused.op.name):
            _filter_collections(pruned.meta_graph, present - {unused.op.name})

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
