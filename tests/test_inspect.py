"""Static inspection checks using synthetic SavedModel protobufs."""

import tempfile
import unittest
from pathlib import Path

try:
    import tensorflow  # noqa: F401
    from tensorflow.core.framework import types_pb2
    from tensorflow.core.protobuf import saved_model_pb2

    HAS_TF = True
except ImportError:
    HAS_TF = False

from annc_partition.reader import InspectError, inspect_path


def _make_saved_model(nodes):
    model = saved_model_pb2.SavedModel()
    model.saved_model_schema_version = 1
    meta = model.meta_graphs.add()
    meta.meta_info_def.tags.append("serve")
    for spec in nodes:
        node = meta.graph_def.node.add()
        node.name = spec["name"]
        node.op = spec["op"]
        node.input.extend(spec.get("inputs", ()))
        attrs = spec.get("attrs", {})
        if "InputTypes" in attrs:
            node.attr["InputTypes"].list.type.extend(attrs["InputTypes"])
        if "OutputTypes" in attrs:
            node.attr["OutputTypes"].list.type.extend(attrs["OutputTypes"])
        if "NameList" in attrs:
            node.attr["NameList"].list.s.extend(
                value.encode() for value in attrs["NameList"]
            )
        if "embedding_name" in attrs:
            node.attr["embedding_name"].s = attrs["embedding_name"].encode()
    return model


@unittest.skipUnless(HAS_TF, "TensorFlow is not installed")
class InspectTests(unittest.TestCase):
    def write_model(self, directory: str, name: str, nodes) -> str:
        path = Path(directory) / name
        path.write_bytes(_make_saved_model(nodes).SerializeToString())
        return str(path)

    def test_single_model_reports_ops_devices_and_custom_op(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_model(
                directory,
                "model.pb",
                [
                    {"name": "x", "op": "Placeholder"},
                    {"name": "y", "op": "Identity", "inputs": ["x"]},
                    {
                        "name": "main/PrivateCustomOp",
                        "op": "PrivateCustomOp",
                        "inputs": ["x"],
                        "attrs": {
                            "InputTypes": [types_pb2.DT_FLOAT],
                            "OutputTypes": [types_pb2.DT_FLOAT],
                            "NameList": ["feature"],
                            "embedding_name": "gpu_test",
                        },
                    },
                    {
                        "name": "z",
                        "op": "Identity",
                        "inputs": ["main/PrivateCustomOp"],
                    },
                ],
            )
            report = inspect_path(path)["models"][0]

        self.assertEqual(report["node_count"], 4)
        self.assertEqual(report["op_count"], 3)
        self.assertEqual(report["placeholders"], ["x"])
        self.assertEqual(report["custom_ops"], ["PrivateCustomOp"])
        self.assertNotIn("remote_calls", report)
        self.assertTrue(any("SignatureDef" in item for item in report["warnings"]))

    def test_graphdef_only_input_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "graph.pb"
            path.write_bytes(b"\x0a\x04node")
            with self.assertRaises(InspectError):
                inspect_path(str(path))

    def test_multiple_meta_graphs_require_an_explicit_tag_selection(self):
        model = _make_saved_model([{"name": "serve_node", "op": "Placeholder"}])
        meta = model.meta_graphs.add()
        meta.meta_info_def.tags.append("test")
        node = meta.graph_def.node.add()
        node.name = "test_node"
        node.op = "Placeholder"

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pb"
            path.write_bytes(model.SerializeToString())
            with self.assertRaises(InspectError):
                inspect_path(str(path))
            report = inspect_path(str(path), tags={"test"})

        selected = report["models"][0]
        self.assertEqual(selected["tags"], ["test"])
        self.assertEqual(selected["node_count"], 1)
        self.assertEqual(selected["placeholders"], ["test_node"])

    def test_single_string_tags_are_rejected(self):
        model = saved_model_pb2.SavedModel()
        meta = model.meta_graphs.add()
        meta.meta_info_def.tags.extend(["t", "e", "s"])
        node = meta.graph_def.node.add()
        node.name = "character_tags"
        node.op = "Placeholder"

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pb"
            path.write_bytes(model.SerializeToString())
            with self.assertRaisesRegex(InspectError, "single string"):
                inspect_path(str(path), tags="test")


if __name__ == "__main__":
    unittest.main()
