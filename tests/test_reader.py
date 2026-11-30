"""SavedModel reading and copy-isolation checks."""

import hashlib
import tempfile
import unittest
from pathlib import Path

try:
    import tensorflow  # noqa: F401
    from tensorflow.core.protobuf import saved_model_pb2

    HAS_TF = True
except ImportError:
    HAS_TF = False

from annc_partition.reader import ModelReadError, SavedModelReader


def _add_meta_graph(model, tags, node_name):
    meta = model.meta_graphs.add()
    meta.meta_info_def.tags.extend(tags)
    meta.meta_info_def.tensorflow_version = "source-version"
    node = meta.graph_def.node.add()
    node.name = node_name
    node.op = "Placeholder"
    meta.collection_def["inputs"].node_list.value.append(f"{node_name}:0")
    meta.signature_def["serving"].inputs["features"].name = f"{node_name}:0"
    return meta


@unittest.skipUnless(HAS_TF, "TensorFlow is not installed")
class SavedModelReaderTests(unittest.TestCase):
    def write_model(self, directory, model):
        data = model.SerializeToString()
        path = Path(directory) / "model.pb"
        path.write_bytes(data)
        return str(path), data

    def test_single_meta_graph_preserves_file_facts(self):
        model = saved_model_pb2.SavedModel()
        model.saved_model_schema_version = 1
        _add_meta_graph(model, ["serve"], "x")

        with tempfile.TemporaryDirectory() as directory:
            path, data = self.write_model(directory, model)
            file = SavedModelReader().read(path)

        self.assertEqual(file.path, path)
        self.assertEqual(file.sha256, hashlib.sha256(data).hexdigest())
        self.assertEqual(file.size_bytes, len(data))
        self.assertEqual(file.meta_graph_index, 0)
        self.assertEqual(file.tags, ("serve",))
        self.assertEqual(file.signature_count, 1)

    def test_tags_select_meta_graph_and_copy_preserves_whole_model(self):
        model = saved_model_pb2.SavedModel()
        model.saved_model_schema_version = 1
        _add_meta_graph(model, ["serve", "cpu"], "cpu_source")
        _add_meta_graph(model, ["serve", "gpu"], "gpu_source")

        with tempfile.TemporaryDirectory() as directory:
            path, _ = self.write_model(directory, model)
            file = SavedModelReader().read(path, tags={"gpu", "serve"})
            copied = file.copy_saved_model()

        self.assertEqual(file.meta_graph_index, 1)
        self.assertEqual(file.tags, ("serve", "gpu"))
        self.assertEqual(copied.saved_model_schema_version, 1)
        self.assertEqual(len(copied.meta_graphs), 2)
        self.assertEqual(copied.meta_graphs[0].graph_def.node[0].name, "cpu_source")
        self.assertEqual(copied.meta_graphs[1].graph_def.node[0].name, "gpu_source")
        selected = copied.meta_graphs[1]
        self.assertEqual(selected.meta_info_def.tensorflow_version, "source-version")
        self.assertEqual(
            selected.collection_def["inputs"].node_list.value[0], "gpu_source:0"
        )
        self.assertEqual(
            selected.signature_def["serving"].inputs["features"].name,
            "gpu_source:0",
        )

    def test_meta_graph_selection_rejects_missing_unmatched_and_ambiguous_tags(self):
        model = saved_model_pb2.SavedModel()
        _add_meta_graph(model, ["serve", "cpu"], "cpu")
        _add_meta_graph(model, ["serve", "gpu"], "gpu")

        with tempfile.TemporaryDirectory() as directory:
            path, _ = self.write_model(directory, model)
            reader = SavedModelReader()
            with self.assertRaisesRegex(ModelReadError, "multiple MetaGraphDefs"):
                reader.read(path)
            with self.assertRaisesRegex(ModelReadError, "no MetaGraphDef matches"):
                reader.read(path, tags={"missing"})

            _add_meta_graph(model, ["serve", "gpu"], "duplicate_gpu")
            duplicate_path, _ = self.write_model(directory, model)
            with self.assertRaisesRegex(ModelReadError, "ambiguous"):
                reader.read(duplicate_path, tags={"serve", "gpu"})

    def test_single_string_tags_are_rejected_instead_of_split_into_characters(self):
        model = saved_model_pb2.SavedModel()
        _add_meta_graph(model, ["s", "e", "r", "v"], "character_tags")

        with tempfile.TemporaryDirectory() as directory:
            path, _ = self.write_model(directory, model)
            with self.assertRaisesRegex(ModelReadError, "single string"):
                SavedModelReader().read(path, tags="serve")

    def test_empty_tags_select_only_an_untagged_meta_graph(self):
        model = saved_model_pb2.SavedModel()
        _add_meta_graph(model, ["serve"], "tagged")
        _add_meta_graph(model, [], "untagged")

        with tempfile.TemporaryDirectory() as directory:
            path, _ = self.write_model(directory, model)
            file = SavedModelReader().read(path, tags=())

        self.assertEqual(file.meta_graph_index, 1)
        self.assertEqual(file.tags, ())
        self.assertEqual(file.graph_def.node[0].name, "untagged")

    def test_output_copies_are_independent_of_each_other_and_analysis(self):
        model = saved_model_pb2.SavedModel()
        _add_meta_graph(model, ["serve"], "original")

        with tempfile.TemporaryDirectory() as directory:
            path, _ = self.write_model(directory, model)
            file = SavedModelReader().read(path)
            file.graph_def.node[0].name = "analysis_mutation"
            cpu = file.copy_saved_model()
            gpu = file.copy_saved_model()
            selected = file.copy_meta_graph()

        cpu.meta_graphs[0].graph_def.node[0].name = "cpu_mutation"
        selected.graph_def.node[0].name = "selected_mutation"
        self.assertEqual(gpu.meta_graphs[0].graph_def.node[0].name, "original")
        self.assertEqual(
            file.copy_saved_model().meta_graphs[0].graph_def.node[0].name,
            "original",
        )
        self.assertEqual(file.copy_meta_graph().graph_def.node[0].name, "original")


if __name__ == "__main__":
    unittest.main()
