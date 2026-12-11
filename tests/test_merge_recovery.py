"""Offline recovery planning and file-discovery contracts; no graph execution."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from tensorflow import bool as tf_bool, float32, int32, string

from annc_partition.cli import Cli
from annc_partition.merge import MergeError, merge_models
from annc_partition.merge.recovery import _discover, combine_metadata
from annc_partition.merge.recovery_worker import _validation_input
from annc_partition.merge.parameter_recovery import slice_shape
from annc_partition.merge.initialization import definitions, initializer_functions
from annc_partition.reader import SavedModelReader
try:
    from tests.helpers import write_merge_pair
except ModuleNotFoundError:
    from helpers import write_merge_pair


class RecoveryPlanningTests(unittest.TestCase):
    def test_initializer_function_state_and_resource_captures_are_rejected(self):
        from tensorflow.core.framework import graph_pb2, node_def_pb2
        graph = graph_pb2.GraphDef()
        function = graph.library.function.add()
        function.signature.name = "initial"
        function.node_def.add(name="value", op="Const")
        call = node_def_pb2.NodeDef(op="PartitionedCall")
        call.attr["f"].func.name = "initial"
        self.assertEqual(len(initializer_functions([call], graph.library).function), 1)
        function.signature.is_stateful = True
        with self.assertRaisesRegex(ValueError, "initializer function requires unsupported state initial"):
            initializer_functions([call], graph.library)
        function.signature.is_stateful = False
        function.signature.input_arg.add(name="resource", type=20)
        with self.assertRaisesRegex(ValueError, "unsupported state initial"):
            initializer_functions([call], graph.library)

    def test_variable_definitions_deduplicate_and_reject_conflicts(self):
        from tensorflow.core.framework.variable_pb2 import VariableDef
        from tensorflow.core.protobuf.meta_graph_pb2 import MetaGraphDef
        for keys in [("variables", "trainable_variables"), ("trainable_variables", "variables"), ("variables", "variables")]:
            meta = MetaGraphDef()
            value = VariableDef(variable_name="weight:0", initializer_name="init_a")
            for key in keys:
                meta.collection_def[key].bytes_list.value.append(value.SerializeToString())
            self.assertEqual(definitions(meta)["weight"], value)
            value.initializer_name = "init_b"
            meta.collection_def[keys[-1]].bytes_list.value.append(value.SerializeToString())
            with self.assertRaisesRegex(ValueError, "conflicting VariableDef for weight"):
                definitions(meta)
        meta = MetaGraphDef()
        meta.collection_def["variables"].bytes_list.value.append(b"\x80")
        with self.assertRaisesRegex(ValueError, "invalid VariableDef in collection variables"):
            definitions(meta)

    def test_load_verification_requires_recovery(self):
        contract = self.source / "verify.json"
        directory = self.root / "mode-source"
        directory.mkdir()
        _, _, config = write_merge_pair(directory)
        contract.write_text(json.dumps(config))
        with self.assertRaisesRegex(MergeError, "merge_recovery: options:"):
            merge_models(self.models["primary"].path, self.models["secondary"].path,
                         str(contract), str(self.output / "invalid"), verify_load=True)

    def test_slice_shapes_preserve_full_dimensions_and_reject_invalid_ranges(self):
        for spec, shape, expected in [("", [4, 6], [4, 6]), ("4 6 1,2:-", [4, 6], [2, 6]),
                                      ("4 6 0,4:2,3", [4, 6], [4, 3])]:
            self.assertEqual(slice_shape(spec, shape), expected)
        for spec in ["4 6 3,2:-", "4 6 -1,2:-", "4 6 0,-1:-", "4 6 0,1", "5 6 -:-", "bad"]:
            with self.subTest(spec=spec), self.assertRaisesRegex(ValueError, "invalid checkpoint slice"):
                slice_shape(spec, [4, 6])

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.source = self.root / "sources"
        self.source.mkdir()
        primary, secondary, _ = write_merge_pair(self.source)
        self.models = {a: SavedModelReader().read(p) for a, p in (("primary", primary), ("secondary", secondary))}
        self.output = self.root / "output"
        self.output.mkdir()

    def test_asset_copy_rejects_bytes_different_from_inventory(self):
        source = self.source / "assets.extra"
        source.mkdir()
        (source / "sample").write_bytes(b"original")
        with patch("annc_partition.merge.recovery.shutil.copyfile",
                   side_effect=lambda src, dst: dst.write_bytes(b"modified")):
            with self.assertRaisesRegex(MergeError, "merge_recovery_resource:.*sample:.*changed while copying"):
                _discover(self.models, self.output)
        self.assertEqual((source / "sample").read_bytes(), b"original")

    def test_validation_inputs_reject_lossy_json_coercions(self):
        for dtype, value in [(int32, [1.9]), (int32, [2**31]), (int32, [True]),
                             (tf_bool, ["false"]), (string, [123]), (float32, ["1.0"]),
                             (float32, [1e100]), (float32, [float("nan")])]:
            with self.subTest(dtype=dtype, value=value), self.assertRaisesRegex(ValueError, r"cases\[0\].inputs.x"):
                _validation_input(value, dtype, "cases[0].inputs.x", np)
        for dtype, value in [(int32, [1]), (int32, []), (tf_bool, [False]), (string, ["test"]), (float32, [1, 2.5])]:
            with self.subTest(dtype=dtype, value=value):
                self.assertEqual(_validation_input(value, dtype, "cases[0].inputs.x", np).tolist(), value)

    def test_resource_symlinks_are_not_followed(self):
        source = self.source / "assets"
        source.mkdir()
        target = self.root / "outside"
        target.touch()
        try:
            (source / "link").symlink_to(target)
        except OSError as exc:
            self.skipTest(f"symlinks unavailable: {exc}")
        with self.assertRaisesRegex(MergeError, "merge_recovery_resource:.*link:.*symlinked"):
            _discover(self.models, self.output)

    def test_cli_requires_explicit_recovery(self):
        for extra in (["--merge-recover"], ["--merge-validation", "samples.json"], ["--merge-op-library", "kernel.so"],
                      ["--merge-verify-load"]):
            with self.subTest(extra=extra), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                Cli().parse([self.models["primary"].path, "-g", "scope", "-o", "split", *extra])

    def test_invalid_recovery_metadata_is_rejected(self):
        meta = self.models["primary"].meta_graph
        asset = meta.asset_file_def.add(filename="../escape")
        asset.tensor_info.name = "input:0"
        opaque = self.models["secondary"].meta_graph.collection_def["opaque"]
        opaque.bytes_list.value.append(b"unknown")
        with self.assertRaisesRegex(MergeError, "merge_recovery_metadata: secondary::opaque:.*lifecycle"):
            combine_metadata(type(meta)(), self.models, self.models, lambda ref, alias, operation: ref, set())
        del self.models["secondary"].meta_graph.collection_def["opaque"]
        live = {n.name for m in self.models.values() for n in m.graph_def.node}
        with self.assertRaisesRegex(MergeError, "merge_recovery_asset:.*escape:.*relative"):
            combine_metadata(type(meta)(), self.models, self.models, lambda ref, alias, operation: ref, live)
        meta.ClearField("asset_file_def")
        meta.collection_def["reference"].node_list.value.append("missing")
        with self.assertRaisesRegex(MergeError, "merge_recovery_metadata: reference:.*removed"):
            combine_metadata(type(meta)(), self.models, self.models, lambda ref, alias, operation: ref, live)

    def test_recovery_cli_options_are_explicit(self):
        cli = Cli().parse([self.models["primary"].path, "--merge", "--merge-model", self.models["secondary"].path,
                           "--merge-config", "merge.json", "--merge-output", "merged", "--merge-recover",
                           "--merge-validation", "samples.json", "--merge-op-library", "kernel.so", "-g", "scope", "-o", "split"])
        self.assertEqual(cli.get_merge_options(), dict(secondary=self.models["secondary"].path, contract="merge.json",
                                                       output="merged", recover=True, validation="samples.json",
                                                       op_libraries=("kernel.so",)))
        arguments = [self.models["primary"].path, "--merge", "--merge-model", self.models["secondary"].path,
                     "--merge-config", "merge.json", "--merge-output", "merged", "--merge-recover",
                     "--merge-verify-load", "-g", "scope", "-o", "split"]
        self.assertTrue(Cli().parse(arguments).get_merge_options()["verify_load"])
