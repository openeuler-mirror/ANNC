"""Offline recovery planning and file-discovery contracts; no graph execution."""

import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from tensorflow import bool as tf_bool, float32, int32, string

from annc_partition.cli import Cli
from annc_partition.merge import MergeError
from annc_partition.merge.recovery import _discover, combine_metadata
from annc_partition.merge.recovery_worker import _validation_input
from annc_partition.reader import SavedModelReader
try:
    from tests.helpers import write_merge_pair
except ModuleNotFoundError:
    from helpers import write_merge_pair


class RecoveryPlanningTests(unittest.TestCase):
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
        for extra in (["--merge-recover"], ["--merge-validation", "samples.json"], ["--merge-op-library", "kernel.so"]):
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
