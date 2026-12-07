"""Black-box merge CLI checks; numeric loading is explicitly opt-in."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

try:
    from tests.helpers import write_merge_pair
except ImportError:
    from helpers import write_merge_pair


class MergeCliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        sources = self.root / "sources"
        sources.mkdir()
        self.primary, self.secondary, contract = write_merge_pair(sources)
        self.contract = self.root / "merge.json"
        self.contract.write_text(json.dumps(contract))
        self.env = {**os.environ, "TF_CPP_MIN_LOG_LEVEL": "3", "CUDA_VISIBLE_DEVICES": ""}

    def run_cli(self, output, *args):
        return subprocess.run([sys.executable, "-m", "annc_partition", self.primary, "--merge", "--merge-model", self.secondary, "--merge-config", str(self.contract), "--merge-output", str(output), "-o", str(self.root / "partitioned"), *args], capture_output=True, text=True, timeout=120, env=self.env)

    def preview(self):
        output = self.root / "preview"
        result = self.run_cli(output, "-g", "scope")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("CPU-only", result.stderr)
        self.assertTrue((output / "merge-report.json").exists())
        self.assertFalse((self.root / "partitioned").exists())
        return output / "saved_model.pb"

    def test_full_merge_partition_and_failure_preserves_merge(self):
        before = [Path(p).read_bytes() for p in (self.primary, self.secondary)]
        spec = {"schema_version": 5, "model": {}, "partition": {"targets": [{"id": "cpu", "units": []}, {"id": "gpu", "units": [{"kind": "scope", "id": "gpu"}]}], "host": "cpu", "unassigned": "cpu"}}
        config = self.root / "partition.json"
        config.write_text(json.dumps(spec))
        merged = self.root / "merged"
        result = self.run_cli(merged, "-c", str(config))
        self.assertEqual(result.returncode, 0, result.stderr)
        out = self.root / "partitioned"
        plan = json.loads((out / "communication-plan.json").read_text())
        self.assertTrue(plan["calls"])
        self.assertTrue((out / "cpu" / "saved_model.pb").is_file())
        manifest = json.loads((out / "output-manifest.json").read_text())
        self.assertFalse(manifest["deployable"])
        digest = hashlib.sha256((merged / "saved_model.pb").read_bytes()).hexdigest()
        updated = json.loads(config.read_text())
        self.assertEqual(updated["model"]["graph_sha256"], digest)
        self.assertEqual(updated["partition"], spec["partition"])
        self.assertEqual(json.loads((out / "partition-spec.json").read_text())["model"]["graph_sha256"], digest)
        self.assertEqual(before, [Path(p).read_bytes() for p in (self.primary, self.secondary)])

    def test_split_failure_keeps_updated_config_and_merged_model(self):
        spec = {"schema_version": 5, "model": {"graph_sha256": "old-hash"}, "partition": {"targets": [{"id": "cpu", "units": []}, {"id": "gpu", "units": [{"kind": "scope", "id": "absent"}]}], "host": "cpu", "unassigned": "cpu"}}
        config = self.root / "partition.json"
        config.write_text(json.dumps(spec))
        merged = self.root / "merged"
        result = self.run_cli(merged, "-c", str(config))
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("absent", result.stderr)
        self.assertEqual(json.loads(config.read_text())["model"]["graph_sha256"], hashlib.sha256((merged / "saved_model.pb").read_bytes()).hexdigest())
        self.assertFalse((self.root / "partitioned").exists())

    def test_invalid_spec_not_written_and_no_merge_keeps_hash_check(self):
        config = self.root / "partition.json"
        invalid = '{"schema_version": 5, "model": {}, "partition": {}}'
        config.write_text(invalid)
        result = self.run_cli(self.root / "merged", "-c", str(config))
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(config.read_text(), invalid)
        spec = {"schema_version": 5, "model": {"graph_sha256": "0" * 64}, "partition": {"targets": [{"id": "cpu", "units": []}, {"id": "gpu", "units": []}], "host": "cpu", "unassigned": "cpu"}}
        config.write_text(json.dumps(spec))
        original = config.read_bytes()
        result = subprocess.run([sys.executable, "-m", "annc_partition", self.primary, "-c", str(config), "-o", str(self.root / "plain")], capture_output=True, text=True, timeout=120, env=self.env)
        self.assertEqual(result.returncode, 2)
        self.assertIn("does not match", result.stderr)
        self.assertEqual(config.read_bytes(), original)

    def test_merge_failure_maps_to_exit_two(self):
        self.contract.write_text('{"unknown":true}')
        result = self.run_cli(self.root / "bad", "-g", "scope")
        self.assertEqual(result.returncode, 2)
        self.assertIn("merge_config:", result.stderr)
        self.assertFalse((self.root / "bad").exists())

    @unittest.skipUnless(os.environ.get("ANNC_PARTITION_TEST_MERGE_NUMERIC") == "1", "set ANNC_PARTITION_TEST_MERGE_NUMERIC=1 to execute a synthetic merged graph")
    def test_numeric_merged_graph(self):
        model = self.preview()
        script = '''
import json,sys,tensorflow as tf
from tensorflow.core.protobuf import saved_model_pb2
m=saved_model_pb2.SavedModel.FromString(open(sys.argv[1],'rb').read())
g=tf.Graph()
with g.as_default(): tf.compat.v1.import_graph_def(m.meta_graphs[0].graph_def,name='')
with tf.compat.v1.Session(graph=g) as session:
 result=session.run(g.get_tensor_by_name('gpu/out:0'), {g.get_tensor_by_name('input:0'):[2.,-3.]})
print(json.dumps(result.tolist()))
'''
        result = subprocess.run([sys.executable, "-c", script, str(model)], capture_output=True, text=True, timeout=120, env=self.env)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), [4., 9.])
