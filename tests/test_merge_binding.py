"""Merge-only config hash persistence through the public binding API."""

import json
from pathlib import Path
import tempfile
import unittest

from annc_partition.common.errors import PartitionSpecError
from annc_partition.merge import MergeError, bind_partition_config


class MergeBindingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.path = self.root / "partition.json"
        self.payload = {"schema_version": 6, "model": {"tags": ["serve"]}, "partition": {"targets": [
            {"id": "cpu", "machine_id": "machine-a", "devices": [{"device_id": "cpu-a", "units": [{"kind": "node", "id": "input"}]}]},
            {"id": "gpu", "machine_id": "machine-b", "devices": [{"device_id": "gpu-b", "units": [{"kind": "node", "id": "gpu/out"}]}]},
        ], "host": "cpu"}, "origin": {"note": "example"}}
        self.digest = "a" * 64

    def test_missing_empty_null_stale_hash_binding_preserves_other_fields(self):
        for previous in (None, "", "old", "0" * 64):
            with self.subTest(previous=previous):
                self.payload["model"]["graph_sha256"] = previous
                self.path.write_text(json.dumps(self.payload))
                spec = bind_partition_config(str(self.path), self.digest)
                self.assertEqual(spec.graph_sha256, self.digest)
                actual = json.loads(self.path.read_text())
                expected = json.loads(json.dumps(self.payload))
                expected["model"]["graph_sha256"] = self.digest
                self.assertEqual(actual, expected)
                self.assertEqual(list(self.root.iterdir()), [self.path])
        del self.payload["model"]["graph_sha256"]
        self.path.write_text(json.dumps(self.payload))
        self.assertEqual(bind_partition_config(str(self.path), self.digest).graph_sha256, self.digest)

    def test_already_bound_preserves_bytes(self):
        self.payload["model"]["graph_sha256"] = self.digest
        original = json.dumps(self.payload, separators=(",", ":")).encode()
        self.path.write_bytes(original)
        bind_partition_config(str(self.path), self.digest)
        self.assertEqual(self.path.read_bytes(), original)

    def test_invalid_config_keeps_file_unchanged(self):
        for original in ('{bad', '{"model":{},"model":{}}', '[]', '{"model":1}', '{"model":{},"origin":{"bad":NaN}}'):
            self.path.write_text(original)
            with self.assertRaisesRegex(MergeError, "merge_spec_binding:.*partition.json:"):
                bind_partition_config(str(self.path), self.digest)
            self.assertEqual(self.path.read_text(), original)
        self.payload["partition"]["host"] = "unknown"
        original = json.dumps(self.payload)
        self.path.write_text(original)
        with self.assertRaises(PartitionSpecError):
            bind_partition_config(str(self.path), self.digest)
        self.assertEqual(self.path.read_text(), original)
