"""Black-box CLI E2E for explicit interfaces on signature-less models."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
from tests.partition_fixtures import hardware_payload

NODES = [
    {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
    {"name": "cpu/prep", "op": "Identity", "inputs": ["input"], "attrs": {"T": 1}},
    {"name": "gpu/mm", "op": "Identity", "inputs": ["cpu/prep"], "attrs": {"T": 1}},
    {
        "name": "gpu/out",
        "op": "Identity",
        "inputs": ["gpu/mm"],
        "attrs": {"T": 1, "_output_shapes": [[2, 3]]},
    },
]


def _write_model(directory: str, nodes, **kwargs) -> str:
    try:
        from tests.helpers import write_model
    except ImportError:  # discovered as top-level modules under coverage
        from helpers import write_model

    return write_model(directory, nodes, **kwargs)


def _payload(model_path: str) -> dict:
    return {
        "schema_version": 6,
        "model": {
            "graph_sha256": hashlib.sha256(
                Path(model_path).read_bytes()
            ).hexdigest(),
            "tags": ["serve"],
            "interface": {
                "inputs": [
                    {
                        "name": "x",
                        "tensor": "input:0",
                        "dtype": "float32",
                        "shape": None,
                    }
                ],
                "outputs": [
                    {
                        "name": "y",
                        "tensor": "gpu/out:0",
                        "dtype": "float32",
                        "shape": [2, 3],
                    }
                ],
            },
        },
        "partition": {
            "targets": [
                {"id": "cpu", "machine_id": "cpu", "devices": [{"device_id": "cpu", "units": [
                        {"kind": "node", "id": "input"},
                        {"kind": "scope", "id": "cpu"},
                    ]}]},
                {"id": "gpu", "machine_id": "gpu", "devices": [{"device_id": "gpu", "units": [{"kind": "scope", "id": "gpu"}]}]},
            ],
            "host": "cpu",
        },
    }


def _snapshot(directory: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(directory)): path.read_bytes()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


class ExplicitInterfaceE2ETests(unittest.TestCase):
    def setUp(self):
        self._directory = tempfile.TemporaryDirectory()
        self.addCleanup(self._directory.cleanup)
        self.base = Path(self._directory.name)
        self.model_path = _write_model(self.base, NODES)
        self.hardware_path = self.base / "hardware.json"
        self.hardware_path.write_text(json.dumps(hardware_payload(("cpu", "gpu"), "cpu")))
        self.spec_path = self.base / "spec.json"
        self.spec_path.write_text(json.dumps(_payload(self.model_path)))
        self.source_sha256 = hashlib.sha256(
            Path(self.model_path).read_bytes()
        ).hexdigest()

    def _run(self, *args: str) -> subprocess.CompletedProcess:
        env = os.environ.copy()
        env.pop("LD_LIBRARY_PATH", None)
        env["PYTHONPATH"] = (
            str(ROOT / "src")
            + os.pathsep
            + env.get("PYTHONPATH", "")
        )
        env["TF_CPP_MIN_LOG_LEVEL"] = "3"
        env["CUDA_VISIBLE_DEVICES"] = ""
        return subprocess.run(
            [sys.executable, "-m", "annc_partition", *args, "--hardware", str(self.hardware_path)],
            cwd=ROOT,
            env=env,
            text=True,
            capture_output=True,
            timeout=120,
        )

    def test_success_replay_determinism_and_audit(self):
        first = self.base / "out-first"
        result = self._run(
            self.model_path, "-c", str(self.spec_path), "-o", str(first)
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(first.is_dir())

        second = self.base / "out-second"
        result = self._run(
            self.model_path, "-c", str(self.spec_path), "-o", str(second)
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(_snapshot(first), _snapshot(second))

        replay = self.base / "out-replay"
        result = self._run(
            self.model_path,
            "-c",
            str(first / "partition-spec.json"),
            "-o",
            str(replay),
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(_snapshot(first), _snapshot(replay))

        self.assertEqual(
            hashlib.sha256(Path(self.model_path).read_bytes()).hexdigest(),
            self.source_sha256,
        )

        manifest = json.loads((first / "output-manifest.json").read_text())
        self.assertFalse(manifest["deployable"])
        self.assertEqual(manifest["interface"]["source"], "explicit")
        self.assertEqual(
            manifest["interface"]["signature_name"], "serving_default"
        )
        written_spec = json.loads((first / "partition-spec.json").read_text())
        self.assertEqual(written_spec["schema_version"], 6)
        self.assertIn("interface", written_spec["model"])

        plan = json.loads((first / "communication-plan.json").read_text())
        interface = plan["interface"]
        mapping = {
            "inputs": [
                {
                    key: item[key]
                    for key in ("name", "tensor", "dtype", "shape")
                }
                for item in interface["inputs"]
            ],
            "outputs": [
                {
                    key: item[key]
                    for key in ("name", "tensor", "dtype", "shape")
                }
                for item in interface["outputs"]
            ],
        }
        canonical = (
            json.dumps(mapping, indent=2, sort_keys=True) + "\n"
        ).encode("utf-8")
        self.assertEqual(
            manifest["interface"]["mapping_sha256"],
            hashlib.sha256(canonical).hexdigest(),
        )

        from tensorflow.core.protobuf import saved_model_pb2

        caller = saved_model_pb2.SavedModel.FromString(
            (first / "cpu" / "saved_model.pb").read_bytes()
        )
        callee = saved_model_pb2.SavedModel.FromString(
            (first / "gpu" / "saved_model.pb").read_bytes()
        )
        self.assertEqual(
            sorted(caller.meta_graphs[0].signature_def),
            ["serving_default"],
        )
        self.assertEqual(
            sorted(callee.meta_graphs[0].signature_def),
            [plan["calls"][0]["callee_signature"]],
        )

    def test_invalid_declaration_fails_without_partial_output(self):
        payload = _payload(self.model_path)
        payload["model"]["interface"]["outputs"][0]["tensor"] = "missing:0"
        bad_spec = self.base / "bad-spec.json"
        bad_spec.write_text(json.dumps(payload))
        output = self.base / "out-bad"
        result = self._run(
            self.model_path, "-c", str(bad_spec), "-o", str(output)
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("unknown node", result.stderr)
        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
