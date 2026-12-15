"""Sketch candidates enter the same rich-Hardware and v6 planning path."""

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from annc_partition.hardware import Hardware
from annc_partition.partition import GraphPartitioner, SketchHeuristic
from annc_partition.reader import SavedModelReader
from tests.helpers import write_inference_model
from tests.partition_fixtures import rich_hardware_payload


class SketchIntegrationTests(unittest.TestCase):
    def test_candidate_becomes_v6_machine_device_groups_with_origin(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model_path = write_inference_model(root, [
                {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
                {"name": "gpu/work", "op": "Identity", "inputs": ["input"],
                 "attrs": {"T": 1}},
            ])
            model = SavedModelReader().read(model_path)
            calls = []

            def sketch_main(argv):
                calls.append(argv[4:])
                spec_path = Path(argv[argv.index("--emit-json") + 1])
                spec_path.write_text(json.dumps({
                    "model": {"graph_sha256": hashlib.sha256(model.serialized_bytes).hexdigest()},
                    "partition": {"targets": [{"id": "gpu", "units": [
                        {"kind": "scope", "id": "gpu"},
                    ]}]},
                    "origin": {"kind": "sketch", "variant": "v1", "device": "gpu"},
                }))

            fake_sketch = SimpleNamespace(partition=SimpleNamespace(main=sketch_main))
            with patch.dict(sys.modules, {"annc_sketch": fake_sketch}), patch(
                "annc_partition.partition.sketch.version", return_value="0.1.0"
            ):
                planner = GraphPartitioner(hardware=Hardware.from_payload(rich_hardware_payload()))
                plan = planner.design(model, heuristic=SketchHeuristic())
                disabled = planner.design(model, heuristic=SketchHeuristic(options={"ignore_device": False}))
                options = {"ops": "MatMul, Softmax", "ignore_device": True, "threshold": 0}
                cost = planner.design(model, heuristic=SketchHeuristic(options=options))

            self.assertEqual(calls, [[], [], ["--ops", "MatMul,Softmax", "--ignore-device", "--threshold", "0"]])
            self.assertEqual(options["ops"], "MatMul, Softmax")
            self.assertEqual(disabled.candidate.spec, plan.candidate.spec)
            self.assertEqual(dict(cost.candidate.spec.origin), {
                **dict(plan.candidate.spec.origin), "ops": "MatMul,Softmax",
                "ignore_device": True, "threshold_ns": 0,
            })

            payload = plan.candidate.spec.to_json_dict()
            self.assertEqual(payload["schema_version"], 6)
            gpu_group = plan.candidate.spec.target("gpu").devices[0]
            self.assertEqual(gpu_group.to_json_dict()["units"], [{"kind": "scope", "id": "gpu"}])
            self.assertEqual(payload["origin"], {
                "kind": "sketch", "variant": "v1", "device": "gpu", "version": "0.1.0",
            })
            self.assertEqual(dict(plan.candidate.target_machines), {
                "cpu": "machine-a", "gpu": "machine-b",
            })
            self.assertEqual(dict(plan.candidate.node_devices), {
                "input": "cpu-a", "gpu/work": "gpu-b",
            })


if __name__ == "__main__":
    unittest.main()
