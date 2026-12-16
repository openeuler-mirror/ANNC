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
from tests.partition_fixtures import gpu_fixture_hardware, rich_hardware_payload


class SketchIntegrationTests(unittest.TestCase):
    def test_gpu_target_respects_cpu_annotations_without_changing_the_cut(self):
        with tempfile.TemporaryDirectory() as temporary:
            model = SavedModelReader().read(write_inference_model(temporary, [
                {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
                {"name": "prep/x", "op": "Identity", "inputs": ["input"],
                 "device": "/CPU:0", "attrs": {"T": 1}},
                {"name": "mix/x", "op": "Identity", "inputs": ["prep/x"],
                 "device": "/job:worker/task:0/device:CPU:0", "attrs": {"T": 1}},
                {"name": "mix/y", "op": "Identity", "inputs": ["mix/x"],
                 "device": "/job:cpu/device:GPU:0", "attrs": {"T": 1}},
                {"name": "out", "op": "Identity", "inputs": ["mix/y"], "attrs": {"T": 1}},
            ]))

            def sketch_main(argv):
                Path(argv[argv.index("--emit-json") + 1]).write_text(json.dumps({
                    "model": {"graph_sha256": model.sha256},
                    "partition": {"targets": [{"id": "gpu", "units": [
                        {"kind": "scope", "id": "prep"}, {"kind": "scope", "id": "mix"},
                        {"kind": "node", "id": "out"},
                    ]}]},
                    "origin": {"kind": "sketch", "variant": argv[1][2:], "device": "gpu"},
                }))

            fake = SimpleNamespace(partition=SimpleNamespace(main=sketch_main))
            with patch.dict(sys.modules, {"annc_sketch": fake}), patch(
                "annc_partition.partition.sketch.version", return_value="1.0.0"
            ):
                planner = GraphPartitioner(hardware=Hardware.from_payload(rich_hardware_payload()))
                for variant in ("v1", "v2"):
                    with self.subTest(variant=variant):
                        plan = planner.design(model, heuristic=SketchHeuristic(variant))
                        self.assertEqual(dict(plan.candidate.node_devices), {
                            "input": "cpu-a", "prep/x": "cpu-b", "mix/x": "cpu-b",
                            "mix/y": "gpu-b", "out": "gpu-b",
                        })
                        groups = plan.candidate.spec.target("gpu").devices
                        self.assertEqual([group.device_id for group in groups], ["cpu-b", "gpu-b"])
                        self.assertIn(("scope", "prep"), {unit.key() for unit in groups[0].units})
                        edge, = plan.candidate.boundary_edges
                        self.assertEqual((edge.source, edge.target), ("input", "prep/x"))
                        replay = planner.design(model, config_path=plan.candidate.spec)
                        self.assertEqual(replay.candidate.node_devices, plan.candidate.node_devices)

                legacy = GraphPartitioner(hardware=gpu_fixture_hardware()).design(model, heuristic="sketch")
                self.assertEqual(dict(legacy.candidate.node_devices)["mix/x"], "gpu")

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
