"""Complete graph-topology export for the standalone partition viewer."""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from annc_partition.common.errors import PlannerError
from annc_partition.partition import GraphPartitioner, ScopeHeuristic
from annc_partition.reader import SavedModelReader
from annc_partition.output import (
    build_model_graph,
    build_partition_graph,
    model_graph_bytes,
    partition_graph_bytes,
)
from tests.partition_fixtures import complete_spec, gpu_fixture_hardware

try:
    import tensorflow  # noqa: F401

    HAS_TF = True
except ImportError:
    HAS_TF = False

if HAS_TF:
    try:
        from tests.helpers import ACYCLIC_PIPELINE, write_model
    except ImportError:  # discovered as top-level modules
        from helpers import ACYCLIC_PIPELINE, write_model


@unittest.skipUnless(HAS_TF, "TensorFlow is not installed")
class ViewerGraphTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.directory = Path(self._tmp.name)
        self.model = SavedModelReader().read(
            write_model(self.directory, ACYCLIC_PIPELINE)
        )
        self.plan = GraphPartitioner().design(
            self.model, heuristic=ScopeHeuristic("gpu", hardware=gpu_fixture_hardware())
        )

    def test_a_node_outside_every_side_is_reported(self):
        # The viewer names the side of every node; a cut that leaves one out
        # is the plan's fault to report, not a lookup to fail.
        cpu, gpu = self.plan.candidate.sides
        starved = replace(
            self.plan,
            candidate=replace(self.plan.candidate, sides=(replace(cpu, nodes=()), gpu)),
        )
        with self.assertRaisesRegex(PlannerError, "does not cover"):
            build_partition_graph(self.model, starved)

    def test_graph_contains_all_nodes_and_original_internal_edges(self):
        graph = build_partition_graph(self.model, self.plan)

        self.assertEqual(graph["schema_version"], 2)
        self.assertEqual(graph["host"], "cpu")
        self.assertEqual(graph["graph_sha256"], self.model.sha256)
        self.assertEqual(graph["tags"], ["serve"])
        self.assertEqual(
            [(node["name"], node["op"], node["side"], node["scope"])
             for node in graph["nodes"]],
            [
                ("cpu/out", "Identity", "cpu", "cpu"),
                ("gpu/gemm", "MatMul", "gpu", "gpu"),
                ("gpu/out", "Identity", "gpu", "gpu"),
                ("input", "Placeholder", "cpu", ""),
            ],
        )
        self.assertEqual(graph["nodes"][1]["device"], "/device:GPU:0")
        self.assertEqual(
            [(edge["source"], edge["target"], edge["index"], edge["control"])
             for edge in graph["edges"]],
            [
                ("gpu/gemm", "gpu/out", 0, False),
                ("input", "cpu/out", 0, False),
                ("input", "gpu/gemm", 0, False),
                ("input", "gpu/gemm", 1, False),
            ],
        )
        self.assertNotIn("boundary", graph["edges"][0])

    def test_shared_nodes_and_control_edges_are_preserved(self):
        nodes = [
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "gpu/v", "op": "VariableV2", "attrs": {"dtype": 1}},
            {"name": "gpu/v/read", "op": "Identity", "inputs": ["gpu/v"],
             "attrs": {"T": 1}},
            {"name": "gpu/mm", "op": "MatMul",
             "inputs": ["gpu/v/read", "gpu/v/read"], "attrs": {"T": 1}},
            {"name": "cpu/out", "op": "Identity", "inputs": ["input", "^gpu/mm"],
             "attrs": {"T": 1}},
        ]
        model = SavedModelReader().read(
            write_model(self.directory, nodes, name="shared.pb")
        )
        plan = GraphPartitioner(hardware=gpu_fixture_hardware()).design(
            model, config_path=complete_spec(model, {"cpu": ()})
        )

        graph = build_partition_graph(model, plan)

        sides = {node["name"]: node["side"] for node in graph["nodes"]}
        self.assertEqual(sides["gpu/v"], "shared")
        self.assertEqual(sides["gpu/v/read"], "shared")
        controls = [edge for edge in graph["edges"] if edge["control"]]
        self.assertEqual(len(controls), 1)
        self.assertEqual(controls[0]["source"], "gpu/mm")
        self.assertEqual(controls[0]["target"], "cpu/out")
        self.assertEqual(controls[0]["tensor"], "gpu/mm")

    def test_source_graph_contains_all_nodes_without_partition_sides(self):
        graph = build_model_graph(self.model)

        self.assertEqual(graph["schema_version"], 1)
        self.assertEqual(graph["kind"], "source")
        self.assertEqual(graph["graph_sha256"], self.model.sha256)
        self.assertEqual(graph["tags"], ["serve"])
        self.assertEqual(
            [(node["name"], node["op"], node["scope"])
             for node in graph["nodes"]],
            [
                ("cpu/out", "Identity", "cpu"),
                ("gpu/gemm", "MatMul", "gpu"),
                ("gpu/out", "Identity", "gpu"),
                ("input", "Placeholder", ""),
            ],
        )
        self.assertTrue(all("side" not in node for node in graph["nodes"]))
        self.assertEqual(
            [(edge["source"], edge["target"], edge["index"], edge["control"])
             for edge in graph["edges"]],
            [
                ("gpu/gemm", "gpu/out", 0, False),
                ("input", "cpu/out", 0, False),
                ("input", "gpu/gemm", 0, False),
                ("input", "gpu/gemm", 1, False),
            ],
        )
        self.assertEqual(graph["source"]["path"], self.model.path)
        self.assertEqual(graph["source"]["meta_graph_index"], 0)

    def test_source_graph_bytes_are_deterministic(self):
        self.assertEqual(
            model_graph_bytes(self.model),
            model_graph_bytes(self.model),
        )

    def test_graph_bytes_are_deterministic(self):
        self.assertEqual(
            partition_graph_bytes(self.model, self.plan),
            partition_graph_bytes(self.model, self.plan),
        )

    def test_validation_report_preserves_scalar_boundary_shape(self):
        edge = self.plan.candidate.boundary_edges[0]
        candidate = replace(
            self.plan.candidate,
            boundary_edges=(replace(edge, shape=()),),
        )

        report = replace(self.plan, candidate=candidate).to_json_dict()

        self.assertEqual(report["boundary_edges"][0]["shape"], [])


if __name__ == "__main__":
    unittest.main()
