"""Resolver, validator, heuristics, and GraphPartitioner checks."""

from tests.partition_fixtures import fixture_hardware, target_spec, complete_spec, FixedScopeSource

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from annc_partition.common.errors import (
    PartitionResolveError,
    PartitionSpecError,
    PartitionValidationError,
)
from annc_partition.spec import DeviceGroupSpec
from annc_partition.partition import (
    BoundaryEdge,
    CutCandidate,
    GraphPartitioner,
    PartitionPlan,
    PartitionSpec,
    PartitionSpecResolver,
    PartitionUnitSpec,
    ResolvedCandidate,
    ScopeHeuristic,
    SideAssignment,
    StaticMetrics,
    TargetSpec,
)
from annc_partition.reader import SavedModelReader
from annc_partition.validate import PartitionValidator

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
    from annc_partition.reader import GraphView


def _config(
    directory: Path,
    model,
    units,
    name="spec.json",
    tags=("serve",),
    extra_targets=(),
):
    selections = {"cpu": (), "gpu": tuple(PartitionUnitSpec(**unit) for unit in units)}
    selections.update({target["id"]: tuple(PartitionUnitSpec(**unit)
                       for unit in target["devices"][0]["units"]) for target in extra_targets})
    payload = complete_spec(model, selections).to_json_dict()
    payload["model"].pop("tags", None)
    if tags is not None:
        payload["model"]["tags"] = list(tags)
    path = directory / name
    path.write_text(json.dumps(payload))
    return str(path)


def _spec(
    model,
    target_ids=("cpu", "gpu"),
    units=None,
    host="cpu",

):
    return complete_spec(model, {name: tuple((units or {}).get(name, ()))
                                 for name in target_ids}, host)


def _side(candidate, target_id):
    return candidate.side_nodes(target_id)


@unittest.skipUnless(HAS_TF, "TensorFlow is not installed")
class ResolverTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.directory = Path(self._tmp.name)

    def test_scope_expansion_computes_complement_and_boundaries(self):
        path = write_model(self.directory, ACYCLIC_PIPELINE)
        model = SavedModelReader().read(path)
        spec_path = _config(
            self.directory, model, [{"kind": "scope", "id": "gpu"}]
        )
        plan = GraphPartitioner(hardware=fixture_hardware()).design(model, config_path=spec_path)

        self.assertEqual(_side(plan.candidate, "gpu"), ("gpu/gemm", "gpu/out"))
        self.assertEqual(_side(plan.candidate, "cpu"), ("cpu/out", "input"))
        boundary = plan.candidate.boundary_edges
        self.assertEqual(
            [(edge.tensor, edge.source_side, edge.target_side) for edge in boundary],
            [("input", "cpu", "gpu"), ("input", "cpu", "gpu")],
        )
        self.assertTrue(all(edge.dtype == "float32" for edge in boundary))
        metrics = plan.candidate.metrics
        self.assertEqual(metrics.boundary_tensor_count, 1)
        self.assertEqual(metrics.boundary_edge_count, 2)
        self.assertEqual(
            dict(metrics.side_node_counts), {"cpu": 2, "gpu": 2}
        )

    def test_resolve_and_validate_are_separate_stages(self):
        path = write_model(self.directory, ACYCLIC_PIPELINE, name="stages.pb")
        model = SavedModelReader().read(path)
        spec_path = _config(
            self.directory,
            model,
            [{"kind": "scope", "id": "gpu"}],
            name="stages.json",
        )
        partitioner = GraphPartitioner(hardware=fixture_hardware())

        resolved = partitioner.resolve(model, config_path=spec_path)
        self.assertEqual(_side(resolved.candidate, "gpu"), ("gpu/gemm", "gpu/out"))
        plan = partitioner.validate(model, resolved)

        self.assertEqual(plan.candidate, resolved.candidate)
        self.assertIs(plan.model, model)
        self.assertEqual(
            plan.serialize(),
            partitioner.design(model, config_path=spec_path).serialize(),
        )

    def test_three_targets_assign_disjoint_sides_and_boundaries(self):
        nodes = [
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "cpu/x", "op": "Identity", "inputs": ["input"],
             "attrs": {"T": 1}},
            {"name": "gpu/y", "op": "Identity", "inputs": ["cpu/x"],
             "attrs": {"T": 1}},
            {"name": "npu/z", "op": "Identity", "inputs": ["gpu/y"],
             "attrs": {"T": 1}},
        ]
        model = SavedModelReader().read(
            write_model(self.directory, nodes, name="three.pb")
        )
        spec = _spec(
            model,
            target_ids=("cpu", "gpu", "npu"),
            units={
                "cpu": (PartitionUnitSpec("scope", "cpu"),),
                "gpu": (PartitionUnitSpec("scope", "gpu"),),
                "npu": (PartitionUnitSpec("scope", "npu"),),
            },

        )
        candidate = PartitionSpecResolver(model, hardware=fixture_hardware()).resolve(spec)

        self.assertEqual(_side(candidate, "cpu"), ("cpu/x", "input"))
        self.assertEqual(_side(candidate, "gpu"), ("gpu/y",))
        self.assertEqual(_side(candidate, "npu"), ("npu/z",))
        self.assertEqual(
            [
                (edge.source_side, edge.target_side, edge.tensor)
                for edge in candidate.boundary_edges
            ],
            [
                ("cpu", "gpu", "cpu/x"),
                ("gpu", "npu", "gpu/y"),
            ],
        )
        self.assertEqual(
            dict(candidate.metrics.side_node_counts),
            {"cpu": 2, "gpu": 1, "npu": 1},
        )

    def test_overlapping_device_groups_are_rejected(self):
        nodes = [
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "middle", "op": "Identity", "inputs": ["input"],
             "attrs": {"T": 1}},
            {"name": "output", "op": "Identity", "inputs": ["middle"],
             "attrs": {"T": 1}},
        ]
        model = SavedModelReader().read(
            write_model(self.directory, nodes, name="overlapping-groups.pb")
        )
        spec = PartitionSpec(
            model.sha256,
            targets=(
                TargetSpec("cpu", "cpu", (
                    DeviceGroupSpec("cpu", (PartitionUnitSpec("node", "input"),
                                              PartitionUnitSpec("node", "middle"))),
                )),
                TargetSpec("gpu", "gpu", (
                    DeviceGroupSpec("gpu", (PartitionUnitSpec("node", "middle"),
                                              PartitionUnitSpec("node", "output"))),
                )),
            ),
            host="cpu",
            tags=("serve",),
        )

        with self.assertRaisesRegex(PartitionResolveError, "overlapping device groups"):
            PartitionSpecResolver(model, hardware=fixture_hardware()).resolve(spec)

    def test_multiple_subgraphs_merge_into_one_target(self):
        nodes = [
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "a/x", "op": "Identity", "inputs": ["input"],
             "attrs": {"T": 1}},
            {"name": "b/y", "op": "Identity", "inputs": ["input"],
             "attrs": {"T": 1}},
        ]
        model = SavedModelReader().read(
            write_model(self.directory, nodes, name="merge.pb")
        )
        spec = _spec(
            model,
            units={
                "gpu": (
                    PartitionUnitSpec("scope", "a"),
                    PartitionUnitSpec("scope", "b"),
                )
            },

        )
        candidate = PartitionSpecResolver(model, hardware=fixture_hardware()).resolve(spec)

        self.assertEqual(_side(candidate, "gpu"), ("a/x", "b/y"))
        self.assertEqual(_side(candidate, "cpu"), ("input",))
        self.assertEqual(len(candidate.boundary_edges), 2)
        self.assertTrue(
            all(
                edge.source_side == "cpu" and edge.target_side == "gpu"
                for edge in candidate.boundary_edges
            )
        )



    def test_empty_declared_target_is_rejected(self):
        nodes = [
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "gpu/x", "op": "Identity", "inputs": ["input"],
             "attrs": {"T": 1}},
        ]
        model = SavedModelReader().read(
            write_model(self.directory, nodes, name="empty-target.pb")
        )
        spec = _spec(
            model,
            target_ids=("cpu", "gpu", "npu"),
            units={"gpu": (PartitionUnitSpec("scope", "gpu"),)},

        )
        with self.assertRaisesRegex(PartitionResolveError, "target 'npu' is empty"):
            PartitionSpecResolver(model, hardware=fixture_hardware()).resolve(spec)


    def test_host_must_be_a_declared_target(self):
        nodes = [
            {"name": "a", "op": "Placeholder", "attrs": {"dtype": 1}},
        ]
        model = SavedModelReader().read(
            write_model(self.directory, nodes, name="host.pb")
        )
        with self.assertRaisesRegex(PartitionSpecError, "partition.host"):
            PartitionSpecResolver(model, hardware=fixture_hardware()).resolve(
                _spec(model, target_ids=("cpu", "gpu"), host="npu")
            )

    def test_node_selection_control_flow_extension_is_recorded(self):
        nodes = [
            {"name": "a", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "p", "op": "Placeholder", "attrs": {"dtype": 10}},
            {"name": "s1", "op": "Switch", "inputs": ["a", "p"]},
            {"name": "m1", "op": "Merge", "inputs": ["s1"]},
        ]
        model = SavedModelReader().read(
            write_model(self.directory, nodes, name="flow.pb")
        )
        spec_path = _config(
            self.directory, model, [{"kind": "node", "id": "s1"}], name="flow.json"
        )
        plan = GraphPartitioner(hardware=fixture_hardware()).design(model, config_path=spec_path)

        self.assertIn("m1", _side(plan.candidate, "gpu"))
        self.assertTrue(
            any(
                "control-flow unit" in note
                for note in plan.candidate.expansion_notes
            )
        )

    def test_identity_mismatch_is_rejected(self):
        model = SavedModelReader().read(
            write_model(self.directory, ACYCLIC_PIPELINE, name="id.pb")
        )
        resolver = PartitionSpecResolver(model, hardware=fixture_hardware())
        with self.assertRaisesRegex(PartitionSpecError, "graph_sha256"):
            resolver.resolve(
                PartitionSpec(
                    graph_sha256="b" * 64,
                    targets=(
                        target_spec("cpu"),
                        target_spec(
                            "gpu",
                            (PartitionUnitSpec(kind="node", id="input"),),
                        ),
                    ),
                    host="cpu",

                )
            )

    def test_unknown_references_are_rejected(self):
        model = SavedModelReader().read(
            write_model(self.directory, ACYCLIC_PIPELINE, name="ref.pb")
        )
        resolver = PartitionSpecResolver(model, hardware=fixture_hardware())
        with self.assertRaisesRegex(PartitionSpecError, "unknown node"):
            resolver.resolve(
                _spec(
                    model,
                    units={"gpu": (PartitionUnitSpec(kind="node", id="nope"),)},

                )
            )
        with self.assertRaisesRegex(PartitionSpecError, "unknown or empty scope"):
            resolver.resolve(
                _spec(
                    model,
                    units={"gpu": (PartitionUnitSpec(kind="scope", id="nope"),)},

                )
            )

    def test_empty_host_side_is_rejected(self):
        model = SavedModelReader().read(
            write_model(
                self.directory,
                [{"name": "a", "op": "Placeholder", "attrs": {"dtype": 1}}],
                name="empty.pb",
            )
        )
        resolver = PartitionSpecResolver(model, hardware=fixture_hardware())
        with self.assertRaisesRegex(
            PartitionResolveError, "host target 'cpu' is empty"
        ):
            resolver.resolve(
                _spec(
                    model,
                    units={"gpu": (PartitionUnitSpec(kind="node", id="a"),)},
                )
            )

@unittest.skipUnless(HAS_TF, "TensorFlow is not installed")
class ValidatorTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.directory = Path(self._tmp.name)
        self.part = GraphPartitioner(hardware=fixture_hardware())

    def test_host_device_host_chain_is_a_valid_region_dag(self):
        nodes = [
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "gpu/gemm", "op": "MatMul", "inputs": ["input", "input"],
             "attrs": {"T": 1}},
            {"name": "cpu/out", "op": "Identity", "inputs": ["gpu/gemm"],
             "attrs": {"T": 1}},
        ]
        model = SavedModelReader().read(
            write_model(self.directory, nodes, name="chain.pb")
        )
        spec_path = _config(
            self.directory, model, [{"kind": "scope", "id": "gpu"}], name="chain.json"
        )
        plan = self.part.design(model, config_path=spec_path)
        self.assertEqual(
            {side.id: side.nodes for side in plan.candidate.sides}["cpu"],
            ("cpu/out", "input"),
        )

    def test_three_target_chain_is_a_valid_region_dag(self):
        nodes = [
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "cpu/a", "op": "Identity", "inputs": ["input"],
             "attrs": {"T": 1}},
            {"name": "gpu/b", "op": "Identity", "inputs": ["cpu/a"],
             "attrs": {"T": 1}},
            {"name": "npu/c", "op": "Identity", "inputs": ["gpu/b"],
             "attrs": {"T": 1}},
            {"name": "cpu/d", "op": "Identity", "inputs": ["npu/c"],
             "attrs": {"T": 1}},
        ]
        model = SavedModelReader().read(
            write_model(self.directory, nodes, name="chain3.pb")
        )
        spec_path = self.directory / "chain3.json"
        spec_path.write_text(
            json.dumps(
                {
                    "schema_version": 6,
                    "model": {"graph_sha256": model.sha256, "tags": ["serve"]},
                    "partition": {
                        "targets": [
                            {"id": "cpu", "machine_id": "cpu", "devices": [{"device_id": "cpu", "units": [{"kind": "node", "id": "input"}, {"kind": "scope", "id": "cpu"}]}]},
                            {"id": "gpu", "machine_id": "gpu", "devices": [{"device_id": "gpu", "units": [{"kind": "scope", "id": "gpu"}]}]},
                            {"id": "npu", "machine_id": "npu", "devices": [{"device_id": "npu", "units": [{"kind": "scope", "id": "npu"}]}]},
                        ],
                        "host": "cpu",

                    },
                }
            )
        )
        plan = self.part.design(model, config_path=str(spec_path))
        self.assertEqual(len(plan.candidate.sides), 3)

    def test_region_cycle_preserves_static_placement_and_boundaries(self):
        nodes = [
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "cpu/a1", "op": "Identity", "inputs": ["input"],
             "attrs": {"T": 1}},
            {"name": "cpu/a2", "op": "AddV2", "inputs": ["cpu/a1", "gpu/b2"],
             "attrs": {"T": 1}},
            {"name": "gpu/b1", "op": "Identity", "inputs": ["cpu/a1"],
             "attrs": {"T": 1}},
            {"name": "gpu/b2", "op": "Identity", "inputs": ["gpu/b1"],
             "attrs": {"T": 1}},
        ]
        model = SavedModelReader().read(
            write_model(self.directory, nodes, name="region-cycle.pb")
        )
        spec_path = self.directory / "region-cycle.json"
        spec_path.write_text(
            json.dumps(
                {
                    "schema_version": 6,
                    "model": {"graph_sha256": model.sha256},
                    "partition": {
                        "targets": [
                            {"id": "cpu", "machine_id": "cpu", "devices": [{"device_id": "cpu", "units": [{"kind": "node", "id": "input"}, {"kind": "scope", "id": "cpu"}]}]},
                            {"id": "gpu", "machine_id": "gpu", "devices": [{"device_id": "gpu", "units": [{"kind": "scope", "id": "gpu"}]}]},
                        ],
                        "host": "cpu",

                    },
                }
            )
        )
        plan = self.part.design(model, config_path=str(spec_path))
        self.assertFalse(plan.report.errors, plan.report.to_json_dict())
        self.assertEqual(
            {side.id: tuple(sorted(side.nodes)) for side in plan.candidate.sides},
            {"cpu": ("cpu/a1", "cpu/a2", "input"), "gpu": ("gpu/b1", "gpu/b2")},
        )
        self.assertEqual(
            {(edge.source, edge.target) for edge in plan.candidate.boundary_edges},
            {("cpu/a1", "gpu/b1"), ("gpu/b2", "cpu/a2")},
        )

    def test_colocation_cut_is_rejected(self):
        nodes = [
            {"name": "a", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "g1", "op": "MatMul", "inputs": ["a", "a"],
             "attrs": {"T": 1, "_class": [b"loc:@shared"]}},
            {"name": "g2", "op": "MatMul", "inputs": ["a", "a"],
             "attrs": {"T": 1, "_class": [b"loc:@shared"]}},
        ]
        model = SavedModelReader().read(
            write_model(self.directory, nodes, name="colo.pb")
        )
        spec_path = _config(
            self.directory, model, [{"kind": "node", "id": "g1"}], name="colo.json"
        )
        with self.assertRaisesRegex(PartitionValidationError, "colocation_cut"):
            self.part.design(model, config_path=spec_path)

    def test_control_flow_and_op_crossing_are_reported_by_validator(self):
        nodes = [
            {"name": "a", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "left/s1", "op": "Switch", "inputs": ["a", "a"]},
            {"name": "right/m1", "op": "Merge", "inputs": ["left/s1"]},
        ]
        model = SavedModelReader().read(
            write_model(self.directory, nodes, name="cfcut.pb")
        )
        spec = _spec(model, target_ids=("cpu", "gpu"))
        candidate = CutCandidate(
            spec=spec,
            sides=(
                SideAssignment("cpu", ("a", "left/s1")),
                SideAssignment("gpu", ("right/m1",)),
            ),
            boundary_edges=(
                BoundaryEdge(
                    tensor="left/s1",
                    source="left/s1",
                    target="right/m1",
                    source_side="cpu",
                    target_side="gpu",
                    index=0,
                    control=False,
                    dtype="float32",
                    shape=None,
                    evidence="unknown",
                ),
            ),
            expansion_notes=(),
            metrics=StaticMetrics(
                boundary_tensor_count=1,
                boundary_edge_count=1,
                known_boundary_bytes=0,
                unknown_shape_count=1,
                side_node_counts=(("cpu", 2), ("gpu", 1)),
            ),
        )
        view = GraphView.from_graph_def(model.graph_def)
        report = PartitionValidator().validate(candidate, view, model.graph_def, hardware=fixture_hardware())
        codes = {entry.code for entry in report.errors}
        self.assertIn("control_flow_cut", codes)
        self.assertIn("control_flow_crossing", codes)

    def test_boundary_edge_mismatch_is_reported(self):
        nodes = [
            {"name": "a", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "g1", "op": "Identity", "inputs": ["a"], "attrs": {"T": 1}},
            {"name": "c1", "op": "Identity", "inputs": ["a"], "attrs": {"T": 1}},
        ]
        model = SavedModelReader().read(
            write_model(self.directory, nodes, name="bedge.pb")
        )
        spec = _spec(model)
        candidate = CutCandidate(
            spec=spec,
            sides=(
                SideAssignment("cpu", ("a", "c1")),
                SideAssignment("gpu", ("g1",)),
            ),
            boundary_edges=(),
            expansion_notes=(),
            metrics=StaticMetrics(0, 0, 0, 0, (("cpu", 2), ("gpu", 1))),
        )
        view = GraphView.from_graph_def(model.graph_def)
        report = PartitionValidator().validate(candidate, view, model.graph_def, hardware=fixture_hardware())
        self.assertIn(
            "boundary_edge_mismatch",
            {entry.code for entry in report.errors},
        )
        with self.assertRaises(PartitionValidationError):
            GraphPartitioner(hardware=fixture_hardware()).validate(model, ResolvedCandidate(candidate, view))

    def test_unknown_side_is_reported(self):
        nodes = [
            {"name": "a", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "g1", "op": "Identity", "inputs": ["a"], "attrs": {"T": 1}},
        ]
        model = SavedModelReader().read(
            write_model(self.directory, nodes, name="unknown-side.pb")
        )
        candidate = CutCandidate(
            spec=_spec(model),
            sides=(
                SideAssignment("cpu", ("a", "g1")),
                SideAssignment("npu", ()),
            ),
            boundary_edges=(),
            expansion_notes=(),
            metrics=StaticMetrics(0, 0, 0, 0, (("cpu", 2), ("npu", 0))),
        )
        view = GraphView.from_graph_def(model.graph_def)
        report = PartitionValidator().validate(candidate, view, model.graph_def, hardware=fixture_hardware())
        codes = {entry.code for entry in report.errors}
        self.assertIn("unknown_side", codes)
        self.assertIn("empty_side", codes)

    def test_resource_crossing_is_rejected(self):
        nodes = [
            {"name": "a", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "ta", "op": "TensorArrayV3", "inputs": ["a"],
             "attrs": {"dtype": 1}},
            {"name": "out", "op": "Identity", "inputs": ["ta"],
             "attrs": {"T": 1}},
        ]
        model = SavedModelReader().read(
            write_model(self.directory, nodes, name="res.pb")
        )
        spec_path = _config(
            self.directory, model, [{"kind": "node", "id": "out"}], name="res.json"
        )
        with self.assertRaisesRegex(PartitionValidationError, "resource_crossing"):
            self.part.design(model, config_path=spec_path)

    def test_plan_defers_independent_validation(self):
        nodes = [
            {"name": "a", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "ta", "op": "TensorArrayV3", "inputs": ["a"],
             "attrs": {"dtype": 1}},
            {"name": "out", "op": "Identity", "inputs": ["ta"],
             "attrs": {"T": 1}},
        ]
        model = SavedModelReader().read(
            write_model(self.directory, nodes, name="defer-val.pb")
        )
        spec_path = _config(
            self.directory, model, [{"kind": "node", "id": "out"}],
            name="defer-val.json",
        )
        draft = self.part.plan(model, config_path=spec_path)
        self.assertIsInstance(draft, PartitionPlan)
        report = PartitionValidator().validate(
            draft.candidate,
            draft.view,
            draft.model.graph_def,
            draft.model.meta_graph,
            hardware=self.part.hardware,
        )
        self.assertIn("resource_crossing", {entry.code for entry in report.errors})
        with self.assertRaises(PartitionValidationError):
            self.part.design(model, config_path=spec_path)

    def test_shared_variable_infrastructure_is_not_a_boundary(self):
        nodes = [
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "gpu/v", "op": "VariableV2",
             "attrs": {"dtype": 1, "_class": [b"loc:@gpu/v"]}},
            {"name": "gpu/v/init", "op": "Const", "attrs": {"dtype": 1}},
            {"name": "gpu/v/Assign", "op": "Assign",
             "inputs": ["gpu/v", "gpu/v/init"],
             "attrs": {"T": 1, "_class": [b"loc:@gpu/v"]}},
            {"name": "gpu/v/read", "op": "Identity", "inputs": ["gpu/v"],
             "attrs": {"T": 1, "_class": [b"loc:@gpu/v"]}},
            {"name": "gpu/mm", "op": "MatMul",
             "inputs": ["gpu/v/read", "gpu/v/read"], "attrs": {"T": 1}},
            {"name": "cpu/out", "op": "Identity", "inputs": ["input"],
             "attrs": {"T": 1}},
        ]
        model = SavedModelReader().read(
            write_model(self.directory, nodes, name="infra.pb")
        )
        spec_path = _config(
            self.directory, model, [{"kind": "scope", "id": "gpu"}],
            name="infra.json",
        )
        plan = GraphPartitioner(hardware=fixture_hardware()).design(model, config_path=spec_path)

        candidate = plan.candidate
        self.assertEqual(
            candidate.shared_infrastructure_nodes,
            ("gpu/v", "gpu/v/Assign", "gpu/v/init", "gpu/v/read"),
        )
        self.assertEqual(_side(candidate, "gpu"), ("gpu/mm",))
        self.assertEqual(candidate.boundary_edges, ())
        self.assertEqual(candidate.metrics.shared_infrastructure_node_count, 4)

    def test_dead_variable_update_does_not_enter_shared_infrastructure(self):
        nodes = [
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "cpu/prep", "op": "Identity", "inputs": ["input"],
             "attrs": {"T": 1}},
            {"name": "gpu/v", "op": "VariableV2",
             "attrs": {"dtype": 1, "_class": [b"loc:@gpu/v"]}},
            {"name": "gpu/v/init", "op": "Const", "attrs": {"dtype": 1}},
            {"name": "gpu/v/Assign", "op": "Assign",
             "inputs": ["gpu/v", "gpu/v/init"],
             "attrs": {"T": 1, "_class": [b"loc:@gpu/v"]}},
            {"name": "gpu/v/read", "op": "Identity", "inputs": ["gpu/v"],
             "attrs": {"T": 1, "_class": [b"loc:@gpu/v"]}},
            {"name": "gpu/mm", "op": "MatMul",
             "inputs": ["cpu/prep", "gpu/v/read"], "attrs": {"T": 1}},
            {"name": "gpu/out", "op": "Identity", "inputs": ["gpu/mm"],
             "attrs": {"T": 1}},
            {"name": "gpu/mm/Assign", "op": "Assign",
             "inputs": ["gpu/v", "gpu/mm"],
             "attrs": {"T": 1, "_class": [b"loc:@gpu/v"]}},
        ]
        signature = {
            "inputs": {"x": ("input:0", 1)},
            "outputs": {"y": ("gpu/out:0", 1)},
        }
        model = SavedModelReader().read(
            write_model(
                self.directory,
                nodes,
                name="dead-update.pb",
                signature=signature,
            )
        )
        spec_path = _config(
            self.directory,
            model,
            [{"kind": "scope", "id": "gpu"}],
            name="dead-update.json",
        )
        payload = json.loads(Path(spec_path).read_text())
        payload["partition"]["targets"][0]["devices"][0]["units"] = [
            {"kind": "node", "id": "input"}, {"kind": "scope", "id": "cpu"}]
        Path(spec_path).write_text(json.dumps(payload))
        plan = GraphPartitioner(hardware=fixture_hardware()).design(
            model, config_path=spec_path, prune_dead=True
        )

        self.assertIsNot(plan.model, model)
        self.assertIn("gpu/mm/Assign", plan.pruned_nodes)
        self.assertIn("gpu/v/Assign", plan.pruned_nodes)
        self.assertIn("gpu/v/init", plan.pruned_nodes)
        infrastructure = plan.candidate.shared_infrastructure_nodes
        self.assertIn("gpu/v", infrastructure)
        self.assertIn("gpu/v/read", infrastructure)
        self.assertNotIn("input", infrastructure)
        self.assertNotIn("cpu/prep", infrastructure)
        self.assertNotIn("gpu/mm", infrastructure)
        self.assertEqual(_side(plan.candidate, "gpu"), ("gpu/mm", "gpu/out"))
        self.assertEqual(
            [(edge.source, edge.target) for edge in plan.candidate.boundary_edges],
            [("cpu/prep", "gpu/mm")],
        )

    def test_unknown_boundary_dtype_is_rejected(self):
        nodes = [
            {"name": "a", "op": "Placeholder"},
            {"name": "c", "op": "Identity", "inputs": ["a"]},
        ]
        model = SavedModelReader().read(
            write_model(self.directory, nodes, name="dtype.pb")
        )
        spec_path = _config(
            self.directory, model, [{"kind": "node", "id": "c"}], name="dtype.json"
        )
        with self.assertRaisesRegex(
            PartitionValidationError, "boundary_dtype_unknown"
        ):
            self.part.design(model, config_path=spec_path)


@unittest.skipUnless(HAS_TF, "TensorFlow is not installed")
class AdditionalResolverTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.directory = Path(self._tmp.name)



    def test_unit_with_only_infrastructure_members_is_rejected(self):
        nodes = [
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "var/v", "op": "VariableV2", "attrs": {"dtype": 1}},
            {"name": "var/v/read", "op": "Identity", "inputs": ["var/v"],
             "attrs": {"T": 1}},
            {"name": "work/x", "op": "Identity", "inputs": ["input"],
             "attrs": {"T": 1}},
        ]
        model = SavedModelReader().read(
            write_model(self.directory, nodes, name="infra-only.pb")
        )
        with self.assertRaisesRegex(PartitionResolveError, "no compute members"):
            PartitionSpecResolver(model, hardware=fixture_hardware()).resolve(
                _spec(
                    model,
                    units={"gpu": (PartitionUnitSpec(kind="scope", id="var"),)},

                )
            )


@unittest.skipUnless(HAS_TF, "TensorFlow is not installed")
class HeuristicAndParityTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.directory = Path(self._tmp.name)
        self.model = SavedModelReader().read(
            write_model(self.directory, ACYCLIC_PIPELINE)
        )
        self.part = GraphPartitioner(hardware=fixture_hardware())

    def test_manual_config_and_equivalent_heuristic_spec_match(self):
        results = self.part.evaluate(
            self.model, heuristics=[FixedScopeSource("gpu")]
        )
        heuristic_spec = results[0].spec
        path = self.directory / "from-heuristic.json"
        path.write_bytes(heuristic_spec.serialize())
        manual_plan = self.part.design(self.model, config_path=str(path))
        self.assertEqual(manual_plan.candidate, results[0].candidate)

    def test_scope_heuristic_emits_two_targets(self):
        results = self.part.evaluate(
            self.model, heuristics=[FixedScopeSource("gpu")]
        )
        spec = results[0].spec
        self.assertEqual(spec.target_ids(), ("cpu", "gpu"))
        self.assertEqual(spec.host, "cpu")
        self.assertEqual(
            [unit.key() for unit in spec.target("gpu").devices[0].units],
            [("scope", "gpu")],
        )

    def test_evaluate_reports_failures_without_dropping_them(self):
        results = self.part.evaluate(
            self.model,
            heuristics=[FixedScopeSource("nope"), FixedScopeSource("gpu")],
        )
        self.assertIsNotNone(results[0].error)
        self.assertIn("unknown or empty scope", results[0].error)
        self.assertIsNotNone(results[0].spec)
        self.assertIsNone(results[1].error)

    def test_repeated_runs_are_byte_stable(self):
        first = self.part.design(self.model, heuristic=FixedScopeSource("gpu"))
        second = self.part.design(self.model, heuristic=FixedScopeSource("gpu"))
        self.assertEqual(first.serialize(), second.serialize())

    def test_scope_requires_explicit_hardware(self):
        with self.assertRaisesRegex(PartitionSpecError, "explicit rich Hardware v1"):
            GraphPartitioner().design(self.model, heuristic="scope")


if __name__ == "__main__":
    unittest.main()
