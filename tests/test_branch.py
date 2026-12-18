"""Finerank planning and replay on a synthetic multi-output graph."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from annc_partition.common.errors import PartitionSpecError
from annc_partition.partition import GraphPartitioner, ScopeHeuristic, SketchHeuristic
from annc_partition.partition.finerank import extract_finerank
from annc_partition.partition.prune import prune_dead_nodes
from annc_partition.reader import SavedModelReader
from annc_partition.spec import PartitionSpec, PartitionUnitSpec
from tests.helpers import build_model, write_model
from tests.partition_fixtures import gpu_fixture_hardware, target_spec
from tests.scope.topology_support import topology
from tensorflow.core.protobuf.saved_model_pb2 import SavedModel


ROOT = "model_2/main_2/finerank_out"


def identity(name, *inputs):
    return {"name": name, "op": "Identity", "inputs": inputs, "attrs": {"T": 1}}


def merge(name, *inputs):
    return {"name": name, "op": "Merge", "inputs": inputs, "attrs": {"T": 1, "N": len(inputs)}}


class BranchTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.model = SavedModelReader().read(write_model(tmp.name, [
            {"name": "x", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "model_2/ready", "op": "NoOp"},
            identity(ROOT, "x", "^model_2/ready"),
            identity("model_2/other_out", "x"),
            identity("alt/finerank_out", "x"),
            identity("copy/finerank_out", "x"),
            merge("route/inner", "alt/finerank_out", "copy/finerank_out:0"),
            merge("route/Merge", "route/inner:0", "alt/finerank_out"),
            {"name": "route/ports", "op": "Merge", "attrs": {"T": 3, "N": 2},
             "inputs": ["route/inner:1", "route/inner:1"]},
            identity("route/other_out", "x"),
            merge("route/mixed", "copy/finerank_out", "route/other_out"),
            identity("unused", "x"),
        ]))
        self.part = GraphPartitioner(hardware=gpu_fixture_hardware())

    def signed_model(self, *, same_output=False, first="net/a/finerank_out"):
        nodes = [
            {"name": "x", "op": "Placeholder", "attrs": {"dtype": 1}},
            identity("old/finerank_out", "x"),
            identity(first, "x"),
            identity("net/b/finerank_out", "x"),
            merge("net/result", first, "net/b/finerank_out"),
            identity("net/other_out", "x"),
        ]
        saved = SavedModel.FromString(build_model(nodes, signature={
            "inputs": {"x": ("x:0", 1)}, "outputs": {"scores": ("net/result:0", 1)},
        }))
        signatures = saved.meta_graphs[0].signature_def
        signatures["other"].CopyFrom(signatures["serving_default"])
        if not same_output:
            signatures["other"].outputs["scores"].name = "net/other_out:0"
        path = Path(self.model.path).with_name("signed.pb")
        path.write_bytes(saved.SerializeToString(deterministic=True))
        return SavedModelReader().read(path)

    def test_library_defaults_keep_unreachable_nodes(self):
        model = SavedModelReader().read(write_model(Path(self.model.path).parent, [
            {"name": "x", "op": "Placeholder", "attrs": {"dtype": 1}},
            identity("net/score", "x"), identity("unused", "x"),
        ], name="defaults.pb", signature={
            "inputs": {"x": ("x:0", 1)}, "outputs": {"scores": ("net/score:0", 1)},
        }))
        strategy = ScopeHeuristic("net")
        result, = self.part.evaluate(model, heuristics=[strategy])
        self.assertIsNone(result.error)
        for plan in (self.part.plan(model, heuristic=strategy), self.part.resolve(model, heuristic=strategy),
                     self.part.design(model, heuristic=strategy), result.plan):
            self.assertEqual(plan.pruned_nodes, ())
            self.assertIn("unused", plan.candidate.side_nodes("cpu"))
        pruned = self.part.plan(model, heuristic=strategy, prune_dead=True)
        self.assertEqual(pruned.pruned_nodes, ("unused",))

    def test_zero_signature_without_pruning_or_filter_keeps_the_whole_graph(self):
        for prune, skip in ((False, False), (True, True)):
            with self.subTest(prune=prune, skip=skip):
                plan = self.part.plan(self.model, heuristic=ScopeHeuristic("model_2"), prune_dead=prune,
                                      skip_finerank_filter=skip)
                self.assertEqual(plan.pruned_nodes, ())
                self.assertEqual(plan.model.serialized_bytes, self.model.serialized_bytes)
                self.assertIsNone(plan.candidate.spec.interface)
                self.assertIsNone(plan.resolved_interface)
                self.assertIn("unused", plan.candidate.side_nodes("cpu"))
                self.assertEqual("model_2/other_out" in plan.candidate.side_nodes("gpu"), skip)

    def test_automatic_pruning_uses_only_the_score_when_cache_is_absent(self):
        plan = self.part.plan(self.model, heuristic=ScopeHeuristic("model_2"), prune_dead=True)
        self.assertEqual({n.name for n in plan.model.graph_def.node}, {"x", "model_2/ready", ROOT})
        self.assertEqual([(o.name, o.tensor) for o in plan.candidate.spec.interface.outputs],
                         [("rank_stage_4", ROOT + ":0")])
        self.assertIn("route/Merge", plan.pruned_nodes)

    def test_automatic_pruning_keeps_cache_and_matches_explicit_fetches(self):
        cache = "model_2/main_2/finerank_cache_out"
        model = SavedModelReader().read(write_model(Path(self.model.path).parent, [
            {"name": "x", "op": "Placeholder", "attrs": {"dtype": 1}},
            identity("model_2/score", "x"), identity(ROOT, "model_2/score"),
            identity("cache/input", "x"), identity(cache, "cache/input"),
            identity("other/score", "x"), merge("result", ROOT, "other/score"),
        ], name="cache.pb"))
        original = model.serialized_bytes
        strategy = ScopeHeuristic("model_2")
        plan = self.part.design(model, heuristic=strategy, prune_dead=True)
        explicit = self.part.plan(model, heuristic=strategy, prune_dead=True, fetches=(
            f"rank_stage_4={ROOT}:0", f"rank_stage_4_cache={cache}:0",
        ))
        self.assertEqual(plan.candidate, explicit.candidate)
        self.assertEqual(plan.pruned_nodes, ("other/score", "result"))
        self.assertEqual(plan.resolved_interface.output("rank_stage_4_cache").tensor, cache + ":0")
        self.assertIn(cache, plan.candidate.side_nodes("cpu"))
        result, = self.part.evaluate(model, heuristics=[strategy], prune_dead=True)
        self.assertIsNone(result.error)
        self.assertEqual(result.candidate, plan.candidate)
        self.assertEqual(result.plan.pruned_nodes, plan.pruned_nodes)
        for fetches in ((f"score={ROOT}",), (f"same={ROOT}", f"same={cache}"), ("result:0",)):
            with self.subTest(fetches=fetches):
                actual = self.part.plan(model, heuristic=strategy, prune_dead=True, fetches=fetches)
                self.assertEqual(actual.pruned_nodes, plan.pruned_nodes)
                self.assertEqual(actual.candidate, plan.candidate)
        self.assertEqual(model.serialized_bytes, original)

    def test_signed_finerank_rebuilds_missing_outputs_and_retains_input_defaults(self):
        cache = "model_2/main_2/finerank_cache_out"
        saved = SavedModel.FromString(build_model([
            {"name": "x", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "y", "op": "Placeholder", "attrs": {"dtype": 1}},
            identity(ROOT, "x"), identity(cache, "x"), identity("other/out", "y"),
        ], signature={"inputs": {"query": ("x:0", 1), "unused": ("y:0", 1)},
                      "outputs": {"other": ("other/out:0", 1)}}))
        saved.meta_graphs[0].signature_def["serving_default"].defaults["query"].dtype = 1
        path = Path(self.model.path).with_name("signed-cache.pb")
        path.write_bytes(saved.SerializeToString(deterministic=True))
        model = SavedModelReader().read(path)
        strategy = ScopeHeuristic("model_2")
        for fetches in ((), ("other=other/out:0",)):
            plan = self.part.plan(model, heuristic=strategy, prune_dead=True, fetches=fetches)
            self.assertEqual(plan.pruned_nodes, ("other/out", "y"))
            signature = plan.model.meta_graph.signature_def["serving_default"]
            self.assertEqual(set(signature.inputs), {"query"})
            self.assertEqual(set(signature.defaults), {"query"})
            self.assertEqual({k: v.name for k, v in signature.outputs.items()},
                             {"rank_stage_4": ROOT + ":0", "rank_stage_4_cache": cache + ":0"})
            self.assertIsNone(plan.candidate.spec.interface)
            self.assertEqual(plan.model.copy_meta_graph(), plan.model.meta_graph)
        self.assertEqual(model.meta_graph, saved.meta_graphs[0])

    def test_finerank_prunes_other_signature_outputs_and_keeps_placement_dependencies(self):
        saved = SavedModel.FromString(build_model([
            {"name": "x", "op": "Placeholder", "attrs": {"dtype": 1}},
            identity("anchor/input", "x"), identity("anchor/out", "anchor/input"),
            {"name": ROOT, "op": "Identity", "inputs": ["x"],
             "attrs": {"T": 1, "_class": [b"loc:@anchor/out"]}},
            identity("other_out", "x"), identity("unused", "x"),
        ], signature={"inputs": {"x": ("x:0", 1)},
                      "outputs": {"scores": (ROOT + ":0", 1), "other": ("other_out:0", 1)}}))
        meta = saved.meta_graphs[0]
        meta.collection_def["heads"].node_list.value.extend([ROOT, "other_out", "unused"])
        path = Path(self.model.path).with_name("placement.pb")
        path.write_bytes(saved.SerializeToString(deterministic=True))
        model = SavedModelReader().read(path)
        expected, dropped = prune_dead_nodes(model)
        plan = self.part.plan(model, heuristic=ScopeHeuristic("model_2"), prune_dead=True)
        self.assertEqual(dropped, ("unused",))
        self.assertEqual(plan.pruned_nodes, ("other_out", "unused"))
        self.assertEqual(set(plan.model.meta_graph.signature_def["serving_default"].outputs), {"scores"})
        skipped = self.part.plan(model, heuristic=ScopeHeuristic("model_2"), prune_dead=True,
                                 skip_finerank_filter=True)
        self.assertEqual(skipped.model.serialized_bytes, expected.serialized_bytes)
        graphs = extract_finerank(plan.model)
        self.assertFalse(graphs.excluded)
        branch = graphs.snapshot.meta_graph
        self.assertEqual({n.name for n in branch.graph_def.node},
                         {"x", "anchor/input", "anchor/out", ROOT})
        self.assertEqual(list(branch.collection_def["heads"].node_list.value), [ROOT])
        self.assertEqual(set(branch.signature_def["serving_default"].outputs), {"scores"})
        self.assertEqual(model.meta_graph, meta)

    def test_planning_signature_can_change_without_removing_nodes(self):
        model = SavedModelReader().read(write_model(Path(self.model.path).parent, [
            {"name": "x", "op": "Placeholder", "attrs": {"dtype": 1}},
            identity("features", "x"), identity(ROOT, "features"),
        ], name="same-nodes.pb", signature={
            "inputs": {"x": ("x:0", 1)},
            "outputs": {"features": ("features:0", 1), "scores": (ROOT + ":0", 1)},
        }))
        graphs = extract_finerank(model)
        self.assertFalse(graphs.excluded)
        self.assertEqual(graphs.snapshot.graph_def, model.graph_def)
        self.assertEqual(set(graphs.snapshot.meta_graph.signature_def["serving_default"].outputs), {"scores"})
        self.assertEqual(set(graphs.active.meta_graph.signature_def["serving_default"].outputs),
                         {"scores", "features"})
        self.assertEqual(graphs.active.serialized_bytes, model.serialized_bytes)

    def test_merged_namesakes_without_fixed_root_keep_the_active_graph(self):
        with TemporaryDirectory() as tmp:
            model = SavedModelReader().read(write_model(tmp, [
                {"name": "x", "op": "Placeholder", "attrs": {"dtype": 1}},
                identity("z", "x"),
                merge("inside", "z", "x"),
                identity("a/finerank_out", "inside"),
                identity("b/finerank_out", "x"),
                identity("c/finerank_out", "x"),
                merge("inner", "a/finerank_out", "b/finerank_out:0"),
                merge("outer", "inner:0", "c/finerank_out"),
            ], signature={"inputs": {"x": ("x:0", 1)}, "outputs": {"scores": ("outer:0", 1)}}))
            graphs = extract_finerank(model)
            self.assertEqual(graphs.snapshot.serialized_bytes, model.serialized_bytes)
            self.assertFalse(graphs.excluded)
            self.assertIsNone(graphs.planning_interface)

    def test_single_namesake_does_not_trigger_filtering(self):
        model = SavedModelReader().read(write_model(Path(self.model.path).parent, [
            {"name": "x", "op": "Placeholder", "attrs": {"dtype": 1}},
            identity("other/finerank_out", "x"), identity("other/sibling", "x"),
        ], name="namesake.pb"))
        plan = self.part.plan(model, heuristic=ScopeHeuristic("other"))
        self.assertEqual(set(plan.candidate.side_nodes("gpu")), {"other/finerank_out", "other/sibling"})

    def test_conflicting_fetch_cannot_prune_the_fixed_root_unless_skipped(self):
        fetches = ("alt/finerank_out:0", "model_2/other_out:0")
        with self.assertLogs("annc_partition.partition.finerank", level="WARNING") as logs:
            plan = self.part.plan(self.model, heuristic=ScopeHeuristic("model_2"), prune_dead=True,
                                  fetches=fetches)
        self.assertIn("alt/finerank_out:0", logs.output[0])
        self.assertEqual({n.name for n in plan.model.graph_def.node}, {"x", "model_2/ready", ROOT})
        skipped = self.part.plan(self.model, heuristic=ScopeHeuristic("alt"), prune_dead=True,
                                 fetches=fetches, skip_finerank_filter=True)
        self.assertIn(ROOT, skipped.pruned_nodes)
        self.assertEqual({n.name for n in skipped.model.graph_def.node},
                         {"x", "alt/finerank_out", "model_2/other_out"})

    def test_fixed_root_with_downstream_consumer_keeps_upstream_merge(self):
        model = SavedModelReader().read(write_model(Path(self.model.path).parent, [
            {"name": "x", "op": "Placeholder", "attrs": {"dtype": 1}},
            identity("y", "x"), merge("inside", "x", "y"),
            identity(ROOT, "inside"), identity("postprocess", ROOT),
        ], name="postprocess.pb"))
        graphs = extract_finerank(model)
        self.assertEqual(graphs.excluded, {"postprocess"})
        self.assertEqual({n.name for n in graphs.snapshot.graph_def.node}, {"x", "y", "inside", ROOT})
        self.assertEqual([o.tensor for o in graphs.planning_interface.outputs], [ROOT + ":0"])

    def test_fixed_root_applies_to_automatic_and_manual_planning(self):
        model = SavedModelReader().read(write_model(Path(self.model.path).parent, [
            {"name": "x", "op": "Placeholder", "attrs": {"dtype": 1}},
            identity("a/finerank_out", "x"), identity("b/finerank_out", "x"),
            identity("model_2/hidden", "x"), identity(ROOT, "model_2/hidden"),
            merge("inner", "a/finerank_out", ROOT + ":0"),
            merge("result", "inner", "b/finerank_out"),
            identity("other_out", "x"), identity("dead/finerank_out", "x"),
        ], signature={"inputs": {"x": ("x:0", 1)},
                      "outputs": {"scores": ("result:0", 1), "other": ("other_out:0", 1)}}))
        active, dropped = prune_dead_nodes(model)
        graphs = extract_finerank(active)
        self.assertEqual({n.name for n in graphs.snapshot.graph_def.node}, {"x", "model_2/hidden", ROOT})
        self.assertEqual([o.tensor for o in graphs.planning_interface.outputs], [ROOT + ":0"])
        self.assertEqual(graphs.active.meta_graph.signature_def, model.meta_graph.signature_def)
        self.assertEqual(dropped, ("dead/finerank_out",))
        skipped = self.part.plan(model, heuristic=ScopeHeuristic("model_2"), prune_dead=True,
                                 skip_finerank_filter=True)
        self.assertEqual(skipped.model.graph_def, graphs.active.graph_def)
        self.assertEqual(skipped.pruned_nodes, dropped)

        manual = PartitionSpec(model.sha256, (
            target_spec("cpu", [PartitionUnitSpec("node", "x")]),
            target_spec("gpu", [PartitionUnitSpec("scope", "model_2")]),
        ))
        plan = self.part.plan(model, config_path=manual, prune_dead=True)
        self.assertEqual(set(plan.candidate.side_nodes("gpu")), {"model_2/hidden", ROOT})
        self.assertTrue({"a/finerank_out", "b/finerank_out"} <= set(plan.candidate.side_nodes("cpu")))

    def test_one_branch_replays_without_merged_outputs(self):
        with TemporaryDirectory() as tmp:
            model = SavedModelReader().read(write_model(tmp, [
                {"name": "x", "op": "Placeholder", "attrs": {"dtype": 1}},
                {"name": "y", "op": "Placeholder", "attrs": {"dtype": 1}},
                identity(ROOT, "x"), identity("model_2/alt/finerank_out", "y"),
                merge("route/Merge", ROOT, "model_2/alt/finerank_out"),
                identity("model_2/other_out", "x"),
            ]))
            draft = self.part.plan(model, heuristic=ScopeHeuristic("model_2"), prune_dead=True,
                                   fetches=("other=model_2/other_out:0", "route/Merge:0"))
            plan = self.part.validate(model, draft)
            self.assertEqual(plan.candidate.side_nodes("gpu"), (ROOT,))
            self.assertEqual(set(plan.pruned_nodes), {"route/Merge", "model_2/alt/finerank_out",
                                                     "model_2/other_out", "y"})
            self.assertEqual({o.tensor for o in plan.resolved_interface.outputs}, {ROOT + ":0"})
            replay = self.part.design(model, config_path=plan.candidate.spec, prune_dead=True,
                                      skip_finerank_filter=True)
            self.assertEqual(replay.candidate, plan.candidate)

    def test_automatic_scope_uses_the_two_input_branch_interface_only_for_planning(self):
        model = SavedModelReader().read(write_model(Path(self.model.path).parent, [
            {"name": "x", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "y", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "entry/sum", "op": "AddV2", "inputs": ["x", "y"], "attrs": {"T": 1}},
            {"name": "model_2/mm", "op": "MatMul", "inputs": ["entry/sum", "entry/sum"], "attrs": {"T": 1}},
            identity(ROOT, "model_2/mm"), identity("model_2/other_out", "y"),
        ], name="two-input.pb"))
        part = GraphPartitioner(hardware=topology())
        plan = part.plan(model, heuristic="scope")
        result, = part.evaluate(model, heuristics=[ScopeHeuristic()])
        self.assertIsNone(result.error)
        self.assertEqual(result.candidate, plan.candidate)
        self.assertIsNone(plan.candidate.spec.interface)
        owners = dict(plan.candidate.node_devices)
        self.assertEqual((owners[ROOT], owners["model_2/other_out"]), ("gpu1", "cpu0"))

    def test_single_leaf_with_shared_input_preserves_both_static_boundaries(self):
        plan = self.part.design(self.signed_model(), heuristic=ScopeHeuristic("net/a"), prune_dead=True)
        self.assertEqual(plan.candidate.side_nodes("gpu"), ("net/a/finerank_out",))
        self.assertEqual(
            {(edge.source, edge.target) for edge in plan.candidate.boundary_edges},
            {("x", "net/a/finerank_out"), ("net/a/finerank_out", "net/result")},
        )

    def test_signed_model_without_fixed_root_resolves_all_live_branches(self):
        model = self.signed_model()
        before = model.serialized_bytes
        plan = self.part.design(model, heuristic=ScopeHeuristic("net"), prune_dead=True)
        self.assertEqual(plan.pruned_nodes, ("old/finerank_out",))
        self.assertEqual(set(plan.candidate.side_nodes("gpu")),
                         {"net/a/finerank_out", "net/b/finerank_out", "net/result", "net/other_out"})
        self.assertEqual(set(plan.model.meta_graph.signature_def), {"serving_default", "other"})
        self.assertEqual(plan.model.meta_graph.signature_def, model.meta_graph.signature_def)
        self.assertNotIn("old/finerank_out", {n.name for n in plan.model.graph_def.node})
        self.assertEqual(plan.candidate.spec.graph_sha256, model.sha256)
        self.assertIsNone(plan.candidate.spec.interface)
        self.assertIsNone(plan.resolved_interface)
        self.assertEqual(model.serialized_bytes, before)
        self.assertEqual(model.copy_saved_model().meta_graphs[0], model.meta_graph)
        for skip in (False, True):
            replay = self.part.plan(model, config_path=plan.candidate.spec, prune_dead=True, skip_finerank_filter=skip)
            self.assertEqual(replay.candidate, plan.candidate)
            self.assertEqual(replay.pruned_nodes, plan.pruned_nodes)
        result, = self.part.evaluate(model, heuristics=[ScopeHeuristic("net")], prune_dead=True)
        self.assertIsNone(result.error)
        self.assertEqual(result.candidate, plan.candidate)
        self.assertEqual(result.plan.pruned_nodes, plan.pruned_nodes)

    def test_signed_sketch_snapshot_and_skip_filter(self):
        for same in (False, True):
            model = self.signed_model(same_output=same, first=ROOT)
            for skip in (False, True):
                seen = []

                def record(argv):
                    snap = SavedModelReader().read(argv[0])
                    self.assertNotIn("--interface", argv)
                    if not skip:
                        outputs = snap.meta_graph.signature_def["serving_default"].outputs
                        self.assertEqual({o.name for o in outputs.values()}, {ROOT + ":0"})
                    seen.append((set(snap.meta_graph.signature_def), {n.name for n in snap.graph_def.node}))
                    raise ValueError("snapshot checked")

                package = SimpleNamespace(partition=SimpleNamespace(main=record))
                with self.subTest(skip=skip, same=same), patch.dict(sys.modules, {"annc_sketch": package}):
                    with self.assertRaisesRegex(PartitionSpecError, "snapshot checked"):
                        self.part.plan(model, heuristic="sketch", prune_dead=True, skip_finerank_filter=skip)
                    self.assertEqual(len(seen), 1)
                    signatures, nodes = seen[0]
                    self.assertEqual(signatures, {"serving_default", "other"} if skip else {"serving_default"})
                    self.assertNotIn("old/finerank_out", nodes)
                    self.assertEqual("net/other_out" in nodes, skip and not same)
                    self.assertEqual("net/result" in nodes, skip)
                    self.assertEqual("net/b/finerank_out" in nodes, skip)
                    self.assertIn(ROOT, nodes)

    def test_signed_multi_output_sketch_preserves_matching_signature_metadata(self):
        for name, multiple in (("serve", False), ("serving_default", False), ("serving_default", True)):
            saved = SavedModel.FromString(build_model([
                {"name": "x", "op": "Placeholder", "attrs": {"dtype": 1}},
                {"name": "aux", "op": "Placeholder", "attrs": {"dtype": 1}},
                identity(ROOT, "x"), identity("b/finerank_out", "x"),
                merge("net/merged", ROOT, "b/finerank_out"),
                identity("net/other_out", "aux"), identity("unused/finerank_out", "x"),
            ], signature={
                "name": name, "inputs": {"x": ("x:0", 1), "aux": ("aux:0", 1)},
                "outputs": {"predictions": ("net/merged:0", 1), "index": ("net/merged:1", 3),
                            "a": (ROOT + ":0", 1), "b": ("b/finerank_out:0", 1),
                            "finerank": ("net/other_out:0", 1)},
            }))
            signatures = saved.meta_graphs[0].signature_def
            signatures[name].defaults["aux"].dtype = 1
            if multiple:
                signatures["secondary"].CopyFrom(signatures[name])
            path = Path(self.model.path).with_name("multi.pb")
            path.write_bytes(saved.SerializeToString(deterministic=True))
            model = SavedModelReader().read(path)
            for skip in (False, True):
                def inspect(argv):
                    snap = SavedModelReader().read(argv[0])
                    self.assertNotIn("--interface", argv)
                    self.assertEqual(set(snap.meta_graph.signature_def), set(signatures) if skip else {name})
                    signature = snap.meta_graph.signature_def[name]
                    self.assertEqual(set(signature.outputs), set(signatures[name].outputs) if skip else {"a"})
                    for key in signature.outputs:
                        self.assertEqual(signature.outputs[key], signatures[name].outputs[key])
                    self.assertEqual(set(signature.inputs), {"x", "aux"} if skip else {"x"})
                    self.assertEqual(set(signature.defaults), {"aux"} if skip else set())
                    expected = {"x", ROOT}
                    if skip:
                        expected.update({"aux", "b/finerank_out", "net/other_out", "net/merged"})
                    self.assertEqual({n.name for n in snap.graph_def.node}, expected)
                    raise ValueError("snapshot checked")

                package = SimpleNamespace(partition=SimpleNamespace(main=inspect))
                with self.subTest(name=name, multiple=multiple, skip=skip), patch.dict(sys.modules, {"annc_sketch": package}):
                    with self.assertRaisesRegex(PartitionSpecError, "snapshot checked"):
                        self.part.plan(model, heuristic="sketch", prune_dead=True, skip_finerank_filter=skip)
            self.assertEqual(model.meta_graph.signature_def, signatures)

    def test_same_finerank_nodes_with_or_without_signatures_and_explicit_fetches(self):
        nodes = [
            {"name": "x", "op": "Placeholder", "attrs": {"dtype": 1}},
            identity(ROOT, "x"), identity("model_2/other_out", "x"),
        ]
        for mode, heads in (
            ("unsigned", {}), ("fetch", {}),
            ("default_is_other", {"serving_default": "other", "secondary": "finerank"}),
            ("no_default", {"primary": "other", "secondary": "finerank"}),
        ):
            with self.subTest(mode=mode):
                saved = SavedModel.FromString(build_model(nodes))
                signatures = saved.meta_graphs[0].signature_def
                for name, head in heads.items():
                    signature = signatures[name]
                    signature.inputs["x"].name = "x:0"
                    signature.inputs["x"].dtype = 1
                    signature.outputs["scores"].name = ROOT + ":0" if head == "finerank" else "model_2/other_out:0"
                    signature.outputs["scores"].dtype = 1
                path = Path(self.model.path).with_name(mode + ".pb")
                path.write_bytes(saved.SerializeToString(deterministic=True))
                model = SavedModelReader().read(path)
                fetches = (ROOT + ":0", "model_2/other_out:0") if mode == "fetch" else ()
                plan = self.part.plan(model, heuristic=ScopeHeuristic("model_2"), fetches=fetches)
                self.assertEqual(plan.candidate.side_nodes("gpu"), (ROOT,))
                self.assertIn("model_2/other_out", plan.candidate.side_nodes("cpu"))
                self.assertEqual(plan.model.meta_graph.signature_def, signatures)
                self.assertEqual(plan.candidate.spec.interface is not None, mode == "fetch")

    def test_sketch_uses_only_fixed_root_across_separate_signatures(self):
        saved = SavedModel.FromString(self.model.serialized_bytes)
        for name, tensor in (("serving_default", ROOT + ":0"), ("second", "route/Merge:0"),
                             ("third", "model_2/other_out:0")):
            sig = saved.meta_graphs[0].signature_def[name]
            sig.inputs["x"].name = "x:0"
            sig.inputs["x"].dtype = 1
            sig.outputs["value"].name = tensor
            sig.outputs["value"].dtype = 1
        path = Path(self.model.path).with_name("split-heads.pb")
        path.write_bytes(saved.SerializeToString(deterministic=True))
        model = SavedModelReader().read(path)

        def propose(argv):
            snapshot = SavedModelReader().read(argv[0])
            self.assertNotIn("--interface", argv)
            self.assertEqual(set(snapshot.meta_graph.signature_def), {"serving_default"})
            self.assertEqual({n.name for n in snapshot.graph_def.node}, {"x", "model_2/ready", ROOT})
            units = [{"kind": "scope", "id": "model_2"}]
            candidate = {
                "model": {"graph_sha256": snapshot.sha256},
                "partition": {"targets": [{"id": "gpu", "units": units}]},
                "origin": {"kind": "partition-sketch", "variant": "v1", "device": {}},
            }
            Path(argv[argv.index("--emit-json") + 1]).write_text(json.dumps(candidate))

        package = SimpleNamespace(partition=SimpleNamespace(main=propose))
        with patch.dict(sys.modules, {"annc_sketch": package}), patch(
            "annc_partition.partition.sketch.version", return_value="1.0.0"
        ):
            plan = self.part.plan(model, heuristic="sketch", prune_dead=True)
            result, = self.part.evaluate(model, heuristics=[SketchHeuristic()], prune_dead=True)
        self.assertEqual(result.spec, plan.candidate.spec)
        self.assertEqual(result.candidate, plan.candidate)
        self.assertIsNone(plan.candidate.spec.interface)
        self.assertIsNone(plan.resolved_interface)
        self.assertEqual(set(plan.model.meta_graph.signature_def), {"serving_default"})
        self.assertEqual(plan.model.meta_graph.signature_def["serving_default"],
                         model.meta_graph.signature_def["serving_default"])
        self.assertIn(ROOT, plan.candidate.side_nodes("gpu"))
        self.assertTrue({"route/Merge", "route/inner", "model_2/other_out"} <= set(plan.pruned_nodes))

    def test_signature_name_and_output_alias_do_not_select_a_branch(self):
        saved = SavedModel.FromString(build_model([
            {"name": "x", "op": "Placeholder", "attrs": {"dtype": 1}},
            identity("net/score", "x"), identity("net/other_out", "x"),
        ], signature={"inputs": {"x": ("x:0", 1)}, "outputs": {"finerank": ("net/score:0", 1)}}))
        signatures = saved.meta_graphs[0].signature_def
        signatures["second"].CopyFrom(signatures["serving_default"])
        signatures["second"].outputs["finerank"].name = "net/other_out:0"
        path = Path(self.model.path).with_name("no-head.pb")
        path.write_bytes(saved.SerializeToString(deterministic=True))
        plan = self.part.plan(SavedModelReader().read(path), heuristic=ScopeHeuristic("net"))
        self.assertEqual(set(plan.candidate.side_nodes("gpu")), {"net/score", "net/other_out"})

    def test_signed_direct_head_and_sibling_are_separated_for_planning_only(self):
        with TemporaryDirectory() as tmp:
            model = SavedModelReader().read(write_model(tmp, [
                {"name": "x", "op": "Placeholder", "attrs": {"dtype": 1}},
                identity(ROOT, "x"), identity("model_2/other_out", "x"),
            ], signature={"inputs": {"x": ("x:0", 1)},
                          "outputs": {"score": (ROOT + ":0", 1), "other": ("model_2/other_out:0", 1)}}))
            plan = self.part.design(model, heuristic=ScopeHeuristic("model_2"))
            self.assertEqual(plan.candidate.side_nodes("gpu"), (ROOT,))
            self.assertIn("model_2/other_out", plan.candidate.side_nodes("cpu"))
            self.assertEqual(plan.model.meta_graph.signature_def, model.meta_graph.signature_def)
            self.assertIsNone(plan.candidate.spec.interface)
            self.assertEqual(plan.pruned_nodes, ())
            replay = self.part.plan(model, config_path=plan.candidate.spec, skip_finerank_filter=True)
            self.assertEqual(replay.candidate, plan.candidate)

    def test_sketch_receives_only_the_finerank_dependencies(self):
        def inspect_inputs(argv):
            snapshot = SavedModelReader().read(argv[0])
            interface = json.loads(Path(argv[argv.index("--interface") + 1]).read_text())
            self.assertEqual({n.name for n in snapshot.graph_def.node}, {"x", "model_2/ready", ROOT})
            self.assertEqual([o["tensor"] for o in interface["outputs"]], [ROOT + ":0"])
            raise ValueError("snapshot checked")

        package = SimpleNamespace(partition=SimpleNamespace(main=inspect_inputs))
        with patch.dict(sys.modules, {"annc_sketch": package}):
            for strategy in ("sketch", "sketch-v2"):
                with self.subTest(strategy=strategy), self.assertRaisesRegex(PartitionSpecError, "snapshot checked"):
                    self.part.plan(self.model, heuristic=strategy, prune_dead=True)

    def test_ambiguous_direct_heads_are_all_live_without_choosing_one(self):
        with TemporaryDirectory() as tmp:
            model = SavedModelReader().read(write_model(tmp, [
                {"name": "x", "op": "Placeholder", "attrs": {"dtype": 1}},
                identity("a/finerank_out", "x"), identity("b/finerank_out", "x"),
                identity("a/other_out", "x"), identity("dead", "x"),
            ]))
            plan = self.part.plan(model, heuristic=ScopeHeuristic("a"), prune_dead=True)
            self.assertEqual(plan.pruned_nodes, ())
            self.assertIsNone(plan.resolved_interface)
            self.assertEqual(set(plan.candidate.side_nodes("gpu")), {"a/finerank_out", "a/other_out"})

    def test_skip_filter_still_prunes_explicit_public_outputs(self):
        plan = self.part.plan(
            self.model, heuristic=ScopeHeuristic("model_2"), skip_finerank_filter=True, prune_dead=True,
            fetches=(f"finerank={ROOT}", "other=model_2/other_out", "route/Merge"),
        )
        self.assertEqual(set(plan.pruned_nodes), {"route/ports", "route/mixed", "route/other_out", "unused"})
        self.assertIn("model_2/other_out", plan.candidate.side_nodes("gpu"))
        self.assertEqual({o.name for o in plan.resolved_interface.outputs}, {"finerank", "other", "route/Merge"})

    def test_scope_expansion_preserves_siblings_and_merged_outputs(self):
        result, = self.part.evaluate(self.model, heuristics=[ScopeHeuristic("model_2")])
        self.assertIsNone(result.error)
        self.assertEqual(set(result.candidate.side_nodes("gpu")), {"model_2/ready", ROOT})
        self.assertIn("model_2/other_out", result.candidate.side_nodes("cpu"))
        self.assertIsNone(result.plan.resolved_interface)
        self.assertEqual(result.plan.pruned_nodes, ())
        self.assertEqual(result.plan.model.serialized_bytes, self.model.serialized_bytes)

    def test_batch_keeps_automatic_pruning_separate_from_custom_heuristics(self):
        builtin = ScopeHeuristic("model_2", hardware=gpu_fixture_hardware())
        custom = SimpleNamespace(id="custom", propose=builtin.propose)
        for strategies in ((builtin, custom, builtin), (custom, builtin, custom)):
            results = self.part.evaluate(self.model, heuristics=list(strategies), prune_dead=True)
            for strategy, result in zip(strategies, results, strict=True):
                self.assertIsNone(result.error)
                expected = self.part.plan(self.model, heuristic=strategy, prune_dead=True)
                self.assertEqual(result.candidate, expected.candidate)
                self.assertEqual(result.plan.pruned_nodes, expected.pruned_nodes)
                self.assertEqual(result.plan.resolved_interface, expected.resolved_interface)
                self.assertEqual("unused" in result.plan.pruned_nodes, strategy is builtin)

    def test_batch_returns_replayable_spec_after_a_failed_heuristic(self):
        for skip in (False, True):
            with self.subTest(skip=skip):
                failed, result = self.part.evaluate(
                    self.model, heuristics=[ScopeHeuristic("missing"), ScopeHeuristic("model_2")],
                    skip_finerank_filter=skip,
                )
                self.assertIn("unknown or empty scope", failed.error)
                self.assertIsNone(result.error)
                self.assertEqual("model_2/other_out" in result.candidate.side_nodes("gpu"), skip)
                replay = self.part.plan(self.model, config_path=result.spec, skip_finerank_filter=True)
                self.assertEqual(replay.candidate, result.candidate)

    def test_merged_head_prunes_unused_loop_exit_and_replays_without_it(self):
        with TemporaryDirectory() as tmp:
            model = SavedModelReader().read(write_model(tmp, [
                {"name": "x", "op": "Placeholder", "attrs": {"dtype": 1}},
                {"name": "loop/enter", "op": "Enter", "inputs": ["x"], "attrs": {"T": 1}},
                {"name": "loop/value", "op": "Exit", "inputs": ["loop/enter"], "attrs": {"T": 1}},
                {"name": "loop/unused", "op": "Exit", "inputs": ["loop/enter"], "attrs": {"T": 1}},
                identity(ROOT, "loop/value"), identity("b/finerank_out", "x"),
                merge("result", ROOT, "b/finerank_out"),
                identity("loop/other_out", "x"),
            ]))
            plan = self.part.plan(model, heuristic=ScopeHeuristic("loop"), prune_dead=True,
                                  fetches=("result:0", "other=loop/other_out"))
            self.assertEqual(plan.pruned_nodes, ("b/finerank_out", "loop/other_out", "loop/unused", "result"))
            self.assertEqual(set(plan.candidate.side_nodes("gpu")), {"loop/enter", "loop/value"})
            replay = self.part.plan(model, config_path=plan.candidate.spec, prune_dead=True,
                                    skip_finerank_filter=True)
            self.assertEqual(replay.pruned_nodes, plan.pruned_nodes)
            self.assertEqual(replay.candidate, plan.candidate)

    def test_manual_spec_must_match_the_selected_graph(self):
        model = SavedModelReader().read(write_model(Path(self.model.path).parent, [
            {"name": "x", "op": "Placeholder", "attrs": {"dtype": 1}},
            identity(ROOT, "x"), identity("model_2/other_out", "x"),
            identity("alt/output", "x"), identity("dead", "x"),
        ], name="manual.pb", signature={
            "inputs": {"x": ("x:0", 1)},
            "outputs": {"score": (ROOT + ":0", 1), "other": ("model_2/other_out:0", 1),
                        "alt": ("alt/output:0", 1)},
        }))
        for kind, names, error in (
            ("node", (ROOT, "model_2/other_out", "alt/output"), "unknown node 'model_2/other_out'"),
            ("scope", ("model_2", "alt"), "unknown or empty scope 'alt'"),
        ):
            with self.subTest(kind=kind):
                cpu = target_spec("cpu", [PartitionUnitSpec("node", "x")])
                branch = PartitionSpec(model.sha256, (
                    cpu, target_spec("gpu", [PartitionUnitSpec(kind, names[0])]),
                ))
                manual = PartitionSpec(model.sha256, (
                    cpu, target_spec("gpu", [PartitionUnitSpec(kind, name) for name in names]),
                ))
                before = manual.serialize()
                filtered = self.part.design(model, config_path=branch, prune_dead=True)
                with self.assertRaisesRegex(PartitionSpecError, error):
                    self.part.plan(model, config_path=manual, prune_dead=True)
                full = self.part.design(model, config_path=manual, prune_dead=True, skip_finerank_filter=True)
                self.assertEqual(filtered.candidate.side_nodes("gpu"), (ROOT,))
                self.assertEqual(set(filtered.candidate.side_nodes("cpu")), {"x", "model_2/other_out", "alt/output"})
                self.assertEqual(set(full.candidate.side_nodes("gpu")), {ROOT, "model_2/other_out", "alt/output"})
                self.assertEqual(filtered.pruned_nodes, ("dead",))
                self.assertEqual(full.pruned_nodes, filtered.pruned_nodes)
                self.assertEqual(full.model.serialized_bytes, filtered.model.serialized_bytes)
                self.assertEqual(manual.serialize(), before)

    def test_manual_spec_rejects_unknown_or_globally_pruned_units(self):
        for kind, name in (("node", "missing"), ("node", "unused"), ("scope", "missing")):
            with self.subTest(kind=kind, name=name):
                manual = PartitionSpec(self.model.sha256, (
                    target_spec("cpu", [PartitionUnitSpec("node", "x")]),
                    target_spec("gpu", [PartitionUnitSpec("scope", "model_2"), PartitionUnitSpec(kind, name)]),
                ))
                with self.assertRaisesRegex(PartitionSpecError, f"unknown .*{name}"):
                    self.part.plan(self.model, config_path=manual, prune_dead=True, fetches=(ROOT, "alt/finerank_out"))

    def test_replay_requires_assignments_for_the_selected_graph(self):
        spec = PartitionSpec(self.model.sha256, (
            target_spec("cpu", [PartitionUnitSpec("node", "x")]),
            target_spec("gpu", [PartitionUnitSpec("scope", "model_2")]),
        ))
        plan = self.part.plan(self.model, config_path=spec, prune_dead=True)
        self.assertIn("model_2/other_out", plan.candidate.side_nodes("cpu"))
        self.assertEqual(set(plan.candidate.side_nodes("gpu")), {"model_2/ready", ROOT})
        self.assertTrue({"alt/finerank_out", "copy/finerank_out"} <= set(plan.candidate.side_nodes("cpu")))
        replay = self.part.plan(self.model, config_path=plan.candidate.spec, prune_dead=True,
                                skip_finerank_filter=True)
        self.assertEqual(replay.candidate, plan.candidate)
        self.assertEqual(replay.pruned_nodes, plan.pruned_nodes)

    def test_skip_filter_uses_requested_outputs_and_ordinary_pruning(self):
        plan = self.part.plan(
            self.model, heuristic=ScopeHeuristic("model_2"), prune_dead=True,
            fetches=("score=model_2/other_out:0",), skip_finerank_filter=True,
        )
        self.assertEqual(plan.resolved_interface.output("score").tensor, "model_2/other_out:0")
        self.assertEqual({n.name for n in plan.model.graph_def.node}, {"x", "model_2/other_out"})
