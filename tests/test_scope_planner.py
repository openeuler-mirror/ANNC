"""Standard Scope entry: four-stage planning, current v6 replay and interfaces."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

from annc_partition.common.errors import PartitionSpecError
from annc_partition.hardware import Hardware
from annc_partition.partition import GraphPartitioner, PartitionSpecResolver, ScopeHeuristic
from annc_partition.partition.scope import OpAffinity
from annc_partition.reader import SavedModelReader
from annc_partition.reader.interface import interface_from_fetches, resolve_explicit_interface
from annc_partition.spec import CustomOpCatalog, load_partition_spec
from tests.helpers import write_model
from tests.scope.support import node
from tests.scope.topology_support import topology


class ScopePlannerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)

    def model(self, nodes, **options):
        return SavedModelReader().read(write_model(self.path, nodes, **options))

    def request_model(self):
        return self.model([node('request', 'Placeholder', dtype=1),
            node('front/x', 'GatherV2', 'request', Tparams=1, Tindices=3),
            node('g/x', 'MatMul', 'front/x'), node('tail/x', 'Identity', 'g/x')])

    def test_affinity_configuration(self):
        policy = OpAffinity.load()
        self.assertEqual((policy.preference('GatherV2'), policy.preference('MatMul'), policy.preference('Identity')),
                         ('cpu', 'gpu', None))
        for bad in ({'cpu': ['MatMul'], 'gpu': ['MatMul']}, {'cpu': 'GatherV2', 'gpu': []},
                    {'cpu': [2], 'gpu': []}, {'cpu': [], 'gpu': [], 'scope': []}):
            with self.subTest(policy=bad), self.assertRaises(PartitionSpecError):
                OpAffinity.from_payload(bad)
        path = self.path / 'config.json'
        path.write_text('{"cpu": ["Identity", "Identity"], "gpu": []}')
        self.assertEqual(OpAffinity.load(path), OpAffinity(('Identity',), ()))

    def test_package_api_uses_one_canonical_placement_type(self):
        from annc_partition.partition import scope
        from annc_partition.partition.scope import planner, placement
        self.assertTrue(hasattr(scope, 'plan_scope'))
        self.assertIs(scope.plan_scope, planner.plan_scope)
        self.assertIs(scope.generate_scope_spec, planner.generate_scope_spec)
        self.assertIs(scope.PlacementPlan, placement.PlacementPlan)
        self.assertIs(scope.PlannedPartition, placement.PlannedPartition)
        self.assertIs(scope.ScopePlanningResult, planner.ScopePlanningResult)
        self.assertIs(scope.ScopePlanningError, planner.ScopePlanningError)
        self.assertFalse(hasattr(scope, 'analyze_scopes'))
        self.assertFalse(hasattr(scope, 'place_scopes'))

    def test_automatic_entry_uses_four_stage_planner_and_replays_current_v6(self):
        model = self.request_model()
        before = model.graph_def.SerializeToString(deterministic=True)
        partitioner = GraphPartitioner(hardware=topology())
        for heuristic in ('scope', ScopeHeuristic()):
            with self.subTest(heuristic=heuristic):
                plan = partitioner.design(model, heuristic=heuristic)
                self.assertEqual(dict(plan.candidate.spec.origin)['id'], 'scope-four-stage')
                self.assertEqual(plan.candidate.spec.schema_version, 6)
                self.assertEqual(dict(plan.candidate.node_devices), {'request': 'cpu0',
                    'front/x': 'cpu0', 'g/x': 'gpu1', 'tail/x': 'gpu1'})
                replay = PartitionSpecResolver(model, topology()).resolve(
                    replace(plan.candidate.spec, origin=None))
                self.assertEqual(replay.node_devices, plan.candidate.node_devices)
                self.assertEqual(replay.target_machines, plan.candidate.target_machines)
                result, = partitioner.evaluate(model, heuristics=[ScopeHeuristic()])
                self.assertIsNone(result.error)
                self.assertEqual(result.candidate.node_devices, replay.node_devices)
        spec = ScopeHeuristic(hardware=topology()).propose(model)
        path = self.path / 'spec.json'
        path.write_bytes(spec.serialize())
        self.assertEqual(spec.serialize(), load_partition_spec(path).serialize())
        self.assertEqual(model.graph_def.SerializeToString(deterministic=True), before)
        with self.assertRaisesRegex(PartitionSpecError, 'explicit rich Hardware v1'):
            ScopeHeuristic().propose(model)

    def test_fetch_declaration_reaches_planner_before_request_selection(self):
        model = self.model([node('x', 'Placeholder', dtype=1), node('unused', 'Placeholder', dtype=1),
            node('front/x', 'GatherV2', 'x', Tparams=1),
            node('g/x', 'MatMul', 'front/x'), node('out', 'Identity', 'g/x')])
        before = model.graph_def.SerializeToString(deterministic=True)
        partitioner = GraphPartitioner(hardware=topology())
        plan = partitioner.plan(model, heuristic='scope', fetches=('score=out:0',))
        declaration = interface_from_fetches(model, ('score=out:0',))
        self.assertEqual(plan.candidate.spec.interface, declaration)
        self.assertEqual(plan.resolved_interface.outputs[0].tensor, 'out:0')
        self.assertEqual(dict(plan.candidate.spec.origin)['id'], 'scope-four-stage')
        self.assertIn('unused', dict(plan.candidate.node_devices))
        spec = ScopeHeuristic(hardware=topology()).propose(model, interface=declaration)
        self.assertEqual(spec.interface, declaration)
        with self.assertRaisesRegex(PartitionSpecError, 'ExplicitInterfaceSpec'):
            ScopeHeuristic(hardware=topology()).propose(model,
                interface=resolve_explicit_interface(model, declaration))
        self.assertEqual(model.graph_def.SerializeToString(deterministic=True), before)

    def test_automatic_entry_passes_custom_output_facts(self):
        model = self.model([node('request', 'Placeholder', dtype=1),
            node('front/x', 'GatherV2', 'request', Tparams=1),
            node('g/x', 'SyntheticValue', 'front/x'), node('out', 'Relu', 'g/x')])
        catalog = CustomOpCatalog.from_payloads([{'schema_version': 1, 'spec_kind': 'custom_op',
            'op_type': 'SyntheticValue', 'io': {'output_dtypes': ['float32']}}])
        interface = interface_from_fetches(model, ('y=out:0',), custom_ops=catalog)
        spec = ScopeHeuristic(hardware=topology()).propose(model, custom_ops=catalog,
                                                         interface=interface)
        replay = PartitionSpecResolver(model, topology(), custom_ops=catalog).resolve(spec)
        self.assertEqual(dict(spec.origin)['id'], 'scope-four-stage')
        self.assertEqual(spec.interface, interface)
        self.assertEqual(set(dict(replay.node_devices)), {'request', 'front/x', 'g/x', 'out'})

    def test_public_topology_probe_records_solver_route_limit_and_keeps_config(self):
        model = self.request_model()
        config = Path(__file__).resolve().parents[1] / 'config/hardware/cpu-entry-two-machine.json'
        before = config.read_bytes()
        from annc_partition.partition.scope import ScopePlanningError
        with self.assertRaises(ScopePlanningError) as caught:
            GraphPartitioner(hardware=Hardware.load(config)).design(model, heuristic='scope')
        self.assertTrue(any(row.get('status') == 'unsupported_route_topology' and
                            'unsupported_joint_topology' in row.get('reason', '')
                            for row in caught.exception.trace))
        for payload in (Hardware.cpu_only().to_json_dict(), topology().to_json_dict()):
            if payload['xpu']['devices']:
                payload['xpu']['devices'][0]['kind'] = 'npu'
            with self.subTest(payload=payload), self.assertRaisesRegex(PartitionSpecError, 'unsupported_topology'):
                ScopeHeuristic(hardware=Hardware.from_payload(payload)).propose(model)
        self.assertEqual(config.read_bytes(), before)

    def test_pruning_precedes_automatic_partitioning(self):
        model = self.model([node('input', 'Placeholder', dtype=1),
            node('category', 'Placeholder', dtype=1), node('features/numeric', 'GatherV2', 'input', Tparams=1),
            node('features/lookup', 'GatherV2', 'category', Tparams=1),
            node('layers/project', 'MatMul', 'features/numeric'),
            node('layers/out', 'MatMul', 'layers/project', 'features/lookup'),
            node('state/mean', 'VariableV2', dtype=1),
            node('training/update', 'AssignSub', 'state/mean', 'layers/project')],
            signature={'inputs': {'x': ('input:0', 1)}, 'outputs': {'y': ('layers/out:0', 1)}})
        before = Path(model.path).read_bytes()
        partitioner = GraphPartitioner(hardware=topology())
        plan = partitioner.plan(model, heuristic='scope', prune_dead=True)
        result, = partitioner.evaluate(model, heuristics=[ScopeHeuristic()], prune_dead=True)
        self.assertIsNone(result.error)
        for candidate_plan in (plan, result.plan):
            self.assertEqual(candidate_plan.pruned_nodes, ('training/update',))
            self.assertIn('input', candidate_plan.candidate.side_nodes(candidate_plan.candidate.host))
            self.assertEqual(candidate_plan.candidate.shared_infrastructure_nodes, ('state/mean',))
        self.assertEqual(Path(model.path).read_bytes(), before)
