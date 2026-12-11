"""Standard Scope entry uses hard units while explicit scope remains available."""
from dataclasses import replace
from pathlib import Path

from annc_partition.hardware import Hardware
from annc_partition.partition import GraphPartitioner, PartitionSpecResolver, ScopeHeuristic
from annc_partition.partition.scope import PlacementPlan, PlannedPartition, plan_scope
from annc_partition.spec import CustomOpCatalog
from annc_partition.validate import PartitionValidator
from tests.partition_fixtures import gpu_fixture_hardware
from tests.scope.support import ScopeModelTestCase, node
from tests.scope.test_joint_cut import hardware


class ScopeDefaultTests(ScopeModelTestCase):
    def request_model(self):
        return self.model([node('request', 'Placeholder', dtype=1),
                           node('front/x', 'GatherV2', 'request', Tparams=1, Tindices=3),
                           node('later/x', 'Relu', 'front/x')])

    def test_automatic_string_and_instance_use_new_cpu_downstream_search(self):
        model = self.request_model()
        configured = hardware()
        facts = configured.to_json_dict()
        source = Path(model.path).read_bytes()
        expected = {'request': 'ac', 'front/x': 'ac', 'later/x': 'bc'}
        partitioner = GraphPartitioner(hardware=configured)
        for heuristic in ('scope', ScopeHeuristic()):
            with self.subTest(heuristic=type(heuristic).__name__):
                plan = partitioner.design(model, heuristic=heuristic)
                self.assertEqual(dict(plan.candidate.node_devices), expected)
                self.assertEqual(dict(plan.candidate.spec.origin)['id'], 'scope-four-stage')
                self.assertEqual(plan.candidate.spec.schema_version, 6)
                self.assertFalse(plan.report.errors)
        direct = plan_scope(model, configured)
        self.assertEqual(direct.validation['route_objective']['n'], 1)
        self.assertEqual(direct.validation['route_objective']['g'], 0)
        self.assertEqual(configured.to_json_dict(), facts)
        self.assertEqual(Path(model.path).read_bytes(), source)

    def test_heuristic_hardware_reaches_evaluate_and_origin_free_replay(self):
        model = self.request_model()
        strategy = ScopeHeuristic(hardware=hardware())
        partitioner = GraphPartitioner()
        outcome, = partitioner.evaluate(model, heuristics=[strategy])
        self.assertIsNone(outcome.error)
        replay = GraphPartitioner(hardware=strategy.hardware).design(
            model, config_path=replace(outcome.spec, origin=()))
        self.assertEqual(replay.candidate.sides, outcome.candidate.sides)
        self.assertEqual(replay.candidate.node_devices, outcome.candidate.node_devices)
        self.assertEqual(replay.candidate.target_machines, outcome.candidate.target_machines)
        self.assertIsNone(partitioner.hardware)

    def test_explicit_scope_keeps_two_device_selector_and_evaluate_path(self):
        model = self.model([node('request', 'Placeholder', dtype=1),
                            node('front/x', 'GatherV2', 'request', Tparams=1, Tindices=3),
                            node('hidden/x', 'MatMul', 'front/x')])
        configured = gpu_fixture_hardware()
        partitioner = GraphPartitioner(hardware=configured)
        strategy = ScopeHeuristic('hidden')
        result = partitioner.design(model, heuristic=strategy)
        self.assertEqual(dict(result.candidate.node_devices), {
            'request': 'cpu', 'front/x': 'cpu', 'hidden/x': 'gpu'})
        self.assertEqual(result.candidate.spec.target_ids(), ('cpu', 'gpu'))
        self.assertEqual(dict(result.candidate.spec.origin)['parameters'], {'scope': 'hidden'})
        outcome, = partitioner.evaluate(model, heuristics=[strategy])
        self.assertIsNone(outcome.error)
        self.assertEqual(outcome.candidate.node_devices, result.candidate.node_devices)
        self.assertIsNone(strategy.hardware)

    def test_fetch_declaration_and_custom_facts_reach_new_entry_before_planning(self):
        model = self.model([node('left', 'Placeholder', dtype=1),
                            node('right', 'Placeholder', dtype=1),
                            node('front/merge', 'AddV2', 'left', 'right'),
                            node('decode/x', 'PublicDecode', 'front/merge'),
                            node('work/x', 'MatMul', 'decode/x')])
        catalog = CustomOpCatalog.from_payloads([{
            'schema_version': 1, 'spec_kind': 'custom_op', 'op_type': 'PublicDecode',
            'io': {'output_dtypes': ['float32']}}])
        partitioner = GraphPartitioner(hardware=hardware())
        draft = partitioner.plan(model, heuristic='scope', fetches=('score=work/x:0',),
                                 prune_dead=True, custom_ops=catalog)
        plan = partitioner.validate(model, draft)
        self.assertEqual({item.tensor for item in plan.resolved_interface.inputs},
                         {'left:0', 'right:0'})
        self.assertEqual(plan.resolved_interface.source, 'explicit')
        self.assertIs(plan.custom_ops, catalog)
        self.assertEqual(plan.candidate.spec.interface.outputs[0].tensor, 'work/x:0')
        self.assertEqual(dict(plan.candidate.node_devices)['work/x'], 'bg')
        self.assertEqual({edge.dtype for edge in plan.candidate.boundary_edges}, {'float32'})
        resolver = PartitionSpecResolver(draft.model, hardware(), custom_ops=catalog)
        replay = resolver.resolve(replace(plan.candidate.spec, origin=()))
        report = PartitionValidator().validate(replay, resolver.view, draft.model.graph_def,
                                                draft.model.meta_graph, hardware=hardware())
        self.assertFalse(report.errors)
        self.assertEqual(replay.node_devices, plan.candidate.node_devices)

    def test_extra_direct_link_records_round_limits_without_mutating_hardware(self):
        payload = hardware().to_json_dict()
        payload['communication']['links'].append({
            'id': 'direct', 'endpoint_device_ids': ['ac', 'bg'], 'directed': True})
        configured = Hardware.from_payload(payload)
        before = configured.to_json_dict()
        result = plan_scope(self.request_model(), configured)
        rejected_rounds = [row for row in result.trace
                           if row.get('status') == 'unsupported_route_topology']
        self.assertTrue(rejected_rounds)
        self.assertTrue(all('unsupported_joint_topology' in row.get('reason', '')
                            for row in rejected_rounds))
        # The checker can retain a legal CPU-only candidate even though joint-cut
        # rounds reject this topology; do not turn a route limitation into a blanket rejection.
        self.assertTrue(result.validation['structural_valid'])
        owners = {name: result.assignment[unit.key] for unit in result.analysis.units
                  for name in unit.members}
        self.assertEqual(owners['later/x'], 'bc')
        self.assertEqual(configured.to_json_dict(), before)

    def test_machine_plan_types_are_public_and_retain_per_node_devices(self):
        partition = PlannedPartition('part_000', 'a', ('unit:x',), ('x',), (('x', 'ac'),))
        plan = PlacementPlan((partition,), 'part_000')
        self.assertEqual(plan.partitions[0].machine_id, 'a')
        self.assertEqual(plan.partitions[0].node_devices, (('x', 'ac'),))
        self.assertEqual((plan.trace, plan.ingress), ((), None))
