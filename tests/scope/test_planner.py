"""Scope planning outcomes and replay through the public partitioning pipeline."""
from dataclasses import replace
from pathlib import Path

from annc_partition.common.errors import PartitionSpecError
from annc_partition.hardware import Hardware
from annc_partition.partition import GraphPartitioner
from annc_partition.partition import PartitionSpecResolver
from annc_partition.partition.scope.planner import ScopePlanningError, generate_scope_spec, plan_scope
from annc_partition.partition.scope.affinity import OpAffinity
from annc_partition.reader import SavedModelReader
from annc_partition.reader.interface import interface_from_fetches, resolve_explicit_interface
from annc_partition.spec import CustomOpCatalog
from annc_partition.validate import PartitionValidator
from tests.helpers import write_model
from .support import ScopeModelTestCase, node
from .test_joint_cut import hardware as cut_hardware


def hardware():
    return cut_hardware(single=True)


def topology():
    return cut_hardware()


class PlannerTests(ScopeModelTestCase):
    def test_explicit_declaration_and_custom_op_replay_through_current_validator(self):
        model = self.model([node('request', 'Placeholder', dtype=1),
                            node('front/x', 'GatherV2', 'request', Tparams=1),
                            node('g/x', 'SyntheticValue', 'front/x'),
                            node('tail/x', 'Relu', 'g/x')])
        catalog = CustomOpCatalog.from_payloads([{
            'schema_version': 1, 'spec_kind': 'custom_op', 'op_type': 'SyntheticValue',
            'io': {'output_dtypes': ['float32']}}])
        interface = interface_from_fetches(model, ('y=tail/x:0',), custom_ops=catalog)
        resolved_interface = resolve_explicit_interface(model, interface, custom_ops=catalog)
        before = model.graph_def.SerializeToString(deterministic=True)
        spec = generate_scope_spec(model, topology(), custom_ops=catalog, interface=interface)
        self.assertEqual(spec.interface, interface)
        self.assertEqual(spec.to_json_dict()['model']['interface'], interface.to_json_dict())
        resolver = PartitionSpecResolver(model, topology(), custom_ops=catalog)
        candidate = resolver.resolve(spec)
        report = PartitionValidator().validate(candidate, resolver.view, model.graph_def,
                                                model.meta_graph, hardware=topology())
        self.assertFalse(report.errors, report.to_json_dict())
        again = resolver.resolve(replace(spec, origin=None))
        self.assertEqual((candidate.sides, candidate.node_devices, candidate.target_machines,
                          candidate.shared_infrastructure_nodes, candidate.boundary_edges),
                         (again.sides, again.node_devices, again.target_machines,
                          again.shared_infrastructure_nodes, again.boundary_edges))
        with self.assertRaisesRegex(PartitionSpecError, 'ExplicitInterfaceSpec'):
            generate_scope_spec(model, topology(), custom_ops=catalog, interface=resolved_interface)
        self.assertEqual(model.graph_def.SerializeToString(deterministic=True), before)

    def test_trace_is_deterministic_except_seconds_and_modes_validate_inputs(self):
        model = self.model([node('request', 'Placeholder', dtype=1),
                            node('front/x', 'GatherV2', 'request'),
                            node('g/x', 'MatMul', 'front/x')])
        first, second = plan_scope(model, topology()), plan_scope(model, topology())
        without_seconds = lambda trace: [{k: v for k, v in row.items() if k != 'seconds'} for row in trace]
        self.assertEqual(first.assignment, second.assignment)
        self.assertEqual(without_seconds(first.trace), without_seconds(second.trace))
        self.assertEqual(first.trace[0]['phase'], 'analysis')
        self.assertEqual(first.trace[-1]['phase'], 'selection')
        for options in ({'mode_budget': True}, {'mode_budget': 0}, {'unknown_policy': 'guess'}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                plan_scope(model, topology(), **options)

    def test_generated_spec_replays_static_device_reentry(self):
        model = self.model([node('request', 'Placeholder', dtype=1),
                            node('front/first', 'GatherV2', 'request', Tparams=1),
                            node('g/x', 'MatMul', 'front/first'),
                            node('front/last', 'Add', 'g/x', 'front/first')])
        facts = (('MatMul', 'cpu', False, 'synthetic kernel contract'),)
        result = plan_scope(model, topology(), capability_facts=facts)
        self.assertTrue(result.validation['structural_valid'])
        spec = generate_scope_spec(model, topology(), capability_facts=facts)
        resolver = PartitionSpecResolver(model, topology())
        candidate = resolver.resolve(replace(spec, origin=None))
        report = PartitionValidator().validate(candidate, resolver.view, model.graph_def,
                                                model.meta_graph, hardware=topology())
        self.assertFalse(report.errors, report.to_json_dict())
        self.assertEqual(dict(candidate.node_devices), {
            'request': 'ac', 'front/first': 'ac', 'front/last': 'ac', 'g/x': 'bg'})
        self.assertEqual(
            {(edge.source, edge.target) for edge in candidate.boundary_edges},
            {('front/first', 'g/x'), ('g/x', 'front/last')})

    def test_unsupported_capability_domain_preserves_search_trace(self):
        model = self.model([node('request', 'Placeholder', dtype=1),
                            node('front/x', 'GatherV2', 'request'),
                            node('g/x', 'MatMul', 'front/x')])
        denied = tuple(('MatMul', kind, False, 'synthetic kernel contract') for kind in ('cpu', 'gpu'))
        with self.assertRaises(ScopePlanningError) as raised:
            plan_scope(model, topology(), capability_facts=denied)
        self.assertEqual(raised.exception.status, 'unsupported_capability_domain')
        self.assertEqual([row['phase'] for row in raised.exception.trace], ['analysis', 'mode_policy'])
        self.assertIn('global infeasibility unproven', str(raised.exception))

    def test_joint_machine_and_device_search_keeps_gpu_region_together(self):
        model = self.model([node('request', 'Placeholder', dtype=1),
                            node('front/x', 'GatherV2', 'request'),
                            node('g/first', 'MatMul', 'front/x'),
                            node('g/bridge/x', 'Identity', 'g/first'),
                            node('g/last', 'Identity', 'g/bridge/x')])
        result = plan_scope(model, topology(), mode_budget=1)
        devices = {name: result.assignment[unit.key]
                   for unit in result.analysis.units for name in unit.members}
        self.assertEqual(devices, {'request': 'ac', 'front/x': 'ac',
                                  'g/first': 'bg', 'g/bridge/x': 'bg', 'g/last': 'bg'})
        objective = result.validation['route_objective']
        self.assertEqual((objective['n'], objective['g']), (1, 1))
        self.assertTrue(result.validation['structural_valid'])

    def test_lower_machine_objective_can_release_a_gpu_soft_group(self):
        model = self.model([node('request', 'Placeholder', dtype=1),
                            node('front/x', 'GatherV2', 'request'),
                            node('front/branch', 'GatherV2', 'request'),
                            node('g/work/x', 'MatMul', 'front/x'),
                            node('g/neutral/x', 'Identity', 'front/branch'),
                            node('tail/x', 'GatherV2', 'g/neutral/x')])
        result = plan_scope(model, topology(), mode_budget=1,
            capability_facts=(('MatMul', 'cpu', False, 'synthetic kernel contract'),))
        units = {name: unit for unit in result.analysis.units for name in unit.members}
        self.assertTrue(any({units['g/work/x'].key, units['g/neutral/x'].key}
                            <= set(group.units) for group in result.forest.groups))
        self.assertEqual(result.assignment[units['g/work/x'].key], 'bg')
        self.assertEqual(result.assignment[units['g/neutral/x'].key], 'ac')
        self.assertEqual(result.assignment[units['tail/x'].key], 'ac')
        objective = result.validation['route_objective']
        self.assertEqual((objective['n'], objective['g']), (1, 1))
        self.assertTrue(result.validation['structural_valid'])

    def test_request_work_on_second_machine_does_not_require_gpu_work(self):
        model = self.model([node('request', 'Placeholder', dtype=1),
                            node('front/x', 'GatherV2', 'request'),
                            node('later/x', 'Relu', 'front/x')])
        result = plan_scope(model, topology(), mode_budget=1)
        devices = {name: result.assignment[unit.key]
                   for unit in result.analysis.units for name in unit.members}
        self.assertEqual(devices, {'request': 'ac', 'front/x': 'ac', 'later/x': 'bc'})
        objective = result.validation['route_objective']
        self.assertEqual((objective['n'], objective['g']), (1, 0))

    def test_hard_scope_can_return_from_gpu_to_its_entry_machine(self):
        model = self.model([node('request', 'Placeholder', dtype=1),
                            node('front/first', 'GatherV2', 'request'),
                            node('work/x', 'MatMul', 'front/first'),
                            node('front/last', 'Identity', 'work/x')])
        result = plan_scope(model, topology(), mode_budget=1,
            capability_facts=(('MatMul', 'cpu', False, 'synthetic kernel contract'),))
        units = {name: unit.key for unit in result.analysis.units for name in unit.members}
        self.assertEqual(units['front/first'], units['front/last'])
        self.assertEqual(result.assignment[units['front/first']], 'ac')
        self.assertEqual(result.assignment[units['work/x']], 'bg')
        objective = result.validation['route_objective']
        self.assertEqual((objective['n'], objective['g']), (2, 2))
        self.assertTrue(result.validation['structural_valid'])

    def test_bounded_witness_search_does_not_claim_round_optimality(self):
        # Either downstream unit can witness work on B, but only b uses one input.
        model = self.model([node('request', 'Placeholder', dtype=1),
                            node('front/x', 'GatherV2', 'request'),
                            node('front/y', 'GatherV2', 'request'),
                            node('a/x', 'Add', 'front/x', 'front/y'),
                            node('b/x', 'Relu', 'front/x')])
        bounded = plan_scope(model, topology(), use_coarsening=False, mode_budget=1)
        complete = plan_scope(model, topology(), use_coarsening=False, mode_budget=2)
        self.assertEqual(bounded.n, 2)
        self.assertEqual(complete.n, 1)
        self.assertEqual(bounded.validation['round_optimality'], 'unproven_witness_budget')
        self.assertNotEqual(complete.validation['round_optimality'], 'unproven_witness_budget')
        self.assertTrue(bounded.validation['structural_valid'])
        self.assertTrue(complete.validation['structural_valid'])

    def test_unresolved_shared_join_keeps_only_the_known_compute_projection(self):
        model = self.model([
            node('v1', 'VariableV2', dtype=1), node('v2', 'VariableV2', dtype=1),
            node('join', 'Add', 'v1', 'v2'),
            node('c/raw', 'Opaque', 'v1', InputTypes=[101], OutputTypes=[1]),
            node('c/work', 'GatherV2', 'c/raw'),
            node('g/raw', 'Opaque', 'v2', InputTypes=[101], OutputTypes=[1]),
            node('g/work', 'MatMul', 'g/raw'), node('out/x', 'Relu', 'join'),
        ])
        model.meta_graph.collection_def['saved_model_main_op'].node_list.value.append('join')
        result = plan_scope(model, hardware(), use_coarsening=False, mode_budget=1)
        devices = {name: result.assignment[unit.key]
                   for unit in result.analysis.units for name in unit.members}
        self.assertEqual(devices['c/work'], 'bc')
        self.assertEqual(devices['g/work'], 'bg')
        self.assertTrue(result.validation['structural_valid'])
        self.assertIsNone(result.n)
        self.assertFalse(result.validation['route_objective']['complete'])
        self.assertIn('join:0', result.validation['route_objective']['unresolved_owners'])
        self.assertFalse(result.deployable)

    def test_mixed_namespace_constants_and_inactive_nodes_replay_without_origin(self):
        nodes = [node('region/input', 'Placeholder', dtype=1),
                 node('region/prep', 'GatherV2', 'region/input', Tparams=1),
                 node('region/literal', 'Const', dtype=1),
                 node('region/gpu/mm', 'MatMul', 'region/prep', 'region/literal'),
                 node('region/gpu/out', 'Identity', 'region/gpu/mm'),
                 node('region/final', 'GatherV2', 'region/gpu/out'),
                 node('region/dead', 'Const', dtype=1)]
        model = SavedModelReader().read(write_model(self.path, nodes, signature={
            'inputs': {'x': ('region/input:0', 1)}, 'outputs': {'y': ('region/final:0', 1)}}))
        before = Path(model.path).read_bytes()
        spec = generate_scope_spec(model, topology())
        self.assertEqual(spec.schema_version, 6)
        self.assertFalse(any(unit.kind == 'scope' and unit.id == 'region'
            for target in spec.targets for group in target.devices for unit in group.units))
        path = self.path / 'replay.json'
        path.write_bytes(replace(spec, origin=()).serialize())
        replay = GraphPartitioner(hardware=topology()).design(model, config_path=path)
        self.assertFalse(replay.report.errors, replay.report.to_json_dict())
        self.assertEqual(dict(replay.candidate.node_devices), {
            'region/input': 'ac', 'region/prep': 'ac', 'region/literal': 'ac',
            'region/gpu/mm': 'bg', 'region/gpu/out': 'bg',
            'region/final': 'ac', 'region/dead': 'ac'})
        self.assertEqual(Path(model.path).read_bytes(), before)

    def test_explicit_kernel_denial_overrides_a_gpu_hint(self):
        model = self.model([node('a/x', 'GatherV2'), node('b/x', 'MatMul', 'a/x')])
        result = plan_scope(model, hardware(),
            capability_facts=(('MatMul', 'gpu', False, 'synthetic kernel contract'),))
        self.assertEqual(set(result.assignment.values()), {'bc'})

    def test_single_machine_keeps_request_prefix_on_host_with_gpu_hints(self):
        model = self.model([node('request', 'Placeholder', dtype=1),
                            node('front/x', 'GatherV2', 'request'),
                            node('work/x', 'MatMul', 'front/x')])
        policy = OpAffinity((), ('GatherV2', 'MatMul'))
        result = plan_scope(model, hardware(), policy=policy, use_coarsening=False)
        devices = {name: result.assignment[unit.key]
                   for unit in result.analysis.units for name in unit.members}
        self.assertEqual(devices['request'], 'bc')
        self.assertEqual(devices['front/x'], 'bc')

    def test_original_framework_npu_config_is_not_relabelled_for_scope(self):
        path = Path(__file__).resolve().parents[2] / 'config/hardware/hardware-spec.json'
        configured = Hardware.load(path)
        before = configured.to_json_dict()
        model = self.model([node('entry/x', 'GatherV2'), node('work/x', 'MatMul', 'entry/x')])
        with self.assertRaisesRegex(PartitionSpecError, 'unsupported_topology'):
            plan_scope(model, configured)
        self.assertEqual(configured.to_json_dict(), before)
