"""Scope planner contracts: configuration, whole-scope inference and placement."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

from annc_partition.common.errors import PartitionSpecError, PartitionValidationError
from annc_partition.partition import GraphPartitioner, ScopeHeuristic
from annc_partition.partition.scope import (
    Constraint, Device, Hardware, OpAffinity, ScopeAnalysis, SelectedUnit,
    analyze_scopes, generate_scope_spec, place_scopes,
)
from annc_partition.reader import SavedModelReader
from annc_partition.reader.graph import GraphEdge
from annc_partition.spec import load_partition_spec
try:
    from tests.helpers import write_model
except ImportError:  # unittest discovery
    from helpers import write_model


#: Attributes that type each fixture operator the way its OpDef declares it.
OP_ATTRS = {
    'GatherV2': {'Tparams': 1, 'Tindices': 3},
    'HashTableV2': {'key_dtype': 1, 'value_dtype': 1},
    'LookupTableFindV2': {'Tin': 1, 'Tout': 1},
}


def node(name, op, *inputs, **attrs):
    return {'name': name, 'op': op, 'inputs': inputs,
            'attrs': {**OP_ATTRS.get(op, {'T': 1}), **attrs}}


def hardware(links=(('cpu0', 'gpu0'),)):
    return Hardware.from_payload({
        'schema_version': 1,
        'cpu': {'value_source': 'measured', 'devices': [{'id': 'cpu0'}]},
        'xpu': {'value_source': 'estimated', 'devices': [{'id': 'gpu0', 'kind': 'gpu'}]},
        'communication': {
            'value_source': 'estimated',
            'links': [
                {'id': f'link{index}', 'endpoint_device_ids': list(pair), 'directed': False}
                for index, pair in enumerate(links)
            ],
        },
    })


class ScopePlannerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)

    def model(self, nodes):
        return SavedModelReader().read(write_model(self.path, nodes))

    def test_configuration(self):
        hw = hardware()
        payload = {
            'schema_version': 1,
            'cpu': {'value_source': 'measured', 'devices': [{'id': 'cpu0'}]},
            'xpu': {'value_source': 'estimated', 'devices': [{'id': 'gpu0', 'kind': 'gpu'}]},
            'communication': {
                'value_source': 'estimated',
                'links': [
                    {'id': 'l1', 'endpoint_device_ids': ['gpu0', 'cpu0'], 'directed': False},
                    {'id': 'l2', 'endpoint_device_ids': ['cpu0', 'gpu0'], 'directed': True},
                ],
            },
        }
        self.assertEqual(Hardware.from_payload(payload), hw)
        self.assertEqual(Hardware.cpu_only().devices, (Device('cpu0', 'cpu'),))
        self.assertTrue(hw.connected('gpu0', 'cpu0'))
        self.assertTrue(hw.connected('cpu0', 'cpu0'))
        for patch in (
            {'schema_version': 2},
            {'devices': [{'id': 'cpu0', 'type': 'cpu'}]},
            {'cpu': {'value_source': 'measured', 'devices': []}},
            {'cpu': {'value_source': 'measured', 'devices': [{'id': 'x'}, {'id': 'x'}]}},
            {'xpu': {'value_source': 'estimated', 'devices': [{'id': 'x', 'kind': 'tpu'}]}},
            {'xpu': {'value_source': 'estimated', 'devices': [{'id': 'cpu0', 'kind': 'gpu'}]}},
            {'communication': {'value_source': 'estimated'}},
            {'communication': {'value_source': 'estimated', 'links': 'bad'}},
            {'communication': {'value_source': 'estimated', 'links': [
                {'id': 'l', 'endpoint_device_ids': ['cpu0', 'cpu0'], 'directed': False}]}},
            {'communication': {'value_source': 'estimated', 'links': [
                {'id': 'l', 'endpoint_device_ids': ['cpu0', 'missing'], 'directed': False}]}},
            {'communication': {'value_source': 'estimated', 'links': [
                {'id': 'l', 'endpoint_device_ids': ['cpu0'], 'directed': False}]}},
            {'communication': {'value_source': 'estimated', 'links': [
                {'id': 'l', 'endpoint_device_ids': ['cpu0', 'gpu0'], 'directed': 'no'}]}},
            {'communication': {'value_source': 'estimated', 'links': [
                {'id': 'l', 'endpoint_device_ids': ['cpu0', 'gpu0']},
                {'id': 'l', 'endpoint_device_ids': ['cpu0', 'gpu0']}]}},
        ):
            with self.subTest(patch=patch), self.assertRaises(PartitionSpecError):
                Hardware.from_payload({**payload, **patch})
        chain = Hardware.from_payload({
            'schema_version': 1,
            'cpu': {'value_source': 'measured', 'devices': [{'id': 'cpu0'}]},
            'xpu': {'value_source': 'estimated', 'devices': [
                {'id': 'gpu0', 'kind': 'gpu'}, {'id': 'gpu1', 'kind': 'gpu'}]},
            'communication': {'value_source': 'estimated', 'links': [
                {'id': 'l1', 'endpoint_device_ids': ['cpu0', 'gpu0'], 'directed': False},
                {'id': 'l2', 'endpoint_device_ids': ['gpu0', 'gpu1'], 'directed': False}]},
        })
        self.assertFalse(chain.connected('cpu0', 'gpu1'))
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
        path.write_text(json.dumps(payload))
        self.assertEqual(Hardware.load(path), hw)
        for value in ('{', None):
            path.write_text(value) if value else path.unlink()
            with self.subTest(value=value), self.assertRaises(PartitionSpecError):
                Hardware.load(path)

    def test_whole_scope_affinity_and_neutral_children(self):
        cases = [
            ('cpu', [node('features/lookup', 'GatherV2'), node('features/shape/value', 'Const'),
                     node('features/reshape', 'Reshape', 'features/lookup', 'features/shape/value'),
                     node('dense/x', 'MatMul', 'features/reshape')], 'features', 'cpu'),
            ('gpu', [node('input/x', 'GatherV2'), node('dense/shape/value', 'Const'),
                     node('dense/x', 'MatMul', 'input/x'), node('output/x', 'GatherV2', 'dense/x')], 'dense', 'gpu'),
            ('mixed', [node('before/x', 'GatherV2'), node('region/cpu/x', 'GatherV2', 'before/x'),
                       node('region/gpu/x', 'MatMul', 'region/cpu/x'),
                       node('after/x', 'MatMul', 'region/gpu/x')], 'region', 'cpu'),
            ('wrapper', [node('wrap/deep/left/x', 'GatherV2'), node('wrap/deep/right/x', 'GatherV2'),
                         node('out/x', 'MatMul', 'wrap/deep/right/x')], 'wrap/deep', 'cpu'),
            ('shared sibling', [node('features/state/v', 'VariableV2'), node('features/data/x', 'GatherV2'),
                                node('dense/x', 'MatMul', 'features/data/x')], 'features', 'cpu'),
            ('shared evidence', [node('wrap/v', 'VariableV2'), node('wrap/mm', 'MatMul'),
                                 node('wrap/update', 'Assign', 'wrap/v', 'wrap/mm'),
                                 node('wrap/inner/x', 'Identity', 'wrap/mm')], 'wrap', 'gpu'),
            ('shared conflict', [node('before/x', 'MatMul'), node('wrap/v', 'VariableV2'), node('wrap/mm', 'MatMul'),
                                 node('wrap/update', 'Assign', 'wrap/v', 'wrap/mm'),
                                 node('wrap/inner/x', 'GatherV2', 'before/x', 'wrap/mm')], 'wrap', 'gpu'),
        ]
        for label, nodes, scope, preference in cases:
            with self.subTest(case=label):
                result = analyze_scopes(self.model(nodes), OpAffinity.load())
                unit = next(u for u in result.units if u.id == scope)
                self.assertEqual((unit.kind, unit.preference), ('scope', preference))
                self.assertEqual(set(unit.members), {n['name'] for n in nodes
                    if n['name'].startswith(scope + '/') and n['name'] not in result.shared})
                owned = [n for u in result.units for n in u.members]
                self.assertEqual(len(owned), len(set(owned)))
                self.assertEqual(set(owned) | set(result.shared), {n['name'] for n in nodes})

    def test_topology_uses_fixed_data_anchors(self):
        cases = [
            ([node('a/x', 'GatherV2'), node('b/x', 'Identity', 'a/x'), node('c/x', 'Identity', 'b/x'),
              node('d/x', 'MatMul', 'c/x')], {'a': 'cpu', 'b': 'cpu', 'c': 'cpu', 'd': 'gpu'}),
            ([node('prefix/x', 'Identity'), node('compute/x', 'MatMul', 'prefix/x')], {'prefix': 'gpu', 'compute': 'gpu'}),
            ([node('a/x', 'GatherV2'), node('b/x', 'MatMul'), node('z/x', 'AddV2', 'b/x', 'a/x')],
             {'a': 'cpu', 'b': 'gpu', 'z': 'cpu'}),
            ([node('features/x', 'GatherV2'), node('bottom/x', 'MatMul'), node('join/axis', 'Const'),
              node('join', 'ConcatV2', 'features/x', 'bottom/x', 'join/axis'), node('top/x', 'MatMul', 'join')],
             {'features': 'cpu', 'bottom': 'gpu', 'join': 'gpu', 'top': 'gpu'}),
            ([node('source/x', 'Identity'), node('left/x', 'Identity', 'source/x'), node('right/x', 'MatMul', 'source/x')],
             {'source': 'gpu', 'left': 'gpu', 'right': 'gpu'}),
            ([node('source/x', 'GatherV2'), node('state/v', 'VariableV2'),
              node('state/update', 'Assign', 'state/v', 'source/x'), node('sink/x', 'Identity', 'source/x'),
              node('compute/x', 'MatMul', 'sink/x')], {'sink': 'gpu', 'compute': 'gpu'}),
        ]
        for nodes, expected in cases:
            with self.subTest(expected=expected):
                result = analyze_scopes(self.model(nodes), OpAffinity.load())
                self.assertEqual({u.id: u.preference for u in result.units}, expected)
                self.assertEqual(result, analyze_scopes(self.model(list(reversed(nodes))), OpAffinity.load()))
        for nodes in ([node('a/x', 'Identity')], [node('a/x', 'GatherV2'), node('b/x', 'Identity', '^a/x')]):
            with self.subTest(nodes=nodes), self.assertRaisesRegex(PartitionSpecError, 'unresolved.*Identity'):
                analyze_scopes(self.model(nodes), OpAffinity.load())

    def test_placement_merging_and_constraints(self):
        # Tuples describe a -> b -> c -> d, with optional indivisible/physical groups.
        cases = [
            ('ccgg', (), [('cpu0', ('a', 'b')), ('gpu0', ('c', 'd'))]),
            ('cgc', (), [('cpu0', ('a',)), ('gpu0', ('b',)), ('cpu0', ('c',))]),
            ('cgg', (Constraint('same_partition', ('scope:a', 'scope:b'), 'atomic'),),
             [('cpu0', ('a', 'b')), ('gpu0', ('c',))]),
            ('ggg', (Constraint('host_required', ('scope:a', 'scope:b'), 'host'),),
             [('cpu0', ('a', 'b')), ('gpu0', ('c',))]),
            ('cgc', (Constraint('same_device', ('scope:a', 'scope:c'), 'colocation'),),
             [('cpu0', ('a',)), ('gpu0', ('b',)), ('cpu0', ('c',))]),
        ]
        for preferences, constraints, expected in cases:
            units = tuple(SelectedUnit('scope', c, (c + '/x',), {'c': 'cpu', 'g': 'gpu'}[p])
                          for c, p in zip('abcd', preferences))
            edges = tuple(GraphEdge(a.members[0], a.members[0], b.members[0], 0, False)
                          for a, b in zip(units, units[1:]))
            analysis = ScopeAnalysis(units, (), edges, constraints)
            with self.subTest(preferences=preferences, constraints=constraints):
                plan = place_scopes(analysis, hardware())
                self.assertEqual([(p.device_id, tuple(k.split(':')[1] for k in p.source_unit_ids))
                                  for p in plan.partitions], expected)
                self.assertEqual(plan, place_scopes(replace(analysis, units=units[::-1]), hardware()))
                self.assertEqual(plan.host, 'part_000')
        units = tuple(SelectedUnit('scope', c, (c + '/x',), p) for c, p in zip('abc', ('cpu', 'gpu', 'cpu')))
        edges = tuple(GraphEdge(a + '/x', a + '/x', b + '/x', 0, False) for a, b in (('a', 'b'), ('b', 'c'), ('a', 'c')))
        analysis = ScopeAnalysis(units, (), edges, ())
        self.assertEqual(len(place_scopes(analysis, hardware()).partitions), 3)  # merging a/c would create a cycle
        fallback = place_scopes(replace(analysis, dependencies=edges[:1]), hardware(links=()))
        self.assertTrue(all(p.device_id == 'cpu0' for p in fallback.partitions))
        multi = Hardware.from_payload({
            'schema_version': 1,
            'cpu': {'value_source': 'measured', 'devices': [{'id': 'cpu0'}]},
            'xpu': {'value_source': 'estimated', 'devices': [
                {'id': 'gpu9', 'kind': 'gpu'}, {'id': 'gpu1', 'kind': 'gpu'}]},
            'communication': {'value_source': 'estimated', 'links': [
                {'id': 'l1', 'endpoint_device_ids': ['cpu0', 'gpu9'], 'directed': False},
                {'id': 'l2', 'endpoint_device_ids': ['cpu0', 'gpu1'], 'directed': False}]},
        })
        self.assertEqual(place_scopes(analysis, multi).partitions[1].device_id, 'gpu1')
        for patch, hw, error in (
            ({'units': units[:1], 'dependencies': ()}, hardware(), 'no_split_candidate'),
            ({'units': (replace(units[0], preference='unresolved'),), 'dependencies': ()}, hardware(), 'unresolved'),
            ({'constraints': (Constraint('same_partition', ('scope:a', 'scope:c'), 'atomic'),)}, hardware(), 'quotient_cycle'),
            ({'constraints': (Constraint('unsupported', ('scope:a',), 'unknown'),)}, hardware(), 'unsupported constraint'),
            ({'units': tuple(replace(u, preference='gpu') for u in units), 'dependencies': ()}, hardware(), 'host.*non-empty'),
            ({'units': (replace(units[0], preference='gpu'), units[1], units[2]),
              'constraints': (Constraint('host_required', ('scope:c',), 'host'),)}, hardware(links=()), 'no_compatible_candidate'),
            ({}, Hardware.cpu_only(), 'CPU-only'),
        ):
            with self.subTest(error=error), self.assertRaisesRegex(PartitionSpecError, error):
                place_scopes(replace(analysis, **patch), hw)

    def test_public_spec_roundtrip_and_compact_result(self):
        model = self.model([node('input/x', 'GatherV2'), node('hidden/x', 'MatMul', 'input/x'),
                            node('result/x', 'GatherV2', 'hidden/x')])
        heuristic = ScopeHeuristic(hardware=hardware())
        spec = heuristic.propose(model)
        path = self.path / 'spec.json'
        path.write_bytes(spec.serialize())
        plan = GraphPartitioner().design(model, config_path=path)
        self.assertEqual(spec.serialize(), load_partition_spec(path).serialize())
        self.assertFalse(plan.report.errors)
        self.assertEqual((spec.graph_sha256, spec.tags, spec.unassigned), (model.sha256, ('serve',), 'reject'))
        metadata = dict(spec.origin)['planning']
        self.assertEqual(set(metadata), {'hardware_source', 'target_devices', 'deployable', 'kernel_support', 'communication'})
        self.assertEqual((metadata['hardware_source'], metadata['deployable'], metadata['kernel_support']),
                         ('simulated', False, 'unknown'))
        self.assertEqual(metadata['communication'], 'annc_remote_call')
        self.assertEqual({n: metadata['target_devices'][s.id]['type'] for s in plan.candidate.sides for n in s.nodes},
                         {'input/x': 'cpu', 'hidden/x': 'gpu', 'result/x': 'cpu'})
        with self.assertRaisesRegex(PartitionSpecError, 'CPU-only'):
            ScopeHeuristic().propose(model)

    def test_public_placeholders_stay_on_host(self):
        model = self.model([
            {'name': 'input', 'op': 'Placeholder', 'attrs': {'dtype': 1}},
            node('features/lookup', 'GatherV2', 'input'),
            node('layers/project', 'MatMul', 'features/lookup'),
        ])
        policy = OpAffinity.from_payload({'cpu': ['MatMul'], 'gpu': ['GatherV2']})

        plan = GraphPartitioner().design(
            model,
            heuristic=ScopeHeuristic(hardware=hardware(), op_affinity=policy),
        )

        self.assertIn('input', plan.candidate.side_nodes(plan.candidate.host))
        self.assertIn('layers/project', plan.candidate.side_nodes(plan.candidate.host))
        self.assertEqual(len(plan.candidate.sides), 2)

    def test_pruning_precedes_automatic_partitioning(self):
        model = SavedModelReader().read(write_model(self.path, [
            {'name': 'input', 'op': 'Placeholder', 'attrs': {'dtype': 1}},
            {'name': 'category', 'op': 'Placeholder', 'attrs': {'dtype': 1}},
            node('features/numeric', 'Identity', 'input'),
            node('features/lookup', 'GatherV2', 'category'),
            node('layers/project', 'MatMul', 'features/numeric'),
            node('layers/out', 'MatMul', 'layers/project', 'features/lookup'),
            {'name': 'state/mean', 'op': 'VariableV2', 'attrs': {'dtype': 1}},
            node('training/update', 'AssignSub', 'state/mean', 'layers/project'),
        ], signature={'inputs': {'x': ('input:0', 1)},
                      'outputs': {'y': ('layers/out:0', 1)}}))
        original = Path(model.path).read_bytes()
        partitioner = GraphPartitioner()
        heuristic = ScopeHeuristic(hardware=hardware())
        plan = partitioner.plan(model, heuristic=heuristic, prune_dead=True)
        result, = partitioner.evaluate(model, heuristics=[heuristic], prune_dead=True)
        self.assertIsNone(result.error)
        for candidate_plan in (plan, result.plan):
            self.assertEqual(candidate_plan.pruned_nodes, ('training/update',))
            self.assertIn('input', candidate_plan.candidate.side_nodes(
                candidate_plan.candidate.host))
            self.assertEqual(candidate_plan.candidate.shared_infrastructure_nodes,
                             ('state/mean',))
        self.assertEqual(Path(model.path).read_bytes(), original)

    def test_atomic_boundaries_and_selector_collision(self):
        # A lookup reads a table handle and a default besides its keys.
        table = [node('a/table', 'HashTableV2'), node('a/default', 'Const')]
        for op, edge, inputs, extra in (
            ('Identity', '^a/y', ['a/x'], []),
            ('LookupTableFindV2', 'a/y', ['a/table', 'a/x', 'a/default'], table),
            ('UserDefinedKernel', 'a/y', ['a/x'], []),
            ('Switch', 'a/y', ['a/x'], []),
        ):
            with self.subTest(op=op):
                model = self.model(extra + [node('a/x', 'GatherV2'), node('a/y', op, *inputs),
                    node('b/x', 'MatMul', edge), node('c/x', 'MatMul', 'b/x')])
                plan = GraphPartitioner().design(model, heuristic=ScopeHeuristic(hardware=hardware()))
                owner = {n: s.id for s in plan.candidate.sides for n in s.nodes}
                self.assertEqual(owner['a/y'], owner['b/x'])
        model = self.model([node('a/x', 'GatherV2'), node('b/x', 'MatMul', 'a/x', _class=[b'loc:@a/x']),
                            node('c/x', 'MatMul', 'b/x')])
        plan = GraphPartitioner().design(model, heuristic=ScopeHeuristic(hardware=hardware()))
        owner = {n: s.id for s in plan.candidate.sides for n in s.nodes}
        self.assertEqual(owner['a/x'], owner['b/x'])
        model = self.model([node('input/x', 'GatherV2'), node('branch', 'MatMul', 'input/x'),
                            node('branch/leaf/x', 'GatherV2', 'branch'), node('out/x', 'MatMul', 'branch/leaf/x')])
        plan = GraphPartitioner().design(model, heuristic=ScopeHeuristic(hardware=hardware()))
        self.assertTrue(any({'branch', 'branch/leaf/x'} <= set(s.nodes) for s in plan.candidate.sides))
        model = self.model([{'name': 'left/a', 'op': 'GatherV2'}, node('right/b', 'MatMul', 'left/a')])
        with self.assertRaises(PartitionValidationError) as caught:
            GraphPartitioner().design(model, heuristic=ScopeHeuristic(hardware=hardware()))
        self.assertIn('boundary_dtype_unknown', {e.code for e in caught.exception.report.errors})
