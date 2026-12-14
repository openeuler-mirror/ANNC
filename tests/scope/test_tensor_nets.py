"""Original nets, registered port facts and direct PR3 composition."""
from dataclasses import replace
from annc_partition.partition.scope import OpAffinity, analyze_hard_units
from annc_partition.partition.scope.analysis import SelectedUnit
from annc_partition.partition.scope.coarsening import coarsen_units
from annc_partition.partition.scope.joint_cut import solve_joint_cut
from annc_partition.partition.scope.tensor_nets import build_tensor_nets
from annc_partition.partition.scope.unit_placement import validate_unit_placement
from .support import ScopeModelTestCase, node
from .topology_support import topology


class TensorNetPlacementTests(ScopeModelTestCase):
    def facts(self, nodes):
        model = self.model(nodes)
        graph = self.graph(model)
        return model, graph, analyze_hard_units(model, OpAffinity.load(), graph)

    def test_ports_fanout_and_registered_dtype_preserve_source(self):
        model, graph, analysis = self.facts([
            node('split', 'Split', num_split=2), node('a', 'Identity', 'split:01'),
            node('b', 'Identity', 'split:1'), node('c', 'Identity', 'split')])
        before = model.graph_def.SerializeToString(deterministic=True)
        owners = {n: u.key for u in analysis.units for n in u.members}
        nets, unresolved = build_tensor_nets(graph, analysis)
        self.assertEqual([(e.tensor, set(e.pins)) for e in nets], [
            ('split:0', {owners['split'], owners['c']}),
            ('split:1', {owners['split'], owners['a'], owners['b']})])
        self.assertEqual(unresolved, ())
        assignment = {u.key: 'cpu0' if 'split' in u.members else 'gpu1' for u in analysis.units}
        checked = validate_unit_placement(model, graph, analysis, topology(), assignment)
        self.assertEqual(graph.nodes['split'].output_dtypes, ())
        self.assertEqual(graph.output_dtype('split', 1), 'float32')
        self.assertEqual(checked['boundary_dtype_unknown'], [])
        self.assertEqual(checked['n'], 2)
        self.assertEqual(model.graph_def.SerializeToString(deterministic=True), before)

    def test_unwitnessed_resource_owner_stays_unknown(self):
        model, graph, analysis = self.facts([
            node('variable', 'VarHandleOp', dtype=1),
            node('read', 'ReadVariableOp', 'variable', dtype=1), node('out', 'Identity', 'read')])
        self.assertEqual(build_tensor_nets(graph, analysis), ((), ('read:0',)))
        checked = validate_unit_placement(model, graph, analysis, topology(),
                                          {u.key: 'gpu1' for u in analysis.units})
        self.assertTrue(checked['structural_valid'])
        self.assertIsNone(checked['n'])
        self.assertEqual(checked['resource_owner_unknown_count'], 1)
        self.assertEqual(checked['unresolved_owners'], ['read:0'])
        self.assertEqual(checked['safety_status'], 'unknown')
        self.assertFalse(checked['route_objective']['complete'])

    def test_one_unresolved_fanout_excludes_the_entire_tensor_net(self):
        model, graph, analysis = self.facts([
            node('producer', 'Placeholder', dtype=1),
            node('known', 'Identity', 'producer'),
            node('unknown', 'Identity', 'producer')])
        missing = next(unit for unit in analysis.units if 'unknown' in unit.members)
        partial = replace(analysis, units=tuple(unit for unit in analysis.units
                                                if unit.key != missing.key))

        nets, unresolved = build_tensor_nets(graph, partial)

        self.assertEqual(nets, ())
        self.assertEqual(unresolved, ('producer:0',))

    def test_registered_state_root_uses_read_only_output_facts(self):
        model = self.model([node('handle', 'Placeholder', dtype=20),
                            node('alias', 'Identity', 'handle', T=20),
                            node('read', 'ReadVariableOp', 'alias', dtype=1),
                            node('out', 'Identity', 'read')])
        model.meta_graph.collection_def['saved_model_main_op'].node_list.value.append('alias')
        graph = self.graph(model)
        before = model.meta_graph.SerializeToString(deterministic=True)
        analysis = analyze_hard_units(model, OpAffinity.load(), graph)
        nets, unresolved = build_tensor_nets(graph, analysis)
        self.assertEqual(set(analysis.shared), {'handle', 'alias'})
        self.assertEqual(graph.nodes['handle'].output_dtypes, ())
        self.assertEqual(graph.output_dtype('handle', 0), 'resource')
        self.assertEqual([e.tensor for e in nets], ['alias:0', 'read:0'])
        self.assertEqual(unresolved, ())
        checked = validate_unit_placement(model, graph, analysis, topology(),
                                          {u.key: 'cpu0' for u in analysis.units})
        self.assertTrue(checked['structural_valid'])
        self.assertEqual(checked['resource_owner_unknown_count'], 0)
        self.assertEqual(checked['safety_status'], 'verified')
        self.assertEqual(model.meta_graph.SerializeToString(deterministic=True), before)

    def test_analysis_nets_coarsening_joint_cut_and_original_graph_check(self):
        model, graph, analysis = self.facts([
            node('request', 'Placeholder', dtype=1), node('P/a/mm', 'MatMul', 'request'),
            node('P/b/out', 'Identity', 'P/a/mm'), node('response', 'Identity', 'P/b/out')])
        before = model.meta_graph.SerializeToString(deterministic=True)
        nets, unresolved = build_tensor_nets(graph, analysis)
        forest = coarsen_units(analysis)
        self.assertEqual(len(forest.merges), 1)
        self.assertEqual(forest.expand(), analysis.units)
        owners = {n: u.key for u in analysis.units for n in u.members}
        result = solve_joint_cut([u.key for u in forest.expand()], nets, topology(),
            fixed_devices={owners['request']: 'cpu0', owners['response']: 'cpu0'},
            fixed_gpu=[owners['P/a/mm']], equalities=[g.units for g in forest.groups],
            objective_complete=not unresolved)
        locations = {n: result.assignment[k] for n, k in owners.items()}
        self.assertEqual(locations, {'request': 'cpu0', 'P/a/mm': 'gpu1',
                                     'P/b/out': 'gpu1', 'response': 'cpu0'})
        self.assertEqual(result.objective, (2, 2))
        checked = validate_unit_placement(model, graph, analysis, topology(), result.assignment,
            ingress_nodes=('request',), capability_facts=[(op, kind, True, 'fixture') for op, kind in
                [('Placeholder', 'cpu'), ('MatMul', 'gpu'), ('Identity', 'gpu'), ('Identity', 'cpu')]])
        self.assertTrue(checked['structural_valid'])
        self.assertEqual(checked['events'], [('P/b/out:0', 'm0'), ('request:0', 'm1')])
        self.assertEqual((checked['route_objective']['n'], checked['route_objective']['g']), (2, 2))
        self.assertEqual(checked['safety_status'], 'verified')
        self.assertEqual(checked['capability_status'], 'verified')
        self.assertEqual(checked['capacity_status'], 'unknown')
        self.assertFalse(checked['deployable'])
        self.assertEqual(model.meta_graph.SerializeToString(deterministic=True), before)

    def test_checker_rebuilds_mandatory_closures_from_original_graph(self):
        cases = [(node('a', 'Identity'), node('b', 'Identity', '^a'), 'control_crossing'),
                 (node('a', 'Identity', T=20), node('b', 'Identity', 'a', T=20), 'nontransferable_crossing'),
                 (node('a', 'Opaque'), node('b', 'Identity', 'a'), 'nontransferable_crossing')]
        for first, second, expected in cases:
            with self.subTest(expected=expected, op=first['op']):
                model, graph, analysis = self.facts([first, second])
                forged = replace(analysis, units=tuple(SelectedUnit('test', n, (n,), 'unknown')
                                                       for n in ('a', 'b')), constraints=())
                checked = validate_unit_placement(model, graph, forged, topology(),
                                                  {'test:a': 'cpu0', 'test:b': 'gpu1'})
                self.assertIn('hard_unit_split', checked['errors'])
                self.assertIn(expected, checked['errors'])
                self.assertEqual(checked['safety_status'], 'failed')
                self.assertEqual(checked['proof_scope'], 'known_structural_constraints_only')
                if first['op'] == 'Opaque':
                    self.assertEqual(checked['boundary_dtype_unknown'], ['a:0'])
