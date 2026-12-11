"""Original scope membership and the graph facts that require atomic placement."""
from annc_partition.partition.scope import OpAffinity, analyze_hard_units
from annc_partition.partition.scope.constraints import bind_shared_devices
from annc_partition.reader.graph import GraphView
from annc_partition.spec import CustomOpCatalog

from .support import ScopeModelTestCase, node


class ScopeAnalysisTests(ScopeModelTestCase):
    def analyze(self, nodes):
        return analyze_hard_units(self.model(nodes), OpAffinity.load())

    @staticmethod
    def owners(result):
        return {name: unit for unit in result.units for name in unit.members}

    def test_returning_parent_scope_stays_whole_without_absorbing_child_scope(self):
        result = self.analyze([node('region/first', 'GatherV2'),
                               node('region/child/value', 'Identity', 'region/first'),
                               node('region/constant', 'Const'),
                               node('region/second', 'MatMul', 'region/child/value'),
                               node('region/last', 'MatMul', 'region/second', 'region/constant')])
        owner = self.owners(result)
        self.assertEqual(set(owner['region/first'].members),
                         {'region/first', 'region/constant', 'region/second', 'region/last'})
        self.assertEqual(owner['region/first'].preference, 'unknown')
        self.assertNotEqual(owner['region/first'].key, owner['region/child/value'].key)
        self.assertEqual(owner['region/child/value'].preference, 'unknown')

    def test_occupied_prefix_uses_first_real_parent_but_root_nodes_remain_separate(self):
        result = self.analyze([node('block/a', 'Identity'),
                               node('block/a/x', 'GatherV2'),
                               node('block/a/x/y', 'Identity', 'block/a/x'),
                               node('block/b', 'MatMul'),
                               node('root', 'Placeholder'),
                               node('root/x', 'Identity', 'root')])
        self.assertEqual({unit.members for unit in result.units},
                         {('block/a', 'block/a/x', 'block/a/x/y', 'block/b'),
                          ('root',), ('root/x',)})

    def test_control_cycle_closes_whole_scopes_transitively(self):
        result = self.analyze([node('a/endpoint', 'Identity', '^c/endpoint'),
                               node('a/unrelated', 'GatherV2'),
                               node('b/endpoint', 'Identity', '^a/endpoint'),
                               node('b/unrelated', 'MatMul'),
                               node('c/endpoint', 'Identity', '^b/endpoint'),
                               node('c/unrelated', 'Identity')])
        self.assertEqual(len(result.units), 1)
        self.assertEqual(len(result.units[0].members), 6)
        self.assertEqual(result.units[0].source_scopes, ('a', 'b', 'c'))

    def test_state_handle_port_is_atomic_but_value_port_and_ref_dereference_can_cross(self):
        model = self.model([
            node('custom/ports', 'DeclaredCustom', OutputTypes=[20, 1]),
            node('handle/alias', 'Identity', 'custom/ports:0', T=20),
            node('consumer/use', 'Identity', 'handle/alias', T=20),
            node('value/use', 'Identity', 'custom/ports:1'),
            node('ref/alias', 'Identity', T=101),
            node('numeric/read', 'Identity', 'ref/alias')])
        catalog = CustomOpCatalog.from_payloads([{
            'schema_version': 1, 'spec_kind': 'custom_op',
            'op_type': 'DeclaredCustom', 'io': {'output_types_attr': 'OutputTypes'},
        }])
        graph = GraphView.from_graph_def(model.graph_def, custom_ops=catalog)
        result = analyze_hard_units(model, OpAffinity.load(), graph)
        owner = self.owners(result)
        self.assertEqual(owner['custom/ports'].key, owner['handle/alias'].key)
        self.assertEqual(owner['handle/alias'].key, owner['consumer/use'].key)
        self.assertNotEqual(owner['custom/ports'].key, owner['value/use'].key)
        self.assertNotEqual(owner['ref/alias'].key, owner['numeric/read'].key)

    def test_constant_colocation_is_device_equality_without_merging_gpu_work(self):
        result = self.analyze([node('cpu/lookup', 'GatherV2'),
                               node('literal/value', 'Const', _class=[b'loc:@cpu/lookup']),
                               node('gpu/mm', 'MatMul', 'literal/value', 'cpu/lookup')])
        owner = self.owners(result)
        self.assertEqual(len(result.units), 3)
        self.assertEqual(owner['gpu/mm'].preference, 'gpu')
        pair = {owner['literal/value'].key, owner['cpu/lookup'].key}
        self.assertTrue(any(fact.kind == 'same_device' and set(fact.units) == pair
                            for fact in result.constraints))

    def test_shared_state_and_inactive_constants_are_not_compute_units(self):
        result = self.analyze([node('variable', 'VariableV2'),
                               node('state/update', 'Assign', 'variable'),
                               node('scope/x', 'MatMul'),
                               node('scope/out', 'Identity', 'scope/x'),
                               node('unused', 'Const')])
        self.assertEqual(set(result.shared), {'variable', 'state/update'})
        self.assertEqual(result.inactive_nodes, ('unused',))
        self.assertEqual({name for unit in result.units for name in unit.members},
                         {'scope/x', 'scope/out'})

    def test_anchored_shared_control_binds_devices_but_ordinary_read_does_not(self):
        nodes = [node('state', 'VariableV2', dtype=1), node('initial', 'Const', dtype=1),
                 node('assign', 'Assign', 'state', 'initial'),
                 node('read', 'Identity', 'state', _class=[b'loc:@anchor/x']),
                 node('anchor/x', 'GatherV2'), node('barrier/x', 'NoOp', '^assign')]
        model = self.model(nodes)
        graph = self.graph(model)
        analysis = analyze_hard_units(model, OpAffinity.load(), graph)
        bound = bind_shared_devices(analysis, graph)
        owner = self.owners(bound)
        pair = {owner['anchor/x'].key, owner['barrier/x'].key}
        self.assertEqual(len(pair), 2)
        self.assertTrue(any(fact.kind == 'same_device' and set(fact.units) == pair
                            for fact in bound.constraints))
        nodes[-1] = node('barrier/x', 'Identity', 'read')
        model = self.model(nodes)
        analysis = analyze_hard_units(model, OpAffinity.load())
        self.assertEqual(bind_shared_devices(analysis, self.graph(model)).constraints,
                         analysis.constraints)

    def test_custom_affinity_replaces_defaults_without_lending_hints_to_neighbours(self):
        model = self.model([node('first/x', 'MatMul'),
                            node('neutral/x', 'GatherV2', 'first/x'),
                            node('last/x', 'Identity', 'neutral/x')])
        policy = OpAffinity.from_payload({'cpu': ['Identity'], 'gpu': []})
        owner = self.owners(analyze_hard_units(model, policy))
        self.assertEqual(owner['first/x'].preference, 'unknown')
        self.assertEqual(owner['neutral/x'].preference, 'unknown')
        self.assertEqual(owner['last/x'].preference, 'cpu')
        self.assertEqual(owner['last/x'].explicit_preference, 'cpu')
        self.assertEqual(owner['last/x'].hint_reason, 'cpu_hints_only')
        self.assertEqual(owner['first/x'].hint_reason, 'no_hint')
        self.assertEqual(owner['neutral/x'].hint_evidence, (('neutral/x', 'GatherV2', 'neutral'),))

    def test_control_flow_region_is_atomic_across_original_scopes(self):
        owner = self.owners(self.analyze([
            node('features/x', 'GatherV2'),
            node('loop/gate', 'Switch', 'features/x', 'loop/return'),
            node('body/value', 'Identity', 'loop/gate:1'),
            node('loop/return', 'Identity', 'body/value'),
            node('dense/mm', 'MatMul', 'loop/return')]))
        self.assertEqual(owner['loop/gate'].key, owner['body/value'].key)
        self.assertEqual(owner['loop/gate'].key, owner['loop/return'].key)
        self.assertNotEqual(owner['loop/gate'].key, owner['dense/mm'].key)

    def test_analysis_is_deterministic_and_preserves_model_and_graph_facts(self):
        nodes = [node('input', 'Placeholder', dtype=1),
                 node('work/first', 'MatMul', 'input'),
                 node('work/last', 'Identity', 'work/first'),
                 node('metadata/value', 'Const'), node('unused/value', 'Const')]
        model = self.model(nodes)
        model.meta_graph.signature_def['serving_default'].outputs['y'].name = 'work/last:0'
        model.meta_graph.collection_def['audit'].node_list.value.append('metadata/value:0')
        before = model.meta_graph.SerializeToString(deterministic=True)
        source = self.path.joinpath('model.pb').read_bytes()
        graph = self.graph(model)
        policy = OpAffinity.load()

        result = analyze_hard_units(model, policy, graph)
        repeated = analyze_hard_units(model, policy, graph)
        self.assertEqual(self.path.joinpath('model.pb').read_bytes(), source)
        reordered = self.model(list(reversed(nodes)))
        reordered.meta_graph.signature_def['serving_default'].CopyFrom(
            model.meta_graph.signature_def['serving_default'])
        reordered.meta_graph.collection_def['audit'].CopyFrom(model.meta_graph.collection_def['audit'])

        self.assertEqual(result, repeated)
        self.assertEqual(result, analyze_hard_units(reordered, policy))
        self.assertEqual(result.inactive_nodes, ('unused/value',))
        self.assertIn('metadata/value', self.owners(result))
        self.assertEqual(model.meta_graph.SerializeToString(deterministic=True), before)
        self.assertEqual(model.serialized_bytes, source)
        self.assertEqual(graph.nodes['work/first'].output_dtypes, ())
        self.assertEqual(graph.output_dtype('work/first', 0), 'float32')

    def test_unknown_custom_outputs_stay_atomic_while_described_values_can_cross(self):
        model = self.model([node('opaque/x', 'UndescribedCustom'),
                            node('opaque_consumer/x', 'Identity', 'opaque/x'),
                            node('known/x', 'DeclaredCustom', OutputTypes=[1]),
                            node('value_consumer/x', 'Identity', 'known/x')])
        catalog = CustomOpCatalog.from_payloads([{
            'schema_version': 1, 'spec_kind': 'custom_op', 'op_type': 'DeclaredCustom',
            'io': {'output_dtypes': ['float32']}}])
        graph = GraphView.from_graph_def(model.graph_def, custom_ops=catalog)
        owner = self.owners(analyze_hard_units(model, OpAffinity.load(), graph))
        self.assertEqual(owner['opaque/x'].key, owner['opaque_consumer/x'].key)
        self.assertNotEqual(owner['known/x'].key, owner['value_consumer/x'].key)

    def test_raw_shared_resource_consumers_bind_but_unowned_controls_do_not(self):
        model = self.model([node('state', 'VarHandleOp', dtype=1),
                            node('first/x', 'IdentityN', 'state', T=[20]),
                            node('second/x', 'IdentityN', 'state', T=[20]),
                            node('unowned', 'VarHandleOp', dtype=1),
                            node('control/x', 'NoOp', '^unowned')])
        graph = self.graph(model)
        analysis = analyze_hard_units(model, OpAffinity.load(), graph)
        before = analysis.constraints
        bound = bind_shared_devices(analysis, graph)
        owner = self.owners(bound)
        expected = {owner['first/x'].key, owner['second/x'].key}
        self.assertTrue(any(fact.kind == 'same_device' and set(fact.units) == expected
                            for fact in bound.constraints))
        self.assertFalse(any(owner['control/x'].key in fact.units for fact in bound.constraints))
        self.assertEqual(analysis.constraints, before)

    def test_native_resource_handle_stays_atomic_but_lookup_value_can_cross(self):
        model = self.model([node('table/x', 'HashTableV2', key_dtype=9, value_dtype=1),
                            node('keys/x', 'Placeholder', dtype=9),
                            node('default/x', 'Const', dtype=1),
                            node('lookup/x', 'LookupTableFindV2', 'table/x', 'keys/x', 'default/x',
                                 Tin=9, Tout=1),
                            node('consumer/x', 'Identity', 'lookup/x')])
        owner = self.owners(analyze_hard_units(model, OpAffinity.load()))
        self.assertEqual(owner['table/x'].key, owner['lookup/x'].key)
        self.assertNotEqual(owner['lookup/x'].key, owner['consumer/x'].key)
