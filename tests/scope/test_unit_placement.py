"""Independent resource ownership and framework memory facts used by Scope."""
from annc_partition.hardware import Hardware
from annc_partition.partition.scope import OpAffinity
from annc_partition.partition.scope.analysis import analyze_hard_units
from annc_partition.partition.scope.unit_placement import validate_unit_placement
from tests.partition_fixtures import rich_hardware_payload
from .support import ScopeModelTestCase, node
from .topology_support import topology


class UnitPlacementTests(ScopeModelTestCase):
    def check(self, nodes, locations, *, hardware=None, **kwargs):
        model = self.model(nodes)
        graph = self.graph(model)
        analysis = analyze_hard_units(model, OpAffinity.load(), graph)
        assignment = {
            unit.key: next(locations[name] for name in unit.members if name in locations)
            for unit in analysis.units
        }
        return validate_unit_placement(model, graph, analysis, hardware or topology(),
                                       assignment, **kwargs)

    def test_partial_member_locations_cover_grouped_hard_unit(self):
        result = self.check([node('group/a', 'Const'), node('group/b', 'Const')],
                            {'group/b': 'cpu0'})
        self.assertTrue(result['structural_valid'])

    def test_resource_read_owner_is_reconstructed_from_original_graph(self):
        result = self.check([node('variable', 'VarHandleOp', dtype=1),
                             node('read', 'ReadVariableOp', 'variable', dtype=1,
                                  _class=[b'loc:@anchor']),
                             node('anchor', 'Opaque', OutputTypes=[1]),
                             node('out', 'Identity', 'read')],
                            {'anchor': 'cpu0', 'out': 'gpu1'})
        self.assertTrue(result['structural_valid'])
        self.assertEqual(result['resource_owner_unknown_count'], 0)
        self.assertEqual(result['events'], [('read:0', 'm1')])
        self.assertEqual(result['n'], 1)

    def test_available_memory_limits_scope_demand_without_changing_rich_facts(self):
        payload = rich_hardware_payload()
        payload['cpu']['devices'][0]['memory'] = {
            'available': {'value': 1, 'unit': 'GB', 'mode': 'hard', 'on_unknown': 'allow'},
            'capacity': {'value': 4, 'unit': 'GB', 'mode': 'hard', 'on_unknown': 'allow'}}
        hardware = Hardware.from_payload(payload)
        before = hardware.to_json_dict()
        result = self.check([node('work', 'Opaque', OutputTypes=[1])], {'work': 'cpu-a'},
                            hardware=hardware, memory_bytes={'work': 1_000_000_001})
        self.assertIn('memory_lower_bound_exceeded', result['errors'])
        self.assertEqual(result['capacity_status'], 'failed')
        self.assertEqual(hardware.to_json_dict(), before)

    def test_unknown_available_memory_is_not_replaced_by_total_capacity(self):
        payload = rich_hardware_payload()
        payload['cpu']['devices'][0]['memory'] = {
            'available': {'value': None, 'unit': 'GiB', 'mode': 'hard', 'on_unknown': 'allow'},
            'capacity': {'value': 1, 'unit': 'GiB', 'mode': 'hard', 'on_unknown': 'allow'}}
        hardware = Hardware.from_payload(payload)
        before = hardware.to_json_dict()
        result = self.check([node('work', 'Opaque', OutputTypes=[1])], {'work': 'cpu-a'},
                            hardware=hardware, memory_bytes={'work': 3 * 2**30})
        self.assertTrue(result['structural_valid'])
        self.assertEqual(result['capacity_status'], 'unknown')
        self.assertEqual(result['capability_status'], 'unknown')
        self.assertFalse(result['deployable'])
        self.assertEqual(hardware.to_json_dict(), before)

    def test_multihop_machine_route_is_not_a_structural_mismatch(self):
        hardware = Hardware.from_payload({
            'schema_version': 1, 'host_device_id': 'cpu0',
            'cpu': {'devices': [
                {'id': 'cpu0', 'physical_node_id': 'm0'},
                {'id': 'cpu1', 'physical_node_id': 'm1'},
                {'id': 'cpu2', 'physical_node_id': 'm2'}]},
            'xpu': {'devices': []},
            'communication': {
                'physical_nodes': [{'id': 'm0'}, {'id': 'm1'}, {'id': 'm2'}],
                'links': [
                    {'id': 'm0-m1', 'endpoint_device_ids': ['cpu0', 'cpu1'], 'directed': True},
                    {'id': 'm1-m0', 'endpoint_device_ids': ['cpu1', 'cpu0'], 'directed': True},
                    {'id': 'm1-m2', 'endpoint_device_ids': ['cpu1', 'cpu2'], 'directed': True},
                    {'id': 'm2-m1', 'endpoint_device_ids': ['cpu2', 'cpu1'], 'directed': True},
                ]},
        })
        result = self.check([node('source', 'Placeholder'),
                             node('target', 'Identity', 'source')],
                            {'source': 'cpu0', 'target': 'cpu2'}, hardware=hardware)
        self.assertTrue(result['structural_valid'], result['errors'])
        self.assertEqual(result['events'], [('source:0', 'm2')])
        self.assertEqual(result['n'], 2)
        self.assertEqual(result['route_objective']['network_events'], [
            ('source:0', 'cpu0', 'cpu1'), ('source:0', 'cpu1', 'cpu2')])
