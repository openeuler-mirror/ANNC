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
        assignment = {unit.key: locations[unit.members[0]] for unit in analysis.units}
        return validate_unit_placement(model, graph, analysis, hardware or topology(),
                                       assignment, **kwargs)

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
