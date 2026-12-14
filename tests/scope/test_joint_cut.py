"""Small independent route enumeration checks the joint device-cut objective."""
from itertools import product
import unittest
from annc_partition.common.errors import PartitionSpecError

from annc_partition.hardware import Hardware
from annc_partition.partition.scope.flow import TensorHyperedge
from annc_partition.partition.scope.joint_cut import solve_joint_cut
from annc_partition.partition.scope.route_objective import evaluate_route_objective

from .support import ScopeModelTestCase, node


def hardware(single=False, missing=()):
    cpus = [{'id': 'bc', 'physical_node_id': 'b'}]
    paths = [('bc', 'bg'), ('bg', 'bc')]
    if not single:
        cpus.insert(0, {'id': 'ac', 'physical_node_id': 'a'})
        paths += [('ac', 'bc'), ('bc', 'ac')]
    paths = [path for path in paths if path not in missing]
    return Hardware.from_payload({
        'schema_version': 1, 'host_device_id': 'bc' if single else 'ac',
        'cpu': {'devices': cpus},
        'xpu': {'devices': [{'id': 'bg', 'kind': 'gpu', 'physical_node_id': 'b'}]},
        'communication': {
            'physical_nodes': [{'id': 'b'}] if single else [{'id': 'a'}, {'id': 'b'}],
            'links': [{'id': f'l{i}', 'endpoint_device_ids': [a, b], 'directed': True}
                      for i, (a, b) in enumerate(paths)]}})


def route_objective(assignment, edges):
    """Count per-tensor directed physical links, unioning consumer routes."""
    tensors = {}
    for edge in edges:
        tensors.setdefault(edge.tensor, set()).update(edge.pins)
    paths = {('ac', 'bc'): (('ac', 'bc'),),
             ('ac', 'bg'): (('ac', 'bc'), ('bc', 'bg')),
             ('bc', 'ac'): (('bc', 'ac'),),
             ('bc', 'bg'): (('bc', 'bg'),),
             ('bg', 'ac'): (('bg', 'bc'), ('bc', 'ac')),
             ('bg', 'bc'): (('bg', 'bc'),)}
    n = g = 0
    for pins in tensors.values():
        # The net is symmetric on a tree; choose any one pin as its producer.
        first, *consumers = sorted(pins)
        links = set()
        for consumer in consumers:
            links.update(paths.get((assignment[first], assignment[consumer]), ()))
        n += sum('ac' in link for link in links)
        g += sum(set(link) == {'bc', 'bg'} for link in links)
    return n, g


def enumerate_minima(variables, edges, *, single=False, fixed_devices=None,
                      fixed_cpu=(), fixed_gpu=(), equalities=()):
    candidates = []
    for devices in product(('bc', 'bg') if single else ('ac', 'bc', 'bg'),
                           repeat=len(variables)):
        assignment = dict(zip(variables, devices))
        if any(assignment[key] != value for key, value in (fixed_devices or {}).items()):
            continue
        if any(assignment[key] == 'bg' for key in fixed_cpu):
            continue
        if any(assignment[key] != 'bg' for key in fixed_gpu):
            continue
        if any(len({assignment[key] for key in group}) > 1 for group in equalities):
            continue
        candidates.append((route_objective(assignment, edges), assignment))
    minimum = min((cost for cost, _ in candidates), default=None)
    return minimum, [assignment for cost, assignment in candidates if cost == minimum]


class JointCutTests(unittest.TestCase):
    def assert_minimum(self, variables, edges, *, single=False, **conditions):
        expected, winners = enumerate_minima(variables, edges, single=single, **conditions)
        result = solve_joint_cut(variables, edges, hardware(single), **conditions)
        self.assertEqual(result.objective, expected)
        if expected is not None:
            self.assertIn(dict(result.assignment), winners)
            self.assertEqual(route_objective(result.assignment, edges), expected)
        return result

    def test_joint_move_escapes_strict_single_move_barrier(self):
        edges = [TensorHyperedge(f's:{port}', ('s', 'x')) for port in range(2)]
        edges += [TensorHyperedge(f'x:{port}', ('x', 'y')) for port in range(3)]
        edges += [TensorHyperedge('y:0', ('y', 'g'))]
        result = self.assert_minimum(('s', 'x', 'y', 'g'), edges,
            fixed_devices={'s': 'ac', 'g': 'bg'}, fixed_cpu=('x', 'y'))
        self.assertEqual(result.objective, (1, 1))
        self.assertEqual((result.assignment['x'], result.assignment['y']), ('ac', 'ac'))

    def test_free_label_uses_original_port_counts_and_shared_fanout(self):
        edges = [TensorHyperedge('a:0', ('a', 'free')),
                 TensorHyperedge('a:0', ('a', 'gpu')),
                 TensorHyperedge('a:0', ('a', 'gpu2')),
                 TensorHyperedge('a:1', ('a', 'free')),
                 TensorHyperedge('a:2', ('a', 'free')),
                 TensorHyperedge('free:0', ('free', 'gpu'))]
        result = self.assert_minimum(('a', 'free', 'gpu', 'gpu2'), edges,
            fixed_devices={'a': 'ac', 'gpu': 'bg', 'gpu2': 'bg'})
        self.assertEqual(result.objective, (2, 2))
        self.assertEqual(result.assignment['free'], 'ac')

    def test_releasing_soft_equality_improves_fine_cut(self):
        variables = ('s', 'x', 'y')
        edges = [TensorHyperedge('s:0', ('s', 'x')),
                 TensorHyperedge('s:1', ('s', 'x')), TensorHyperedge('x:0', ('x', 'y'))]
        fixed = {'s': 'ac', 'y': 'bc'}
        coarse = self.assert_minimum(variables, edges, fixed_devices=fixed,
                                     fixed_cpu=('x',), equalities=(('x', 'y'),))
        fine = self.assert_minimum(variables, edges, fixed_devices=fixed, fixed_cpu=('x',))
        self.assertEqual((coarse.objective, fine.objective), ((2, 0), (1, 0)))

    def test_contradictory_device_equality_is_only_conditionally_infeasible(self):
        edges = [TensorHyperedge('u:0', ('u', 'v'))]
        conflict = self.assert_minimum(('u', 'v'), edges, fixed_cpu=('u',),
                                       fixed_gpu=('v',), equalities=(('u', 'v'),))
        self.assertEqual(conflict.status, 'conditional_infeasible')
        self.assertEqual(dict(conflict.assignment), {})
        released = self.assert_minimum(('u', 'v'), edges, fixed_cpu=('u',), fixed_gpu=('v',))
        self.assertEqual(released.status, 'conditional_optimal')

    def test_incumbent_is_preserved_on_equal_cost_and_replaced_on_improvement(self):
        edges = [TensorHyperedge('u:0', ('u', 'v'))]
        equal = solve_joint_cut(('u', 'v'), edges, hardware(),
                                incumbent={'u': 'bc', 'v': 'bc'})
        self.assertEqual(dict(equal.assignment), {'u': 'bc', 'v': 'bc'})
        improved = solve_joint_cut(('u', 'v'), edges, hardware(),
                                   incumbent={'u': 'ac', 'v': 'bg'})
        self.assertEqual(improved.objective, (0, 0))

    def test_single_machine_has_only_local_gpu_link_events(self):
        edges = [TensorHyperedge('a:0', ('a', 'b'))]
        result = self.assert_minimum(('a', 'b'), edges, single=True,
                                     fixed_cpu=('a',), fixed_gpu=('b',))
        self.assertEqual(result.objective, (0, 1))


class RouteObjectiveTests(ScopeModelTestCase):
    def test_directed_fanout_shares_hops_but_distinguishes_output_ports(self):
        graph = self.graph(self.model([
            node('p', 'Opaque', OutputTypes=[1, 1]),
            node('one', 'Identity', 'p'), node('two', 'Identity', 'p:1'),
            node('again', 'Identity', 'p:0'), node('back', 'Identity', 'one'),
            node('barrier', 'NoOp', '^p')]))
        locations = {'p': 'bg', 'one': 'ac', 'two': 'ac', 'again': 'ac',
                     'back': 'bg', 'barrier': 'ac'}
        result = evaluate_route_objective(graph, hardware(), locations)
        self.assertTrue(result['complete'])
        self.assertEqual((result['n'], result['g']), (3, 3))
        self.assertEqual(result['network_events'], [('one:0', 'ac', 'bc'),
                                                   ('p:0', 'bc', 'ac'), ('p:1', 'bc', 'ac')])

    def test_missing_owner_keeps_known_projection_without_counting_shared_internals(self):
        graph = self.graph(self.model([
            node('shared/a', 'Identity'), node('shared/b', 'Identity', 'shared/a'),
            node('p', 'Opaque', OutputTypes=[1]), node('known', 'Identity', 'p'),
            node('missing', 'Identity', 'p')]))
        result = evaluate_route_objective(graph, hardware(), {'p': 'ac', 'known': 'bg'},
                                          compute_nodes={'known', 'missing'})
        self.assertFalse(result['complete'])
        self.assertEqual((result['n'], result['g']), (None, None))
        self.assertEqual((result['known_n'], result['known_g']), (1, 1))
        self.assertEqual(result['unresolved_owners'], ['p:0'])

    def test_missing_directed_route_is_unknown_instead_of_zero(self):
        graph = self.graph(self.model([node('p', 'Identity'), node('out', 'Identity', 'p')]))
        result = evaluate_route_objective(graph, hardware(missing=(('ac', 'bc'),)),
                                          {'p': 'ac', 'out': 'bg'})
        self.assertFalse(result['complete'])
        self.assertEqual((result['n'], result['g']), (None, None))
        self.assertEqual(result['unresolved_routes'], [('p:0', 'ac', 'bg')])


class JointCutBoundaryTests(unittest.TestCase):
    def test_extra_direct_or_missing_reverse_link_is_rejected(self):
        direct = hardware().to_json_dict()
        direct['communication']['links'].append({
            'id': 'entry-to-gpu', 'endpoint_device_ids': ['ac', 'bg'], 'directed': True})
        for topology in (Hardware.from_payload(direct), hardware(missing=(('bc', 'ac'),))):
            with self.subTest(topology=topology.to_json_dict()):
                with self.assertRaisesRegex(PartitionSpecError, 'unsupported_joint_topology'):
                    solve_joint_cut(('s', 'g'), (TensorHyperedge('s:0', ('s', 'g')),),
                                    topology, fixed_devices={'s': 'ac', 'g': 'bg'})

    def test_fixed_machine_cut_matches_independent_small_enumeration(self):
        variables = ('s', 'x', 'g')
        edges = (TensorHyperedge('s:0', ('s', 'x')), TensorHyperedge('x:0', ('x', 'g')))
        result = solve_joint_cut(variables, edges, hardware(),
                                fixed_devices={'s': 'ac', 'g': 'bg'}, fixed_machines={'x': 'b'})
        candidates = [dict(zip(variables, row)) for row in product(('ac', 'bc', 'bg'), repeat=3)
                      if row[0] == 'ac' and row[2] == 'bg' and row[1] in {'bc', 'bg'}]
        self.assertEqual(result.objective, min(route_objective(row, edges) for row in candidates))
        self.assertIn(result.assignment['x'], {'bc', 'bg'})

    def test_input_iteration_order_keeps_deterministic_assignment(self):
        variables = ('s', 'x', 'y', 'g')
        edges = (TensorHyperedge('s:0', ('s', 'x', 'y')),
                 TensorHyperedge('x:0', ('x', 'g')), TensorHyperedge('y:0', ('y', 'g')))
        fixed = {'s': 'ac', 'g': 'bg'}
        forward = solve_joint_cut(variables, edges, hardware(), fixed_devices=fixed)
        reverse = solve_joint_cut(reversed(variables), reversed(edges), hardware(), fixed_devices=fixed)
        self.assertEqual(dict(forward.assignment), dict(reverse.assignment))
        self.assertEqual((forward.objective, forward.tie_break), (reverse.objective, reverse.tie_break))
