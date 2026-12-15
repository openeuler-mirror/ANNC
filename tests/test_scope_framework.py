"""Scope integration: public Hardware, explicit ownership and independent replay."""
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from annc_partition.common.errors import PartitionSpecError
from annc_partition.hardware import Hardware
from annc_partition.partition import GraphPartitioner, PartitionSpecResolver, ScopeHeuristic
from annc_partition.reader import SavedModelReader
from annc_partition.reader.graph import GraphView
from annc_partition.spec import DeviceGroupSpec, PartitionSpec, PartitionUnitSpec, TargetSpec
from annc_partition.validate import PartitionValidator
from tests.helpers import write_model
from tests.partition_fixtures import rich_hardware_payload
from tests.scope.test_joint_cut import hardware as cut_hardware


def node(name, op, *inputs, **attrs):
    return {'name': name, 'op': op, 'inputs': inputs, 'attrs': attrs}


class ScopeFrameworkTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.directory = Path(self.tmp.name)
        self.hardware = Hardware.from_payload(rich_hardware_payload())

    def model(self, nodes, **kwargs):
        return SavedModelReader().read(write_model(self.directory, nodes, **kwargs))

    @staticmethod
    def target(name, machine, *groups):
        return TargetSpec(name, machine, tuple(DeviceGroupSpec(device, tuple(
            PartitionUnitSpec('node', member) for member in members)) for device, members in groups))

    def report(self, model, candidate, hardware=None):
        return PartitionValidator().validate(candidate,
            GraphView.from_graph_def(model.graph_def), model.graph_def,
            model.meta_graph, hardware=hardware or self.hardware)

    def local_hardware(self):
        payload = rich_hardware_payload()
        payload['xpu']['devices'][0]['physical_node_id'] = 'machine-a'
        payload['communication']['links'][1]['endpoint_device_ids'] = ['cpu-a', 'gpu-b']
        return Hardware.from_payload(payload)

    def test_partitioner_hardware_reaches_scope_instances(self):
        model = self.model([
            node('input/x', 'GatherV2', Tparams=1, Tindices=3),
            node('hidden/x', 'MatMul', 'input/x', T=1),
        ])
        partitioner = GraphPartitioner(hardware=cut_hardware(single=True))
        expected = partitioner.design(model, heuristic='scope').candidate.node_devices
        for strategy in (ScopeHeuristic(), ScopeHeuristic('hidden')):
            with self.subTest(scope=strategy.scope):
                plan = partitioner.design(model, heuristic=strategy)
                self.assertEqual(plan.candidate.node_devices, expected)
                result, = partitioner.evaluate(model, heuristics=[strategy])
                self.assertIsNone(result.error)
                self.assertEqual(result.candidate.node_devices, expected)
                self.assertIsNone(strategy.hardware)

    def test_machine_device_groups_and_candidate_ownership_are_independent(self):
        model = self.model([node(name, 'Placeholder', dtype=1) for name in ('a', 'b', 'c')])
        hardware = self.local_hardware()
        spec = PartitionSpec(model.sha256, (
            self.target('host', 'machine-a', ('cpu-a', ['a']), ('gpu-b', ['b'])),
            self.target('worker', 'machine-b', ('cpu-b', ['c']))), 'host')
        candidate = PartitionSpecResolver(model, hardware).resolve(spec)
        self.assertEqual(candidate.target_machines, (('host', 'machine-a'), ('worker', 'machine-b')))
        self.assertEqual(candidate.node_devices, (('a', 'cpu-a'), ('b', 'gpu-b'), ('c', 'cpu-b')))
        self.assertEqual(self.report(model, candidate, hardware=hardware).errors, ())
        forged = replace(candidate, node_devices=(('a', 'gpu-b'), ('b', 'gpu-b'), ('c', 'cpu-b')))
        self.assertIn('node_device_mismatch', {
            error.code for error in self.report(model, forged, hardware=hardware).errors})

    def test_cross_machine_device_claim_is_rejected(self):
        model = self.model([node('x', 'Placeholder', dtype=1)])
        valid = PartitionSpec(model.sha256, (
            self.target('host', 'machine-a', ('cpu-a', ['x'])),), 'host')
        bad = replace(valid, targets=(self.target('host', 'machine-a', ('cpu-b', ['x'])),))
        with self.assertRaisesRegex(PartitionSpecError, 'does not belong to target machine'):
            PartitionSpecResolver(model, self.hardware).resolve(bad)

    def test_colocation_requires_one_device_even_on_one_machine(self):
        model = self.model([node('a', 'PublicCustom', OutputTypes=[1]),
            node('b', 'Identity', 'a', T=1, _class=[b'loc:@a'])])
        hardware = self.local_hardware()
        spec = PartitionSpec(model.sha256, (self.target('host', 'machine-a',
            ('cpu-a', ['a']), ('gpu-b', ['b'])),), 'host')
        candidate = PartitionSpecResolver(model, hardware).resolve(spec)
        self.assertIn('colocation_cut', {e.code for e in self.report(model, candidate, hardware=hardware).errors})

    def lookup_model(self, *, wrong_read=False, extra=False, update=False):
        colocated = [b'loc:@table']
        nodes = [node('table', 'VariableV2', dtype=1, _class=colocated),
                 node('read', 'Identity', 'table', T=1, _class=colocated)]
        for side in ('a', 'b'):
            nodes.extend([
                node(side + '/ids', 'Placeholder', dtype=3),
                node(side + '/axis', 'Const', dtype=3, _class=colocated),
                node(side + '/lookup', 'GatherV2',
                     'other' if wrong_read and side == 'b' else 'read:0',
                     side + '/ids', side + '/axis', Tparams=1, Tindices=3,
                     _class=colocated),
            ])
        if update:
            nodes.extend([node('delta', 'Const', dtype=1),
                          node('update', 'AssignAdd', 'table', 'delta', T=1, _class=colocated)])
            next(n for n in nodes if n['name'] == 'a/lookup')['inputs'] += ('^update',)
        if wrong_read:
            nodes.append(node('other', 'Const', dtype=1))
        if extra:
            nodes.append(node('extra', 'Identity', 'a/lookup', T=1, _class=colocated))
        return self.model(nodes)

    def lookup_report(self, model, *, split_axis=False, remote_axis=False):
        host = ['a/ids', 'a/axis', 'a/lookup']
        host.extend(n.name for n in model.graph_def.node if n.name in ('other', 'extra'))
        worker = ['b/ids', 'b/axis', 'b/lookup']
        groups = [('cpu-a', host)]
        hardware = self.hardware
        if remote_axis:
            host.remove('a/axis')
            worker.append('a/axis')
        if split_axis:
            hardware = self.local_hardware()
            host.remove('a/axis')
            groups.append(('gpu-b', ['a/axis']))
        spec = PartitionSpec(model.sha256, (
            self.target('host', 'machine-a', *groups),
            self.target('worker', 'machine-b', ('cpu-b', worker))), 'host')
        candidate = PartitionSpecResolver(model, hardware).resolve(spec)
        self.assertTrue({'table', 'read'} <= set(candidate.shared_infrastructure_nodes))
        return self.report(model, candidate, hardware)

    def test_lookup_colocation_uses_each_targets_variable_copy(self):
        self.assertEqual(self.lookup_report(self.lookup_model()).errors, ())

    def test_lookup_colocation_still_requires_local_device_and_matching_reads(self):
        for options, split in [({}, True), ({'wrong_read': True}, False),
                               ({'extra': True}, False)]:
            with self.subTest(options=options, split=split):
                report = self.lookup_report(self.lookup_model(**options), split_axis=split)
                error, = [e for e in report.errors if e.code == 'colocation_cut']
                self.assertEqual(error.subject, 'table')
                self.assertIn('devices', error.message)

    def test_lookup_axis_cannot_be_supplied_by_another_replica(self):
        report = self.lookup_report(self.lookup_model(), remote_axis=True)
        self.assertIn(('colocation_cut', 'table'), {(e.code, e.subject) for e in report.errors})

    def test_lookup_must_not_replicate_a_table_updated_during_inference(self):
        report = self.lookup_report(self.lookup_model(update=True))
        self.assertIn(('colocation_cut', 'table'), {(e.code, e.subject) for e in report.errors})
