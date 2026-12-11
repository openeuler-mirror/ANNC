"""Isolated v6 ownership resolution and independent spec replay."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

from annc_partition.common.errors import PartitionResolveError, PartitionSpecError
from annc_partition.hardware import Hardware
from annc_partition.partition.placement import resolve_device_placement
from annc_partition.reader import GraphView, SavedModelReader
from annc_partition.spec.v6 import DeviceGroupSpec, PartitionSpec, PartitionUnitSpec, TargetSpec
from annc_partition.validate.placement import check_device_placement
from tests.helpers import write_model


class DevicePlacementTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.directory = Path(self.tmp.name)
        self.hardware = Hardware.load(Path(__file__).resolve().parents[1] /
                                      'config/hardware/cpu-entry-two-machine.json')
        self.model = SavedModelReader().read(write_model(self.directory, [
            {'name': 'input', 'op': 'Placeholder', 'attrs': {'dtype': 1}},
            {'name': 'stage/x', 'op': 'Identity', 'inputs': ['input'], 'attrs': {'T': 1}},
            {'name': 'output', 'op': 'Identity', 'inputs': ['stage/x'], 'attrs': {'T': 1}},
            {'name': 'state', 'op': 'VariableV2', 'attrs': {'dtype': 1}},
        ]))
        self.view = GraphView.from_graph_def(self.model.graph_def)
        self.infrastructure = frozenset({'state'})
        self.spec = PartitionSpec(self.model.sha256, (
            TargetSpec('entry', 'machine-a', (self.group('cpu-a', 'node', 'input'),)),
            TargetSpec('worker', 'machine-b', (self.group('cpu-b', 'scope', 'stage'),
                                             self.group('gpu-b', 'node', 'output'))),
        ), 'entry')

    @staticmethod
    def group(device, kind, *names):
        return DeviceGroupSpec(device, tuple(PartitionUnitSpec(kind, name) for name in names))

    def replay(self, spec, hardware=None, *, view=None, infrastructure=None):
        entries = []
        result = check_device_placement(spec, view or self.view,
            self.infrastructure if infrastructure is None else infrastructure,
            hardware or self.hardware, lambda *entry: entries.append(entry))
        return result, entries

    def test_machine_device_ownership_and_shared_exclusion(self):
        sides, machines, devices, notes = resolve_device_placement(
            self.view, self.spec, self.hardware, self.infrastructure)
        self.assertEqual(sides, {'entry': {'input'}, 'worker': {'stage/x', 'output'}})
        self.assertEqual(machines, (('entry', 'machine-a'), ('worker', 'machine-b')))
        self.assertEqual(devices, (('input', 'cpu-a'), ('output', 'gpu-b'), ('stage/x', 'cpu-b')))
        self.assertFalse(notes)
        replay, entries = self.replay(self.spec)
        self.assertFalse(entries)
        self.assertEqual(replay['target_machines'], dict(machines))
        self.assertEqual(replay['node_devices'], dict(devices))
        self.assertEqual(replay['node_targets'], {'input': 'entry', 'output': 'worker', 'stage/x': 'worker'})

    def test_machine_device_and_host_references_are_checked(self):
        worker = self.spec.targets[1]
        for target, host, message, code in (
            (replace(worker, machine_id='absent'), 'entry', 'unknown machine', 'unknown_machine'),
            (replace(worker, devices=(self.group('absent', 'scope', 'stage'),
                                      self.group('gpu-b', 'node', 'output'))),
             'entry', 'unknown device', 'unknown_device'),
            (replace(worker, devices=(self.group('cpu-a', 'scope', 'stage'),
                                      self.group('gpu-b', 'node', 'output'))),
             'entry', 'does not belong', 'cross_machine_device'),
            (worker, 'worker', 'entry machine', 'host_machine_mismatch'),
        ):
            spec = replace(self.spec, targets=(self.spec.targets[0], target), host=host)
            with self.subTest(code=code):
                with self.assertRaisesRegex(PartitionSpecError, message):
                    resolve_device_placement(self.view, spec, self.hardware, self.infrastructure)
                _, entries = self.replay(spec)
                self.assertIn(code, {entry[1] for entry in entries})

    def test_units_must_exist_cover_compute_and_not_overlap(self):
        worker = self.spec.targets[1]
        for groups, message, code in (
            ((self.group('cpu-b', 'node', 'absent'), self.group('gpu-b', 'node', 'output')),
             'unknown node', 'unknown_unit_node'),
            ((self.group('cpu-b', 'scope', 'absent'), self.group('gpu-b', 'node', 'output')),
             'unknown or empty scope', 'unknown_unit_scope'),
            ((self.group('cpu-b', 'node', 'state'), self.group('gpu-b', 'node', 'output')),
             'no compute members', 'unit_without_compute'),
            ((self.group('gpu-b', 'node', 'output'),), 'not covered', 'node_target_uncovered'),
            ((self.group('cpu-b', 'scope', 'stage'), self.group('gpu-b', 'node', 'stage/x', 'output')),
             'overlapping device groups', 'device_group_conflict'),
        ):
            spec = replace(self.spec, targets=(self.spec.targets[0], replace(worker, devices=groups)))
            with self.subTest(code=code):
                with self.assertRaisesRegex((PartitionSpecError, PartitionResolveError), message):
                    resolve_device_placement(self.view, spec, self.hardware, self.infrastructure)
                _, entries = self.replay(spec)
                self.assertIn(code, {entry[1] for entry in entries})

    def test_empty_targets_are_rejected(self):
        spec = replace(self.spec, targets=(self.spec.targets[0],
            replace(self.spec.targets[1], devices=(self.group('gpu-b', 'node'),))))
        with self.assertRaisesRegex(PartitionResolveError, 'not covered'):
            resolve_device_placement(self.view, spec, self.hardware, self.infrastructure)
        _, entries = self.replay(spec)
        self.assertIn('target_empty', {entry[1] for entry in entries})
        with self.assertRaisesRegex(PartitionSpecError, 'at least one target'):
            resolve_device_placement(self.view, PartitionSpec(self.model.sha256),
                                     self.hardware, self.infrastructure)

    def test_control_flow_regions_expand_within_one_device(self):
        model = SavedModelReader().read(write_model(self.directory, [
            {'name': 'a', 'op': 'Placeholder', 'attrs': {'dtype': 1}},
            {'name': 'p', 'op': 'Placeholder', 'attrs': {'dtype': 10}},
            {'name': 'switch', 'op': 'Switch', 'inputs': ['a', 'p']},
            {'name': 'merge', 'op': 'Merge', 'inputs': ['switch']},
        ], name='flow.pb'))
        view = GraphView.from_graph_def(model.graph_def)
        spec = PartitionSpec(model.sha256, (
            TargetSpec('entry', 'machine-a', (self.group('cpu-a', 'node', 'a', 'p'),)),
            TargetSpec('worker', 'machine-b', (self.group('gpu-b', 'node', 'switch'),)),
        ), 'entry')
        sides, _, devices, notes = resolve_device_placement(view, spec, self.hardware, frozenset())
        self.assertEqual(sides['worker'], {'switch', 'merge'})
        self.assertEqual(dict(devices)['merge'], 'gpu-b')
        self.assertTrue(any('control-flow unit' in note for note in notes))
        replay, entries = self.replay(spec, view=view, infrastructure=frozenset())
        self.assertFalse(entries)
        self.assertEqual(replay['node_devices'], dict(devices))
