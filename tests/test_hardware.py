"""The framework rich schema is authoritative for every consumer."""
import json
import unittest
from pathlib import Path

from annc_partition.common.errors import PartitionSpecError
from annc_partition.hardware import Hardware

from tests.partition_fixtures import rich_hardware_payload

ROOT = Path(__file__).resolve().parents[1]


class HardwareTests(unittest.TestCase):
    def test_schema_version_is_an_integer_v1(self):
        payload = rich_hardware_payload()
        for invalid in (True, 1.0, '1'):
            with self.subTest(schema_version=invalid), self.assertRaisesRegex(
                PartitionSpecError, 'schema_version 1'
            ):
                Hardware.from_payload({**payload, 'schema_version': invalid})

    def test_communication_value_source_rejects_invalid_values(self):
        for invalid in (1, 'estimate', []):
            payload = rich_hardware_payload()
            payload['communication']['value_source'] = invalid
            with self.subTest(value_source=invalid), self.assertRaisesRegex(
                PartitionSpecError, r'hardware\.communication\.value_source is unsupported'
            ):
                Hardware.from_payload(payload)

    def test_communication_value_source_roundtrips_supported_values(self):
        for value_source in ('measured', 'estimated', None):
            payload = rich_hardware_payload()
            payload['communication']['value_source'] = value_source
            with self.subTest(value_source=value_source):
                self.assertEqual(Hardware.from_payload(payload).to_json_dict(), payload)

    def test_real_framework_config_roundtrips_all_rich_facts(self):
        payload = json.loads((ROOT / 'config/hardware/hardware-spec.json').read_text())
        hardware = Hardware.from_payload(payload)
        self.assertEqual(hardware.to_json_dict(), payload)
        self.assertEqual(Hardware.from_payload(hardware.to_json_dict()), hardware)
        self.assertEqual(hardware.host, 'cpu0')
        self.assertEqual(hardware.host_machine_id, 'node0')
        self.assertEqual({d.id: (d.type, d.machine_id) for d in hardware.devices}, {
            'cpu0': ('cpu', 'node0'), 'npu0': ('npu', 'node0'), 'npu1': ('npu', 'node1')})
        self.assertEqual(hardware.to_json_dict()['xpu']['devices'][0]['memory']['available']['unit'], 'byte')
        self.assertEqual(hardware.to_json_dict()['communication']['domains'], payload['communication']['domains'])

    def test_missing_physical_membership_roundtrips_without_invented_machine(self):
        payload = {'schema_version': 1, 'cpu': {'devices': [{'id': 'cpu0'}]},
                   'xpu': {'devices': []}, 'communication': {'links': []}}
        hardware = Hardware.from_payload(payload)
        self.assertEqual(hardware.machines, ())
        self.assertEqual(hardware.devices[0].machine_id, '')
        self.assertEqual(hardware.to_json_dict(), payload)
        self.assertEqual(Hardware.from_payload(hardware.to_json_dict()), hardware)

    def test_directed_routes_and_explicit_host_use_framework_fields(self):
        hardware = Hardware.from_payload(rich_hardware_payload())
        self.assertEqual(hardware.route('cpu-a', 'gpu-b'), ('cpu-a', 'cpu-b', 'gpu-b'))
        self.assertIsNone(hardware.route('gpu-b', 'cpu-a'))
        self.assertEqual(hardware.route('gpu-b', 'cpu-b'), ('gpu-b', 'cpu-b'))


if __name__ == '__main__':
    unittest.main()
