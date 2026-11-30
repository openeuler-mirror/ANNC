"""PartitionSpec schema v5 checks."""

import json
import tempfile
import unittest
from pathlib import Path

from annc_partition.common.config import default_init_collections
from annc_partition.common.errors import PartitionSpecError
from annc_partition.partition import (
    PartitionSpec,
    PartitionUnitSpec,
    TargetSpec,
    load_partition_spec,
    spec_from_payload,
    spec_sha256,
)

_SHA = "a" * 64


def _payload(**overrides):
    payload = {
        "schema_version": 5,
        "model": {"graph_sha256": _SHA, "tags": ["serve"]},
        "partition": {
            "targets": [
                {"id": "cpu", "units": [{"kind": "scope", "id": "cpu"}]},
                {"id": "gpu", "units": [{"kind": "scope", "id": "gpu"}]},
            ],
            "host": "cpu",
            "unassigned": "reject",
        },
    }
    payload.update(overrides)
    return payload


class PartitionSpecTests(unittest.TestCase):
    def test_spec_package_is_canonical_and_partition_reexports_it(self):
        from annc_partition import spec as contract
        from annc_partition.partition import spec as compat

        self.assertIs(compat.PartitionSpec, contract.PartitionSpec)
        self.assertIs(compat.PartitionUnitSpec, contract.PartitionUnitSpec)
        self.assertIs(compat.TargetSpec, contract.TargetSpec)
        self.assertIs(compat.load_partition_spec, contract.load_partition_spec)
        self.assertIs(compat.spec_from_payload, contract.spec_from_payload)
        self.assertIs(compat.spec_sha256, contract.spec_sha256)
        self.assertFalse(hasattr(compat, "CommunicationSpec"))
        self.assertEqual(compat.SCHEMA_VERSION, contract.SCHEMA_VERSION)
        self.assertEqual(contract.SCHEMA_VERSION, 5)

    def test_valid_payload_normalizes_and_dedupes_units(self):
        payload = _payload()
        payload["partition"]["targets"][0]["units"].append(
            {"kind": "node", "id": "a"}
        )
        payload["partition"]["targets"][0]["units"].append(
            {"kind": "node", "id": "a"}
        )
        payload["partition"]["targets"][0]["units"].append(
            {"kind": "scope", "id": "b"}
        )

        spec = spec_from_payload(payload)

        self.assertEqual(spec.graph_sha256, _SHA)
        self.assertEqual(spec.tags, ("serve",))
        self.assertEqual(spec.target_ids(), ("cpu", "gpu"))
        self.assertEqual(
            [unit.key() for unit in spec.target("cpu").units],
            [("node", "a"), ("scope", "b"), ("scope", "cpu")],
        )
        self.assertEqual(
            [unit.key() for unit in spec.target("gpu").units],
            [("scope", "gpu")],
        )
        self.assertEqual(spec.host, "cpu")
        self.assertEqual(spec.unassigned, "reject")

    def test_three_targets_are_sorted_and_roundtrip(self):
        targets = [
            {"id": "npu", "units": [{"kind": "scope", "id": "top"}]},
            {"id": "cpu", "units": []},
            {"id": "gpu", "units": [{"kind": "node", "id": "bottom"}]},
        ]
        payload = _payload()
        payload["partition"]["targets"] = targets
        payload["partition"]["unassigned"] = "npu"
        first = spec_from_payload(payload)
        second = spec_from_payload(json.loads(first.serialize()))
        self.assertEqual(first.serialize(), second.serialize())
        self.assertEqual(first.target_ids(), ("cpu", "gpu", "npu"))
        self.assertEqual(first.unassigned, "npu")
        self.assertEqual(spec_sha256(first), spec_sha256(second))

    def test_canonical_form_writes_targets_host_and_unassigned(self):
        payload = _payload()
        del payload["partition"]["host"]
        del payload["partition"]["unassigned"]
        spec = json.loads(spec_from_payload(payload).serialize())
        self.assertEqual(
            spec["partition"]["targets"],
            [
                {"id": "cpu", "units": [{"kind": "scope", "id": "cpu"}]},
                {"id": "gpu", "units": [{"kind": "scope", "id": "gpu"}]},
            ],
        )
        self.assertEqual(spec["partition"]["host"], "cpu")
        self.assertEqual(spec["partition"]["unassigned"], "reject")
        self.assertNotIn("remote", spec["partition"])

    def test_unknown_top_level_fields_are_rejected(self):
        with self.assertRaisesRegex(PartitionSpecError, "unknown partition spec fields"):
            spec_from_payload(_payload(valid=False))

    def test_v2_is_rejected_with_migration_hint(self):
        with self.assertRaisesRegex(PartitionSpecError, "migrate"):
            spec_from_payload(_payload(schema_version=2))

    def test_v1_is_rejected_with_migration_hint(self):
        with self.assertRaisesRegex(PartitionSpecError, "migrate"):
            spec_from_payload(_payload(schema_version=1))

    def test_v3_is_rejected_with_upgrade_hint(self):
        with self.assertRaisesRegex(
            PartitionSpecError, "schema_version must be 5; migrate the v3 config"
        ):
            spec_from_payload(_payload(schema_version=3))

    def test_v4_is_rejected_with_upgrade_hint(self):
        with self.assertRaisesRegex(
            PartitionSpecError, "schema_version must be 5; migrate the v4 config"
        ):
            spec_from_payload(_payload(schema_version=4))

    def test_wrong_schema_version_is_rejected(self):
        with self.assertRaisesRegex(PartitionSpecError, "schema_version"):
            spec_from_payload(_payload(schema_version=6))

    def test_bad_sha256_is_rejected(self):
        payload = _payload()
        payload["model"]["graph_sha256"] = "XYZ"
        with self.assertRaisesRegex(PartitionSpecError, "graph_sha256"):
            spec_from_payload(payload)

    def test_partition_is_required(self):
        payload = _payload()
        del payload["partition"]
        with self.assertRaisesRegex(PartitionSpecError, "partition must be an object"):
            spec_from_payload(payload)

    def test_unknown_partition_fields_are_rejected(self):
        payload = _payload()
        payload["partition"]["cpu"] = {"units": []}
        with self.assertRaisesRegex(PartitionSpecError, "unknown partition fields"):
            spec_from_payload(payload)

    def test_targets_are_required(self):
        payload = _payload()
        del payload["partition"]["targets"]
        with self.assertRaisesRegex(PartitionSpecError, "partition.targets"):
            spec_from_payload(payload)
        payload["partition"]["targets"] = []
        with self.assertRaisesRegex(PartitionSpecError, "non-empty list"):
            spec_from_payload(payload)

    def test_target_id_rules(self):
        cases = [
            ("GPU", "must match"),
            ("gpu/0", "must match"),
            ("../gpu", "must match"),
            ("cpu\n", "must match"),
            ("shared", "reserved"),
            ("remote", "reserved"),
            ("model", "reserved"),
        ]
        for target_id, fragment in cases:
            payload = _payload()
            payload["partition"]["targets"][1]["id"] = target_id
            with self.assertRaisesRegex(PartitionSpecError, fragment):
                spec_from_payload(payload)

    def test_target_spec_rejects_invalid_ids_at_construction(self):
        for target_id, fragment in (
            ("../gpu", "must match"),
            ("cpu\n", "must match"),
            ("model", "reserved"),
        ):
            with self.assertRaisesRegex(PartitionSpecError, fragment):
                TargetSpec(target_id)

    def test_partition_spec_validates_direct_construction(self):
        with self.assertRaisesRegex(PartitionSpecError, "duplicate"):
            PartitionSpec(
                graph_sha256=_SHA,
                targets=(TargetSpec("cpu"), TargetSpec("cpu")),
                host="cpu",
            )
        with self.assertRaisesRegex(PartitionSpecError, "partition.host"):
            PartitionSpec(
                graph_sha256=_SHA,
                targets=(TargetSpec("cpu"),),
                host="gpu",
            )
        with self.assertRaisesRegex(PartitionSpecError, "partition.unassigned"):
            PartitionSpec(
                graph_sha256=_SHA,
                targets=(TargetSpec("cpu"),),
                host="cpu",
                unassigned="gpu",
            )

    def test_duplicate_target_ids_are_rejected(self):
        payload = _payload()
        payload["partition"]["targets"][1]["id"] = "cpu"
        with self.assertRaisesRegex(PartitionSpecError, "duplicated"):
            spec_from_payload(payload)

    def test_target_unknown_fields_are_rejected(self):
        payload = _payload()
        payload["partition"]["targets"][1]["device"] = "gpu"
        with self.assertRaisesRegex(PartitionSpecError, "unknown fields"):
            spec_from_payload(payload)

    def test_host_must_name_a_declared_target(self):
        payload = _payload()
        payload["partition"]["host"] = "npu"
        with self.assertRaisesRegex(PartitionSpecError, "partition.host"):
            spec_from_payload(payload)
        payload["partition"]["targets"][1]["id"] = "gpu0"
        payload["partition"]["host"] = "gpu0"
        spec = spec_from_payload(payload)
        self.assertEqual(spec.host, "gpu0")

    def test_empty_units_are_accepted(self):
        payload = _payload()
        payload["partition"]["targets"][0]["units"] = []
        payload["partition"]["targets"][1]["units"] = []
        spec = spec_from_payload(payload)
        self.assertEqual(spec.target("cpu").units, ())
        self.assertEqual(spec.target("gpu").units, ())

    def test_target_units_must_be_a_list(self):
        payload = _payload()
        payload["partition"]["targets"][1]["units"] = {"kind": "node", "id": "a"}
        with self.assertRaisesRegex(PartitionSpecError, "units must be a list"):
            spec_from_payload(payload)

    def test_function_units_are_explicitly_deferred(self):
        payload = _payload()
        payload["partition"]["targets"][1]["units"] = [
            {"kind": "function", "id": "f", "call_site": "c"}
        ]
        with self.assertRaisesRegex(PartitionSpecError, "deferred"):
            spec_from_payload(payload)

    def test_unassigned_accepts_target_ids(self):
        payload = _payload()
        payload["partition"]["unassigned"] = "gpu"
        spec = spec_from_payload(payload)
        self.assertEqual(spec.unassigned, "gpu")

    def test_invalid_unassigned_value_is_rejected(self):
        payload = _payload()
        payload["partition"]["unassigned"] = "shared"
        with self.assertRaisesRegex(PartitionSpecError, "unassigned"):
            spec_from_payload(payload)

    def test_legacy_remote_field_is_rejected(self):
        payload = _payload()
        payload["partition"]["remote"] = ["device/compute"]
        with self.assertRaisesRegex(PartitionSpecError, "unknown partition fields"):
            spec_from_payload(payload)

    def test_declared_communication_field_is_rejected(self):
        payload = _payload()
        payload["communication"] = {"mode": "declared"}
        with self.assertRaisesRegex(PartitionSpecError, "unknown partition spec fields"):
            spec_from_payload(payload)

    def test_duplicate_tags_are_rejected(self):
        payload = _payload()
        payload["model"]["tags"] = ["serve", "serve"]
        with self.assertRaisesRegex(PartitionSpecError, "duplicates"):
            spec_from_payload(payload)

    def test_load_partition_spec_reads_from_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "spec.json"
            path.write_text(json.dumps(_payload()))
            with self.assertLogs("annc_partition.spec.loader", level="DEBUG") as captured:
                spec = load_partition_spec(str(path))
        self.assertEqual(spec.target("gpu").units[0].id, "gpu")
        self.assertIn("targets=2", captured.output[0])

    def test_default_init_collections_come_from_config_file(self):
        spec = spec_from_payload(_payload())
        self.assertEqual(spec.init_collections(), default_init_collections())
        self.assertEqual(
            json.loads(spec.serialize())["infrastructure"]["init_collections"],
            list(default_init_collections()),
        )

    def test_infrastructure_section_overrides_defaults(self):
        payload = _payload(
            infrastructure={"init_collections": ["serving_init_op"]}
        )
        spec = spec_from_payload(payload)
        self.assertEqual(spec.init_collections(), ("serving_init_op",))
        self.assertEqual(
            json.loads(spec.serialize())["infrastructure"]["init_collections"],
            ["serving_init_op"],
        )

    def test_unknown_infrastructure_fields_are_rejected(self):
        with self.assertRaisesRegex(
            PartitionSpecError, "unknown infrastructure fields"
        ):
            spec_from_payload(_payload(infrastructure={"roots": []}))

    def test_duplicate_init_collections_are_rejected(self):
        with self.assertRaisesRegex(PartitionSpecError, "duplicates"):
            spec_from_payload(
                _payload(
                    infrastructure={
                        "init_collections": ["serving_init_op", "serving_init_op"]
                    }
                )
            )

    def test_load_partition_spec_missing_file(self):
        with self.assertRaisesRegex(PartitionSpecError, "not found"):
            load_partition_spec("/definitely/missing/spec.json")

    def test_dataclass_helpers(self):
        spec = spec_from_payload(_payload())
        self.assertEqual(
            spec.target("cpu"), TargetSpec("cpu", (PartitionUnitSpec("scope", "cpu"),))
        )
        self.assertIsNone(spec.target("npu"))


def _interface_payload(**overrides):
    interface = {
        "inputs": [
            {
                "name": "x",
                "tensor": "input",
                "dtype": "float32",
                "shape": None,
            }
        ],
        "outputs": [
            {
                "name": "y",
                "tensor": "out",
                "dtype": "float32",
                "shape": [],
            }
        ],
    }
    interface.update(overrides)
    return interface


class ExplicitInterfaceSpecTests(unittest.TestCase):
    def _payload_with_interface(self, interface):
        payload = _payload()
        payload["model"]["interface"] = interface
        return payload

    def test_interface_normalises_and_sorts(self):
        payload = self._payload_with_interface(
            {
                "inputs": [
                    {
                        "name": "z",
                        "tensor": "z_input",
                        "dtype": "float32",
                        "shape": [None, 4],
                    },
                    {
                        "name": "a",
                        "tensor": "a_input:0",
                        "dtype": "string",
                        "shape": None,
                    },
                ],
                "outputs": [
                    {
                        "name": "y2",
                        "tensor": "out",
                        "dtype": "float32",
                        "shape": [2, None],
                    },
                    {
                        "name": "y1",
                        "tensor": "out",
                        "dtype": "float32",
                        "shape": [2, None],
                    },
                ],
            }
        )
        spec = spec_from_payload(payload)
        self.assertEqual(
            [item.name for item in spec.interface.inputs], ["a", "z"]
        )
        self.assertEqual(
            [item.tensor for item in spec.interface.inputs],
            ["a_input:0", "z_input:0"],
        )
        self.assertEqual(spec.interface.inputs[1].shape, (None, 4))
        self.assertEqual(
            [item.name for item in spec.interface.outputs], ["y1", "y2"]
        )
        self.assertEqual(spec.interface.outputs[0].tensor, "out:0")

    def test_interface_roundtrips_and_changes_hash(self):
        payload = self._payload_with_interface(_interface_payload())
        first = spec_from_payload(payload)
        second = spec_from_payload(json.loads(first.serialize()))
        self.assertEqual(first.serialize(), second.serialize())
        base = spec_from_payload(_payload())
        self.assertNotEqual(spec_sha256(first), spec_sha256(base))
        changed = json.loads(json.dumps(payload))
        changed["model"]["interface"]["outputs"][0]["shape"] = [1]
        self.assertNotEqual(
            spec_sha256(first), spec_sha256(spec_from_payload(changed))
        )

    def test_interface_is_optional_and_absent_from_canonical_json(self):
        spec = spec_from_payload(_payload())
        self.assertIsNone(spec.interface)
        self.assertNotIn("interface", json.loads(spec.serialize())["model"])

    def test_interface_rejects_unknown_fields(self):
        payload = self._payload_with_interface(
            _interface_payload(extra=True)
        )
        with self.assertRaisesRegex(PartitionSpecError, "unknown fields"):
            spec_from_payload(payload)
        payload = self._payload_with_interface(_interface_payload())
        payload["model"]["interface"]["inputs"][0]["op"] = "Placeholder"
        with self.assertRaisesRegex(PartitionSpecError, "unknown fields"):
            spec_from_payload(payload)

    def test_interface_requires_both_directions(self):
        for field in ("inputs", "outputs"):
            interface = _interface_payload()
            del interface[field]
            with self.assertRaisesRegex(
                PartitionSpecError, f"model.interface.{field}"
            ):
                spec_from_payload(self._payload_with_interface(interface))
            interface = _interface_payload(**{field: []})
            with self.assertRaisesRegex(
                PartitionSpecError, f"model.interface.{field}"
            ):
                spec_from_payload(self._payload_with_interface(interface))

    def test_interface_entry_fields_are_required(self):
        for field in ("name", "tensor", "dtype", "shape"):
            interface = _interface_payload()
            del interface["inputs"][0][field]
            with self.assertRaisesRegex(PartitionSpecError, field):
                spec_from_payload(self._payload_with_interface(interface))

    def test_interface_rejects_duplicate_names(self):
        interface = _interface_payload()
        interface["inputs"].append(dict(interface["inputs"][0]))
        with self.assertRaisesRegex(PartitionSpecError, "duplicate"):
            spec_from_payload(self._payload_with_interface(interface))

    def test_interface_rejects_control_and_invalid_ports(self):
        for tensor in ("^input:0", "input:-1", "input:x", ":0"):
            interface = _interface_payload()
            interface["inputs"][0]["tensor"] = tensor
            with self.assertRaisesRegex(PartitionSpecError, "tensor"):
                spec_from_payload(self._payload_with_interface(interface))

    def test_interface_rejects_invalid_dtypes(self):
        for dtype in ("DT_FLOAT", "resource", "variant", "float32_ref", 7):
            interface = _interface_payload()
            interface["inputs"][0]["dtype"] = dtype
            with self.assertRaisesRegex(PartitionSpecError, "dtype"):
                spec_from_payload(self._payload_with_interface(interface))

    def test_interface_rejects_invalid_shapes(self):
        for shape in ([True], [-1], ["?"], {"dim": 1}):
            interface = _interface_payload()
            interface["inputs"][0]["shape"] = shape
            with self.assertRaisesRegex(PartitionSpecError, "shape"):
                spec_from_payload(self._payload_with_interface(interface))

    def test_direct_construction_normalises(self):
        from annc_partition.partition import ExplicitTensorSpec

        tensor = ExplicitTensorSpec(
            name="x", tensor="input", dtype="float32", shape=[2, None]
        )
        self.assertEqual(tensor.tensor, "input:0")
        self.assertEqual(tensor.shape, (2, None))

if __name__ == "__main__":
    unittest.main()
