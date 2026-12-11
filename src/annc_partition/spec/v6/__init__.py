"""Isolated PartitionSpec v6 contract, not used by the v5 runtime."""

from annc_partition.spec.v6.loader import load_partition_spec, spec_from_payload
from annc_partition.spec.v6.partition import (
    SCHEMA_VERSION,
    DeviceGroupSpec,
    PartitionSpec,
    PartitionUnitSpec,
    TargetSpec,
    is_valid_target_id,
    spec_sha256,
    validate_target_id,
)

__all__ = [
    "SCHEMA_VERSION",
    "DeviceGroupSpec",
    "PartitionSpec",
    "PartitionUnitSpec",
    "TargetSpec",
    "is_valid_target_id",
    "load_partition_spec",
    "spec_from_payload",
    "spec_sha256",
    "validate_target_id",
]
