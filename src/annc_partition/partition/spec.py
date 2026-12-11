"""Compatibility re-export of the configuration contract package."""

from annc_partition.spec import (
    SCHEMA_VERSION,
    DeviceGroupSpec,
    ExplicitInterfaceSpec,
    ExplicitTensorSpec,
    PartitionSpec,
    PartitionUnitSpec,
    TargetSpec,
    is_valid_target_id,
    load_partition_spec,
    spec_from_payload,
    spec_sha256,
    validate_target_id,
)

__all__ = [
    "SCHEMA_VERSION",
    "DeviceGroupSpec",
    "ExplicitInterfaceSpec",
    "ExplicitTensorSpec",
    "PartitionSpec",
    "PartitionUnitSpec",
    "TargetSpec",
    "is_valid_target_id",
    "load_partition_spec",
    "spec_from_payload",
    "spec_sha256",
    "validate_target_id",
]
