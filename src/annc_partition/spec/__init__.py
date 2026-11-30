"""Configuration contract package: PartitionSpec model, loading and hashing."""

from __future__ import annotations

from annc_partition.spec.interface import (
    ExplicitInterfaceSpec,
    ExplicitTensorSpec,
)
from annc_partition.spec.loader import load_partition_spec, spec_from_payload
from annc_partition.spec.partition import (
    SCHEMA_VERSION,
    PartitionSpec,
    PartitionUnitSpec,
    TargetSpec,
    is_valid_target_id,
    spec_sha256,
    validate_target_id,
)

__all__ = [
    "SCHEMA_VERSION",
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
