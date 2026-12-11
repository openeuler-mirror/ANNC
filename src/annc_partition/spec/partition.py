"""PartitionSpec model: versioned multi-target configuration shared by sources."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any

from annc_partition.common.config import default_init_collections
from annc_partition.common.errors import PartitionSpecError, stable_json_bytes
from annc_partition.spec.interface import ExplicitInterfaceSpec

SCHEMA_VERSION = 6

_RESERVED_TARGET_IDS = frozenset({"shared", "remote", "model"})
_TARGET_ID_PATTERN = r"^[a-z][a-z0-9_-]{0,31}$"
_TARGET_ID_RE = re.compile(_TARGET_ID_PATTERN)


def is_valid_target_id(target_id: Any) -> bool:
    """Whether one target id is a safe output directory name."""
    return (
        isinstance(target_id, str)
        and _TARGET_ID_RE.fullmatch(target_id) is not None
        and target_id not in _RESERVED_TARGET_IDS
    )


def validate_target_id(target_id: Any, *, label: str = "target") -> str:
    """Reject unsafe or reserved target ids at every public entry point."""
    if not isinstance(target_id, str) or _TARGET_ID_RE.fullmatch(target_id) is None:
        raise PartitionSpecError(f"{label} must match {_TARGET_ID_PATTERN}")
    if target_id in _RESERVED_TARGET_IDS:
        raise PartitionSpecError(
            f"{label} {target_id!r} is reserved for artifact labels"
        )
    return target_id


@dataclass(frozen=True)
class PartitionUnitSpec:
    """One target selection expressed against top-level graph objects."""

    kind: str
    id: str

    def __post_init__(self) -> None:
        if not isinstance(self.kind, str) or self.kind not in {"node", "scope"}:
            raise PartitionSpecError("unit kind must be node or scope")
        if not isinstance(self.id, str) or not self.id:
            raise PartitionSpecError("unit id must be a non-empty string")

    def key(self) -> tuple[str, str]:
        return (self.kind, self.id)

    def to_json_dict(self) -> dict[str, str]:
        return {"kind": self.kind, "id": self.id}


@dataclass(frozen=True)
class DeviceGroupSpec:
    """Explicit selection owned by one device within a machine target."""

    device_id: str
    units: tuple[PartitionUnitSpec, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.device_id, str) or not self.device_id:
            raise PartitionSpecError("DeviceGroupSpec.device_id must be a non-empty string")
        if not isinstance(self.units, tuple) or not all(isinstance(unit, PartitionUnitSpec) for unit in self.units):
            raise PartitionSpecError("DeviceGroupSpec.units must contain PartitionUnitSpec values")

    def to_json_dict(self) -> dict[str, Any]:
        return {"device_id": self.device_id,
                "units": [unit.to_json_dict() for unit in self.units]}


@dataclass(frozen=True)
class TargetSpec:
    """One machine target with explicit device-group membership."""

    id: str
    machine_id: str
    devices: tuple[DeviceGroupSpec, ...]

    def __post_init__(self) -> None:
        validate_target_id(self.id, label="TargetSpec.id")
        if not isinstance(self.machine_id, str) or not self.machine_id:
            raise PartitionSpecError("TargetSpec.machine_id must be a non-empty string")
        if not isinstance(self.devices, tuple) or not self.devices or not all(isinstance(group, DeviceGroupSpec) for group in self.devices):
            raise PartitionSpecError("TargetSpec.devices must be a non-empty tuple of DeviceGroupSpec values")
        device_ids = [group.device_id for group in self.devices]
        if len(set(device_ids)) != len(device_ids):
            raise PartitionSpecError("target.devices contains duplicate device_id groups")

    def to_json_dict(self) -> dict[str, Any]:
        return {"id": self.id, "machine_id": self.machine_id,
                "devices": [group.to_json_dict() for group in self.devices]}


@dataclass(frozen=True)
class PartitionSpec:
    """Normalized external declaration; identical for manual and heuristic use."""

    graph_sha256: str
    targets: tuple[TargetSpec, ...] = ()
    host: str = "cpu"
    tags: tuple[str, ...] | None = None
    origin: tuple[tuple[str, Any], ...] | None = None
    infrastructure_init_collections: tuple[str, ...] | None = None
    interface: ExplicitInterfaceSpec | None = None

    @property
    def schema_version(self) -> int:
        return SCHEMA_VERSION

    def __post_init__(self) -> None:
        validate_target_id(self.host, label="partition.host")
        machine_ids = [target.machine_id for target in self.targets]
        if len(set(machine_ids)) != len(machine_ids):
            raise PartitionSpecError("partition.targets requires one target per machine")
        target_ids = [target.id for target in self.targets]
        if len(set(target_ids)) != len(target_ids):
            raise PartitionSpecError("partition.targets contains duplicate ids")
        if self.targets and self.host not in target_ids:
            raise PartitionSpecError(
                f"partition.host {self.host!r} must name a declared target; "
                f"declared={sorted(target_ids)}"
            )

    def target_ids(self) -> tuple[str, ...]:
        return tuple(target.id for target in self.targets)

    def target(self, target_id: str) -> TargetSpec | None:
        for target in self.targets:
            if target.id == target_id:
                return target
        return None

    def init_collections(self) -> tuple[str, ...]:
        """Effective init-collection keys: spec override or packaged defaults."""
        if self.infrastructure_init_collections is not None:
            return self.infrastructure_init_collections
        return default_init_collections()

    def to_json_dict(self) -> dict[str, Any]:
        model: dict[str, Any] = {"graph_sha256": self.graph_sha256}
        if self.tags is not None:
            model["tags"] = list(self.tags)
        if self.interface is not None:
            model["interface"] = self.interface.to_json_dict()
        partition: dict[str, Any] = {
            "targets": [target.to_json_dict() for target in self.targets],
            "host": self.host,
        }
        payload: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "model": model,
            "partition": partition,
        }
        if self.infrastructure_init_collections is not None:
            payload["infrastructure"] = {
                "init_collections": list(self.infrastructure_init_collections)
            }
        if self.origin is not None:
            payload["origin"] = dict(self.origin)
        return payload

    def serialize(self) -> bytes:
        return stable_json_bytes(self.to_json_dict())


def spec_sha256(spec: PartitionSpec) -> str:
    """SHA256 of the canonical serialization, for audit trails."""
    return hashlib.sha256(spec.serialize()).hexdigest()
