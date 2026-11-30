"""PartitionSpec model: versioned multi-target configuration shared by sources."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any

from annc_partition.common.config import default_init_collections
from annc_partition.common.errors import PartitionSpecError, stable_json_bytes
from annc_partition.spec.interface import ExplicitInterfaceSpec

SCHEMA_VERSION = 5

_UNASSIGNED_DEFAULT = "reject"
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

    def key(self) -> tuple[str, str]:
        return (self.kind, self.id)

    def to_json_dict(self) -> dict[str, str]:
        return {"kind": self.kind, "id": self.id}


@dataclass(frozen=True)
class TargetSpec:
    """One deployment target: a stable id plus its selection units."""

    id: str
    units: tuple[PartitionUnitSpec, ...] = ()

    def __post_init__(self) -> None:
        validate_target_id(self.id, label="TargetSpec.id")

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "units": [unit.to_json_dict() for unit in self.units],
        }


@dataclass(frozen=True)
class PartitionSpec:
    """Normalized external declaration; identical for manual and heuristic use."""

    graph_sha256: str
    targets: tuple[TargetSpec, ...] = ()
    host: str = "cpu"
    unassigned: str = _UNASSIGNED_DEFAULT
    tags: tuple[str, ...] | None = None
    origin: tuple[tuple[str, Any], ...] | None = None
    infrastructure_init_collections: tuple[str, ...] | None = None
    interface: ExplicitInterfaceSpec | None = None

    def __post_init__(self) -> None:
        validate_target_id(self.host, label="partition.host")
        target_ids = [target.id for target in self.targets]
        if len(set(target_ids)) != len(target_ids):
            raise PartitionSpecError("partition.targets contains duplicate ids")
        if self.targets and self.host not in target_ids:
            raise PartitionSpecError(
                f"partition.host {self.host!r} must name a declared target; "
                f"declared={sorted(target_ids)}"
            )
        if self.unassigned != _UNASSIGNED_DEFAULT and (
            self.unassigned not in target_ids or not self.targets
        ):
            raise PartitionSpecError(
                f"partition.unassigned {self.unassigned!r} must be "
                f"\"reject\" or one of {sorted(target_ids)}"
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
            "unassigned": self.unassigned,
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
