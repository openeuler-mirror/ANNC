"""PartitionSpec loading: strict field validation and frozen spec construction."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from annc_partition.common.config import default_init_collections
from annc_partition.common.errors import PartitionSpecError
from annc_partition.spec.interface import ExplicitInterfaceSpec
from annc_partition.spec.v6.partition import (
    SCHEMA_VERSION,
    PartitionSpec,
    PartitionUnitSpec,
    DeviceGroupSpec,
    TargetSpec,
    validate_target_id,
)

logger = logging.getLogger(__name__)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_UNIT_KINDS = frozenset({"node", "scope"})


def load_partition_spec(path: str | Path) -> PartitionSpec:
    """Load one PartitionSpec JSON file; config errors precede graph work."""
    file_path = Path(path)
    if not file_path.is_file():
        raise PartitionSpecError(f"{path}: partition spec file not found")
    try:
        raw = file_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise PartitionSpecError(
            f"{path}: cannot read partition spec ({exc})"
        ) from exc
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise PartitionSpecError(
            f"{path}: invalid partition spec JSON ({exc})"
        ) from exc
    spec = spec_from_payload(
        payload, source=str(path), base_dir=file_path.parent
    )
    logger.debug(
        "loaded partition spec %s: targets=%d host=%s",
        path,
        len(spec.targets),
        spec.host,
    )
    return spec


def spec_from_payload(
    payload: Any,
    *,
    source: str = "<memory>",
    base_dir: str | Path | None = None,
) -> PartitionSpec:
    """Validate a decoded schema-v6 payload and build the frozen spec."""
    if not isinstance(payload, dict):
        raise PartitionSpecError(f"{source}: partition spec must be a JSON object")
    unknown = sorted(set(payload) - _TOP_FIELDS)
    if unknown:
        raise PartitionSpecError(f"{source}: unknown partition spec fields {unknown}")
    version = payload.get("schema_version")
    if version != SCHEMA_VERSION:
        raise PartitionSpecError(
            f"{source}: schema_version must be {SCHEMA_VERSION}"
        )

    graph_sha256, tags, interface = _parse_identity(
        payload.get("model"), source, "model"
    )

    partition = payload.get("partition")
    if not isinstance(partition, dict):
        raise PartitionSpecError(f"{source}: partition must be an object")
    unknown = sorted(set(partition) - _PARTITION_FIELDS)
    if unknown:
        raise PartitionSpecError(f"{source}: unknown partition fields {unknown}")
    targets = _parse_targets(partition.get("targets"), source)
    target_ids = tuple(target.id for target in targets)
    host = partition.get("host", "cpu")
    if not isinstance(host, str) or host not in target_ids:
        raise PartitionSpecError(
            f"{source}: partition.host must name a declared target; "
            f"declared={list(target_ids)}"
        )

    origin = payload.get("origin")
    origin_items: tuple[tuple[str, Any], ...] | None = None
    if origin is not None:
        if not isinstance(origin, dict):
            raise PartitionSpecError(f"{source}: origin must be an object")
        origin_items = tuple(sorted(origin.items()))

    infrastructure = payload.get("infrastructure")
    if infrastructure is None:
        init_collections = default_init_collections()
    else:
        if not isinstance(infrastructure, dict):
            raise PartitionSpecError(f"{source}: infrastructure must be an object")
        unknown = sorted(set(infrastructure) - {"init_collections"})
        if unknown:
            raise PartitionSpecError(
                f"{source}: unknown infrastructure fields {unknown}"
            )
        init_collections = _validate_init_collections(
            infrastructure.get("init_collections"), source
        )

    return PartitionSpec(
        graph_sha256=graph_sha256,
        targets=targets,
        host=host,
        tags=tags,
        origin=origin_items,
        infrastructure_init_collections=init_collections,
        interface=interface,
    )


_TOP_FIELDS = frozenset(
    {"schema_version", "model", "partition", "origin", "infrastructure"}
)

_PARTITION_FIELDS = frozenset({"targets", "host"})


def _parse_identity(
    value: Any, source: str, where: str
) -> tuple[str, tuple[str, ...] | None, ExplicitInterfaceSpec | None]:
    if not isinstance(value, dict):
        raise PartitionSpecError(f"{source}: {where} must be an object")
    unknown = sorted(set(value) - {"graph_sha256", "tags", "interface"})
    if unknown:
        raise PartitionSpecError(f"{source}: unknown {where} fields {unknown}")
    graph_sha256 = value.get("graph_sha256")
    if not isinstance(graph_sha256, str) or not _SHA256_RE.match(graph_sha256):
        raise PartitionSpecError(
            f"{source}: {where}.graph_sha256 must be a lowercase 64-hex SHA256"
        )
    tags = value.get("tags")
    if tags is not None:
        tags = _validate_tags(tags, source, where)
    interface = value.get("interface")
    if interface is not None:
        interface = ExplicitInterfaceSpec.from_payload(
            interface, f"{where}.interface"
        )
    return graph_sha256, tags, interface


def _parse_targets(value: Any, source: str) -> tuple[TargetSpec, ...]:
    if not isinstance(value, list) or not value:
        raise PartitionSpecError(
            f"{source}: partition.targets must be a non-empty list"
        )
    targets: dict[str, TargetSpec] = {}
    for index, entry in enumerate(value):
        label = f"{source}: partition.targets[{index}]"
        if not isinstance(entry, dict):
            raise PartitionSpecError(f"{label} must be an object")
        unknown = sorted(set(entry) - {"id", "machine_id", "devices"})
        if unknown:
            raise PartitionSpecError(f"{label} has unknown fields {unknown}")
        target_id = validate_target_id(entry.get("id"), label=f"{label}.id")
        if target_id in targets:
            raise PartitionSpecError(f"{label}.id {target_id!r} is duplicated")
        machine_id = entry.get("machine_id")
        if not isinstance(machine_id, str) or not machine_id:
            raise PartitionSpecError(f"{label}.machine_id must be a non-empty string")
        groups = entry.get("devices")
        if not isinstance(groups, list) or not groups:
            raise PartitionSpecError(f"{label}.devices must be a non-empty list")
        devices = []
        for group_index, group in enumerate(groups):
            where = f"{label}.devices[{group_index}]"
            if not isinstance(group, dict):
                raise PartitionSpecError(f"{where} must be an object")
            unknown = sorted(set(group) - {"device_id", "units"})
            if unknown:
                raise PartitionSpecError(f"{where} has unknown fields {unknown}")
            devices.append(DeviceGroupSpec(group.get("device_id"),
                                           _parse_units(group.get("units"), where)))
        targets[target_id] = TargetSpec(target_id, machine_id,
                                       tuple(sorted(devices, key=lambda group: group.device_id)))
    return tuple(sorted(targets.values(), key=lambda target: target.id))


def _parse_units(value: Any, label: str) -> tuple[PartitionUnitSpec, ...]:
    if not isinstance(value, list):
        raise PartitionSpecError(f"{label}.units must be a list")
    units: dict[tuple[str, str], PartitionUnitSpec] = {}
    for index, entry in enumerate(value):
        unit = _validate_unit(entry, index, label)
        units.setdefault(unit.key(), unit)
    return tuple(sorted(units.values(), key=lambda unit: unit.key()))


def _validate_init_collections(value: Any, source: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(
        isinstance(name, str) and name for name in value
    ):
        raise PartitionSpecError(
            f"{source}: infrastructure.init_collections must be a list of "
            "non-empty strings"
        )
    if len(set(value)) != len(value):
        raise PartitionSpecError(
            f"{source}: infrastructure.init_collections contains duplicates"
        )
    return tuple(sorted(value))


def _validate_tags(tags: Any, source: str, where: str = "model") -> tuple[str, ...]:
    if not isinstance(tags, list) or not all(isinstance(tag, str) for tag in tags):
        raise PartitionSpecError(
            f"{source}: {where}.tags must be a list of strings"
        )
    if any(tag == "" for tag in tags):
        raise PartitionSpecError(f"{source}: {where}.tags contains an empty tag")
    if len(set(tags)) != len(tags):
        raise PartitionSpecError(
            f"{source}: {where}.tags contains duplicates"
        )
    return tuple(sorted(tags))


def _validate_unit(
    entry: Any, index: int, where: str
) -> PartitionUnitSpec:
    label = f"{where}.units[{index}]"
    if not isinstance(entry, dict):
        raise PartitionSpecError(f"{label} must be an object")
    kind = entry.get("kind")
    if kind not in _UNIT_KINDS:
        raise PartitionSpecError(
            f"{label} has unsupported kind {kind!r}; expected one of "
            f"{sorted(_UNIT_KINDS)}"
        )
    unit_id = entry.get("id")
    if not isinstance(unit_id, str) or not unit_id:
        raise PartitionSpecError(f"{label} needs a non-empty id")
    unknown = sorted(set(entry) - {"kind", "id"})
    if unknown:
        raise PartitionSpecError(f"{label} has unknown fields {unknown}")
    return PartitionUnitSpec(kind=kind, id=unit_id)
