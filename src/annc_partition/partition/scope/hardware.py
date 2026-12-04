"""Project the hardware spec into the simulated scope topology; no discovery."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from annc_partition.common.errors import PartitionSpecError

_SCHEMA_VERSION = 1
_TOP_FIELDS = {"schema_version", "cpu", "xpu", "communication"}
_XPU_KINDS = {"gpu", "npu"}


def read_json(path: str | Path) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PartitionSpecError(f"{path}: cannot read JSON ({exc})") from exc


@dataclass(frozen=True)
class Device:
    id: str
    type: str


@dataclass(frozen=True)
class Hardware:
    """Legacy CPU/accelerator topology projected from one hardware spec."""

    devices: tuple[Device, ...]
    links: tuple[tuple[str, str], ...]
    host: str

    @classmethod
    def cpu_only(cls) -> Hardware:
        """Default diagnostic topology: one CPU and no split target."""
        return cls((Device("cpu0", "cpu"),), (), "cpu0")

    @classmethod
    def load(cls, path: str | Path) -> Hardware:
        return cls.from_payload(read_json(path))

    @classmethod
    def from_payload(cls, payload: Any) -> Hardware:
        """Project one hardware spec onto the legacy CPU/accelerator topology."""
        if not isinstance(payload, dict):
            raise PartitionSpecError("hardware spec must be a JSON object")
        unknown = sorted(set(payload) - _TOP_FIELDS)
        if unknown:
            raise PartitionSpecError(f"hardware spec has unknown fields {unknown}")
        missing = sorted(_TOP_FIELDS - set(payload))
        if missing:
            raise PartitionSpecError(f"hardware spec is missing fields {missing}")
        if payload["schema_version"] != _SCHEMA_VERSION:
            raise PartitionSpecError(
                f"hardware schema_version must be {_SCHEMA_VERSION}"
            )
        devices = (
            _devices(payload["cpu"], "cpu", "cpu")
            + _devices(payload["xpu"], "xpu", "gpu")
        )
        ids = [device.id for device in devices]
        if len(set(ids)) != len(ids):
            raise PartitionSpecError("hardware device ids must be unique")
        cpus = sorted(device.id for device in devices if device.type == "cpu")
        if not cpus:
            raise PartitionSpecError("hardware requires at least one CPU device")
        links = _links(payload["communication"], set(ids))
        return cls(
            tuple(sorted(devices, key=lambda device: device.id)),
            links,
            cpus[0],
        )

    def connected(self, left: str, right: str) -> bool:
        return left == right or tuple(sorted((left, right))) in self.links


def _devices(payload: Any, block: str, legacy_type: str) -> tuple[Device, ...]:
    if not isinstance(payload, dict):
        raise PartitionSpecError(f"hardware.{block} must be an object")
    items = payload.get("devices")
    if not isinstance(items, list):
        raise PartitionSpecError(f"hardware.{block}.devices must be a list")
    devices = []
    for index, item in enumerate(items):
        label = f"hardware.{block}.devices[{index}]"
        if not isinstance(item, dict):
            raise PartitionSpecError(f"{label} must be an object")
        device_id = item.get("id")
        if not isinstance(device_id, str) or not device_id.strip():
            raise PartitionSpecError(f"{label}.id must be a non-empty string")
        if block == "xpu" and item.get("kind") not in _XPU_KINDS:
            raise PartitionSpecError(
                f"{label}.kind must be one of {sorted(_XPU_KINDS)}"
            )
        # Scope placement has one accelerator bucket; GPU and NPU both map to "gpu".
        devices.append(Device(device_id, legacy_type))
    return tuple(devices)


def _links(
    payload: Any, device_ids: set[str]
) -> tuple[tuple[str, str], ...]:
    if not isinstance(payload, dict):
        raise PartitionSpecError("hardware.communication must be an object")
    items = payload.get("links")
    if not isinstance(items, list):
        raise PartitionSpecError("hardware.communication.links must be a list")
    links = set()
    link_ids = set()
    for index, item in enumerate(items):
        label = f"hardware.communication.links[{index}]"
        if not isinstance(item, dict):
            raise PartitionSpecError(f"{label} must be an object")
        link_id = item.get("id")
        if not isinstance(link_id, str) or not link_id.strip():
            raise PartitionSpecError(f"{label}.id must be a non-empty string")
        if link_id in link_ids:
            raise PartitionSpecError(f"hardware link ids must be unique: {link_id!r}")
        link_ids.add(link_id)
        endpoints = item.get("endpoint_device_ids")
        if not isinstance(endpoints, list) or len(endpoints) != 2:
            raise PartitionSpecError(
                f"{label}.endpoint_device_ids must contain exactly two ids"
            )
        first, second = endpoints
        if (
            not isinstance(first, str)
            or not isinstance(second, str)
            or first == second
        ):
            raise PartitionSpecError(
                f"{label}.endpoint_device_ids must name two distinct devices"
            )
        if first not in device_ids or second not in device_ids:
            raise PartitionSpecError(
                f"{label}.endpoint_device_ids references an unknown device"
            )
        if not isinstance(item.get("directed", False), bool):
            raise PartitionSpecError(f"{label}.directed must be a boolean")
        # Scope placement checks connectivity, not direction; normalize every link.
        links.add(tuple(sorted((first, second))))
    return tuple(sorted(links))
