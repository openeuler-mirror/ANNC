"""Injected simulated devices and undirected direct connections; no discovery."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from annc_partition.common.errors import PartitionSpecError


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
    devices: tuple[Device, ...]
    links: tuple[tuple[str, str], ...]
    host: str

    @classmethod
    def load(cls, path: str | Path) -> Hardware:
        return cls.from_payload(read_json(path))

    @classmethod
    def from_payload(cls, payload: Any) -> Hardware:
        if not isinstance(payload, dict) or set(payload) != {"devices", "links", "host"}:
            raise PartitionSpecError("hardware requires only devices, links and host")
        items, links, host = payload["devices"], payload["links"], payload["host"]
        if not isinstance(items, list) or not items:
            raise PartitionSpecError("hardware.devices must be a non-empty list")
        devices = {}
        for item in items:
            if not isinstance(item, dict) or set(item) != {"id", "type"}:
                raise PartitionSpecError("hardware device requires only id and type")
            name, kind = item["id"], item["type"]
            if not isinstance(name, str) or not name.strip() or name in devices:
                raise PartitionSpecError("hardware device id must be non-empty and unique")
            if not isinstance(kind, str) or kind not in {"cpu", "gpu"}:
                raise PartitionSpecError(f"hardware device {name!r}: unsupported type {kind!r}")
            devices[name] = Device(name, kind)
        if not isinstance(host, str) or host not in devices or devices[host].type != "cpu":
            raise PartitionSpecError("hardware.host must name an existing CPU device")
        if not isinstance(links, list):
            raise PartitionSpecError("hardware.links must be a list of endpoint pairs")
        normalized = set()
        for link in links:
            if (not isinstance(link, list) or len(link) != 2
                    or any(not isinstance(n, str) or n not in devices for n in link)
                    or link[0] == link[1]):
                raise PartitionSpecError(f"hardware link has invalid endpoints: {link!r}")
            normalized.add(tuple(sorted(link)))
        return cls(tuple(devices[n] for n in sorted(devices)), tuple(sorted(normalized)), host)

    def connected(self, left: str, right: str) -> bool:
        return left == right or tuple(sorted((left, right))) in self.links
