"""Framework hardware facts in the existing cpu/xpu/communication schema.

The rich input is the sole serialized source. Query records preserve physical
membership and real kinds; algorithm-specific projections belong to consumers.
Loading facts never discovers or activates a deployment device.
"""
from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from annc_partition.common.errors import PartitionSpecError

_MEMORY_UNITS = {'byte', 'GiB', 'MiB', 'GB', 'MB'}


def read_json(path: str | Path) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        raise PartitionSpecError(f'{path}: cannot read JSON ({exc})') from exc


def _facts_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(',', ':'), ensure_ascii=False)


@dataclass(frozen=True)
class Device:
    """Read-only query of one rich device, retaining its unprojected facts."""

    id: str
    type: str
    machine_id: str
    facts_json: str
    value_source: str | None = None

    @property
    def facts(self) -> dict[str, Any]:
        return json.loads(self.facts_json)


@dataclass(frozen=True)
class Machine:
    """A declared physical_node or an explicit physical_node_id grouping."""

    id: str
    device_ids: tuple[str, ...]


@dataclass(frozen=True)
class Link:
    """A route derived from endpoint_device_ids and the rich directed flag."""

    id: str
    source: str
    target: str
    directed: bool


@dataclass(frozen=True)
class Hardware:
    """The framework rich v1 hardware facts and their query indexes."""

    _payload_json: str
    devices: tuple[Device, ...]
    links: tuple[Link, ...]
    host: str
    machines: tuple[Machine, ...]

    @property
    def cpu(self) -> dict[str, Any]:
        return self.to_json_dict()['cpu']

    @property
    def xpu(self) -> dict[str, Any]:
        return self.to_json_dict()['xpu']

    @property
    def communication(self) -> dict[str, Any]:
        return self.to_json_dict()['communication']

    @property
    def host_machine_id(self) -> str:
        return next(device.machine_id for device in self.devices if device.id == self.host)

    @classmethod
    def cpu_only(cls) -> Hardware:
        """Diagnostic facts with no invented physical machine or accelerator."""
        return cls.from_payload({'schema_version': 1, 'cpu': {'devices': [{'id': 'cpu0'}]},
                                 'xpu': {'devices': []}, 'communication': {'links': []}})

    @classmethod
    def load(cls, path: str | Path) -> Hardware:
        return cls.from_payload(read_json(path))

    @classmethod
    def from_payload(cls, payload: Any) -> Hardware:
        """Validate rich facts without replacing their schema, units or fields."""
        if not isinstance(payload, dict):
            raise PartitionSpecError('hardware spec must be a JSON object using cpu/xpu/communication')
        allowed = {'schema_version', 'host_device_id', 'cpu', 'xpu', 'communication'}
        if (
            type(payload.get('schema_version')) is not int
            or payload['schema_version'] != 1
            or set(payload) - allowed
        ):
            raise PartitionSpecError('hardware requires schema_version 1 and cpu/xpu/communication')
        missing = sorted({'cpu', 'xpu', 'communication'} - set(payload))
        if missing:
            raise PartitionSpecError(f'hardware cpu/xpu/communication is missing fields {missing}')
        communication = payload['communication']
        if not isinstance(communication, dict) or not isinstance(communication.get('links'), list):
            raise PartitionSpecError('hardware.communication.links must be a list')
        value_source = communication.get('value_source')
        if value_source is not None and (not isinstance(value_source, str)
                                         or value_source not in {'measured', 'estimated'}):
            raise PartitionSpecError('hardware.communication.value_source is unsupported')
        node_ids = _physical_nodes(communication.get('physical_nodes'))
        devices = _devices(payload['cpu'], 'cpu', node_ids) + _devices(payload['xpu'], 'xpu', node_ids)
        by_id = {device.id: device for device in devices}
        if len(by_id) != len(devices):
            raise PartitionSpecError('duplicate hardware device id')
        cpus = sorted(device.id for device in devices if device.type == 'cpu')
        if not cpus:
            raise PartitionSpecError('hardware requires at least one CPU device')
        host = payload.get('host_device_id')
        if host is None:
            if len(cpus) != 1:
                raise PartitionSpecError('hardware.host_device_id is required when multiple CPU devices exist')
            host = cpus[0]
        if not isinstance(host, str) or host not in by_id or by_id[host].type != 'cpu':
            raise PartitionSpecError('hardware.host_device_id must name an existing CPU device')
        machines = node_ids if node_ids is not None else {d.machine_id for d in devices if d.machine_id}
        return cls(_facts_json(payload), tuple(sorted(devices, key=lambda d: d.id)),
                   _links(communication['links'], set(by_id)), host,
                   tuple(Machine(machine, tuple(sorted(d.id for d in devices if d.machine_id == machine)))
                         for machine in sorted(machines)))

    def to_json_dict(self) -> dict[str, Any]:
        """Return a copy of rich facts, including all fields not used by Scope."""
        return json.loads(self._payload_json)

    def connected(self, left: str, right: str) -> bool:
        return left == right or any(
            link.source == left and link.target == right
            or not link.directed and link.source == right and link.target == left
            for link in self.links)

    def route(self, source: str, target: str) -> tuple[str, ...] | None:
        known = {device.id for device in self.devices}
        if source not in known or target not in known:
            return None
        queue, seen = deque([(source,)]), {source}
        while queue:
            path = queue.popleft()
            if path[-1] == target:
                return path
            adjacent = []
            for link in self.links:
                if link.source == path[-1]:
                    adjacent.append(link.target)
                if not link.directed and link.target == path[-1]:
                    adjacent.append(link.source)
            for next_id in sorted(adjacent):
                if next_id not in seen:
                    seen.add(next_id)
                    queue.append((*path, next_id))
        return None


def _identifier(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise PartitionSpecError(f'hardware {label} must be a non-empty string')
    return value


def _physical_nodes(raw: Any) -> set[str] | None:
    if raw is None:
        return None
    if not isinstance(raw, list) or not raw:
        raise PartitionSpecError('hardware.communication.physical_nodes must be a non-empty list')
    nodes = set()
    for item in raw:
        if not isinstance(item, dict):
            raise PartitionSpecError('hardware physical node must be an object')
        name = _identifier(item.get('id'), 'physical node id')
        if name in nodes:
            raise PartitionSpecError(f'duplicate physical node id {name!r}')
        nodes.add(name)
    return nodes


def _devices(raw: Any, block: str, node_ids: set[str] | None) -> tuple[Device, ...]:
    if not isinstance(raw, dict) or not isinstance(raw.get('devices'), list):
        raise PartitionSpecError(f'hardware.{block}.devices must be a list')
    value_source = raw.get('value_source')
    if value_source is not None and (not isinstance(value_source, str)
                                     or value_source not in {'measured', 'estimated'}):
        raise PartitionSpecError(f'hardware.{block}.value_source is unsupported')
    devices = []
    for index, item in enumerate(raw['devices']):
        label = f'hardware.{block}.devices[{index}]'
        if not isinstance(item, dict):
            raise PartitionSpecError(f'{label} must be an object')
        name = _identifier(item.get('id'), f'{label}.id')
        kind = 'cpu' if block == 'cpu' else item.get('kind')
        if not isinstance(kind, str) or kind not in {'cpu', 'gpu', 'npu', 'tpu'} or block == 'xpu' and kind == 'cpu':
            raise PartitionSpecError(f'{label}.kind is unsupported')
        machine = item.get('physical_node_id', '')
        if (not isinstance(machine, str) or 'physical_node_id' in item and not machine.strip()
                or node_ids is not None and machine not in node_ids):
            raise PartitionSpecError(f'device {name!r} references missing or unknown physical_node_id')
        _validate_memory(item.get('memory'), label)
        devices.append(Device(name, kind, machine, _facts_json(item), value_source))
    return tuple(devices)


def _validate_memory(raw: Any, label: str) -> None:
    if raw is None:
        return
    if not isinstance(raw, dict):
        raise PartitionSpecError(f'{label}.memory must be an object')
    for key in ('available', 'capacity'):
        fact = raw.get(key)
        if fact is None:
            continue
        where = f'{label}.memory.{key}'
        if not isinstance(fact, dict) or set(fact) != {'value', 'unit', 'mode', 'on_unknown'}:
            raise PartitionSpecError(f'{where} requires value, unit, mode and on_unknown')
        mode, policy = fact['mode'], fact['on_unknown']
        if not isinstance(mode, str) or mode not in {'hard', 'objective'}:
            raise PartitionSpecError(f'{where}.mode is invalid')
        if not isinstance(policy, str) or policy not in {'reject', 'exclude_objective', 'allow'}:
            raise PartitionSpecError(f'{where}.on_unknown is invalid')
        value, unit = fact['value'], fact['unit']
        if not isinstance(unit, str) or unit not in _MEMORY_UNITS:
            raise PartitionSpecError(f'{where}.unit is unsupported')
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                  or not math.isfinite(value) or value < 0):
            raise PartitionSpecError(f'{where}.value is invalid')
        if mode == 'hard' and value is None and policy == 'reject':
            raise PartitionSpecError(f'{where} is unknown under on_unknown=reject')


def _links(raw: list[Any], device_ids: set[str]) -> tuple[Link, ...]:
    links, ids, paths = [], set(), set()
    for index, item in enumerate(raw):
        label = f'hardware.communication.links[{index}]'
        if not isinstance(item, dict):
            raise PartitionSpecError(f'{label} must be an object')
        name = _identifier(item.get('id'), f'{label}.id')
        endpoints = item.get('endpoint_device_ids')
        if not isinstance(endpoints, list) or len(endpoints) != 2:
            raise PartitionSpecError(f'{label}.endpoint_device_ids must contain two device ids')
        source, target = endpoints
        directed = item.get('directed', False)
        if not isinstance(directed, bool):
            raise PartitionSpecError(f'{label}.directed must be a boolean')
        if (not isinstance(source, str) or not isinstance(target, str) or source == target
                or source not in device_ids or target not in device_ids):
            raise PartitionSpecError(f'{label}.endpoint_device_ids references invalid devices')
        path = (source, target) if directed else tuple(sorted((source, target)))
        if name in ids or path in paths:
            raise PartitionSpecError(f'duplicate hardware link id or path at {label}')
        ids.add(name)
        paths.add(path)
        links.append(Link(name, source, target, directed))
    return tuple(sorted(links, key=lambda link: link.id))
