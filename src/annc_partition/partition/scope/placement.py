"""Stable greedy placement, then direct-adjacent acyclic contraction."""
from __future__ import annotations

import heapq
from dataclasses import dataclass

from annc_partition.common.errors import PartitionSpecError
from annc_partition.hardware import Hardware
from .analysis import ScopeAnalysis


class _Groups:
    def __init__(self, keys):
        self.parent = {k: k for k in keys}

    def find(self, k):
        while self.parent[k] != k:
            self.parent[k] = self.parent[self.parent[k]]
            k = self.parent[k]
        return k

    def join(self, keys):
        roots = sorted({self.find(k) for k in keys})
        for root in roots[1:]:
            self.parent[root] = roots[0]


def _order(groups, edges):
    incoming = {k: set() for k in groups}
    outgoing = {k: set() for k in groups}
    for a, b in edges:
        if a != b:
            incoming[b].add(a)
            outgoing[a].add(b)
    queue = [k for k in groups if not incoming[k]]
    heapq.heapify(queue)
    result = []
    while queue:
        key = heapq.heappop(queue)
        result.append(key)
        for target in sorted(outgoing[key]):
            incoming[target].discard(key)
            if not incoming[target]:
                heapq.heappush(queue, target)
    if len(result) != len(groups):
        blocked = sorted(k for k in groups if incoming[k])
        raise PartitionSpecError(f"quotient_cycle at {blocked[:10]}: current whole-scope candidate is cyclic")
    return result


@dataclass(frozen=True)
class PlannedPartition:
    id: str
    device_id: str
    source_unit_ids: tuple[str, ...]
    members: tuple[str, ...]


@dataclass(frozen=True)
class PlacementPlan:
    partitions: tuple[PlannedPartition, ...]
    host: str


def place_scopes(analysis: ScopeAnalysis, hardware: Hardware) -> PlacementPlan:
    if any(device.type not in {"cpu", "gpu"} for device in hardware.devices):
        raise PartitionSpecError("unsupported_topology: Scope supports only CPU and GPU devices")
    if not any(d.type == "gpu" for d in hardware.devices):
        raise PartitionSpecError("cannot_split: CPU-only hardware; at least two deployment units required")
    units = {u.key: u for u in analysis.units}
    for key, unit in sorted(units.items()):
        if unit.preference not in {"cpu", "gpu"}:
            raise PartitionSpecError(f"unresolved affinity for {key}")
    node_owner = {n: u.key for u in units.values() for n in u.members}
    unit_edges = {(node_owner[e.source], node_owner[e.target]) for e in analysis.dependencies
                  if e.source in node_owner and e.target in node_owner and node_owner[e.source] != node_owner[e.target]}
    partition_groups, device_groups = _Groups(units), _Groups(units)
    host_units = set()
    for c in analysis.constraints:
        if c.kind not in {"same_partition", "same_device", "host_required"} or any(k not in units for k in c.units):
            raise PartitionSpecError(f"placement: unsupported constraint {c.kind}: {c.reason}")
        if c.kind in {"same_partition", "host_required"}:
            partition_groups.join(c.units)
        device_groups.join(c.units)
        if c.kind == "host_required":
            host_units.update(c.units)
    # All logical-host requirements mean the same target, not just one CPU.
    partition_groups.join(host_units)
    device_groups.join(host_units)
    grouped = {}
    for key in sorted(units):
        grouped.setdefault(partition_groups.find(key), set()).add(key)
    owner = {k: g for g, keys in grouped.items() for k in keys}
    edges = {(owner[a], owner[b]) for a, b in unit_edges if owner[a] != owner[b]}
    order = _order(grouped, edges)
    # Stable member preference follows unit dependency order within hard groups.
    # Atomic internal loops are legal; their tied order falls back to unit id.
    try:
        unit_order = _order(units, unit_edges)
    except PartitionSpecError:
        unit_order = sorted(units)
    rank = {k: i for i, k in enumerate(unit_order)}
    device_members = {}
    for key in units:
        device_members.setdefault(device_groups.find(key), set()).add(key)
    bindings, assigned = {}, {}
    for group in order:
        keys = grouped[group]
        dgroup = device_groups.find(min(keys))
        all_keys = device_members[dgroup]
        first = min(all_keys, key=lambda k: (rank[k], k))
        preference = units[first].preference
        host_required = bool(all_keys & host_units)
        candidates = sorted(hardware.devices, key=lambda d: (d.type != preference, d.id))
        legal = []
        for device in candidates:
            if host_required and device.id != hardware.host:
                continue
            if dgroup in bindings and device.id != bindings[dgroup]:
                continue
            compatible = True
            # Check every already assigned dependency of the full same-device
            # component, including future partitions bound by this decision.
            for a, b in unit_edges:
                if a in all_keys and b in assigned and not hardware.connected(device.id, assigned[b]):
                    compatible = False
                if b in all_keys and a in assigned and not hardware.connected(assigned[a], device.id):
                    compatible = False
            if compatible:
                legal.append(device)
        if not legal:
            blocked = sorted((a, b) for a, b in unit_edges if a in all_keys or b in all_keys)
            raise PartitionSpecError(f"no_compatible_candidate for {sorted(all_keys)}; direct links/constraints block {blocked[:10]}; greedy strategy found no candidate, global infeasibility unproven")
        chosen = legal[0]
        bindings[dgroup] = chosen.id
        for key in sorted(keys):
            assigned[key] = chosen.id
    for a, b in unit_edges:
        if not hardware.connected(assigned[a], assigned[b]):
            raise PartitionSpecError(f"no_compatible_candidate: missing direct link {a} -> {b}")

    # For a DAG, contracting adjacent a->b is acyclic exactly when there
    # is no alternative a->...->b path. Update adjacency after every merge;
    # this avoids rebuilding the full quotient for each rejected pair.
    adjacency = {g: set() for g in grouped}
    for a, b in edges:
        adjacency[a].add(b)
    while True:
        merged = False
        candidates = sorted({tuple(sorted((a, b))) for a in adjacency for b in adjacency[a]})
        for left, right in candidates:
            if assigned[min(grouped[left])] != assigned[min(grouped[right])]:
                continue
            source, target = (left, right) if right in adjacency[left] else (right, left)
            stack, seen = list(adjacency[source] - {target}), set()
            while stack:
                key = stack.pop()
                if key == target:
                    break
                if key not in seen:
                    seen.add(key)
                    stack.extend(adjacency[key] - seen)
            else:
                grouped[left].update(grouped.pop(right))
                adjacency[left].update(adjacency.pop(right))
                adjacency[left].discard(left)
                adjacency[left].discard(right)
                for outgoing in adjacency.values():
                    if right in outgoing:
                        outgoing.remove(right)
                        outgoing.add(left)
                merged = True
                break
        if not merged:
            break
    if len(grouped) < 2:
        raise PartitionSpecError("no_split_candidate: fewer than two deployment units after legal merging")
    owner = {k: g for g, keys in grouped.items() for k in keys}
    edges = {(owner[a], owner[b]) for a, b in unit_edges if owner[a] != owner[b]}
    partitions = tuple(PlannedPartition(f"part_{i:03d}", assigned[min(grouped[g])], tuple(sorted(grouped[g])),
                       tuple(sorted(n for k in grouped[g] for n in units[k].members)))
                       for i, g in enumerate(_order(grouped, edges)))
    hosts = [p for p in partitions if p.device_id == hardware.host and host_units <= set(p.source_unit_ids)]
    if not hosts:
        raise PartitionSpecError("host has no compatible non-empty partition; placement is unchanged")
    return PlacementPlan(partitions, hosts[0].id)
