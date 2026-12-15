"""Resolve explicit machine and device ownership from a v6 declaration."""

from __future__ import annotations

from typing import Any

from annc_partition.common.errors import PartitionResolveError, PartitionSpecError
from annc_partition.hardware import Hardware
from annc_partition.reader.graph import GraphView, control_flow_regions, scope_index
from annc_partition.spec.partition import validate_target_id


def resolve_device_placement(
    view: GraphView,
    spec: Any,
    hardware: Hardware | None,
    infrastructure: frozenset[str],
) -> tuple[
    dict[str, set[str]],
    tuple[tuple[str, str], ...],
    tuple[tuple[str, str], ...],
    tuple[str, ...],
]:
    """Return sides, target machines, node devices and sorted expansion notes."""
    target_ids = [target.id for target in spec.targets]
    if not target_ids:
        raise PartitionSpecError(
            "partition.targets must declare at least one target"
        )
    for target in spec.targets:
        validate_target_id(target.id, label="partition.targets[].id")
    if len(set(target_ids)) != len(target_ids):
        raise PartitionSpecError("partition.targets contains duplicate ids")
    if spec.host not in target_ids:
        raise PartitionSpecError(
            f"partition.host {spec.host!r} must name a declared target; "
            f"declared={sorted(target_ids)}"
        )
    if hardware is None:
        raise PartitionSpecError("placement resolution requires rich Hardware v1")

    infrastructure = frozenset(infrastructure)
    compute = frozenset(view.nodes) - infrastructure
    scopes = scope_index(view) if any(
        unit.kind == "scope" for target in spec.targets
        for group in target.devices for unit in group.units
    ) else {}
    regions = control_flow_regions(view)
    devices = {device.id: device for device in hardware.devices}
    machines = {machine.id for machine in hardware.machines}
    target_machines: dict[str, str] = {}
    node_owner: dict[str, tuple[str, str]] = {}
    sides = {target.id: set() for target in spec.targets}
    notes: list[str] = []
    for target in sorted(spec.targets, key=lambda item: item.id):
        if target.machine_id not in machines:
            raise PartitionSpecError(
                f"target {target.id!r} references unknown machine {target.machine_id!r}"
            )
        target_machines[target.id] = target.machine_id
        for group in target.devices:
            device = devices.get(group.device_id)
            if device is None:
                raise PartitionSpecError(
                    f"target {target.id!r} references unknown device {group.device_id!r}"
                )
            if device.machine_id != target.machine_id:
                raise PartitionSpecError(
                    f"device {device.id!r} does not belong to target machine {target.machine_id!r}"
                )
            selected: set[str] = set()
            for unit, members in expand_units(
                view, scopes, group.units, target.id, infrastructure
            ).items():
                compute_members = set(members) & compute
                if not compute_members:
                    raise PartitionResolveError(
                        f"target {target.id!r} device {device.id!r} unit "
                        f"{unit.kind} {unit.id!r} has no compute members"
                    )
                selected.update(compute_members)
            for region in regions:
                region_members = set(region) & compute
                if selected & region_members:
                    added = region_members - selected
                    if added:
                        notes.append(
                            f"control-flow unit {region[0]} extended to {target.id}/{device.id}"
                        )
                        selected.update(added)
            for name in sorted(selected):
                previous = node_owner.get(name)
                if previous is not None:
                    raise PartitionResolveError(
                        f"node {name!r} is claimed by overlapping device groups "
                        f"{previous[0]}/{previous[1]} and {target.id}/{device.id}"
                    )
                node_owner[name] = (target.id, device.id)
                sides[target.id].add(name)
    if len(set(target_machines.values())) != len(target_machines):
        raise PartitionSpecError("partition.targets requires one target per machine")
    if target_machines.get(spec.host) != hardware.host_machine_id:
        raise PartitionSpecError("partition.host target must be on the hardware entry machine")
    remaining = set(compute) - set(node_owner)
    if remaining:
        raise PartitionResolveError(
            f"{len(remaining)} compute node(s) are not covered by any target: {sorted(remaining)[:10]}"
        )
    if not sides.get(spec.host):
        raise PartitionResolveError(
            f"resolved host target {spec.host!r} is empty"
        )
    for target_id in sorted(sides):
        if not sides[target_id]:
            raise PartitionResolveError(
                f"resolved target {target_id!r} is empty"
            )
    return (
        sides,
        tuple(sorted(target_machines.items())),
        tuple(sorted((name, owner[1]) for name, owner in node_owner.items())),
        tuple(sorted(notes)),
    )


def expand_units(
    view: GraphView,
    scopes: dict,
    units: tuple[Any, ...],
    target_id: str,
    infrastructure: frozenset[str],
) -> dict[Any, frozenset[str]]:
    expanded: dict[Any, frozenset[str]] = {}
    for unit in units:
        if unit.kind == "node":
            if unit.id not in view.nodes:
                raise PartitionSpecError(
                    f"target {target_id!r} unit kind node references "
                    f"unknown node {unit.id!r}"
                )
            members = frozenset({unit.id})
        else:
            scope_members = scopes.get(unit.id)
            if not scope_members:
                raise PartitionSpecError(
                    f"target {target_id!r} unit kind scope references "
                    f"unknown or empty scope {unit.id!r}"
                )
            members = frozenset(scope_members)
        if not (members - infrastructure):
            raise PartitionResolveError(
                f"target {target_id!r} unit {unit.kind} {unit.id!r} has "
                "no compute members: every selected node is shared "
                "infrastructure"
            )
        expanded[unit] = members
    return expanded
