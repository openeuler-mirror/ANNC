"""Independent validation of v6 machine and device-group ownership."""

from __future__ import annotations

from annc_partition.reader.graph import control_flow_regions, scope_index


def check_device_placement(spec, view, infrastructure, hardware, entry):
    """Recompute Hardware references and node ownership from the v6 spec."""
    if hardware is None:
        entry("error", "hardware_required", "partition.targets",
              "placement validation requires the hardware configuration")
        return None

    machines = {machine.id for machine in hardware.machines}
    devices = {device.id: device for device in hardware.devices}
    target_machines = {}
    for target in spec.targets:
        target_machines[target.id] = target.machine_id
        if target.machine_id not in machines:
            entry("error", "unknown_machine", target.id,
                  f"target machine_id {target.machine_id!r} is absent from hardware")
        if target.id == spec.host and target.machine_id != hardware.host_machine_id:
            entry("error", "host_machine_mismatch", target.id,
                  "partition.host target must be on the hardware entry machine")
        group_ids = [group.device_id for group in target.devices]
        for device_id in group_ids:
            device = devices.get(device_id)
            if device is None:
                entry("error", "unknown_device", target.id,
                      f"device group references unknown device {device_id!r}")
            elif device.machine_id != target.machine_id:
                entry("error", "cross_machine_device", target.id,
                      f"device {device_id!r} belongs to a different machine")
        if len(group_ids) != len(set(group_ids)):
            entry("error", "duplicate_device_group", target.id,
                  "a device may occur in only one group for a target")

    if len(set(target_machines.values())) != len(target_machines):
        entry("error", "machine_target_conflict", "partition.targets",
              "partition.targets requires one target per machine")

    node_targets, node_devices = _resolve_device_groups(
        spec, view, infrastructure, entry
    )
    locations = {
        name: (devices[device_id].machine_id, device_id)
        for name, device_id in node_devices.items() if device_id in devices
    }
    return {"target_machines": target_machines, "node_targets": node_targets,
            "node_devices": node_devices,
            "node_locations": locations}


def _resolve_device_groups(spec, view, infrastructure, entry):
    """Expand each explicit device group and replay control-flow atomicity."""
    compute = set(view.nodes) - set(infrastructure)
    scopes = scope_index(view)
    regions = [set(region) & compute for region in control_flow_regions(view)]
    claims = {}

    for target in spec.targets:
        target_members = set()
        for group in target.devices:
            members = set()
            for unit in group.units:
                if unit.kind == "node":
                    selected = {unit.id} if unit.id in view.nodes else None
                    if selected is None:
                        entry("error", "unknown_unit_node", target.id,
                              f"unit references unknown node {unit.id!r}")
                        continue
                elif unit.kind == "scope":
                    selected = scopes.get(unit.id)
                    if not selected:
                        entry("error", "unknown_unit_scope", target.id,
                              f"unit references unknown or empty scope {unit.id!r}")
                        continue
                else:
                    entry("error", "unknown_unit_kind", target.id,
                          f"unsupported unit kind {unit.kind!r}")
                    continue
                selected_compute = set(selected) & compute
                if not selected_compute:
                    entry("error", "unit_without_compute", target.id,
                          f"unit {unit.kind} {unit.id!r} has no compute members")
                members.update(selected_compute)

            for region in regions:
                if members & region:
                    members.update(region)
            target_members.update(members)
            for name in members:
                claims.setdefault(name, []).append((target.id, group.device_id))

        if not target_members:
            entry("error", "target_empty", target.id,
                  "target has no effective compute members")

    node_targets, node_devices = {}, {}
    for name in sorted(compute):
        owners = claims.get(name, ())
        if not owners:
            entry("error", "node_target_uncovered", name,
                  "compute node has no explicit device-group owner")
        elif len(owners) > 1:
            entry("error", "device_group_conflict", name,
                  f"node is claimed by overlapping device groups: {list(owners)}")
        else:
            node_targets[name], node_devices[name] = owners[0]
    return node_targets, node_devices


def check_placement(candidate, view, infrastructure, hardware, entry):
    """Compare candidate ownership with independently replayed placement."""
    placement = check_device_placement(
        candidate.spec, view, infrastructure, hardware, entry
    )
    if placement is None:
        return None
    claimed_targets = {
        name: side.id for side in candidate.sides for name in side.nodes
        if name in view.nodes
    }
    if placement["node_targets"] != claimed_targets:
        entry("error", "node_target_mismatch", "partition.targets",
              "candidate node-to-target assignments differ from device-group resolution")
    if tuple(sorted(placement["target_machines"].items())) != tuple(candidate.target_machines):
        entry("error", "target_machine_mismatch", "partition.targets",
              "candidate target-to-machine assignments differ from the v6 spec")
    if tuple(sorted(placement["node_devices"].items())) != tuple(candidate.node_devices):
        entry("error", "node_device_mismatch", "partition.targets",
              "candidate node-to-device assignments differ from device-group resolution")
    return {"target_machines": placement["target_machines"],
            "node_devices": placement["node_devices"],
            "node_locations": placement["node_locations"]}
