"""Project the existing greedy Scope plan into framework machine/device targets."""
from __future__ import annotations

from annc_partition.common.config import default_init_collections
from annc_partition.common.errors import PartitionSpecError
from annc_partition.hardware import Hardware
from annc_partition.reader.graph import GraphView, scope_index
from annc_partition.spec import DeviceGroupSpec, PartitionSpec, PartitionUnitSpec, TargetSpec
from .affinity import OpAffinity
from .analysis import analyze_scopes
from .placement import place_scopes


def generate_scope_spec(
    model,
    hardware: Hardware,
    policy: OpAffinity | None = None,
    *,
    custom_ops=None,
) -> PartitionSpec:
    """Keep the existing algorithm; adapt only its hardware and spec boundary."""
    if not isinstance(hardware, Hardware):
        raise PartitionSpecError('Scope requires framework Hardware')
    if any(not device.machine_id for device in hardware.devices):
        raise PartitionSpecError('unsupported_topology: Scope requires physical_node_id for every device')
    if {device.type for device in hardware.devices} != {'cpu', 'gpu'}:
        raise PartitionSpecError('unsupported_topology: existing Scope requires CPU and GPU devices')
    analysis = analyze_scopes(
        model, policy or OpAffinity.load(), custom_ops=custom_ops
    )
    placement = place_scopes(analysis, hardware)
    devices = {device.id: device for device in hardware.devices}
    grouped = {}
    node_devices = {}
    for partition in placement.partitions:
        device_id = partition.device_id
        grouped.setdefault(devices[device_id].machine_id, {}).setdefault(device_id, set()).update(partition.members)
        node_devices.update((name, device_id) for name in partition.members)
    scopes = scope_index(
        GraphView.from_graph_def(
            model.graph_def, label=model.path, custom_ops=custom_ops
        )
    )
    shared = set(analysis.shared)
    targets, expected = [], {}
    host = None
    for index, (machine_id, device_members) in enumerate(sorted(grouped.items())):
        target_id = f'part_{index:03d}'
        if machine_id == hardware.host_machine_id:
            host = target_id
        device_groups = []
        for device_id, members in sorted(device_members.items()):
            selections, covered = [], set()
            for path, descendants in sorted(scopes.items(), key=lambda item: (item[0].count('/'), item[0])):
                compute = set(descendants) - shared
                if compute and compute <= members and not compute <= covered:
                    selections.append(PartitionUnitSpec('scope', path))
                    covered.update(compute)
            selections.extend(PartitionUnitSpec('node', name) for name in sorted(members - covered))
            device_groups.append(DeviceGroupSpec(device_id, tuple(sorted(selections, key=lambda unit: (unit.kind, unit.id)))))
        targets.append(TargetSpec(target_id, machine_id, tuple(device_groups)))
        expected[target_id] = set().union(*device_members.values())
    if host is None:
        raise PartitionSpecError('scope adaptation: host machine has no compute members')
    metadata = {'hardware_source': 'framework_hardware', 'deployable': False,
                'kernel_support': 'unknown', 'communication': 'annc_remote_call'}
    spec = PartitionSpec(model.sha256, tuple(targets), host, tags=tuple(sorted(model.tags)),
                         infrastructure_init_collections=default_init_collections(),
                         origin=tuple(sorted({'kind': 'heuristic', 'id': 'scope', 'planning': metadata}.items())))
    from annc_partition.partition import PartitionSpecResolver
    candidate = PartitionSpecResolver(
        model, hardware, custom_ops=custom_ops
    ).resolve(spec)
    if ({side.id: set(side.nodes) for side in candidate.sides} != expected
            or dict(candidate.node_devices) != node_devices
            or tuple(candidate.shared_infrastructure_nodes) != analysis.shared):
        raise PartitionSpecError('scope adaptation: resolver ownership differs from the whole-unit placement')
    return spec


def _to_partition_spec(model, view, analysis, placement):
    """Compress only scopes whose complete compute set belongs to one device."""
    scopes = scope_index(view)
    shared = set(analysis.shared)
    targets = []
    for partition in placement.partitions:
        grouped = {}
        for name, device_id in partition.node_devices:
            grouped.setdefault(device_id, set()).add(name)
        device_groups = []
        for device_id, members in sorted(grouped.items()):
            selections, covered = [], set()
            for path, descendants in sorted(scopes.items(),
                                            key=lambda item: (item[0].count('/'), item[0])):
                compute = set(descendants) - shared
                if compute and compute <= members and not compute <= covered:
                    selections.append(PartitionUnitSpec('scope', path))
                    covered.update(compute)
            selections.extend(PartitionUnitSpec('node', name) for name in sorted(members - covered))
            device_groups.append(DeviceGroupSpec(device_id, tuple(sorted(
                selections, key=lambda unit: (unit.kind, unit.id)))))
        targets.append(TargetSpec(partition.id, machine_id=partition.machine_id,
                                  devices=tuple(device_groups)))
    metadata = {'hardware_source': 'framework_hardware', 'deployable': False,
                'kernel_support': 'unknown', 'communication': 'not implemented'}
    return PartitionSpec(model.sha256, tuple(targets), placement.host,
                         tags=tuple(sorted(model.tags)),
                         infrastructure_init_collections=default_init_collections(),
                         origin=tuple(sorted({'kind': 'heuristic', 'id': 'scope',
                                              'planning': metadata}.items())))
