"""Project complete fine-unit placement into current v6 machine/device targets."""
from annc_partition.common.config import default_init_collections
from annc_partition.reader.graph import scope_index
from annc_partition.spec import DeviceGroupSpec, PartitionSpec, PartitionUnitSpec, TargetSpec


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
