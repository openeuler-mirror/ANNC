"""Adapt the whole-unit plan to schema v5; downstream validation stays independent."""
from __future__ import annotations

from annc_partition.common.config import default_init_collections
from annc_partition.common.errors import PartitionSpecError
from annc_partition.hardware import Hardware
from annc_partition.spec import PartitionSpec, PartitionUnitSpec, TargetSpec
from .affinity import OpAffinity
from .analysis import analyze_scopes
from .placement import PlannedPartition, place_scopes


def _deployment_partitions(placement, host_device: str) -> tuple[PlannedPartition, ...]:
    device_ids = tuple(dict.fromkeys(p.device_id for p in placement.partitions))
    partitions = []
    for device_id in device_ids:
        group = tuple(p for p in placement.partitions if p.device_id == device_id)
        partitions.append(PlannedPartition(
            placement.host if device_id == host_device else group[0].id,
            device_id,
            tuple(sorted(key for p in group for key in p.source_unit_ids)),
            tuple(sorted(name for p in group for name in p.members)),
        ))
    return tuple(partitions)


def generate_scope_spec(model, hardware: Hardware, policy: OpAffinity | None = None) -> PartitionSpec:
    if any(device.type not in {"cpu", "gpu"} for device in hardware.devices):
        raise PartitionSpecError("unsupported_topology: Scope supports only CPU and GPU devices")
    # CPU-only is an explicit supported diagnostic, including unanchored graphs.
    if not any(device.type == "gpu" for device in hardware.devices):
        raise PartitionSpecError("cannot_split: CPU-only hardware; at least two deployment units required")
    policy = policy or OpAffinity.load()
    analysis = analyze_scopes(model, policy)
    placement = place_scopes(analysis, hardware)
    partitions = _deployment_partitions(placement, hardware.host)
    units = {unit.key: unit for unit in analysis.units}
    targets = tuple(TargetSpec(p.id, tuple(sorted(
        (PartitionUnitSpec(units[key].kind, units[key].id) for key in p.source_unit_ids),
        key=lambda unit: unit.key()))) for p in partitions)
    device_types = {device.id: device.type for device in hardware.devices}
    metadata = {"hardware_source": "framework_hardware",
                "target_devices": {p.id: {"id": p.device_id, "type": device_types[p.device_id]}
                                   for p in partitions},
                "deployable": False, "kernel_support": "unknown", "communication": "annc_remote_call"}
    spec = PartitionSpec(model.sha256, targets, placement.host, unassigned="reject",
                         tags=tuple(sorted(model.tags)), infrastructure_init_collections=default_init_collections(),
                         origin=tuple(sorted({"kind": "heuristic", "id": "scope", "planning": metadata}.items())))
    # The existing resolver owns selectors, shared closure and atomic expansion.
    # Refuse any surprising expansion instead of silently changing the plan.
    from annc_partition.partition import PartitionSpecResolver
    candidate = PartitionSpecResolver(model).resolve(spec)
    expected = {p.id: p.members for p in partitions}
    if any(side.nodes != expected[side.id] for side in candidate.sides) or tuple(candidate.shared_infrastructure_nodes) != analysis.shared:
        raise PartitionSpecError("scope adaptation: resolver ownership differs from the whole-unit placement")
    return spec
