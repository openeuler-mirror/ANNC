"""Select the planning graph and preserve the complete branch output interface."""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from annc_partition.common.errors import PartitionResolveError
from annc_partition.partition.prune import (
    _filter_collections, _pruned_graph_def, _variable_metadata_roots,
)
from annc_partition.reader.graph import (
    GraphView, colocation_groups, producer_map, shared_infrastructure_nodes, tensor_live_nodes,
)
from annc_partition.reader.interface import interface_from_fetches
from annc_partition.reader.reader import SavedModelFile
from annc_partition.reader.tensors import tensor_node
from annc_partition.spec import (
    DeviceGroupSpec, ExplicitInterfaceSpec, PartitionSpec, PartitionUnitSpec, TargetSpec,
)

if TYPE_CHECKING:
    from annc_partition.partition.partition import CutCandidate, PartitionSpecResolver

logger = logging.getLogger(__name__)

_FINERANK_ROOT = "model_2/main_2/finerank_out"


def _branch_nodes(
    active: SavedModelFile, view: GraphView, spec: PartitionSpec | None,
) -> frozenset[str]:
    """Follow the fixed finerank output, plus required resources and placement anchors."""
    live = tensor_live_nodes(view, (_FINERANK_ROOT,))
    infrastructure = shared_infrastructure_nodes(
        view, active.meta_graph, spec.init_collections() if spec is not None else None,
        live_nodes=live,
    )
    retain = set(live | infrastructure)
    retain.update(_variable_metadata_roots(active.meta_graph, view.nodes))
    producers = producer_map(view)
    for anchor, members in colocation_groups(active.graph_def):
        if anchor in view.nodes:
            for member in members:
                producers.setdefault(member, set()).add(anchor)
    pending = list(retain)
    while pending:
        for source in producers.get(pending.pop(), ()):
            if source not in retain:
                retain.add(source)
                pending.append(source)
    return frozenset(retain)


def _retain_planning_signature(meta: Any, retain: frozenset[str]) -> None:
    """Keep usable metadata on the private copy after node selection is complete."""
    signatures = meta.signature_def
    matches = [
        name for name, sig in signatures.items()
        if any(info.name.removesuffix(":0") == _FINERANK_ROOT for info in sig.outputs.values())
    ]
    if "serving_default" in matches:
        matches = ["serving_default"]
    if len(matches) != 1:
        signatures.clear()
        return
    selected, = matches
    for name in list(signatures):
        if name != selected:
            del signatures[name]
    signature = signatures[selected]
    for key in list(signature.outputs):
        if signature.outputs[key].name.removesuffix(":0") != _FINERANK_ROOT:
            del signature.outputs[key]
    for key in list(signature.inputs):
        if tensor_node(signature.inputs[key].name) not in retain:
            del signature.inputs[key]
            if key in signature.defaults:
                del signature.defaults[key]


def extract_finerank(
    active: SavedModelFile, spec: PartitionSpec | None = None, *,
    interface: ExplicitInterfaceSpec | None = None, custom_ops: Any = None,
) -> PlanningGraphs:
    """Select a private planning copy after the caller has finished global pruning."""
    if active.meta_graph.HasField("object_graph_def") or not any(
        node.name == _FINERANK_ROOT for node in active.graph_def.node
    ):
        return PlanningGraphs.unfiltered(active, interface)

    view = GraphView.from_graph_def(active.graph_def, label=active.path, custom_ops=custom_ops)
    retain = _branch_nodes(active, view, spec)
    excluded = frozenset(view.nodes) - retain
    saved = active.copy_saved_model()
    meta = saved.meta_graphs[active.meta_graph_index]
    if excluded:
        meta.graph_def.CopyFrom(_pruned_graph_def(meta.graph_def, retain))
        _filter_collections(meta, retain)
    _retain_planning_signature(meta, retain)
    snapshot = replace(
        active, graph_def=meta.graph_def, meta_graph=meta,
        signature_count=len(meta.signature_def), _data=saved.SerializeToString(deterministic=True),
    )
    planning_interface = None
    if not meta.signature_def:
        planning_interface = interface_from_fetches(
            snapshot, (f"finerank={_FINERANK_ROOT}:0",), custom_ops=custom_ops,
        )
    logger.warning(
        "finerank filter selected %d of %d active nodes for planning, output=%s. "
        "Use --skip-finerank-filter to plan on all active nodes.",
        len(retain), len(view.nodes), _FINERANK_ROOT,
    )
    return PlanningGraphs(active, snapshot, interface, planning_interface, excluded)


@dataclass(frozen=True)
class PlanningGraphs:
    """Keep the heuristic's input and temporary interface separate from the active graph."""

    active: SavedModelFile
    snapshot: SavedModelFile
    public_interface: ExplicitInterfaceSpec | None
    planning_interface: ExplicitInterfaceSpec | None
    excluded: frozenset[str] = frozenset()

    @classmethod
    def unfiltered(
        cls, active: SavedModelFile, interface: ExplicitInterfaceSpec | None = None,
    ) -> PlanningGraphs:
        return cls(active, active, interface, interface)

    def restore_interface(self, spec: PartitionSpec) -> PartitionSpec:
        """Prevent a temporary planning interface from replacing the public outputs."""
        if self.public_interface is not None:
            return replace(spec, interface=self.public_interface)
        if self.planning_interface is not None and spec.interface == self.planning_interface:
            return replace(spec, interface=None)
        return spec

    def resolve(
        self, resolver: PartitionSpecResolver, spec: PartitionSpec, *, custom_ops: Any,
    ) -> CutCandidate:
        """Expand branch scopes before assigning other active nodes to the host."""
        if not self.excluded:
            return resolver.resolve(spec)

        from annc_partition.partition import PartitionSpecResolver

        source = PartitionSpecResolver(self.snapshot, resolver.hardware, custom_ops=custom_ops)
        selected = source.resolve(replace(spec, interface=self.planning_interface))
        shared = shared_infrastructure_nodes(
            resolver.view, self.active.meta_graph, spec.init_collections()
        )
        targets = _full_graph_targets(
            spec, selected.node_devices, set(resolver.view.nodes) - shared, resolver.hardware.host
        )
        candidate = resolver.resolve(replace(spec, targets=targets))
        for name, device in candidate.node_devices:
            if name in self.excluded and device != resolver.hardware.host:
                raise PartitionResolveError(
                    f"node {name!r} outside the planning branch must stay on the host device"
                )
        return candidate


def _full_graph_targets(
    spec: PartitionSpec,
    node_devices: tuple[tuple[str, str], ...],
    compute: set[str],
    host_device: str,
) -> tuple[TargetSpec, ...]:
    """Freeze branch ownership by name so scopes cannot absorb sibling heads."""
    owners = dict(node_devices)
    lost = sorted(set(owners) - compute)
    if lost:
        raise PartitionResolveError(
            f"branch compute became shared infrastructure on the full graph: {lost[:10]}"
        )
    units = defaultdict(list)
    for name in sorted(compute):
        device = owners.get(name, host_device)
        units[device].append(PartitionUnitSpec("node", name))

    targets = []
    for target in spec.targets:
        devices = {group.device_id for group in target.devices}
        if target.id == spec.host and units.get(host_device):
            devices.add(host_device)
        groups = tuple(
            DeviceGroupSpec(device, tuple(units[device])) for device in sorted(devices)
        )
        targets.append(replace(target, devices=groups))
    return tuple(sorted(targets, key=lambda target: target.id))
