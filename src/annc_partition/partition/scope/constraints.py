"""Derive scope placement constraints from read-only graph facts."""
from __future__ import annotations

from dataclasses import dataclass, replace

from annc_partition.reader.graph import (
    OpCategory, colocation_groups, control_flow_regions,
)

from .graph_facts import transferable_output
from .shared_owners import _raw_edge, _state_dtype
from .graph_algorithms import UnionGroups


@dataclass(frozen=True)
class Constraint:
    kind: str
    units: tuple[str, ...]
    reason: str


def build_constraints(model, view, compute, unit_of) -> tuple[Constraint, ...]:
    constraints = []

    def constrain(names, reason, kind="same_partition"):
        units = tuple(sorted({unit_of[n] for n in names if n in unit_of}))
        if units:
            constraints.append(Constraint(kind, units, reason))

    for group, names in colocation_groups(model.graph_def):
        constrain((*names, group), f"colocation {group}", kind="same_device")
    for region in control_flow_regions(view):
        constrain(region, f"control-flow region {region[0]}")
    for edge in view.edges:
        if edge.source not in compute or edge.target not in compute:
            continue
        # Control edges, known handles and resource flow remain atomic.
        # Missing custom signatures do not bind ordinary data consumers.
        source = view.nodes[edge.source]
        if (edge.control
                or (source.category != OpCategory.STANDARD
                    and not transferable_output(view, edge))
                or _raw_edge(view, edge)):
            constrain((edge.source, edge.target), f"atomic edge {edge.tensor} -> {edge.target}")
    return tuple(sorted(set(constraints), key=lambda c: (c.kind, c.units, c.reason)))


def bind_shared_devices(analysis, graph):
    """Bind raw resource consumers and explicit colocations around shared state.

    Ordinary value edges never establish state ownership. Shared terminal reads
    do not join otherwise independent resources through their numeric outputs.
    Controls between already anchored components require a concrete-device
    equality, without establishing any additional shared ownership.
    This is graph-fact constraint derivation, independent of validator code.
    """
    owner = {n: unit.key for unit in analysis.units for n in unit.members}
    shared = set(analysis.shared)
    groups = UnionGroups(graph.nodes)
    touched = set()
    for node in graph.nodes.values():
        for anchor in node.colocated_with:
            if anchor in graph.nodes:
                groups.join((node.name, anchor))
                touched.update((node.name, anchor))
    colocated_compute = {groups.find(name) for name in owner}
    anchored_shared = {name for name in shared if groups.find(name) in colocated_compute}
    for edge in graph.edges:
        if edge.control or edge.source not in shared:
            continue
        _, sep, suffix = edge.tensor.rpartition(':')
        port = int(suffix) if sep and suffix.isdigit() else 0
        state_output = _state_dtype(graph.output_dtype(edge.source, port))
        raw = _raw_edge(graph, edge)
        if raw and edge.target in owner:
            groups.join((edge.source, edge.target))
            touched.update((edge.source, edge.target))
        elif edge.target in shared and (raw or (state_output and edge.target in anchored_shared)):
            # Terminal shared reads still belong to the raw owner's family:
            # explicit colocation anchored at the read binds to that owner.
            # This includes numeric TF1 ref dereferences. Unanchored numeric
            # consumers do not merge independent resource families; ordinary
            # numeric outputs never propagate the owner requirement.
            groups.join((edge.source, edge.target))
            touched.update((edge.source, edge.target))
    bindings = {}
    for name in sorted(touched):
        if name in owner:
            bindings.setdefault(groups.find(name), set()).add(owner[name])
    extra = tuple(Constraint('same_device', tuple(sorted(keys)), 'shared raw resource and colocation closure')
                  for _, keys in sorted(bindings.items()) if len(keys) > 1)
    anchored = {}
    for name, key in owner.items():
        anchored.setdefault(groups.find(name), set()).add(key)
    controls = []
    for edge in graph.edges:
        if not edge.control or not ({edge.source, edge.target} & shared):
            continue
        source = anchored.get(groups.find(edge.source))
        target = anchored.get(groups.find(edge.target))
        if not source or not target:
            # An unowned shared endpoint remains unknown; a control dependency
            # does not supply the missing owner policy.
            continue
        keys = tuple(sorted(source | target))
        if len(keys) > 1:
            controls.append(Constraint('same_device', keys,
                f'shared owner control edge {edge.source} -> {edge.target}'))
    controls = tuple(sorted(set(controls), key=lambda c: (c.units, c.reason)))
    return replace(analysis, constraints=(*analysis.constraints, *extra, *controls))
