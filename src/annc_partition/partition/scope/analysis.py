"""Complete hard-unit analysis from original scopes and graph constraints."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from annc_partition.common.errors import PartitionSpecError
from annc_partition.reader.graph import (
    GraphEdge, GraphView, shared_infrastructure_nodes,
)
from .affinity import OpAffinity, unit_affinity
from .constraints import Constraint, build_constraints
from .graph_algorithms import UnionGroups
from .liveness import analyze_live_nodes
from .scope_tree import ScopeTree


@dataclass(frozen=True)
class SelectedUnit:
    kind: str
    id: str
    members: tuple[str, ...]
    preference: str
    explicit_preference: str | None = None
    hint_reason: str = "no_hint"
    hint_evidence: tuple[tuple[str, str, str], ...] = ()
    source_scopes: tuple[str, ...] = ()

    @property
    def key(self) -> str:
        return f"{self.kind}:{self.id}"


@dataclass(frozen=True)
class ScopeAnalysis:
    units: tuple[SelectedUnit, ...]
    shared: tuple[str, ...]
    dependencies: tuple[GraphEdge, ...]
    constraints: tuple[Constraint, ...]
    inactive_nodes: tuple[str, ...] = ()
    base_scope_count: int = 0


def analyze_hard_units(model, policy: OpAffinity, graph: GraphView | None = None) -> ScopeAnalysis:
    """Close complete real-parent scopes over explicit same-partition facts.

    The unit quotient may contain cycles. Colocation remains a separate
    concrete-device equation, and affinity never changes unit membership.
    """
    view = graph or GraphView.from_graph_def(model.graph_def)
    shared = shared_infrastructure_nodes(view, model.meta_graph)
    liveness = analyze_live_nodes(view, model.meta_graph)
    inactive = set(liveness.inactive) - set(shared)
    compute = set(liveness.live) - shared
    tree = ScopeTree(view, compute)
    bases = tree.base_scopes()
    base_of = {name: index for index, (_, names) in enumerate(bases) for name in names}
    groups = UnionGroups(range(len(bases)))
    facts = build_constraints(model, view, compute, {name: name for name in compute})
    for fact in facts:
        if fact.kind == "same_partition":
            groups.join(base_of[name] for name in fact.units)

    components = defaultdict(list)
    for index in range(len(bases)):
        components[groups.find(index)].append(index)
    units = []
    for indexes in components.values():
        members = tuple(sorted(name for index in indexes for name in bases[index][1]))
        sources = tuple(sorted({bases[index][0] for index in indexes}))
        if len(indexes) == 1:
            path = bases[indexes[0]][0]
            identifier = path if path else f"<root>#{members[0]}"
        else:
            identifier = f"<hard>#{members[0]}"
        preference, reason, evidence = unit_affinity(view, members, policy)
        units.append(SelectedUnit("scope-direct", identifier, members, preference,
                                  preference if preference != "unknown" else None,
                                  reason, evidence, sources))
    units.sort(key=lambda unit: unit.key)
    owner = {name: unit.key for unit in units for name in unit.members}
    if len(owner) != sum(len(unit.members) for unit in units) or set(owner) != compute:
        raise PartitionSpecError("scope analysis: selected units do not cover compute nodes exactly once")
    constraints = tuple(sorted({
        Constraint(fact.kind, tuple(sorted({owner[name] for name in fact.units})), fact.reason)
        for fact in facts}, key=lambda c: (c.kind, c.units, c.reason)))
    dependencies = tuple(sorted(view.edges, key=lambda e: (e.source, e.target, e.tensor, e.index, e.control)))
    return ScopeAnalysis(tuple(units), tuple(sorted(shared)), dependencies, constraints,
                         tuple(sorted(inactive)), len(bases))
