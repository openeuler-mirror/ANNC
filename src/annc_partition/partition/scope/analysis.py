"""Independent hard-unit analysis alongside the existing whole-scope algorithm."""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass

from annc_partition.common.errors import PartitionSpecError
from annc_partition.reader.graph import (
    GraphEdge, GraphView, OpCategory, colocation_groups, control_flow_regions,
    scope_index, shared_infrastructure_nodes,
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


def analyze_scopes(model, policy: OpAffinity, *, custom_ops=None) -> ScopeAnalysis:
    view = GraphView.from_graph_def(
        model.graph_def, label=model.path, custom_ops=custom_ops
    )
    shared = shared_infrastructure_nodes(view, model.meta_graph)
    compute = set(view.nodes) - shared
    children = defaultdict(set)
    direct = defaultdict(list)
    for name in sorted(view.nodes):
        path = view.nodes[name].scope
        if name in compute:
            direct[path].append(name)
        while path:
            parent = path.rsplit("/", 1)[0] if "/" in path else ""
            children[parent].add(path)
            path = parent
    paths = {""} | set(children) | set(direct)
    paths.update(child for cs in children.values() for child in cs)
    scopes = scope_index(view)
    # A selector named x includes both the node x and x/... descendants. Keep
    # that collision in the same unit rather than exporting separate nodes.
    for name in sorted(compute & scopes.keys()):
        direct[view.nodes[name].scope].remove(name)
        direct[name].append(name)
    members, evidence, raw_labels, scope_hits = {}, {}, {}, {}
    for path in sorted(paths, key=lambda p: (-p.count("/"), -len(p), p)):
        members[path] = tuple(sorted(set(direct[path]).union(*(set(members[c]) for c in children[path]))))
        evidence[path] = tuple(sorted(scopes.get(path, ()))) if path else tuple(sorted(view.nodes))
        scope_hits[path] = tuple((n, view.nodes[n].op) for n in evidence[path]
                                 if policy.preference(view.nodes[n].op))
        kinds = {policy.preference(op) for _, op in scope_hits[path]}
        raw_labels[path] = next(iter(kinds)) if len(kinds) == 1 else "unresolved"

    # Choose whole scopes before any topology completion. Neutral descendants
    # cannot acquire an external label and force an otherwise clear scope open.
    atoms = {}
    def select(path):
        active = [c for c in sorted(children[path]) if members[c]]
        wrapper = (path and not direct[path] and len(children[path]) == 1
                   and active and scope_hits[path] == scope_hits[active[0]])
        if path and members[path] and not wrapper:
            atoms[f"scope:{path}"] = ("scope", path, members[path], scope_hits[path], raw_labels[path])
            return
        for name in direct[path]:
            pref = policy.preference(view.nodes[name].op)
            hit = ((name, view.nodes[name].op),) if pref else ()
            atoms[f"node:{name}"] = ("node", name, (name,), hit, pref or "unresolved")
        for child in active:
            select(child)
    select("")
    owner = {n: k for k, (_, _, ns, _, _) in atoms.items() for n in ns}
    labels = {k: value[4] for k, value in atoms.items()}
    upstream, downstream = defaultdict(set), defaultdict(set)
    # Shared members of a selected scope carry its scope identity for data
    # dependencies, without becoming ordinary owned/exported compute nodes.
    data_owner = {n: owner.get(n, f"shared:{n}") for n in view.nodes}
    for key, (kind, path, _, _, _) in atoms.items():
        if kind == "scope":
            for name in evidence[path]:
                if name in shared:
                    data_owner[name] = key
    for edge in view.edges:
        if not edge.control and edge.source in data_owner and edge.target in data_owner:
            a, b = data_owner[edge.source], data_owner[edge.target]
            if a != b:
                upstream[b].add(a)
                downstream[a].add(b)
    neighbors = {key: upstream[key] | downstream[key] for key in data_owner.values()}
    anchors = {k: v for k, v in labels.items() if v in {"cpu", "gpu"}}

    def nearest(start, adjacency):
        queue = deque((k, 1) for k in sorted(adjacency[start]))
        seen = {start}
        found = []
        while queue:
            key, distance = queue.popleft()
            if key in seen:
                continue
            seen.add(key)
            if key in anchors:
                found.append((distance, key))
                continue
            queue.extend((k, distance + 1) for k in sorted(adjacency[key]) if k not in seen)
        if not found:
            return ()
        distance = min(d for d, _ in found)
        return tuple(sorted(item for item in found if item[0] == distance))

    for key in sorted(atoms):
        if key in anchors:
            continue
        before, after = nearest(key, upstream), nearest(key, downstream)
        # Prefer producers, but conflicting producer affinities do not settle
        # a scope. A unanimous consumer frontier can disambiguate a join.
        chosen = next((frontier for frontier in (before, after)
                       if frontier and len({anchors[a] for _, a in frontier}) == 1), ())
        if not chosen:
            chosen = before or after or nearest(key, neighbors)
        if chosen:
            labels[key] = anchors[chosen[0][1]]
    unresolved = [k for k in sorted(atoms) if labels[k] == "unresolved"]
    if unresolved:
        detail = "; ".join(f"{k}: ops={sorted({view.nodes[n].op for n in atoms[k][2]})}" for k in unresolved[:10])
        raise PartitionSpecError(f"scope analysis unresolved affinity; no data anchor: {detail}")
    selected = []
    for key, (kind, identifier, names, hit, _) in sorted(atoms.items()):
        exact = kind == "scope" and set(scopes[identifier]) - shared == set(names)
        if kind == "scope" and not exact:
            # Representation fallback must not change the whole-scope decision.
            selected.extend(SelectedUnit("node", name, (name,), labels[key])
                            for name in names)
        else:
            selected.append(SelectedUnit(kind, identifier, names, labels[key]))
    selected.sort(key=lambda u: u.key)
    unit_of = {n: u.key for u in selected for n in u.members}
    if len(unit_of) != sum(len(u.members) for u in selected) or set(unit_of) != compute:
        raise PartitionSpecError("scope analysis: selected units do not cover compute nodes exactly once")
    constraints = []

    def constrain(names, reason, kind="same_partition"):
        units = tuple(sorted({unit_of[n] for n in names if n in unit_of}))
        if units:
            constraints.append(Constraint(kind, units, reason))

    # Node selectors used to avoid scope-name collisions still represent one
    # original scope and must retain its indivisible placement contract.
    for key, (kind, identifier, names, _, _) in sorted(atoms.items()):
        if kind == "scope" and len({unit_of[n] for n in names}) > 1:
            constrain(names, f"whole scope {identifier}")
    for group, names in colocation_groups(model.graph_def):
        constrain((*names, group), f"colocation {group}")
    for region in control_flow_regions(view):
        constrain(region, f"control-flow region {region[0]}")
    for edge in view.edges:
        if edge.source not in compute or edge.target not in compute:
            continue
        # Output cannot materialize cross-target control edges. Existing static
        # rules forbid boundaries produced by resource/control/custom/save ops.
        if edge.control or view.nodes[edge.source].category != OpCategory.STANDARD:
            constrain((edge.source, edge.target), f"atomic edge {edge.tensor} -> {edge.target}")
    for name in sorted(compute):
        if view.nodes[name].op in {"Placeholder", "PlaceholderWithDefault"}:
            constrain((name,), f"caller input {name}", kind="host_required")
    dependencies = tuple(sorted(view.edges, key=lambda e: (e.source, e.target, e.tensor, e.index, e.control)))
    return ScopeAnalysis(tuple(selected), tuple(sorted(shared)), dependencies,
                         tuple(sorted(set(constraints), key=lambda c: (c.kind, c.units, c.reason))))
