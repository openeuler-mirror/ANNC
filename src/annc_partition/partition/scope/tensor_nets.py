"""Original tensor nets with independently witnessed shared-resource owners."""
from .flow import TensorHyperedge
from .graph_algorithms import UnionGroups
from .graph_facts import _raw_edge, _state_dtype
from .unit_placement import canonical_tensor


def build_tensor_nets(graph, analysis):
    """Rebuild original tensor nets, retaining missing shared-owner diagnostics."""
    compute_owner = {n: u.key for u in analysis.units for n in u.members}
    shared = set(analysis.shared)
    groups = UnionGroups(graph.nodes)
    # Traverse roots separately: an ordinary numeric join does not equate
    # independent families. A uniquely owned terminal read belongs to its root.
    from annc_partition.reader.graph import OpClassifier
    aliases = {e.target for e in graph.edges
               if e.source in shared and e.target in shared and _raw_edge(graph, e)}
    roots = [n for n in sorted(shared) if graph.nodes[n].op in OpClassifier.VARIABLE_OPS
             or n not in aliases and any(_state_dtype(d) for _, d in graph.output_dtype_facts(n))]
    families = {}
    for root in roots:
        pending, seen = [root], {root}
        while pending:
            name = pending.pop()
            state = any(_state_dtype(d) for _, d in graph.output_dtype_facts(name))
            for edge in graph.outgoing(name):
                if edge.control:
                    continue
                raw = _raw_edge(graph, edge)
                if raw:
                    groups.join((edge.source, edge.target))
                if edge.target in shared and (raw or state) and edge.target not in seen:
                    seen.add(edge.target)
                    pending.append(edge.target)
        for name in seen:
            families.setdefault(name, set()).add(root)
    for name, family_roots in families.items():
        if len(family_roots) == 1:
            groups.join((name, next(iter(family_roots))))
    for name, node in graph.nodes.items():
        for anchor in node.colocated_with:
            if anchor in graph.nodes:
                groups.join((name, anchor))
    demands = {}
    for name, key in compute_owner.items():
        demands.setdefault(groups.find(name), set()).add(key)
    device_groups = UnionGroups(u.key for u in analysis.units)
    for fact in analysis.constraints:
        if fact.kind in {'same_device', 'same_partition'}:
            device_groups.join(fact.units)
    owner = {name: (key,) for name, key in compute_owner.items()}
    for name in shared:
        family_roots = families.get(name, ())
        components = ([groups.find(root) for root in family_roots]
                      if len(family_roots) > 1 else [groups.find(name)])
        # Every root needs an ownership witness; never drop an unresolved root.
        if all(demands.get(component) for component in components):
            anchors = tuple(sorted(set().union(*(demands[c] for c in components))))
            # Independent families do not acquire one producer location merely
            # by contributing to an ordinary shared numerical join. Only a
            # proven concrete-device equality makes these anchors one owner.
            if len({device_groups.find(k) for k in anchors}) == 1:
                owner[name] = anchors
    compute = {n for u in analysis.units for n in u.members}
    nets, unresolved = {}, set()
    for edge in graph.edges:
        if edge.control or not ({edge.source, edge.target} & compute):
            continue
        tensor = canonical_tensor(edge.tensor)
        if edge.source not in owner or edge.target not in owner:
            unresolved.add(tensor)
            continue
        nets.setdefault(tensor, set()).update((*owner[edge.source], *owner[edge.target]))
    for tensor in unresolved:
        nets.pop(tensor, None)
    return tuple(TensorHyperedge(t, tuple(sorted(pins))) for t, pins in sorted(nets.items())), tuple(sorted(unresolved))
