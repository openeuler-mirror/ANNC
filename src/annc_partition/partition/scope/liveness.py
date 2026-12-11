"""Conservative filtering of disconnected, unreferenced graph components."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from annc_partition.reader.graph import GraphView, shared_infrastructure_nodes


@dataclass(frozen=True)
class LiveNodes:
    live: frozenset[str]
    inactive: frozenset[str]


def analyze_live_nodes(view: GraphView, meta_graph) -> LiveNodes:
    """Keep every component connected to serving, metadata, or side-effect roots.

    Only disconnected components made entirely of known stateless operations
    can be filtered. If the MetaGraph has no serving output, retain the full
    graph because the intended fetches are unknown.
    """
    names = set(view.nodes)
    signature_roots = set()
    has_signature_output = False
    metadata_roots = set()
    for signature in meta_graph.signature_def.values():
        signature_roots.update(
            name for info in signature.inputs.values()
            for name in _tensor_info_nodes(info, names))
        outputs = [name for info in signature.outputs.values()
                   for name in _tensor_info_nodes(info, names)]
        signature_roots.update(outputs)
        has_signature_output |= bool(outputs)
    for key, collection in meta_graph.collection_def.items():
        metadata_roots.update(_tensor_or_op_name(name, names)
                              for name in collection.node_list.value)
        payloads = [*collection.bytes_list.value,
                    *(item.value for item in collection.any_list.value)]
        metadata_roots.update(_payload_node_refs(payloads, names))
    saver = meta_graph.saver_def
    metadata_roots.update(_tensor_or_op_name(name, names) for name in (
        saver.filename_tensor_name, saver.save_tensor_name, saver.restore_op_name
    ) if name)
    for asset in meta_graph.asset_file_def:
        metadata_roots.update(_tensor_info_nodes(asset.tensor_info, names))
    metadata_roots.discard(None)

    roots = signature_roots | metadata_roots
    roots.update(shared_infrastructure_nodes(view, meta_graph))
    roots.update(name for name, node in view.nodes.items() if _must_preserve(node))
    functions = {function.signature.name for function in meta_graph.graph_def.library.function}
    roots.update(name for name, node in view.nodes.items()
                 if node.op in functions or node.function in functions)

    adjacent = defaultdict(set)
    for edge in view.edges:
        adjacent[edge.source].add(edge.target)
        adjacent[edge.target].add(edge.source)
    for name, node in view.nodes.items():
        for other in node.colocated_with:
            if other in names:
                adjacent[name].add(other)
                adjacent[other].add(name)

    if not has_signature_output:
        # Older exported models may omit SignatureDef. Preserve all connected
        # graph regions, metadata/effect roots, and ops whose definitions
        # expect inputs (possibly supplied by an external feed). Exclude only
        # isolated zero-input pure nodes. If nothing establishes an active core,
        # the graph's intended fetch is unknown and nothing is filtered.
        roots.update(name for name in names
                     if adjacent[name] or _expects_input(view.nodes[name]))
        if not roots:
            return LiveNodes(frozenset(names), frozenset())

    live = set()
    for root in sorted(roots):
        if root not in names or root in live:
            continue
        pending = [root]
        live.add(root)
        while pending:
            current = pending.pop()
            for neighbor in sorted(adjacent[current] - live):
                live.add(neighbor)
                pending.append(neighbor)
    return LiveNodes(frozenset(live), frozenset(names - live))


def _must_preserve(node) -> bool:
    """Unknown, effectful, resource and control-flow ops are conservative roots."""
    if node.category.value != "standard":
        return True
    try:
        from tensorflow.python.framework import op_def_registry
        definition = op_def_registry.get(node.op)
    except ImportError:
        return True
    return definition is None or bool(definition.is_stateful)


def _expects_input(node) -> bool:
    """Treat feed-like and input-bearing ops as possible roots without signatures."""
    if node.op in {"Placeholder", "PlaceholderWithDefault"}:
        return True
    try:
        from tensorflow.python.framework import op_def_registry
        definition = op_def_registry.get(node.op)
    except ImportError:
        return True
    return definition is not None and bool(definition.input_arg)


def _tensor_info_nodes(info, names: set[str]) -> set[str]:
    refs = set()
    name = _tensor_or_op_name(getattr(info, "name", ""), names)
    if name:
        refs.add(name)
    sparse = getattr(info, "coo_sparse", None)
    if sparse is not None:
        for field in ("values_tensor_name", "indices_tensor_name", "dense_shape_tensor_name"):
            refs.add(_tensor_or_op_name(getattr(sparse, field, ""), names))
    composite = getattr(info, "composite_tensor", None)
    if composite is not None:
        for component in getattr(composite, "components", ()):
            refs.add(_tensor_or_op_name(getattr(component, "name", ""), names))
    refs.discard(None)
    return refs


def _tensor_or_op_name(value: str, names: set[str]) -> str | None:
    if not value:
        return None
    return value.lstrip("^").split(":", 1)[0] if value.lstrip("^").split(":", 1)[0] in names else None


def _payload_node_refs(payloads, names: set[str]) -> set[str]:
    refs = set()
    encoded_names = sorted(((name.encode(), name) for name in names), key=lambda item: -len(item[0]))
    for payload in payloads:
        for encoded, name in encoded_names:
            if encoded in payload:
                refs.add(name)
    return refs
