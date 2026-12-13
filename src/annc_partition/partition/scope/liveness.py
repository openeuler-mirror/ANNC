"""Conservative filtering of disconnected, unreferenced graph components."""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass

from annc_partition.reader.graph import GraphView, shared_infrastructure_nodes


_PAYLOAD_REF_TOKEN = re.compile(
    rb"(?<![A-Za-z0-9_./:-])(\^)?([A-Za-z0-9_./-]+)(?::([0-9]+))?(?![A-Za-z0-9_./:-])"
)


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
    encoded_node_names = {name.encode("utf-8"): name for name in names}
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
        metadata_roots.update(_payload_node_refs(payloads, encoded_node_names))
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


def _payload_node_refs(payloads, encoded_node_names: dict[bytes, str]) -> set[str]:
    """Find complete op/tensor-reference tokens in opaque serialized bytes.

    Scan each payload once instead of searching it once per graph node. A
    one-character node name is accepted only with an explicit control or
    output-port marker so arbitrary binary bytes do not keep it alive.
    """
    refs = set()
    for payload in payloads:
        for match in _PAYLOAD_REF_TOKEN.finditer(payload):
            control, encoded, port = match.groups()
            if len(encoded) == 1 and not (control or port):
                continue
            name = encoded_node_names.get(encoded)
            if name is not None:
                refs.add(name)
    return refs
