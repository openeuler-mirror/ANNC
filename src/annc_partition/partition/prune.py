"""Prune nodes that cannot affect a serving SignatureDef.

Inference SavedModels exported from training graphs often keep dead training
updates (BatchNorm moving averages, optimizer assignments) and their
initializers. Treating every variable write as shared infrastructure makes the
write's producer closure swallow live activation nodes, duplicating compute on
both targets and blocking communication insertion.

This module removes nodes outside the SignatureDef-liveness closure before
partitioning. Variables, variable reads, SaverDef/init roots and their producer
closure are retained; dead writes and their exclusive producer subtrees are
dropped. The source file is never modified: the returned ``SavedModelFile``
carries the pruned bytes while keeping the original path and SHA256 identity.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any, Mapping

from annc_partition.common.errors import PartitionResolveError
from annc_partition.partition.spec import PartitionSpec
from annc_partition.reader.contexts import context_nodes
from annc_partition.reader.graph import (
    GraphView,
    OpClassifier,
    shared_infrastructure_nodes,
    signature_live_nodes,
    tensor_live_nodes,
)
from annc_partition.reader.reader import SavedModelFile

logger = logging.getLogger(__name__)


def prune_dead_nodes(
    model: SavedModelFile,
    spec: PartitionSpec | None = None,
    *,
    resolved_interface: Any = None,
) -> tuple[SavedModelFile, tuple[str, ...]]:
    """Return a model without dead nodes and the sorted dropped node names.

    With an explicit interface, liveness starts from the resolved public input
    and output tensors and the caller must provide that object. Otherwise the
    existing SignatureDef path applies and is skipped when no usable signature
    exists. Callers must use the returned model for partitioning,
    communication and output; the original object is never mutated.
    Without a spec, use signatures and default init collections so automatic
    partitioning can run on the pruned model before generating its spec.
    """
    view = GraphView.from_graph_def(model.graph_def, label=model.path)
    producers: dict[str, set[str]] = {}
    for edge in view.edges:
        if edge.source in view.nodes:
            producers.setdefault(edge.target, set()).add(edge.source)
    if spec is not None and spec.interface is not None:
        if resolved_interface is None:
            raise PartitionResolveError(
                "model.interface requires a resolved explicit interface before "
                "pruning"
            )
        live = tensor_live_nodes(
            view,
            tuple(
                item.tensor
                for item in resolved_interface.inputs + resolved_interface.outputs
            ),
        )
    else:
        if resolved_interface is not None:
            raise PartitionResolveError(
                "a resolved explicit interface requires model.interface"
            )
        live = signature_live_nodes(view, model.meta_graph)
    if live is None:
        return model, ()
    if model.meta_graph.HasField("object_graph_def"):
        logger.warning(
            "not pruning dead nodes: the meta graph contains an object graph"
        )
        return model, ()
    infrastructure = shared_infrastructure_nodes(
        view,
        model.meta_graph,
        spec.init_collections() if spec is not None else None,
        live_nodes=live,
    )
    metadata_roots = _variable_metadata_roots(model.meta_graph, view.nodes)
    retain = set(live) | set(infrastructure) | set(metadata_roots)
    # A serialized VariableDef may live outside the public signature closure;
    # retain its producer closure so pruning cannot leave dangling references.
    stack = list(metadata_roots)
    while stack:
        name = stack.pop()
        for source in producers.get(name, ()):
            if source not in retain:
                retain.add(source)
                stack.append(source)
    _retain_live_loops(model.meta_graph, retain, producers, view.nodes)
    retain = frozenset(retain)
    dead = frozenset(view.nodes) - retain
    if not dead:
        return model, ()

    saved = model.copy_saved_model()
    meta = saved.meta_graphs[model.meta_graph_index]
    meta.graph_def.CopyFrom(_pruned_graph_def(meta.graph_def, retain))
    removed_collections = _filter_collections(meta, retain)
    data = saved.SerializeToString(deterministic=True)
    pruned = replace(
        model,
        graph_def=meta.graph_def,
        meta_graph=meta,
        _data=data,
    )
    source = (
        "the resolved public interface"
        if spec is not None and spec.interface is not None
        else "SignatureDef outputs"
    )
    logger.info(
        "pruned %d dead node(s) and %d collection(s) not reachable from %s",
        len(dead),
        len(removed_collections),
        source,
    )
    return pruned, tuple(sorted(dead))


def _retain_live_loops(
    meta: Any, retain: set[str], producers: Mapping[str, set[str]], nodes: Mapping[str, Any]
) -> None:
    """Close live loop metadata over graph inputs, including other loops."""
    loops: dict[str, list[int]] = {}
    contexts: dict[int, set[str]] = {}
    for key in ("while_context", "cond_context"):
        if key not in meta.collection_def:
            continue
        for raw in meta.collection_def[key].bytes_list.value:
            refs, anchors = context_nodes(key, raw)
            index = len(contexts)
            contexts[index] = refs
            for anchor in anchors:
                loops.setdefault(anchor, []).append(index)

    pending = list(retain.intersection(loops))
    while pending:
        name = pending.pop()
        required = set(producers.get(name, ()))
        for index in loops.get(name, ()):
            required.update(contexts.pop(index, ()))
        missing = {ref for ref in required if ref not in nodes}
        if missing:
            raise PartitionResolveError(f"live loop references missing nodes: {sorted(missing)}")
        new = required - retain
        retain.update(new)
        pending.extend(new)


def _variable_metadata_roots(
    meta_graph: Any, by_name: Mapping[str, Any]
) -> set[str]:
    """Node names referenced by serialized VariableDef collection entries."""
    from tensorflow.core.framework import variable_pb2

    roots: set[str] = set()
    for collection in meta_graph.collection_def.values():
        if collection.WhichOneof("kind") != "bytes_list":
            continue
        for raw in collection.bytes_list.value:
            variable = variable_pb2.VariableDef()
            try:
                variable.ParseFromString(raw)
            except Exception:
                continue
            variable_name = variable.variable_name
            if ":" in variable_name:
                variable_name = variable_name.rsplit(":", 1)[0]
            variable_node = by_name.get(variable_name)
            if variable_node is None or variable_node.op not in (
                OpClassifier.VARIABLE_OPS
            ):
                continue
            for ref in (
                variable.variable_name,
                variable.initial_value_name,
                variable.initializer_name,
                variable.snapshot_name,
            ):
                if not ref:
                    continue
                name = ref[1:] if ref.startswith("^") else ref
                name = name.rsplit(":", 1)[0] if ":" in name else name
                if name in by_name:
                    roots.add(name)
    return roots


def _pruned_graph_def(source: Any, retain: frozenset[str]) -> Any:
    from tensorflow.core.framework import graph_pb2

    graph_def = graph_pb2.GraphDef()
    for node in source.node:
        if node.name in retain:
            graph_def.node.add().CopyFrom(node)
    if source.HasField("library"):
        graph_def.library.CopyFrom(source.library)
    if source.HasField("versions"):
        graph_def.versions.CopyFrom(source.versions)
    return graph_def


def _filter_collections(meta: Any, retain: frozenset[str]) -> tuple[str, ...]:
    removed: list[str] = []
    for key in list(meta.collection_def):
        collection = meta.collection_def[key]
        kind = collection.WhichOneof("kind")
        if kind == "node_list":
            nodes = [
                name for name in collection.node_list.value if name in retain
            ]
            del collection.node_list.value[:]
            collection.node_list.value.extend(nodes)
            if not nodes:
                del meta.collection_def[key]
                removed.append(key)
        elif kind == "bytes_list" and key in {"while_context", "cond_context"}:
            entries = collection.bytes_list.value
            kept = [raw for raw in entries if context_nodes(key, raw)[0] <= retain]
            del entries[:]
            entries.extend(kept)
            if not kept:
                del meta.collection_def[key]
                removed.append(key)
        elif kind is None:
            del meta.collection_def[key]
            removed.append(key)
        # Other byte collections, including VariableDef, remain untouched.
    return tuple(removed)
