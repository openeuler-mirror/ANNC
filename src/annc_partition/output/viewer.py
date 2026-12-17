"""Export complete graph topology for the standalone partition viewer."""

from __future__ import annotations

from typing import Any

from annc_partition.common.errors import PlannerError, stable_json_bytes
from annc_partition.partition import ValidatedPlan
from annc_partition.reader import SavedModelFile
from annc_partition.reader.graph import GraphView


def _topology_nodes(view: GraphView) -> list[dict[str, Any]]:
    nodes = []
    for name in sorted(view.nodes):
        node = view.node(name)
        if node is None:
            continue
        nodes.append(
            {
                "name": name,
                "op": node.op,
                "category": node.category.value,
                "device": node.device,
                "scope": node.scope,
            }
        )
    return nodes


def _topology_edges(view: GraphView) -> list[dict[str, Any]]:
    return [
        {
            "tensor": edge.tensor,
            "source": edge.source,
            "target": edge.target,
            "index": edge.index,
            "control": edge.control,
        }
        for edge in sorted(
            view.edges,
            key=lambda item: (
                item.source,
                item.target,
                item.tensor,
                item.index,
                item.control,
            ),
        )
    ]


def build_model_graph(model: SavedModelFile) -> dict[str, Any]:
    """Build a stable, complete view of the unpartitioned source graph."""
    view = GraphView.from_graph_def(model.graph_def, label=model.path)
    return {
        "schema_version": 1,
        "kind": "source",
        "graph_sha256": model.sha256,
        "tags": list(model.tags),
        "source": {
            "path": model.path,
            "size_bytes": model.size_bytes,
            "tensorflow_version": model.tensorflow_version,
            "meta_graph_index": model.meta_graph_index,
            "signature_count": model.signature_count,
            "function_count": model.function_count,
        },
        "nodes": _topology_nodes(view),
        "edges": _topology_edges(view),
    }


def model_graph_bytes(model: SavedModelFile) -> bytes:
    """Serialize the source topology deterministically for the viewer."""
    return stable_json_bytes(build_model_graph(model))


def build_partition_graph(
    model: SavedModelFile, plan: ValidatedPlan
) -> dict[str, Any]:
    """Build a stable, complete view of the selected top-level GraphDef."""
    view = GraphView.from_graph_def(model.graph_def, label=model.path)
    shared = frozenset(plan.candidate.shared_infrastructure_nodes)
    side_of = {
        name: side.id
        for side in plan.candidate.sides
        for name in side.nodes
    }
    # Every node is shown on a side; a cut that leaves one out is a fault to
    # name, not a lookup to fail.
    uncovered = sorted(set(view.nodes) - shared - set(side_of))
    if uncovered:
        raise PlannerError(
            f"the partition does not cover {len(uncovered)} node(s) of the "
            f"graph, e.g. {uncovered[:3]}"
        )
    nodes = []
    for item in _topology_nodes(view):
        name = item["name"]
        if name in shared:
            item["side"] = "shared"
        else:
            item["side"] = side_of[name]
        nodes.append(item)
    return {
        "schema_version": 2,
        "graph_sha256": plan.graph_sha256,
        "tags": list(plan.tags),
        "host": plan.candidate.host,
        "nodes": nodes,
        "edges": _topology_edges(view),
    }


def partition_graph_bytes(model: SavedModelFile, plan: ValidatedPlan) -> bytes:
    """Serialize topology deterministically for manifest verification."""
    return stable_json_bytes(build_partition_graph(model, plan))
