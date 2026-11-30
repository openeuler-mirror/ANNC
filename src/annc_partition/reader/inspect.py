"""Static inspection report rendered from the reader and graph modules."""

from __future__ import annotations

from collections.abc import Collection
from typing import Any

from annc_partition.reader.graph import GraphView, OpCategory, OpClassifier
from annc_partition.reader.reader import ModelReadError, SavedModelFile, SavedModelReader

SCHEMA = "annc_partition.inspect.v1"
TARGET_TF_PREFIX = "2.20."


class InspectError(RuntimeError):
    """Raised when a SavedModel cannot be inspected."""


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, OpCategory):
        return value.value
    return value


def _warnings(file: SavedModelFile, view: GraphView) -> list[str]:
    warnings: list[str] = []
    if not file.tensorflow_version.startswith(TARGET_TF_PREFIX):
        warnings.append(
            f"parsed with TensorFlow {file.tensorflow_version}; spike target is "
            f"{TARGET_TF_PREFIX}x"
        )
    if not file.signature_count:
        warnings.append("no SignatureDef; inspect does not guess an entry point")

    counts = view.op_counts()
    variable_count = sum(
        count for op, count in counts.items() if op in OpClassifier.VARIABLE_OPS
    )
    if variable_count:
        warnings.append(
            f"{variable_count} variable ops; the graph is not frozen and is not "
            "directly exportable"
        )

    custom_ops = [
        usage.op
        for usage in view.op_inventory()
        if usage.category is OpCategory.CUSTOM
    ]
    if custom_ops:
        warnings.append(
            f"{len(custom_ops)} custom op types are not registered in "
            f"TensorFlow {file.tensorflow_version}"
        )

    control_flow_count = sum(
        count
        for op, count in counts.items()
        if op in OpClassifier.CONTROL_FLOW_OPS
    )
    if control_flow_count:
        warnings.append(
            f"{control_flow_count} control-flow ops; they cannot cross the "
            "first-version cut"
        )

    save_restore_count = sum(
        count for op, count in counts.items() if op in OpClassifier.SAVE_RESTORE_OPS
    )
    if save_restore_count:
        warnings.append(
            f"{save_restore_count} save/restore ops; they are not part of the "
            "inference cut"
        )

    return warnings


def _ops_by_category(view: GraphView, category: OpCategory) -> list[str]:
    return [
        usage.op
        for usage in view.op_inventory()
        if usage.category is category
    ]


def _model_report(file: SavedModelFile, view: GraphView) -> dict[str, Any]:
    inventory = view.op_inventory()
    return {
        "path": file.path,
        "sha256": file.sha256,
        "size_bytes": file.size_bytes,
        "schema_version": file.schema_version,
        "meta_graph_count": file.meta_graph_count,
        "tags": list(file.tags),
        "signature_count": file.signature_count,
        "function_count": file.function_count,
        "node_count": len(view.nodes),
        "op_count": len(inventory),
        "devices": view.device_counts(),
        "ops": [
            {
                "op": usage.op,
                "count": usage.count,
                "category": usage.category.value,
            }
            for usage in inventory
        ],
        "custom_ops": _ops_by_category(view, OpCategory.CUSTOM),
        "control_flow_ops": _ops_by_category(view, OpCategory.CONTROL_FLOW),
        "resource_ops": _ops_by_category(view, OpCategory.RESOURCE),
        "save_restore_ops": _ops_by_category(view, OpCategory.SAVE_RESTORE),
        "placeholders": list(view.placeholders()),
        "warnings": _warnings(file, view),
    }


def inspect_path(
    path: str, *, tags: Collection[str] | None = None
) -> dict[str, Any]:
    """Inspect the selected MetaGraph in one SavedModel protobuf file."""
    reader = SavedModelReader()
    try:
        file = reader.read(path, tags=tags)
    except ModelReadError as exc:
        raise InspectError(str(exc)) from exc

    view = GraphView.from_graph_def(file.graph_def, label=file.path)
    return _jsonable(
        {
            "schema": SCHEMA,
            "tensorflow": file.tensorflow_version,
            "models": [_model_report(file, view)],
        }
    )


def _format_counts(counts: dict[str, int]) -> str:
    return ", ".join(f"{name}={count}" for name, count in counts.items())


def format_text(report: dict[str, Any]) -> str:
    """Render a human-readable summary of an inspect report."""
    lines: list[str] = []
    for model in report["models"]:
        lines.append(f"model: {model['path']}")
        lines.append(f"  sha256: {model['sha256']}")
        lines.append(f"  size: {model['size_bytes']} bytes")
        lines.append(
            "  saved_model: "
            f"schema={model['schema_version']} "
            f"tags={','.join(model['tags']) or '-'} "
            f"signatures={model['signature_count']} "
            f"functions={model['function_count']} "
            f"meta_graphs={model['meta_graph_count']}"
        )
        lines.append(
            f"  graph: {model['node_count']} nodes, {model['op_count']} op types"
        )
        lines.append(f"  devices: {_format_counts(model['devices'])}")
        lines.append(f"  placeholders: {len(model['placeholders'])}")
        lines.append(
            f"  custom ops ({len(model['custom_ops'])}): "
            f"{', '.join(model['custom_ops']) or '-'}"
        )
        lines.append(
            "  control-flow ops: "
            f"{', '.join(model['control_flow_ops']) or '-'}"
        )
        lines.append(f"  resource ops: {', '.join(model['resource_ops']) or '-'}")
        lines.append(
            f"  save/restore ops: {', '.join(model['save_restore_ops']) or '-'}"
        )
        top_ops = sorted(
            model["ops"], key=lambda usage: (-usage["count"], usage["op"])
        )[:8]
        lines.append(
            "  top ops: "
            + ", ".join(f"{usage['op']}={usage['count']}" for usage in top_ops)
        )
        if model["warnings"]:
            lines.append("  warnings:")
            for warning in model["warnings"]:
                lines.append(f"    - {warning}")
        lines.append("")
    return "\n".join(lines)
