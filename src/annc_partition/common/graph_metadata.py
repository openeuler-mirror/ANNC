"""Keep SavedModel collection references consistent with a reduced graph."""

from __future__ import annotations

from typing import Any


VALUE_COLLECTIONS = frozenset(
    {
        "variables",
        "trainable_variables",
        "local_variables",
        "model_variables",
        "global_step",
        "asset_filepaths",
        "saved_model_assets",
        "saved_model_main_op",
        "legacy_init_op",
        "serving_init_op",
        "table_initializer",
    }
)


def tensor_node(tensor: str) -> str:
    return tensor.lstrip("^").rsplit(":", 1)[0]


def tensor_port(tensor: str) -> int:
    _, separator, port = tensor.rpartition(":")
    return int(port) if separator and port.isdigit() else 0


def reference_present(
    ref: str, present: set[str], placeholders: set[str]
) -> bool:
    name = tensor_node(ref)
    # A Placeholder replacing a multi-output producer exposes only port zero.
    return name in present and (name not in placeholders or tensor_port(ref) == 0)


def filter_collections(
    meta: Any, present: set[str], *, check_placeholder_ports: bool = False
) -> tuple[str, ...]:
    """Filter graph references, preserving opaque values and parse failures.

    Static partitions replace boundary producers with port-zero Placeholders;
    communication models retain the existing node-only reference policy.
    """
    from tensorflow.core.protobuf import control_flow_pb2

    context_protos = {
        "cond_context": control_flow_pb2.CondContextDef,
        "while_context": control_flow_pb2.WhileContextDef,
    }
    placeholders = {
        node.name for node in meta.graph_def.node
        if node.op in {"Placeholder", "PlaceholderWithDefault"}
    } if check_placeholder_ports else set()
    removed: list[str] = []
    for key in list(meta.collection_def):
        if key in VALUE_COLLECTIONS:
            continue
        collection = meta.collection_def[key]
        if key in context_protos:
            kept_contexts = []
            for raw in collection.bytes_list.value:
                message = context_protos[key]()
                try:
                    message.ParseFromString(raw)
                except Exception:
                    kept_contexts.append(raw)
                    continue
                refs = control_flow_refs(message)
                if all(reference_present(ref, present, placeholders) for ref in refs):
                    kept_contexts.append(raw)
            del collection.bytes_list.value[:]
            collection.bytes_list.value.extend(kept_contexts)
            if collection_is_empty(collection):
                removed.append(key)
                del meta.collection_def[key]
            continue
        kept_nodes = [
            name
            for name in collection.node_list.value
            if reference_present(name, present, placeholders)
        ]
        if kept_nodes:
            del collection.node_list.value[:]
            collection.node_list.value.extend(kept_nodes)
        elif collection.node_list.value:
            del collection.node_list.value[:]
        kept_bytes = [
            value
            for value in collection.bytes_list.value
            if keep_bytes_entry(value, present)
        ]
        if len(kept_bytes) != len(collection.bytes_list.value):
            del collection.bytes_list.value[:]
            collection.bytes_list.value.extend(kept_bytes)
        if collection_is_empty(collection):
            removed.append(key)
            del meta.collection_def[key]
    return tuple(sorted(removed))


def control_flow_refs(message: Any) -> set[str]:
    """Every node/tensor name a control-flow context points at."""
    refs: set[str] = set()
    for field, value in message.ListFields():
        if field.name in {"context_name", "branch"}:
            continue
        if field.type in (field.TYPE_STRING, field.TYPE_BYTES):
            # A repeated field such as loop_exit_names holds many names.
            values = value if field.is_repeated else (value,)
            refs.update(item for item in values if isinstance(item, str) and item)
        elif field.type == field.TYPE_MESSAGE:
            if field.is_repeated:
                if field.message_type.GetOptions().map_entry:
                    for key, item in value.items():
                        if isinstance(key, str) and key:
                            refs.add(key)
                        if isinstance(item, str) and item:
                            refs.add(item)
                else:
                    for item in value:
                        refs.update(control_flow_refs(item))
            else:
                refs.update(control_flow_refs(value))
    return refs


def keep_bytes_entry(value: bytes, present: set[str]) -> bool:
    try:
        text = value.decode("utf-8")
    except UnicodeDecodeError:
        return True
    base = text.lstrip("^").rsplit(":", 1)[0]
    if base == text and ":" not in text and "/" not in text:
        return True
    return base in present


def collection_is_empty(collection: Any) -> bool:
    return not any(
        (
            collection.node_list.value,
            collection.bytes_list.value,
            collection.int64_list.value,
            collection.float_list.value,
            collection.any_list.value,
        )
    )
