"""Tensor references in serialized TF1 control-flow collections."""

from typing import Any


def context_nodes(key: str, raw: bytes) -> tuple[set[str], set[str]]:
    """Return referenced nodes and loop-local nodes that signal a live loop.

    External inputs can be shared with dead loops, so they are not anchors.
    Nested contexts are serialized together and restored as one entry.
    """
    from google.protobuf.message import DecodeError
    from tensorflow.core.protobuf import control_flow_pb2

    kind = (control_flow_pb2.WhileContextDef if key == "while_context"
            else control_flow_pb2.CondContextDef)
    try:
        context = kind.FromString(raw)
    except DecodeError:
        return set(), set()  # Preserve opaque entries as before.

    refs: set[str] = set()
    anchors: set[str] = set()

    def collect(message: Any) -> None:
        if isinstance(message, control_flow_pb2.WhileContextDef):
            anchors.update(message.loop_enter_names)
            anchors.update(message.loop_exit_names)
            anchors.update((message.pivot_name, message.pivot_for_pred_name,
                            message.pivot_for_body_name))
            refs.add(message.maximum_iterations_name)
        else:
            refs.update((message.pred_name, message.pivot_name))
        values = message.values_def
        refs.update(values.values)
        refs.update(values.external_values)
        refs.update(values.external_values.values())
        for nested in message.nested_contexts:
            for _, child in nested.ListFields():
                collect(child)

    collect(context)

    def nodes(tensors: set[str]) -> set[str]:
        return {t.lstrip("^").rsplit(":", 1)[0] for t in tensors if t}

    return nodes(refs | anchors), nodes(anchors)
