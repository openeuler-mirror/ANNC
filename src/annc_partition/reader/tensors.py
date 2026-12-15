"""Static tensor identity and dtype/shape observations shared by all blocks."""

from __future__ import annotations

import re
from typing import Any, Mapping

from annc_partition.common.errors import CommunicationContractError
from annc_partition.reader.graph import GraphNode, GraphView

_TENSOR_RE = re.compile(r"^(?P<node>[^:]+)(?::(?P<port>\d+))?$")


def normalise_shape(shape: Any) -> tuple[int | None, ...] | None:
    """Convert fixture/protobuf shapes to ``None`` for every unknown dimension.

    ``None`` is accepted as an already-normalised unknown dimension so that
    tensors produced by this function can be normalised again.
    """
    if shape is None:
        return None
    dims: list[int | None] = []
    for dim in shape:
        if dim is None:
            dims.append(None)
            continue
        if isinstance(dim, bool) or not isinstance(dim, (int, str)):
            raise CommunicationContractError(
                f"shape dimension {dim!r} is neither an integer nor unknown"
            )
        if isinstance(dim, str):
            if dim not in {"?", "unknown"}:
                raise CommunicationContractError(
                    f"shape dimension {dim!r} is not a recognised unknown marker"
                )
            dims.append(None)
        elif dim < 0:
            dims.append(None)
        else:
            dims.append(int(dim))
    return tuple(dims)


def shape_to_json(shape: tuple[int | None, ...] | None) -> list[int | None] | None:
    return None if shape is None else list(shape)


def shape_from_json(value: Any) -> tuple[int | None, ...] | None:
    if value is None:
        return None
    if not isinstance(value, list):
        raise CommunicationContractError("shape must be null or a list")
    return normalise_shape(value)


def parse_tensor(tensor: str) -> tuple[str, int]:
    """Split a full tensor reference into node name and output port."""
    value = tensor[1:] if tensor.startswith("^") else tensor
    match = _TENSOR_RE.match(value)
    if match is None:
        raise CommunicationContractError(f"{tensor!r} is not a tensor reference")
    port_text = match.group("port")
    return match.group("node"), int(port_text) if port_text is not None else 0


def tensor_node(tensor: str) -> str:
    return parse_tensor(tensor)[0]


def tensor_port(tensor: str) -> int:
    return parse_tensor(tensor)[1]


def tensor_ref(node: str, port: int) -> str:
    return f"{node}:{port}"


def canonical_tensor(tensor: str) -> str:
    """Return ``node:port`` even when the GraphDef omitted the ``:0`` suffix."""
    node, port = parse_tensor(tensor)
    return tensor_ref(node, port)


def node_defs(graph_def: Any) -> dict[str, Any]:
    return {node.name: node for node in graph_def.node}


def observed_dtype(node: GraphNode, node_def: Any, port: int) -> str | None:
    """Output dtype of one port, or ``None`` when nothing determines it.

    The node's own ``output_dtypes`` (its ``OutputTypes`` or its customop
    contract) wins. A registered op is then typed by its OpDef: an output
    argument fixes the dtype, names the attribute carrying it, or repeats a
    typed argument, and a reference output keeps TensorFlow's ``_ref`` name.
    An attribute types the operands as often as the result, so its name is
    never read as an output dtype; an unregistered op without ``OutputTypes``
    or a contract therefore stays unknown.
    """
    if port < len(node.output_dtypes):
        return node.output_dtypes[port]
    if node_def is None:
        return None
    return _op_defined_dtype(node_def, port)


#: Operators whose ``shape`` attribute states the shape of their one output.
PLACEHOLDER_OPS = frozenset({"Placeholder", "PlaceholderWithDefault"})

#: TensorFlow keeps the reference type of a dtype this far above its base type.
_REF_TYPE_OFFSET = 100


def _op_def(node_def: Any) -> Any:
    """The OpDef TensorFlow registered for the node's operator, if any."""
    from tensorflow.python.framework import op_def_registry

    return op_def_registry.get(node_def.op)


def _sizing_value(node_def: Any, op_def: Any, name: str) -> Any:
    """The node's attribute ``name``, or the default its OpDef gives it."""
    value = node_def.attr.get(name)
    if value is None:
        value = next(
            (item.default_value for item in op_def.attr
             if item.name == name and item.HasField("default_value")),
            None,
        )
    return value


def _output_width(node_def: Any, op_def: Any, arg: Any) -> int | None:
    """How many outputs one argument has; ``None`` when nothing states it."""
    name = arg.number_attr or arg.type_list_attr
    if not name:
        return 1
    value = _sizing_value(node_def, op_def, name)
    if value is None:
        return None
    return len(value.list.type) if arg.type_list_attr else int(value.i)


def _op_defined_dtype(node_def: Any, port: int) -> str | None:
    """Resolve one output dtype from the OpDef of a registered operator."""
    op_def = _op_def(node_def)
    if op_def is None:
        return None
    index = 0
    for position, arg in enumerate(op_def.output_arg):
        width = _output_width(node_def, op_def, arg)
        if width is None:
            # The attribute sizing this argument is absent and its OpDef gives
            # no default, so the width is unknown. The type it repeats does not
            # depend on the width, which settles every port of a last output
            # argument.
            if position != len(op_def.output_arg) - 1:
                return None
        elif not index <= port < index + width:
            index += width
            continue
        if arg.type_list_attr and width is not None:
            enum = _sizing_value(node_def, op_def, arg.type_list_attr).list.type[port - index]
        else:
            enum = _op_arg_type(node_def, op_def, arg)
        if arg.is_ref and enum and enum < _REF_TYPE_OFFSET:
            enum += _REF_TYPE_OFFSET
        return _dtype_name(enum) if enum else None
    return None


def output_arity(node_def: Any) -> int | None:
    """Outputs a registered node has; ``None`` when an attribute sizing them is unknown."""
    if node_def is None:
        return None
    op_def = _op_def(node_def)
    if op_def is None:
        return None
    widths = [_output_width(node_def, op_def, arg) for arg in op_def.output_arg]
    return None if None in widths else sum(widths)


def _op_arg_type(node_def: Any, op_def: Any, arg: Any) -> int | None:
    if arg.type:
        return int(arg.type)
    if not arg.type_attr:
        return None
    attr = node_def.attr.get(arg.type_attr)
    if attr is not None and attr.type:
        return int(attr.type)
    for attr_def in op_def.attr:
        if attr_def.name != arg.type_attr:
            continue
        if attr_def.HasField("default_value") and attr_def.default_value.type:
            return int(attr_def.default_value.type)
    return None


def _dtype_name(enum: int) -> str | None:
    from tensorflow.python.framework import dtypes

    try:
        return dtypes.as_dtype(enum).name
    except TypeError:
        return None


def observed_shape(
    node: GraphNode, node_def: Any, port: int
) -> tuple[int | None, ...] | None:
    """The recorded shape of one port, else the shape a placeholder declares."""
    if port < len(node.output_shapes):
        return normalise_shape(node.output_shapes[port])
    if node_def is None or port != 0 or node.op not in PLACEHOLDER_OPS:
        # Another operator's ``shape`` attribute describes an input or a
        # variable, as CollectiveGather's does, not this output.
        return None
    placeholder_shape = node_def.attr.get("shape")
    if placeholder_shape is not None and placeholder_shape.HasField("shape"):
        proto = placeholder_shape.shape
        if proto.unknown_rank:
            return None
        return tuple(
            dim.size if dim.size >= 0 else None for dim in proto.dim
        )
    return None


def tensor_signature(
    view: GraphView,
    defs: Mapping[str, Any],
    tensor: str,
    *,
    fallback_dtype: str | None = None,
    fallback_evidence: str = "observed",
) -> tuple[str, tuple[int | None, ...] | None, str]:
    """Read tensor facts, checking existence and any known port bound first."""
    name, port = parse_tensor(tensor)
    node = view.node(name)
    if node is None:
        raise CommunicationContractError(
            f"{tensor!r} references unknown node {name!r}"
        )
    node_def = defs.get(name)
    arity = output_arity(node_def)
    if arity is None and node.output_dtypes:
        arity = len(node.output_dtypes)
    if arity is not None and port >= arity:
        raise CommunicationContractError(
            f"{tensor!r} requests port {port}, but {node.op!r} exposes {arity} output(s)"
        )
    dtype = observed_dtype(node, node_def, port)
    shape = observed_shape(node, node_def, port)
    if dtype is not None:
        return dtype, shape, "observed"
    if fallback_dtype is not None:
        return fallback_dtype, shape, fallback_evidence
    raise CommunicationContractError(
        f"{tensor!r} has no observable dtype; the communication contract "
        "must not invent one"
    )


def merge_tensor_shapes(
    left: tuple[int | None, ...] | None,
    right: tuple[int | None, ...] | None,
    tensor: str,
) -> tuple[int | None, ...] | None:
    """Combine independent shape facts while retaining all known dimensions."""
    if left is None:
        return right
    if right is None:
        return left
    if len(left) != len(right) or any(
        a is not None and b is not None and a != b for a, b in zip(left, right)
    ):
        raise CommunicationContractError(f"tensor {tensor!r} has conflicting shape evidence")
    return tuple(a if a is not None else b for a, b in zip(left, right))


def dtype_supported(dtype: str) -> bool:
    from annc_partition.communication.plan import SUPPORTED_DTYPES

    return dtype in SUPPORTED_DTYPES


def serialisable_dtype(dtype: str) -> bool:
    """Reject handles that must not be interpreted as tensors on the wire."""
    return dtype not in {"resource", "variant", "ref"} and not dtype.endswith("_ref")
