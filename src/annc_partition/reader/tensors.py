"""Static tensor identity and dtype/shape observations shared by all blocks."""

from __future__ import annotations

import re
from typing import Any, Mapping

from annc_partition.common.errors import CommunicationContractError
from annc_partition.reader.graph import GraphNode, GraphView, OpCategory

_TENSOR_RE = re.compile(r"^(?P<node>[^:]+)(?::(?P<port>\d+))?$")

#: Output dtype attributes ordered by specificity: Cast keeps its input dtype
#: in ``T`` while the result dtype lives in ``DstT``.
_OUTPUT_DTYPE_ATTRS = ("DstT", "out_type", "Tout", "dtype", "T")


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
    if port < len(node.output_dtypes):
        return node.output_dtypes[port]
    if node_def is None:
        return None
    if port == 0:
        for attr_name in _OUTPUT_DTYPE_ATTRS:
            attr = node_def.attr.get(attr_name)
            if attr is not None and attr.type:
                return _dtype_name(attr.type)
    return _op_defined_dtype(node_def, port)


def _op_defined_dtype(node_def: Any, port: int) -> str | None:
    """Resolve one output dtype from the registered OpDef."""
    from tensorflow.python.framework import op_def_registry

    op_def = op_def_registry.get(node_def.op)
    if op_def is None:
        return None
    index = 0
    for arg in op_def.output_arg:
        if arg.number_attr:
            attr = node_def.attr.get(arg.number_attr)
            if attr is None:
                return None
            count = int(attr.i)
        elif arg.type_list_attr:
            attr = node_def.attr.get(arg.type_list_attr)
            if attr is None:
                return None
            values = list(attr.list.type)
            if index <= port < index + len(values):
                return _dtype_name(values[port - index])
            index += len(values)
            continue
        else:
            count = 1
        if index <= port < index + count:
            enum = _op_arg_type(node_def, op_def, arg)
            return _dtype_name(enum) if enum else None
        index += count
    return None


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
    if port < len(node.output_shapes):
        return normalise_shape(node.output_shapes[port])
    if node_def is None:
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


def _consumer_dtype(node_def: Any, op_def: Any, port: int) -> str | None:
    """Look up a flat data-input index across scalar and variadic OpDef arguments."""
    for arg in op_def.input_arg:
        width = 1
        if arg.number_attr or arg.type_list_attr:
            name = arg.number_attr or arg.type_list_attr
            attr = node_def.attr.get(name)
            if attr is None:
                attr = next(
                    (a.default_value for a in op_def.attr
                     if a.name == name and a.HasField("default_value")),
                    None,
                )
            if attr is None:
                return None
            width = attr.i if arg.number_attr else len(attr.list.type)
        if port < width:
            if arg.is_ref:
                return "ref"
            if arg.type_list_attr:
                return _dtype_name(attr.list.type[port])
            enum = _op_arg_type(node_def, op_def, arg)
            return _dtype_name(enum) if enum else None
        port -= width
    return None


def boundary_dtype(
    view: GraphView, defs: Mapping[str, Any], node: GraphNode, port: int
) -> str | None:
    """Resolve one wire dtype, checking custom outputs against their data consumers."""
    if node.category != OpCategory.CUSTOM:
        return observed_dtype(node, defs.get(node.name), port)

    from tensorflow.python.framework import op_def_registry

    types = set()
    if node.output_dtypes:
        if port >= len(node.output_dtypes):
            return None
        types.add(node.output_dtypes[port])
    for edge in view.outgoing(node.name):
        if edge.control or tensor_port(edge.tensor) != port:
            continue
        consumer = view.nodes[edge.target]
        if consumer.input_dtypes:
            if edge.index >= len(consumer.input_dtypes):
                return None
            types.add(consumer.input_dtypes[edge.index])
        op_def = op_def_registry.get(consumer.op)
        if op_def is not None:
            dtype = _consumer_dtype(defs[edge.target], op_def, edge.index)
            if dtype is not None:
                types.add(dtype)
    return next(iter(types)) if len(types) == 1 else None


def tensor_signature(
    view: GraphView,
    defs: Mapping[str, Any],
    tensor: str,
) -> tuple[str, tuple[int | None, ...] | None, str]:
    """Resolve dtype and shape without loading the graph.

    The dtype must be observable in node attributes. Shape may stay ``None``
    for an unknown rank and may contain ``None`` dimensions.
    """
    name, port = parse_tensor(tensor)
    node = view.node(name)
    if node is None:
        raise CommunicationContractError(
            f"{tensor!r} references unknown node {name!r}"
        )
    dtype = boundary_dtype(view, defs, node, port)
    if dtype is None:
        raise CommunicationContractError(
            f"{tensor!r} has no observable dtype; the communication contract "
            "must not invent one"
        )
    shape = observed_shape(node, defs.get(name), port)
    return dtype, shape, "observed"


def dtype_supported(dtype: str) -> bool:
    from annc_partition.communication.plan import SUPPORTED_DTYPES

    return dtype in SUPPORTED_DTYPES


def serialisable_dtype(dtype: str) -> bool:
    """Reject handles that must not be interpreted as tensors on the wire."""
    return dtype not in {"resource", "variant", "ref"}
