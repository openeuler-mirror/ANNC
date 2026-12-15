"""Communication operator description: the vocabulary a description is written in.

At ``target`` granularity the planner hands this stage an operator-independent
plan plus one JSON file that names everything this stage materialises: the
caller-side operator and its attributes, the generated node-name convention
and the callee-side entry chain. No code in this package spells an operator,
attribute or node name of its own; the description is the only place they
live, and this module is its only reader.

The parts that need nothing else come first: the AttrValue fields a described
attribute may occupy and how a value goes in and comes back out, the
TensorFlow node-name rule, the two placeholders of a template, and JSON
decoding that refuses a repeated key or a non-standard number.
"""

from __future__ import annotations

import json
import re
from typing import Any

from annc_partition.common.errors import CommunicationContractError
from annc_partition.communication.tensors import tensor_shape_proto

TYPE = "type"
INT = "int"
BOOL = "bool"
STRING = "string"
LIST_TYPE = "list(type)"
LIST_STRING = "list(string)"
LIST_SHAPE = "list(shape)"
#: AttrValue fields a described attribute may occupy.
PROTOS = (TYPE, INT, BOOL, STRING, LIST_TYPE, LIST_STRING, LIST_SHAPE)
#: The AttrValue field each ``proto`` names.
_PROTO_FIELDS = {
    TYPE: "type",
    INT: "i",
    BOOL: "b",
    STRING: "s",
    LIST_TYPE: "list",
    LIST_STRING: "list",
    LIST_SHAPE: "list",
}

#: The two placeholders a template may contain.
TEMPLATE_FIELDS = ("caller", "callee")
#: TensorFlow's own rule for a node name (``python/framework/ops.py``).
NODE_NAME_PATTERN = r"^[A-Za-z0-9.][A-Za-z0-9_.\\/>-]*$"
_NODE_NAME = re.compile(NODE_NAME_PATTERN)


def is_node_name(value: Any) -> bool:
    """Whether ``value`` is a name TensorFlow accepts for a node."""
    return isinstance(value, str) and _NODE_NAME.fullmatch(value) is not None


def call_node_name(prefix: str, call_id: str) -> str:
    """The generated node name for one call id."""
    return f"{prefix}{call_id}"


def append_suffix(tensor: str, suffix: str) -> str:
    """Append the described suffix after the complete tensor reference.

    Tensor names may already end in a port (``node:1``); the suffix is a
    separate addition, so ``node:1`` stays distinct as ``node:1<suffix>``.
    """
    return f"{tensor}{suffix}"


def render_template(template: str, *, caller: str, callee: str) -> str:
    """Replace the two placeholders of a template with the call's targets."""
    return template.replace("{caller}", caller).replace("{callee}", callee)


def set_attr(attr_value: Any, proto: str, value: Any) -> None:
    """Write ``value`` into a NodeDef ``AttrValue`` following ``proto``."""
    if proto == TYPE:
        attr_value.type = _enum_of(value)
    elif proto == INT:
        attr_value.i = value
    elif proto == BOOL:
        attr_value.b = value
    elif proto == STRING:
        attr_value.s = value.encode("utf-8")
    elif proto in (LIST_TYPE, LIST_STRING, LIST_SHAPE):
        # Mark the list present even when it is empty so the attribute keeps
        # its field on the wire.
        attr_value.list.SetInParent()
        if proto == LIST_TYPE:
            attr_value.list.type.extend(_enum_of(item) for item in value)
        elif proto == LIST_STRING:
            attr_value.list.s.extend(item.encode("utf-8") for item in value)
        else:
            for shape in value:
                attr_value.list.shape.add().CopyFrom(tensor_shape_proto(shape))
    else:
        raise CommunicationContractError(f"unsupported attribute proto {proto!r}")


def read_attr(attr_value: Any, proto: str, *, label: str) -> Any:
    """Read a NodeDef attribute back in the plan's normalised form."""
    field = attr_value.WhichOneof("value")
    expected = _PROTO_FIELDS[proto]
    if field != expected:
        raise CommunicationContractError(
            f"{label} occupies AttrValue field {field!r}; the description "
            f"declares {expected!r}"
        )
    if proto == TYPE:
        return _name_of(attr_value.type)
    if proto == INT:
        return attr_value.i
    if proto == BOOL:
        return bool(attr_value.b)
    if proto == STRING:
        return attr_value.s.decode("utf-8")
    if proto == LIST_TYPE:
        return tuple(_name_of(item) for item in attr_value.list.type)
    if proto == LIST_STRING:
        return tuple(item.decode("utf-8") for item in attr_value.list.s)
    return tuple(_shape_from_proto(item) for item in attr_value.list.shape)


def _shape_from_proto(proto: Any) -> tuple[int | None, ...] | None:
    if proto.unknown_rank:
        return None
    return tuple(dim.size if dim.size >= 0 else None for dim in proto.dim)


def _enum_of(name: str) -> int:
    """The DataType enum of one dtype name."""
    from tensorflow.python.framework import dtypes

    return dtypes.as_dtype(name).as_datatype_enum


def _name_of(enum: int) -> str:
    """The dtype name of one DataType enum."""
    from tensorflow.python.framework import dtypes

    return dtypes.as_dtype(enum).name


def decode_standard_json(raw: bytes, label: str) -> Any:
    """Decode UTF-8 JSON without a repeated key or a non-standard number."""
    try:
        return json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_unique_keys,
            parse_constant=_standard_numbers_only,
        )
    except (UnicodeDecodeError, ValueError) as exc:
        raise CommunicationContractError(f"{label} is not valid JSON ({exc})") from exc


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Decode a JSON object, refusing a key that appears more than once."""
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate object key {key!r}")
        result[key] = value
    return result


def _standard_numbers_only(name: str) -> None:
    """Refuse the non-standard ``NaN`` and ``Infinity`` literals."""
    raise ValueError(f"{name} is not standard JSON")
