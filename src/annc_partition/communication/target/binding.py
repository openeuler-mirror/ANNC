"""Bind one logical boundary to ordered entry fields and physical caller inputs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from annc_partition.common.errors import CommunicationContractError
from annc_partition.reader.graph import _input_dtypes
from annc_partition.reader.tensors import _op_defined_dtype, output_arity, serialisable_dtype

from .op_spec import (
    CALL_INPUT_DTYPES, CALL_INPUT_NAMES, CALL_INPUT_TENSORS,
    ENTRY_OUTPUT_DTYPES, ENTRY_OUTPUT_NAMES, ENTRY_OUTPUT_SHAPES,
    INPUT_DTYPES, INPUT_SHAPES, INPUT_TENSORS,
    AttributeSpec, BindingRef, CommunicationOpSpec, InputAlias,
    attribute_value, call_node_name, set_attr,
)
from .plan import BoundaryTensor, TargetCall


@dataclass(frozen=True)
class CallInput:
    tensor: str
    dtype: str
    name: str


def _auto_name(tensor: str) -> str:
    return "_".join(tensor.rsplit(":", 1))


def _unique(names: tuple[str, ...], label: str) -> tuple[str, ...]:
    if len(set(names)) != len(names):
        raise CommunicationContractError(f"{label} contains duplicate field names")
    return names


@dataclass(frozen=True)
class InputLayout:
    """The plan stays canonical. Only these views are ordered for the protocol."""

    boundary: tuple[BoundaryTensor, ...]
    caller: tuple[CallInput, ...]
    helpers: tuple[Any, ...]
    aliases: dict[str, InputAlias]

    def value(self, call: TargetCall, attr: AttributeSpec, option: Any = None) -> Any:
        source = attr.source
        if source == CALL_INPUT_NAMES:
            return tuple(item.name for item in self.caller)
        if source == CALL_INPUT_TENSORS:
            return tuple(item.tensor for item in self.caller)
        if source == CALL_INPUT_DTYPES:
            return tuple(item.dtype for item in self.caller)
        if source == ENTRY_OUTPUT_NAMES:
            overrides = {
                rule.tensor: rule.suffix for rule in attr.suffix_overrides
                if not rule.optional or rule.tensor in self.aliases
            }
            unknown = overrides.keys() - self.aliases.keys()
            if unknown:
                raise CommunicationContractError(f"unknown suffix_overrides tensors: {sorted(unknown)}")
            names = tuple(
                a.entry_name or (a.call_name + overrides.get(a.tensor, attr.suffix or ""))
                for a in self.aliases.values()
            )
            return _unique(names, attr.name)
        if source in (INPUT_DTYPES, ENTRY_OUTPUT_DTYPES):
            return tuple(item.dtype for item in self.boundary)
        if source in (INPUT_SHAPES, ENTRY_OUTPUT_SHAPES):
            return tuple(item.shape for item in self.boundary)
        if source == INPUT_TENSORS:
            return tuple(item.tensor + (attr.suffix or "") for item in self.boundary)
        return attribute_value(call, attr, option)


def _check_helper(node: Any, types: dict[str, str], protos: dict[str, str]) -> None:
    """Resolve registered stateless op signatures without importing or running a graph."""
    from tensorflow.python.framework import op_def_registry

    op = op_def_registry.get(node.op)
    if op is None or op.is_stateful:
        raise CommunicationContractError(f"{node.name}: expected a registered stateless op")
    attrs = {a.name: a for a in op.attr}
    for key, attr in attrs.items():
        value = node.attr.get(key)
        if value is None:
            if not attr.HasField("default_value"):
                raise CommunicationContractError(f"{node.name}: missing attribute {key}")
            continue
        if protos[key] != attr.type:
            raise CommunicationContractError(f"{node.name}: invalid attribute type for {key}")
        if attr.has_minimum and attr.type == "int" and value.i < attr.minimum:
            raise CommunicationContractError(f"{node.name}: {key} below required minimum")
        allowed = attr.allowed_values.list.type
        if attr.type == "type" and allowed and value.type not in allowed:
            raise CommunicationContractError(f"{node.name}: unsupported dtype for {key}")
    unknown = {name for name in node.attr if not name.startswith("_")} - attrs.keys()
    if unknown:
        raise CommunicationContractError(f"{node.name}: unknown attributes {sorted(unknown)}")
    if node.op == "Const" and node.attr["value"].tensor.dtype != node.attr["dtype"].type:
        raise CommunicationContractError(f"{node.name}: tensor literal differs from dtype")
    for arg in op.input_arg:
        if not arg.number_attr:
            continue
        count = node.attr.get(arg.number_attr, attrs[arg.number_attr].default_value)
        if count.i > len(node.input):
            raise CommunicationContractError(f"{node.name}: input count exceeds available inputs")
    expected_types = _input_dtypes(node)
    if tuple(types[t] for t in node.input) != expected_types:
        raise CommunicationContractError(f"{node.name}: inputs must match {expected_types}")
    count = output_arity(node)
    if not count:
        raise CommunicationContractError(f"{node.name}: cannot resolve output ports")


def bind_inputs(call: TargetCall, spec: CommunicationOpSpec) -> InputLayout:
    boundary = {item.tensor: item for item in call.inputs}
    if spec.input_order is not None:
        if set(spec.input_order) != boundary.keys():
            raise CommunicationContractError("input_order must cover exactly the boundary tensors")
        boundary = {ref: boundary[ref] for ref in spec.input_order}
    configured = {a.tensor: a for a in spec.input_aliases}
    unknown = configured.keys() - boundary.keys()
    if unknown:
        raise CommunicationContractError(f"unknown input_aliases tensors: {sorted(unknown)}")
    aliases = {}
    inputs = []
    for ref, item in boundary.items():
        alias = configured.get(ref)
        name = (alias and alias.call_name) or _auto_name(ref)
        aliases[ref] = InputAlias(ref, name, alias.entry_name if alias else None)
        inputs.append(CallInput(ref, item.dtype, name))

    helpers, types = _helpers(call, spec, boundary)
    for extra in sorted(spec.call_op.extra_inputs, key=lambda x: x.position):
        if extra.position > len(inputs):
            raise CommunicationContractError(f"extra input position {extra.position} out of range")
        inputs.insert(extra.position, CallInput(
            extra.tensor, types[extra.tensor], extra.name or _auto_name(extra.tensor)
        ))
    _unique(tuple(item.name for item in inputs), "call inputs")
    layout = InputLayout(tuple(boundary.values()), tuple(inputs), helpers, aliases)
    # Validate the description even when a call has no data and emits no entry.
    for node in spec.entry.nodes:
        for attr in node.attributes:
            if attr.source == ENTRY_OUTPUT_NAMES:
                layout.value(call, attr)
    return layout


def _helpers(
    call: TargetCall, spec: CommunicationOpSpec, boundary: dict[str, BoundaryTensor]
) -> tuple[tuple[Any, ...], dict[str, str]]:
    from tensorflow.core.framework import node_def_pb2

    built = {}
    types = {ref: item.dtype for ref, item in boundary.items()}
    reserved = {item.name for item in boundary.values()}
    reserved.add(call_node_name(spec.call_op.node_name_prefix, call.id))

    def resolve(ref: str) -> str:
        name, port = ref.rsplit(":", 1)
        dtype = _op_defined_dtype(built[name], int(port))
        if not dtype or not serialisable_dtype(dtype):
            raise CommunicationContractError(f"unknown or unsupported helper output {ref!r}")
        types[ref] = dtype
        return ref

    for helper in spec.call_op.nodes:
        if helper.name in reserved:
            raise CommunicationContractError(f"caller node name collision: {helper.name}")
        node = node_def_pb2.NodeDef(name=helper.name, op=helper.op, device=helper.device or "")
        for ref in helper.inputs:
            if isinstance(ref, BindingRef):
                if ref.tensor not in boundary:
                    raise CommunicationContractError(f"{helper.name}: unknown binding {ref.tensor!r}")
                node.input.append(ref.tensor)
            else:
                node.input.append(resolve(ref))
        for attr in helper.attributes:
            set_attr(node.attr[attr.name], attr.proto, attr.const)
        _check_helper(node, types, {attr.name: attr.proto for attr in helper.attributes})
        built[node.name] = node
    for extra in spec.call_op.extra_inputs:
        resolve(extra.tensor)
    return tuple(built.values()), types
