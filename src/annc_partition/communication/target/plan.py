"""Immutable, operator-independent communication contract for target granularity."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, fields
from typing import Any

from annc_partition.common.errors import CommunicationContractError, stable_json_bytes
from annc_partition.reader.interface import InterfaceTensor, ModelInterfaceSpec
from annc_partition.reader.tensors import merge_tensor_shapes, serialisable_dtype, shape_to_json

TARGET_SCHEMA_VERSION = 3


def _object(value: Any, cls: type, *extra: str) -> None:
    expected = {field.name for field in fields(cls)} | set(extra)
    if not isinstance(value, dict):
        raise CommunicationContractError(f"{cls.__name__} must be an object")
    if value.keys() != expected:
        raise CommunicationContractError(
            f"{cls.__name__} missing fields {sorted(expected - value.keys())}, "
            f"unexpected fields {sorted(value.keys() - expected)}"
        )


def _array(value: Any, field: str) -> list:
    if not isinstance(value, list):
        raise CommunicationContractError(f"{field} must be a list")
    return value


def _string(value: Any, field: str) -> None:
    if not isinstance(value, str) or not value:
        raise CommunicationContractError(f"{field} must be a non-empty string")


def _node(value: Any) -> None:
    _string(value, "node")
    if value.startswith("^") or ":" in value:
        raise CommunicationContractError("expected a node name without '^' or port")


def _index(value: Any) -> None:
    if type(value) is not int or value < 0:
        raise CommunicationContractError("input index must be a non-negative integer")


def _ordered(items: tuple, field: str) -> None:
    if not isinstance(items, tuple) or any(a >= b for a, b in zip(items, items[1:])):
        raise CommunicationContractError(f"{field} must be sorted and unique")


def _tensor(item: BoundaryTensor | InterfaceTensor) -> None:
    _string(item.name, "name")
    _string(item.dtype, "dtype")
    _string(item.tensor, "tensor")
    if not re.fullmatch(r"[^:^]+:(0|[1-9][0-9]*)", item.tensor):
        raise CommunicationContractError("tensor must be a canonical node:port reference")
    if item.evidence not in ("observed", "declared"):
        raise CommunicationContractError("invalid tensor evidence")
    if item.shape is not None and (
        not isinstance(item.shape, tuple)
        or any(dim is not None and (type(dim) is not int or dim < 0) for dim in item.shape)
    ):
        raise CommunicationContractError("shape dimensions must be non-negative integers or null")


@dataclass(frozen=True, order=True)
class TensorConsumerRef:
    """Index in the original NodeDef.input, including control inputs."""

    node: str
    index: int

    def __post_init__(self) -> None:
        _node(self.node)
        _index(self.index)

    def to_json_dict(self) -> dict[str, Any]:
        return {"node": self.node, "index": self.index}

    @classmethod
    def from_json_dict(cls, value: Any) -> TensorConsumerRef:
        _object(value, cls)
        return cls(**value)


@dataclass(frozen=True, order=True)
class ControlEdgeRef:
    """Original control dependency with its consumer slot."""

    source: str
    target: str
    index: int

    def __post_init__(self) -> None:
        _node(self.source)
        _node(self.target)
        _index(self.index)

    def to_json_dict(self) -> dict[str, Any]:
        return {"source": self.source, "target": self.target, "index": self.index}

    @classmethod
    def from_json_dict(cls, value: Any) -> ControlEdgeRef:
        _object(value, cls)
        return cls(**value)


@dataclass(frozen=True)
class BoundaryTensor:
    """One original tensor and all of its uses across this boundary."""

    name: str
    tensor: str
    dtype: str
    shape: tuple[int | None, ...] | None
    evidence: str
    consumers: tuple[TensorConsumerRef, ...] = ()
    public_names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _tensor(self)
        if not serialisable_dtype(self.dtype):
            raise CommunicationContractError(
                f"boundary tensor {self.tensor!r} has unsupported dtype {self.dtype!r}"
            )
        if self.name != self.tensor.split(":")[0]:
            raise CommunicationContractError("name must match the tensor producer")
        for alias in self.public_names:
            _string(alias, "public_names")
        _ordered(self.public_names, "public_names")
        _ordered(self.consumers, "consumers")
        if not self.consumers and not self.public_names:
            raise CommunicationContractError("tensor has no consumer or public binding")

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "name": self.name, "tensor": self.tensor, "dtype": self.dtype,
            "shape": shape_to_json(self.shape), "evidence": self.evidence,
            "consumers": [item.to_json_dict() for item in self.consumers],
            "public_names": list(self.public_names),
        }

    @classmethod
    def from_json_dict(cls, value: Any) -> BoundaryTensor:
        _object(value, cls)
        shape = value["shape"]
        return cls(
            name=value["name"], tensor=value["tensor"], dtype=value["dtype"],
            shape=None if shape is None else tuple(_array(shape, "shape")),
            evidence=value["evidence"],
            consumers=tuple(
                TensorConsumerRef.from_json_dict(item)
                for item in _array(value["consumers"], "consumers")
            ),
            public_names=tuple(_array(value["public_names"], "public_names")),
        )


@dataclass(frozen=True)
class TargetCall:
    """One logical invocation, with ordered data and separate control edges."""

    id: str
    caller: str
    callee: str
    nodes: tuple[str, ...]
    inputs: tuple[BoundaryTensor, ...]
    outputs: tuple[BoundaryTensor, ...]
    control_inputs: tuple[ControlEdgeRef, ...]
    control_outputs: tuple[ControlEdgeRef, ...]

    def __post_init__(self) -> None:
        for key in ("id", "caller", "callee"):
            _string(getattr(self, key), key)
        if self.caller == self.callee or not self.nodes:
            raise CommunicationContractError("call requires distinct targets and nonempty nodes")
        for name in self.nodes:
            _node(name)
        _ordered(self.nodes, "nodes")
        if not self.outputs and not self.control_outputs:
            raise CommunicationContractError("call must expose a tensor or control output")
        members = frozenset(self.nodes)
        slots = set()
        for incoming, tensors, controls in (
            (True, self.inputs, self.control_inputs),
            (False, self.outputs, self.control_outputs),
        ):
            if not isinstance(tensors, tuple):
                raise CommunicationContractError("boundary tensors must be a tuple")
            _ordered(tuple(item.tensor for item in tensors), "boundary tensors")
            _ordered(controls, "control edges")
            for item in tensors:
                # A public feed can be assigned to the callee itself.
                if incoming and item.name in members and not item.public_names:
                    raise CommunicationContractError("internal input must be a public feed")
                if not incoming and item.name not in members:
                    raise CommunicationContractError("wrong tensor producer side")
                for consumer in item.consumers:
                    if (consumer.node in members) != incoming:
                        raise CommunicationContractError("wrong tensor consumer side")
                    _claim_slot(slots, consumer.node, consumer.index)
            for edge in controls:
                if (edge.target in members) != incoming or (edge.source in members) == incoming:
                    raise CommunicationContractError("control edge has wrong direction")
                _claim_slot(slots, edge.target, edge.index)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "caller": self.caller, "callee": self.callee,
            "nodes": list(self.nodes),
            "inputs": [item.to_json_dict() for item in self.inputs],
            "outputs": [item.to_json_dict() for item in self.outputs],
            "control_inputs": [edge.to_json_dict() for edge in self.control_inputs],
            "control_outputs": [edge.to_json_dict() for edge in self.control_outputs],
        }

    @classmethod
    def from_json_dict(cls, value: Any) -> TargetCall:
        _object(value, cls)

        def items(key: str, kind: type) -> tuple:
            return tuple(kind.from_json_dict(item) for item in _array(value[key], key))

        return cls(
            id=value["id"], caller=value["caller"], callee=value["callee"],
            nodes=tuple(_array(value["nodes"], "nodes")),
            inputs=items("inputs", BoundaryTensor),
            outputs=items("outputs", BoundaryTensor),
            control_inputs=items("control_inputs", ControlEdgeRef),
            control_outputs=items("control_outputs", ControlEdgeRef),
        )


def _claim_slot(slots: set[tuple[str, int]], node: str, index: int) -> None:
    if (node, index) in slots:
        raise CommunicationContractError(f"duplicate consumer slot {node}[{index}]")
    slots.add((node, index))


@dataclass(frozen=True)
class TargetCommunicationPlan:
    """Static target contract. Each non-host target owns one logical call."""

    graph_sha256: str
    partition_spec_sha256: str
    tags: tuple[str, ...]
    host: str
    interface: ModelInterfaceSpec
    calls: tuple[TargetCall, ...]
    schema_version: int = TARGET_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != TARGET_SCHEMA_VERSION:
            raise CommunicationContractError(f"schema_version must be {TARGET_SCHEMA_VERSION}")
        for digest in (self.graph_sha256, self.partition_spec_sha256):
            if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
                raise CommunicationContractError("expected a lowercase SHA256 digest")
        if not isinstance(self.tags, tuple):
            raise CommunicationContractError("tags must be a tuple")
        for tag in self.tags:
            _string(tag, "tag")
        _ordered(self.tags, "tags")
        _string(self.host, "host")
        if not isinstance(self.calls, tuple) or not self.calls:
            raise CommunicationContractError("expected a nonempty tuple of calls")
        if len({c.id for c in self.calls}) != len(self.calls):
            raise CommunicationContractError("expected nonempty calls with unique ids")
        _ordered(tuple(c.callee for c in self.calls), "callees")
        for call in self.calls:
            if call.caller != self.host:
                raise CommunicationContractError("call caller must match plan host")
        _string(self.interface.signature_name, "signature_name")
        if self.interface.source not in ("signature", "explicit"):
            raise CommunicationContractError("unsupported interface source")
        for direction in ("inputs", "outputs"):
            public = getattr(self.interface, direction)
            if not isinstance(public, tuple) or not public:
                raise CommunicationContractError(f"interface.{direction} cannot be empty")
            for item in public:
                _tensor(item)
            _ordered(tuple(item.name for item in public), "interface names")
            aliases = {item.name: item for item in public}
            for call in self.calls:
                for item in getattr(call, direction):
                    shape = item.shape
                    for name in item.public_names:
                        alias = aliases.get(name)
                        if alias is None or alias.tensor != item.tensor:
                            raise CommunicationContractError("public_names differ from interface")
                        if alias.dtype != item.dtype:
                            raise CommunicationContractError("public alias dtype differs from boundary")
                        shape = merge_tensor_shapes(shape, alias.shape, item.tensor)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "granularity": "target",
            "deployable": False,
            "graph_sha256": self.graph_sha256,
            "partition_spec_sha256": self.partition_spec_sha256,
            "host": self.host,
            "tags": list(self.tags),
            "interface": self.interface.to_json_dict(),
            "calls": [call.to_json_dict() for call in self.calls],
        }

    def serialize(self) -> bytes:
        return stable_json_bytes(self.to_json_dict())

    def sha256(self) -> str:
        return hashlib.sha256(self.serialize()).hexdigest()

    @classmethod
    def from_json_dict(cls, value: Any) -> TargetCommunicationPlan:
        _object(value, cls, "granularity", "deployable")
        if value["granularity"] != "target" or value["deployable"] is not False:
            raise CommunicationContractError("expected granularity=target and deployable=false")
        interface = value["interface"]
        _object(interface, ModelInterfaceSpec)
        for direction in ("inputs", "outputs"):
            for item in _array(interface[direction], direction):
                _object(item, InterfaceTensor)
        resolved = ModelInterfaceSpec.from_json_dict(interface)
        if resolved.to_json_dict() != interface:
            raise CommunicationContractError("noncanonical interface tensor shape")
        return cls(
            schema_version=value["schema_version"],
            graph_sha256=value["graph_sha256"],
            partition_spec_sha256=value["partition_spec_sha256"],
            host=value["host"],
            tags=tuple(_array(value["tags"], "tags")),
            interface=resolved,
            calls=tuple(TargetCall.from_json_dict(c) for c in _array(value["calls"], "calls")),
        )

    @classmethod
    def from_bytes(cls, data: bytes) -> TargetCommunicationPlan:
        try:
            value = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CommunicationContractError(f"invalid plan JSON ({exc})") from exc
        return cls.from_json_dict(value)
