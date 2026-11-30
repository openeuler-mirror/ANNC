"""Immutable communication contracts: interface, regions, calls and plan."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from annc_partition.common.errors import CommunicationContractError, stable_json_bytes
from annc_partition.reader.interface import InterfaceTensor, ModelInterfaceSpec
from annc_partition.reader.tensors import (
    normalise_shape,
    shape_from_json,
    shape_to_json,
)

SCHEMA_VERSION = 2

#: Wire dtypes the first gRPC implementation must support end to end.
SUPPORTED_DTYPES = frozenset({"float32", "int32", "int64", "bool", "string"})

#: Keys that would bind a plan to one deployment environment.
FORBIDDEN_PLAN_KEYS = frozenset(
    {
        "address",
        "credential",
        "credentials",
        "endpoint",
        "endpoints",
        "password",
        "security",
        "server",
        "timeout",
        "timeout_ms",
        "tls",
        "token",
        "transport",
    }
)


@dataclass(frozen=True)
class TensorConsumer:
    """One graph input position that consumes a contract tensor."""

    node: str
    index: int
    control: bool = False

    def sort_key(self) -> tuple[str, int, bool]:
        return (self.node, self.index, self.control)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "node": self.node,
            "index": self.index,
            "control": self.control,
        }

    @classmethod
    def from_json_dict(cls, payload: Any) -> "TensorConsumer":
        if not isinstance(payload, dict):
            raise CommunicationContractError("consumer must be an object")
        return cls(
            node=_required_str(payload, "node", "consumer"),
            index=_required_int(payload, "index", "consumer"),
            control=bool(payload.get("control", False)),
        )


@dataclass(frozen=True)
class RegionTensor:
    """One unique source tensor that crosses or exposes a region boundary."""

    tensor: str
    dtype: str
    shape: tuple[int | None, ...] | None
    evidence: str

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "tensor": self.tensor,
            "dtype": self.dtype,
            "shape": shape_to_json(self.shape),
            "evidence": self.evidence,
        }

    @classmethod
    def from_json_dict(cls, payload: Any) -> "RegionTensor":
        if not isinstance(payload, dict):
            raise CommunicationContractError("region tensor must be an object")
        return cls(
            tensor=_required_str(payload, "tensor", "region tensor"),
            dtype=_required_str(payload, "dtype", "region tensor"),
            shape=shape_from_json(payload.get("shape")),
            evidence=_required_str(payload, "evidence", "region tensor"),
        )


@dataclass(frozen=True)
class InvocationRegion:
    """Smallest remote scheduling unit: one weak component on one target."""

    target: str
    anchor: str
    nodes: tuple[str, ...]
    inputs: tuple[RegionTensor, ...]
    outputs: tuple[RegionTensor, ...]

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "anchor": self.anchor,
            "nodes": list(self.nodes),
            "inputs": [item.to_json_dict() for item in self.inputs],
            "outputs": [item.to_json_dict() for item in self.outputs],
        }

    @classmethod
    def from_json_dict(cls, payload: Any) -> "InvocationRegion":
        if not isinstance(payload, dict):
            raise CommunicationContractError("region must be an object")
        nodes = payload.get("nodes")
        inputs = payload.get("inputs")
        outputs = payload.get("outputs")
        if not all(isinstance(item, list) for item in (nodes, inputs, outputs)):
            raise CommunicationContractError(
                "region.nodes, region.inputs and region.outputs must be lists"
            )
        return cls(
            target=_required_str(payload, "target", "region"),
            anchor=_required_str(payload, "anchor", "region"),
            nodes=tuple(_required_str_value(name, "region.nodes") for name in nodes),
            inputs=tuple(RegionTensor.from_json_dict(item) for item in inputs),
            outputs=tuple(RegionTensor.from_json_dict(item) for item in outputs),
        )


@dataclass(frozen=True)
class CallInput:
    """One ordered caller-to-callee tensor."""

    name: str
    caller_tensor: str
    callee_tensor: str
    dtype: str
    shape: tuple[int | None, ...] | None
    evidence: str
    consumers: tuple[TensorConsumer, ...]

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "caller_tensor": self.caller_tensor,
            "callee_tensor": self.callee_tensor,
            "dtype": self.dtype,
            "shape": shape_to_json(self.shape),
            "evidence": self.evidence,
            "consumers": [item.to_json_dict() for item in self.consumers],
        }

    @classmethod
    def from_json_dict(cls, payload: Any) -> "CallInput":
        if not isinstance(payload, dict):
            raise CommunicationContractError("call input must be an object")
        consumers = payload.get("consumers", [])
        if not isinstance(consumers, list):
            raise CommunicationContractError("call input consumers must be a list")
        return cls(
            name=_required_str(payload, "name", "call input"),
            caller_tensor=_required_str(payload, "caller_tensor", "call input"),
            callee_tensor=_required_str(payload, "callee_tensor", "call input"),
            dtype=_required_str(payload, "dtype", "call input"),
            shape=shape_from_json(payload.get("shape")),
            evidence=_required_str(payload, "evidence", "call input"),
            consumers=tuple(
                TensorConsumer.from_json_dict(item) for item in consumers
            ),
        )


@dataclass(frozen=True)
class CallOutput:
    """One ordered callee-to-caller tensor and its caller bindings."""

    name: str
    callee_source_tensor: str
    callee_tensor: str
    caller_tensor: str
    dtype: str
    shape: tuple[int | None, ...] | None
    evidence: str
    consumers: tuple[TensorConsumer, ...]
    public_outputs: tuple[str, ...] = ()

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "callee_source_tensor": self.callee_source_tensor,
            "callee_tensor": self.callee_tensor,
            "caller_tensor": self.caller_tensor,
            "dtype": self.dtype,
            "shape": shape_to_json(self.shape),
            "evidence": self.evidence,
            "consumers": [item.to_json_dict() for item in self.consumers],
            "public_outputs": list(self.public_outputs),
        }

    @classmethod
    def from_json_dict(cls, payload: Any) -> "CallOutput":
        if not isinstance(payload, dict):
            raise CommunicationContractError("call output must be an object")
        consumers = payload.get("consumers", [])
        public_outputs = payload.get("public_outputs", [])
        if not isinstance(consumers, list) or not isinstance(public_outputs, list):
            raise CommunicationContractError(
                "call output consumers and public_outputs must be lists"
            )
        return cls(
            name=_required_str(payload, "name", "call output"),
            callee_source_tensor=_required_str(
                payload, "callee_source_tensor", "call output"
            ),
            callee_tensor=_required_str(payload, "callee_tensor", "call output"),
            caller_tensor=_required_str(payload, "caller_tensor", "call output"),
            dtype=_required_str(payload, "dtype", "call output"),
            shape=shape_from_json(payload.get("shape")),
            evidence=_required_str(payload, "evidence", "call output"),
            consumers=tuple(
                TensorConsumer.from_json_dict(item) for item in consumers
            ),
            public_outputs=tuple(
                _required_str_value(name, "call output public_outputs")
                for name in public_outputs
            ),
        )


@dataclass(frozen=True)
class RemoteCallSpec:
    """One ``AnncRemoteCall`` invocation and both sides of its contract."""

    id: str
    caller: str
    callee: str
    origin_anchor: str
    call_node: str
    callee_signature: str
    inputs: tuple[CallInput, ...]
    outputs: tuple[CallOutput, ...]

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "caller": self.caller,
            "callee": self.callee,
            "origin": {"anchor": self.origin_anchor},
            "call_node": self.call_node,
            "callee_signature": self.callee_signature,
            "inputs": [item.to_json_dict() for item in self.inputs],
            "outputs": [item.to_json_dict() for item in self.outputs],
        }

    @classmethod
    def from_json_dict(cls, payload: Any) -> "RemoteCallSpec":
        if not isinstance(payload, dict):
            raise CommunicationContractError("call must be an object")
        origin = payload.get("origin")
        if not isinstance(origin, dict):
            raise CommunicationContractError("call.origin must be an object")
        inputs = payload.get("inputs")
        outputs = payload.get("outputs")
        if not isinstance(inputs, list) or not isinstance(outputs, list):
            raise CommunicationContractError("call inputs and outputs must be lists")
        return cls(
            id=_required_str(payload, "id", "call"),
            caller=_required_str(payload, "caller", "call"),
            callee=_required_str(payload, "callee", "call"),
            origin_anchor=_required_str(origin, "anchor", "call.origin"),
            call_node=_required_str(payload, "call_node", "call"),
            callee_signature=_required_str(payload, "callee_signature", "call"),
            inputs=tuple(CallInput.from_json_dict(item) for item in inputs),
            outputs=tuple(CallOutput.from_json_dict(item) for item in outputs),
        )


@dataclass(frozen=True)
class CalleeIdentity:
    """Artifact identity the plan expects behind one callee target."""

    target: str
    model_sha256: str

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "model_sha256": self.model_sha256,
        }

    @classmethod
    def from_json_dict(cls, payload: Any) -> "CalleeIdentity":
        if not isinstance(payload, dict):
            raise CommunicationContractError("callee identity must be an object")
        return cls(
            target=_required_str(payload, "target", "callee identity"),
            model_sha256=_required_str(payload, "model_sha256", "callee identity"),
        )


@dataclass(frozen=True)
class CommunicationPlan:
    """Versioned, deployment-free plan shared by caller and callee."""

    graph_sha256: str
    partition_spec_sha256: str
    interface: ModelInterfaceSpec
    regions: tuple[InvocationRegion, ...]
    calls: tuple[RemoteCallSpec, ...]
    callees: tuple[CalleeIdentity, ...]
    schema_version: int = SCHEMA_VERSION

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "graph_sha256": self.graph_sha256,
            "partition_spec_sha256": self.partition_spec_sha256,
            "interface": self.interface.to_json_dict(),
            "regions": [region.to_json_dict() for region in self.regions],
            "calls": [call.to_json_dict() for call in self.calls],
            "callees": [callee.to_json_dict() for callee in self.callees],
        }

    def serialize(self) -> bytes:
        return stable_json_bytes(self.to_json_dict())

    def sha256(self) -> str:
        return hashlib.sha256(self.serialize()).hexdigest()

    @classmethod
    def from_json_dict(cls, payload: Any) -> "CommunicationPlan":
        if not isinstance(payload, dict):
            raise CommunicationContractError("communication plan must be an object")
        version = payload.get("schema_version")
        if version != SCHEMA_VERSION:
            raise CommunicationContractError(
                f"communication plan schema_version must be {SCHEMA_VERSION}"
            )
        interface = payload.get("interface")
        regions = payload.get("regions")
        calls = payload.get("calls")
        callees = payload.get("callees")
        if interface is None or not isinstance(regions, list) or not isinstance(
            calls, list
        ):
            raise CommunicationContractError(
                "communication plan needs interface, regions and calls"
            )
        if not isinstance(callees, list):
            raise CommunicationContractError("communication plan needs callees")
        return cls(
            schema_version=SCHEMA_VERSION,
            graph_sha256=_required_str(payload, "graph_sha256", "plan"),
            partition_spec_sha256=_required_str(
                payload, "partition_spec_sha256", "plan"
            ),
            interface=ModelInterfaceSpec.from_json_dict(interface),
            regions=tuple(InvocationRegion.from_json_dict(item) for item in regions),
            calls=tuple(RemoteCallSpec.from_json_dict(item) for item in calls),
            callees=tuple(CalleeIdentity.from_json_dict(item) for item in callees),
        )

    @classmethod
    def from_bytes(cls, data: bytes) -> "CommunicationPlan":
        try:
            payload = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CommunicationContractError(
                f"communication plan is not valid JSON ({exc})"
            ) from exc
        return cls.from_json_dict(payload)


def _required_str(payload: dict[str, Any], key: str, where: str) -> str:
    value = payload.get(key)
    return _required_str_value(value, f"{where}.{key}")


def _required_str_value(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value:
        raise CommunicationContractError(f"{where} must be a non-empty string")
    return value


def _required_int(payload: dict[str, Any], key: str, where: str) -> int:
    value = payload.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise CommunicationContractError(f"{where}.{key} must be an integer")
    return value
