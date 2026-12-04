"""Public interface domain objects and explicit declaration binding."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

from annc_partition.common.errors import (
    CommunicationContractError,
    PartitionResolveError,
    stable_json_bytes,
)
from annc_partition.reader.graph import GraphView, OpCategory
from annc_partition.reader.reader import SavedModelFile
from annc_partition.reader.tensors import (
    node_defs,
    observed_dtype,
    observed_shape,
    parse_tensor,
    shape_from_json,
    shape_to_json,
)
from annc_partition.spec.interface import ExplicitInterfaceSpec, ExplicitTensorSpec, normalise_tensor

_PLACEHOLDER_OPS = frozenset({"Placeholder", "PlaceholderWithDefault"})


@dataclass(frozen=True)
class InterfaceTensor:
    """One logical public input or output of the original model."""

    name: str
    tensor: str
    dtype: str
    shape: tuple[int | None, ...] | None
    evidence: str

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "tensor": self.tensor,
            "dtype": self.dtype,
            "shape": shape_to_json(self.shape),
            "evidence": self.evidence,
        }

    @classmethod
    def from_json_dict(cls, payload: Any) -> "InterfaceTensor":
        if not isinstance(payload, dict):
            raise CommunicationContractError("interface tensor must be an object")
        return cls(
            name=_required_str(payload, "name", "interface tensor"),
            tensor=_required_str(payload, "tensor", "interface tensor"),
            dtype=_required_str(payload, "dtype", "interface tensor"),
            shape=shape_from_json(payload.get("shape")),
            evidence=_required_str(payload, "evidence", "interface tensor"),
        )


@dataclass(frozen=True)
class ModelInterfaceSpec:
    """Public interface rebuilt on the caller and preserved on the callee."""

    signature_name: str
    inputs: tuple[InterfaceTensor, ...]
    outputs: tuple[InterfaceTensor, ...]
    source: str  # signature | explicit

    def input(self, name: str) -> InterfaceTensor | None:
        return next((item for item in self.inputs if item.name == name), None)

    def output(self, name: str) -> InterfaceTensor | None:
        return next((item for item in self.outputs if item.name == name), None)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "signature_name": self.signature_name,
            "source": self.source,
            "inputs": [item.to_json_dict() for item in self.inputs],
            "outputs": [item.to_json_dict() for item in self.outputs],
        }

    @classmethod
    def from_json_dict(cls, payload: Any) -> "ModelInterfaceSpec":
        if not isinstance(payload, dict):
            raise CommunicationContractError("interface must be an object")
        inputs = payload.get("inputs")
        outputs = payload.get("outputs")
        if not isinstance(inputs, list) or not isinstance(outputs, list):
            raise CommunicationContractError(
                "interface.inputs and interface.outputs must be lists"
            )
        source = str(payload.get("source", "signature"))
        if source not in {"signature", "explicit"}:
            raise CommunicationContractError(
                f"interface.source {source!r} must be 'signature' or 'explicit'"
            )
        return cls(
            signature_name=_required_str(payload, "signature_name", "interface"),
            source=source,
            inputs=tuple(InterfaceTensor.from_json_dict(item) for item in inputs),
            outputs=tuple(InterfaceTensor.from_json_dict(item) for item in outputs),
        )


#: A graph-bound explicit interface is the same immutable contract object.
ResolvedInterface = ModelInterfaceSpec


def interface_from_fetches(
    model: SavedModelFile, fetches: tuple[str, ...], *, custom_ops: Any = None
) -> ExplicitInterfaceSpec:
    """Declare fetches and find the placeholders needed to feed them."""
    if model.meta_graph.signature_def:
        raise PartitionResolveError(
            "model.interface is only valid when the selected MetaGraph has no "
            f"SignatureDef; available={sorted(model.meta_graph.signature_def)}"
        )
    view = GraphView.from_graph_def(model.graph_def, label=model.path, custom_ops=custom_ops)
    defs = node_defs(model.graph_def)
    outputs = []
    for value in fetches:
        alias, separator, ref = value.partition("=")
        tensor = normalise_tensor(ref if separator else value, "--fetch")
        node_name, port = parse_tensor(tensor)
        name = alias if separator else (tensor if port else node_name)
        outputs.append(_fetch_tensor(name, tensor, "--fetch", view, defs))

    inputs = []
    pending = [parse_tensor(item.tensor)[0] for item in outputs]
    visited = set()
    while pending:
        name = pending.pop()
        if name in visited:
            continue
        visited.add(name)
        node = view.node(name)
        if node is None:
            raise PartitionResolveError(f"--fetch dependency references unknown node {name!r}")
        if node.op in _PLACEHOLDER_OPS:
            inputs.append(_fetch_tensor(name, f"{name}:0", "--fetch input", view, defs))
        else:
            pending.extend(edge.source for edge in view.incoming(name))
    if not inputs:
        raise PartitionResolveError("--fetch outputs have no reachable placeholder to use as a public input")
    return ExplicitInterfaceSpec(inputs=tuple(inputs), outputs=tuple(outputs))


def _fetch_tensor(
    name: str, tensor: str, label: str, view: GraphView, defs: dict[str, Any],
) -> ExplicitTensorSpec:
    node_name, port = parse_tensor(tensor)
    node = view.node(node_name)
    if node is None:
        raise PartitionResolveError(
            f"{label}.tensor {tensor!r} references unknown node "
            f"{node_name!r}"
        )
    node_def = defs.get(node_name)
    arity = _output_arity(node_def)
    if arity is not None and port >= arity:
        raise PartitionResolveError(
            f"{label}.tensor {tensor!r} requests port {port}, but "
            f"{node.op!r} exposes {arity} output(s)"
        )
    if node.category == OpCategory.CUSTOM:
        dtype = node.output_dtypes[port] if port < len(node.output_dtypes or ()) else None
    else:
        dtype = observed_dtype(node, node_def, port)
    if dtype is None:
        raise PartitionResolveError(
            f"{label}.tensor {tensor!r} has no observable dtype; the "
            "explicit interface must not fill one in"
        )
    return ExplicitTensorSpec(name, tensor, dtype, observed_shape(node, node_def, port))


def resolve_explicit_interface(
    model: SavedModelFile, declaration: Any, *, custom_ops: Any = None
) -> ResolvedInterface:
    """Bind one explicit declaration to the original MetaGraph.

    Only protobuf facts are inspected. Errors are raised before pruning so that
    configuration mistakes are not hidden behind derived graph failures.
    ``custom_ops`` supplies the output dtypes of ops TensorFlow does not register.
    """
    if model.meta_graph.signature_def:
        available = sorted(model.meta_graph.signature_def)
        raise PartitionResolveError(
            "model.interface is only valid when the selected MetaGraph has no "
            f"SignatureDef; available={available}"
        )
    view = GraphView.from_graph_def(
        model.graph_def, label=model.path, custom_ops=custom_ops
    )
    defs = node_defs(model.graph_def)
    inputs = tuple(
        _bind_tensor(item, f"model.interface.inputs[{index}]", view, defs, True)
        for index, item in enumerate(declaration.inputs)
    )
    outputs = tuple(
        _bind_tensor(item, f"model.interface.outputs[{index}]", view, defs, False)
        for index, item in enumerate(declaration.outputs)
    )
    return ResolvedInterface(
        signature_name="serving_default",
        inputs=tuple(sorted(inputs, key=lambda item: item.name)),
        outputs=tuple(sorted(outputs, key=lambda item: item.name)),
        source="explicit",
    )


def interface_mapping_sha256(interface: ModelInterfaceSpec) -> str:
    """Stable hash of the logical mapping without source or evidence."""
    payload = {
        "inputs": [
            {
                "name": item.name,
                "tensor": item.tensor,
                "dtype": item.dtype,
                "shape": shape_to_json(item.shape),
            }
            for item in interface.inputs
        ],
        "outputs": [
            {
                "name": item.name,
                "tensor": item.tensor,
                "dtype": item.dtype,
                "shape": shape_to_json(item.shape),
            }
            for item in interface.outputs
        ],
    }
    return hashlib.sha256(stable_json_bytes(payload)).hexdigest()


def _bind_tensor(
    item: Any,
    label: str,
    view: GraphView,
    defs: dict[str, Any],
    require_placeholder: bool,
) -> InterfaceTensor:
    node_name, port = parse_tensor(item.tensor)
    node = view.node(node_name)
    if node is None:
        raise PartitionResolveError(
            f"{label}.tensor {item.tensor!r} references unknown node "
            f"{node_name!r}"
        )
    node_def = defs.get(node_name)
    arity = _output_arity(node_def)
    if arity is not None and port >= arity:
        raise PartitionResolveError(
            f"{label}.tensor {item.tensor!r} requests port {port}, but "
            f"{node.op!r} exposes {arity} output(s)"
        )
    if require_placeholder and node.op not in _PLACEHOLDER_OPS:
        raise PartitionResolveError(
            f"{label}.tensor {item.tensor!r} is produced by {node.op!r}; "
            "public inputs must be placeholders"
        )
    dtype = observed_dtype(node, node_def, port)
    if dtype is None:
        raise PartitionResolveError(
            f"{label}.tensor {item.tensor!r} has no observable dtype; the "
            "explicit interface must not fill one in"
        )
    if dtype != item.dtype:
        raise PartitionResolveError(
            f"{label}.dtype declares {item.dtype!r}, but the graph observes "
            f"{dtype!r} at {item.tensor!r}"
        )
    observed = observed_shape(node, node_def, port)
    if not _shape_compatible(item.shape, observed):
        raise PartitionResolveError(
            f"{label}.shape declares {_format_shape(item.shape)}, but the graph "
            f"observes {_format_shape(observed)} at {item.tensor!r}"
        )
    return InterfaceTensor(
        name=item.name,
        tensor=item.tensor,
        dtype=item.dtype,
        shape=item.shape,
        evidence="declared",
    )


def _shape_compatible(
    declared: tuple[int | None, ...] | None,
    observed: tuple[int | None, ...] | None,
) -> bool:
    if observed is None or declared is None:
        return True
    if len(declared) != len(observed):
        return False
    for declared_dim, observed_dim in zip(declared, observed):
        if (
            declared_dim is not None
            and observed_dim is not None
            and declared_dim != observed_dim
        ):
            return False
    return True


def _format_shape(shape: tuple[int | None, ...] | None) -> str:
    if shape is None:
        return "unknown rank"
    return "[" + ", ".join(
        "?" if dim is None else str(dim) for dim in shape
    ) + "]"


def _output_arity(node_def: Any) -> int | None:
    if node_def is None:
        return None
    from tensorflow.python.framework import op_def_registry

    op_def = op_def_registry.get(node_def.op)
    if op_def is None:
        return None
    total = 0
    for arg in op_def.output_arg:
        if arg.number_attr:
            attr = node_def.attr.get(arg.number_attr)
            if attr is None:
                return None
            total += int(attr.i)
        elif arg.type_list_attr:
            attr = node_def.attr.get(arg.type_list_attr)
            if attr is None:
                return None
            total += len(attr.list.type)
        else:
            total += 1
    return total


def _required_str(payload: dict[str, Any], key: str, where: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value:
        raise CommunicationContractError(f"{where}.{key} must be a non-empty string")
    return value
