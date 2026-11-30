"""Rewrite independent caller/callee SavedModel copies for remote execution."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from annc_partition.common.errors import CommunicationTransformError
from annc_partition.communication.plan import (
    CallOutput,
    CommunicationPlan,
    InvocationRegion,
    RemoteCallSpec,
)
from annc_partition.communication.tensors import (
    canonical_tensor,
    parse_tensor,
    tensor_info,
    tensor_shape_proto,
)
from annc_partition.partition.partition import ValidatedPlan
from annc_partition.reader.reader import SavedModelFile

logger = logging.getLogger(__name__)

_VALUE_COLLECTIONS = frozenset(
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

_PREDICT_METHOD = "tensorflow/serving/predict"


@dataclass(frozen=True)
class ConnectedModel:
    """One transformed SavedModel side plus its audit facts."""

    target: str
    saved_model_bytes: bytes
    sha256: str
    signature_names: tuple[str, ...]
    signatures_removed: tuple[str, ...]
    collections_removed: tuple[str, ...]
    boundary_inputs: tuple[str, ...]
    call_ids: tuple[str, ...]

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "saved_model_sha256": self.sha256,
            "signature_names": list(self.signature_names),
            "signatures_removed": list(self.signatures_removed),
            "collections_removed": list(self.collections_removed),
            "boundary_inputs": list(self.boundary_inputs),
            "call_ids": list(self.call_ids),
        }


@dataclass(frozen=True)
class ConnectedPlan:
    """Communication plan plus every independently rewritten model copy."""

    plan: CommunicationPlan
    models: tuple[ConnectedModel, ...]
    report: Any = None

    def model(self, target: str) -> ConnectedModel | None:
        return next((item for item in self.models if item.target == target), None)

    def targets(self) -> tuple[str, ...]:
        return tuple(item.target for item in self.models)


class CommunicationGraphTransformer:
    """Insert ``AnncRemoteCall`` and rebuild signatures without touching input."""

    def connect(
        self,
        model: SavedModelFile,
        validated: ValidatedPlan,
        plan: CommunicationPlan,
    ) -> ConnectedPlan:
        caller = plan.calls[0].caller if plan.calls else validated.candidate.host
        if len({call.caller for call in plan.calls}) > 1:
            raise CommunicationTransformError(
                "schema v1 supports exactly one caller target per plan"
            )
        models: list[ConnectedModel] = [
            _caller_model(model, validated, plan, caller)
        ]
        for callee in sorted({call.callee for call in plan.calls}):
            models.append(_callee_model(model, validated, plan, callee))
        logger.debug(
            "connected plan: callers=%s targets=%s",
            ",".join(sorted({call.caller for call in plan.calls})),
            ",".join(sorted(item.target for item in models)),
        )
        return ConnectedPlan(plan=plan, models=tuple(models))


def _caller_model(
    source: SavedModelFile,
    validated: ValidatedPlan,
    plan: CommunicationPlan,
    caller: str,
) -> ConnectedModel:
    saved_model = source.copy_saved_model()
    meta = saved_model.meta_graphs[source.meta_graph_index]
    graph_def = meta.graph_def
    keep = (
        set(validated.candidate.side_nodes(caller))
        | set(validated.candidate.shared_infrastructure_nodes)
    )
    calls = tuple(call for call in plan.calls if call.caller == caller)
    original_signatures = tuple(sorted(meta.signature_def))
    original_nodes = {node.name for node in graph_def.node}

    additions: list[Any] = []
    mapping: dict[str, str] = {}
    for call in calls:
        for output in call.outputs:
            mapping[output.callee_source_tensor] = output.caller_tensor
        additions.append(_call_node(call, plan.sha256()))
    boundary_inputs: list[str] = []
    for item in plan.interface.inputs:
        producer, port = parse_tensor(item.tensor)
        if producer in original_nodes and producer not in keep:
            if port != 0:
                raise CommunicationTransformError(
                    f"interface input {item.name!r} uses output port {port} of "
                    f"{producer!r}; only port 0 can be exposed by a placeholder"
                )
            additions.append(_placeholder(producer, item.dtype, item.shape))
            boundary_inputs.append(item.tensor)
            keep.add(producer)

    kept_nodes = [node for node in graph_def.node if node.name in keep]
    for node in kept_nodes:
        _rewrite_inputs(node, mapping)
    for node in additions:
        if node.name in keep:
            raise CommunicationTransformError(
                f"generated node {node.name!r} collides with a kept node"
            )
        kept_nodes.append(node)
        keep.add(node.name)
    _replace_nodes(graph_def, kept_nodes)
    _reject_dangling(graph_def, "caller")
    _rebuild_caller_signature(meta, plan, keep, mapping)
    removed_collections = _filter_collections(meta, keep)
    data = saved_model.SerializeToString(deterministic=True)
    return ConnectedModel(
        target=caller,
        saved_model_bytes=data,
        sha256=hashlib.sha256(data).hexdigest(),
        signature_names=(plan.interface.signature_name,),
        signatures_removed=tuple(
            name
            for name in original_signatures
            if name != plan.interface.signature_name
        ),
        collections_removed=removed_collections,
        boundary_inputs=tuple(sorted(boundary_inputs)),
        call_ids=tuple(call.id for call in calls),
    )


def _callee_model(
    source: SavedModelFile,
    validated: ValidatedPlan,
    plan: CommunicationPlan,
    target: str,
) -> ConnectedModel:
    saved_model = source.copy_saved_model()
    meta = saved_model.meta_graphs[source.meta_graph_index]
    graph_def = meta.graph_def
    keep = (
        set(validated.candidate.side_nodes(target))
        | set(validated.candidate.shared_infrastructure_nodes)
    )
    calls = tuple(call for call in plan.calls if call.callee == target)
    regions = {
        region.anchor: region
        for region in plan.regions
        if region.target == target
    }
    flat_nodes: list[Any] = [node for node in graph_def.node if node.name in keep]
    by_name = {node.name: node for node in flat_nodes}
    added: dict[str, Any] = {}
    signatures: dict[str, Any] = {}
    boundary_inputs: list[str] = []
    for call in calls:
        region = regions.get(call.origin_anchor)
        if region is None:
            raise CommunicationTransformError(
                f"call {call.id!r} has no matching region on {target!r}"
            )
        region_nodes = set(region.nodes)
        rewrite: dict[str, str] = {}
        for item in call.inputs:
            producer, port = parse_tensor(item.callee_tensor)
            if producer in region_nodes or producer in keep:
                if port != 0:
                    raise CommunicationTransformError(
                        f"call input {item.name!r} points at output port {port} of "
                        f"{producer!r}; only port 0 can be a callee placeholder"
                    )
                if producer not in by_name:
                    raise CommunicationTransformError(
                        f"call input tensor {item.callee_tensor!r} is not in the "
                        f"callee graph of {target!r}"
                    )
                continue
            if item.callee_tensor in by_name:
                raise CommunicationTransformError(
                    f"call input placeholder {item.callee_tensor!r} already exists"
                )
            placeholder = _placeholder(item.callee_tensor, item.dtype, item.shape)
            added[placeholder.name] = placeholder
            rewrite[canonical_tensor(item.caller_tensor)] = item.callee_tensor
            boundary_inputs.append(item.callee_tensor)
        for name, node in list(by_name.items()):
            if name in region_nodes:
                _rewrite_inputs(node, rewrite)
        for output in call.outputs:
            alias = _identity_alias(output)
            if alias.name in added or alias.name in by_name:
                raise CommunicationTransformError(
                    f"callee output alias {alias.name!r} already exists"
                )
            added[alias.name] = alias
        signatures[call.callee_signature] = _call_signature(call)

    flat_nodes.extend(added.values())
    _replace_nodes(graph_def, flat_nodes)
    _reject_dangling(graph_def, "callee")
    meta.ClearField("signature_def")
    for name, signature in sorted(signatures.items()):
        meta.signature_def[name].CopyFrom(signature)
    present = set(keep) | set(added)
    removed_collections = _filter_collections(meta, present)
    data = saved_model.SerializeToString(deterministic=True)
    removed = tuple(
        sorted(
            original
            for original in _original_signatures(source)
            if original not in signatures
        )
    )
    return ConnectedModel(
        target=target,
        saved_model_bytes=data,
        sha256=hashlib.sha256(data).hexdigest(),
        signature_names=tuple(sorted(signatures)),
        signatures_removed=removed,
        collections_removed=removed_collections,
        boundary_inputs=tuple(sorted(set(boundary_inputs))),
        call_ids=tuple(call.id for call in calls),
    )


def _call_node(call: RemoteCallSpec, plan_sha256: str) -> Any:
    from tensorflow.core.framework import attr_value_pb2, node_def_pb2, types_pb2
    from tensorflow.python.framework import dtypes

    node = node_def_pb2.NodeDef()
    node.name = call.call_node
    node.op = "AnncRemoteCall"
    node.input.extend(item.caller_tensor for item in call.inputs)
    node.attr["call_id"].s = call.id.encode("utf-8")
    node.attr["communication_plan_sha256"].s = plan_sha256.encode("utf-8")
    node.attr["Tinputs"].list.type.extend(
        dtypes.as_dtype(item.dtype).as_datatype_enum for item in call.inputs
    )
    node.attr["Toutputs"].list.type.extend(
        dtypes.as_dtype(item.dtype).as_datatype_enum for item in call.outputs
    )
    for item in call.outputs:
        node.attr["output_shapes"].list.shape.add().CopyFrom(
            tensor_shape_proto(item.shape)
        )
        node.attr["_output_shapes"].list.shape.add().CopyFrom(
            tensor_shape_proto(item.shape)
        )
    return node


def _placeholder(name: str, dtype: str, shape: Any) -> Any:
    from tensorflow.core.framework import node_def_pb2
    from tensorflow.python.framework import dtypes

    node = node_def_pb2.NodeDef()
    node.name = name
    node.op = "Placeholder"
    node.attr["dtype"].type = dtypes.as_dtype(dtype).as_datatype_enum
    node.attr["shape"].shape.CopyFrom(tensor_shape_proto(shape))
    return node


def _identity_alias(output: CallOutput) -> Any:
    from tensorflow.core.framework import node_def_pb2
    from tensorflow.python.framework import dtypes

    node = node_def_pb2.NodeDef()
    node.name = output.callee_tensor
    node.op = "Identity"
    node.input.append(output.callee_source_tensor)
    node.attr["T"].type = dtypes.as_dtype(output.dtype).as_datatype_enum
    node.attr["_output_shapes"].list.shape.add().CopyFrom(
        tensor_shape_proto(output.shape)
    )
    return node


def _call_signature(call: RemoteCallSpec) -> Any:
    from tensorflow.core.protobuf import meta_graph_pb2

    signature = meta_graph_pb2.SignatureDef()
    signature.method_name = _PREDICT_METHOD
    for item in call.inputs:
        signature.inputs[item.name].CopyFrom(
            tensor_info(item.callee_tensor, item.dtype, item.shape)
        )
    for item in call.outputs:
        signature.outputs[item.name].CopyFrom(
            tensor_info(item.callee_tensor, item.dtype, item.shape)
        )
    return signature


def _rebuild_caller_signature(
    meta: Any,
    plan: CommunicationPlan,
    present: set[str],
    mapping: Mapping[str, str],
) -> None:
    from tensorflow.core.protobuf import meta_graph_pb2

    meta.ClearField("signature_def")
    signature = meta_graph_pb2.SignatureDef()
    signature.method_name = _PREDICT_METHOD
    for item in plan.interface.inputs:
        if parse_tensor(item.tensor)[0] not in present:
            raise CommunicationTransformError(
                f"caller input tensor {item.tensor!r} is not materialised"
            )
        signature.inputs[item.name].CopyFrom(
            tensor_info(item.tensor, item.dtype, item.shape)
        )
    for item in plan.interface.outputs:
        tensor = item.tensor
        if parse_tensor(tensor)[0] not in present:
            tensor = mapping.get(tensor, "")
            if not tensor:
                raise CommunicationTransformError(
                    f"caller output tensor {item.tensor!r} has no caller binding"
                )
        if parse_tensor(tensor)[0] not in present:
            raise CommunicationTransformError(
                f"caller output binding {tensor!r} is not materialised"
            )
        signature.outputs[item.name].CopyFrom(
            tensor_info(tensor, item.dtype, item.shape)
        )
    meta.signature_def[plan.interface.signature_name].CopyFrom(signature)


def _rewrite_inputs(node: Any, mapping: Mapping[str, str]) -> None:
    if not mapping:
        return
    for index, ref in enumerate(node.input):
        if ref.startswith("^"):
            continue
        replacement = mapping.get(canonical_tensor(ref))
        if replacement is not None:
            node.input[index] = replacement


def _replace_nodes(graph_def: Any, nodes: Iterable[Any]) -> None:
    graph_def.ClearField("node")
    for node in nodes:
        graph_def.node.add().CopyFrom(node)


def _reject_dangling(graph_def: Any, side: str) -> None:
    names = {node.name for node in graph_def.node}
    for node in graph_def.node:
        for ref in node.input:
            base = canonical_tensor(ref[1:] if ref.startswith("^") else ref)
            if base.rsplit(":", 1)[0] not in names:
                raise CommunicationTransformError(
                    f"{side}: node {node.name!r} references unresolved input "
                    f"{ref!r}"
                )


def _original_signatures(source: SavedModelFile) -> tuple[str, ...]:
    return tuple(sorted(source.meta_graph.signature_def))


def _filter_collections(meta: Any, present: set[str]) -> tuple[str, ...]:
    from tensorflow.core.protobuf import control_flow_pb2

    context_protos = {
        "cond_context": control_flow_pb2.CondContextDef,
        "while_context": control_flow_pb2.WhileContextDef,
    }
    removed: list[str] = []
    for key in list(meta.collection_def):
        if key in _VALUE_COLLECTIONS:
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
                refs = _control_flow_refs(message)
                if all(_tensor_node(ref) in present for ref in refs):
                    kept_contexts.append(raw)
            del collection.bytes_list.value[:]
            collection.bytes_list.value.extend(kept_contexts)
            if _collection_is_empty(collection):
                removed.append(key)
                del meta.collection_def[key]
            continue
        kept_nodes = [
            name
            for name in collection.node_list.value
            if _tensor_node(name) in present
        ]
        if kept_nodes:
            del collection.node_list.value[:]
            collection.node_list.value.extend(kept_nodes)
        elif collection.node_list.value:
            del collection.node_list.value[:]
        kept_bytes = [
            value
            for value in collection.bytes_list.value
            if _keep_bytes_entry(value, present)
        ]
        if len(kept_bytes) != len(collection.bytes_list.value):
            del collection.bytes_list.value[:]
            collection.bytes_list.value.extend(kept_bytes)
        if _collection_is_empty(collection):
            removed.append(key)
            del meta.collection_def[key]
    return tuple(sorted(removed))


def _tensor_node(tensor: str) -> str:
    return tensor.lstrip("^").rsplit(":", 1)[0]


def _control_flow_refs(message: Any) -> set[str]:
    refs: set[str] = set()
    for field, value in message.ListFields():
        if field.name in {"context_name", "branch"}:
            continue
        if field.type in (field.TYPE_STRING, field.TYPE_BYTES):
            if isinstance(value, str) and value:
                refs.add(value)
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
                        refs.update(_control_flow_refs(item))
            else:
                refs.update(_control_flow_refs(value))
    return refs


def _keep_bytes_entry(value: bytes, present: set[str]) -> bool:
    try:
        text = value.decode("utf-8")
    except UnicodeDecodeError:
        return True
    base = text.lstrip("^").rsplit(":", 1)[0]
    if base == text and ":" not in text and "/" not in text:
        return True
    return base in present


def _collection_is_empty(collection: Any) -> bool:
    return not any(
        (
            collection.node_list.value,
            collection.bytes_list.value,
            collection.int64_list.value,
            collection.float_list.value,
            collection.any_list.value,
        )
    )
