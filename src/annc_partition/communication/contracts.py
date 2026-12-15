"""Source-model contracts shared by communication planners."""

from __future__ import annotations

from typing import Any, Mapping

from annc_partition.common.errors import (
    CommunicationCapabilityError, CommunicationContractError, PartitionResolveError,
)
from annc_partition.partition.partition import CutCandidate, ValidatedPlan
from annc_partition.reader.graph import GraphView
from annc_partition.reader.interface import InterfaceTensor, ModelInterfaceSpec, resolve_explicit_interface
from annc_partition.reader.reader import SavedModelFile
from annc_partition.reader.tensors import (
    PLACEHOLDER_OPS, canonical_tensor, merge_tensor_shapes, tensor_node, tensor_signature,
)


def plan_contracts(validated: ValidatedPlan, custom_ops: Any) -> Any:
    """The contracts a plan was typed with, unless others are given.

    Other contracts than the plan's own would let the stages disagree, so
    they are refused.
    """
    planned = getattr(validated, "custom_ops", None)
    if custom_ops is None:
        return planned
    if planned is not None and planned.sha256 != custom_ops.sha256:
        raise CommunicationContractError(
            "custom_ops differs from the contracts the plan was typed with; "
            "pass the same catalog or omit the argument"
        )
    return custom_ops


def resolve_interface(
    model: SavedModelFile,
    view: GraphView,
    defs: Mapping[str, Any],
) -> ModelInterfaceSpec:
    """Select serving_default, or the sole SignatureDef when it has another name."""
    meta = model.meta_graph
    available = sorted(meta.signature_def)
    if "serving_default" in available:
        signature_name = "serving_default"
    elif len(available) == 1:
        signature_name = available[0]
    else:
        raise CommunicationContractError(
            "communication requires serving_default or exactly one SignatureDef; "
            f"available={available}"
        )
    signature = meta.signature_def[signature_name]
    inputs = tuple(
        _signature_tensor(name, info, view, defs)
        for name, info in sorted(signature.inputs.items())
    )
    outputs = tuple(
        _signature_tensor(name, info, view, defs)
        for name, info in sorted(signature.outputs.items())
    )
    if not inputs or not outputs:
        raise CommunicationContractError(
            "the model interface must expose at least one input and one output"
        )
    return ModelInterfaceSpec(
        signature_name=signature_name,
        inputs=inputs,
        outputs=outputs,
        source="signature",
    )


def _signature_tensor(name: str, info: Any, view: GraphView, defs: Mapping[str, Any]) -> InterfaceTensor:
    tensor = canonical_tensor(info.name)
    declared_dtype = None
    if info.dtype:
        from tensorflow.python.framework import dtypes

        try:
            declared_dtype = dtypes.as_dtype(info.dtype).name
        except TypeError as exc:
            raise CommunicationContractError(
                f"SignatureDef tensor {tensor!r} has invalid dtype enum {info.dtype}"
            ) from exc
    dtype, shape, evidence = tensor_signature(
        view, defs, tensor, fallback_dtype=declared_dtype
    )
    if declared_dtype is not None and declared_dtype != dtype:
        raise CommunicationContractError(
            f"SignatureDef dtype conflicts with source graph for {tensor!r}"
        )
    shape = merge_tensor_shapes(shape, _shape_from_tensor_info(info), tensor)
    return InterfaceTensor(
        name=name,
        tensor=tensor,
        dtype=dtype,
        shape=shape,
        evidence=evidence,
    )


def _shape_from_tensor_info(info: Any) -> tuple[int | None, ...] | None:
    if not info.HasField("tensor_shape") or info.tensor_shape.unknown_rank:
        return None
    return tuple(
        dim.size if dim.size >= 0 else None for dim in info.tensor_shape.dim
    )


def resolve_target_interface(
    model: SavedModelFile, validated: ValidatedPlan, view: GraphView,
    defs: Mapping[str, Any], custom_ops: Any,
) -> ModelInterfaceSpec:
    """Rebind explicit declarations and confirm the cached binding agrees."""
    declared = validated.candidate.spec.interface
    bound = validated.resolved_interface
    if declared is None:
        if bound is not None:
            raise CommunicationContractError("a resolved explicit interface requires model.interface")
        return resolve_interface(model, view, defs)
    try:
        expected = resolve_explicit_interface(model, declared, custom_ops=custom_ops)
    except PartitionResolveError as exc:
        raise CommunicationContractError(f"explicit interface cannot be recomputed: {exc}") from exc
    if bound != expected:
        raise CommunicationContractError("resolved explicit interface differs from model.interface")
    return expected


def check_public_inputs(candidate: CutCandidate, interface: ModelInterfaceSpec, view: GraphView) -> None:
    infrastructure = frozenset(candidate.shared_infrastructure_nodes)
    for item in interface.inputs:
        producer = tensor_node(item.tensor)
        node = view.node(producer)
        if node is None or node.op not in PLACEHOLDER_OPS:
            op = node.op if node is not None else "<missing>"
            raise CommunicationContractError(
                f"interface input {item.name!r} points at {item.tensor!r} "
                f"produced by {op!r}; serving inputs must be placeholders"
            )
        if producer in infrastructure:
            raise CommunicationCapabilityError(
                f"interface input {item.name!r} is part of shared infrastructure; "
                "its duplicate cannot be fed consistently on both sides"
            )


def check_model_tags(model: SavedModelFile, validated: ValidatedPlan) -> None:
    tags = set(model.tags)
    spec_tags = validated.candidate.spec.tags
    if (tags != set(model.meta_graph.meta_info_def.tags)
            or tags != set(validated.tags)
            or spec_tags is not None and tags != set(spec_tags)):
        raise CommunicationContractError(
            "target plan tags must match the selected MetaGraph, validated plan and spec"
        )
