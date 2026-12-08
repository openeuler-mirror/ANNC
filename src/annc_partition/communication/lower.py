"""Lower a validated partition into invocation regions and remote calls."""

from __future__ import annotations

import hashlib
import logging
from typing import Any, Mapping

from annc_partition.common.errors import (
    CommunicationCapabilityError,
    CommunicationContractError,
    stable_json_bytes,
)
from annc_partition.communication.plan import (
    SUPPORTED_DTYPES,
    CallInput,
    CallOutput,
    CalleeIdentity,
    CommunicationPlan,
    InterfaceTensor,
    InvocationRegion,
    ModelInterfaceSpec,
    RegionTensor,
    RemoteCallSpec,
    TensorConsumer,
)
from annc_partition.communication.tensors import (
    canonical_tensor,
    node_defs,
    parse_tensor,
    tensor_signature,
)
from annc_partition.partition.partition import CutCandidate, ValidatedPlan
from annc_partition.partition.spec import spec_sha256
from annc_partition.reader.graph import GraphView
from annc_partition.reader.reader import SavedModelFile

logger = logging.getLogger(__name__)

_PLACEHOLDER_OPS = frozenset({"Placeholder", "PlaceholderWithDefault"})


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


class CommunicationPlanner:
    """Region identification, contract generation and capability checks."""

    def plan(
        self,
        model: SavedModelFile,
        validated: ValidatedPlan,
        *,
        custom_ops: Any = None,
    ) -> CommunicationPlan:
        custom_ops = plan_contracts(validated, custom_ops)
        candidate = validated.candidate
        view = GraphView.from_graph_def(
            model.graph_def, label=model.path, custom_ops=custom_ops
        )
        defs = node_defs(model.graph_def)
        declared = candidate.spec.interface
        bound = validated.resolved_interface
        if declared is not None:
            if bound is None:
                raise CommunicationContractError(
                    "model.interface is declared but no resolved explicit "
                    "interface was carried by the validated plan"
                )
            if bound.source != "explicit":
                raise CommunicationContractError(
                    "the resolved interface must use source='explicit' for "
                    "model.interface"
                )
            interface = bound
        else:
            if bound is not None:
                raise CommunicationContractError(
                    "a resolved explicit interface requires model.interface"
                )
            interface = resolve_interface(model, view, defs)
        _check_interface_placeholders(view, interface)
        _check_shared_interface_inputs(candidate, interface)
        regions, calls, callees = self._generated_plan(
            candidate, view, defs, interface
        )

        plan = CommunicationPlan(
            graph_sha256=model.sha256,
            partition_spec_sha256=spec_sha256(candidate.spec),
            interface=interface,
            regions=regions,
            calls=calls,
            callees=callees,
        )
        logger.debug(
            "communication plan: regions=%d calls=%d callees=%s",
            len(plan.regions),
            len(plan.calls),
            ",".join(callee.target for callee in plan.callees),
        )
        return plan

    def _generated_plan(
        self,
        candidate: CutCandidate,
        view: GraphView,
        defs: Mapping[str, Any],
        interface: ModelInterfaceSpec,
    ) -> tuple[
        tuple[InvocationRegion, ...],
        tuple[RemoteCallSpec, ...],
        tuple[CalleeIdentity, ...],
    ]:
        if len(candidate.sides) != 2:
            raise CommunicationCapabilityError(
                "communication currently supports exactly two targets (one "
                f"host and one callee); got {sorted(side.id for side in candidate.sides)}"
            )
        host = candidate.host
        non_host = [side.id for side in candidate.sides if side.id != host]
        if len(non_host) != 1:
            raise CommunicationCapabilityError(
                "communication currently supports exactly one non-host target"
            )
        callee = non_host[0]
        regions = _discover_regions(candidate, view, defs, interface)
        if not regions:
            raise CommunicationCapabilityError(
                f"target {callee!r} has no invocation region with both boundary "
                "inputs and observable outputs"
            )
        calls = tuple(
            _call_for_region(region, candidate, view, interface)
            for region in regions
        )
        callees = (
            CalleeIdentity(
                target=callee,
                model_sha256=candidate.spec.graph_sha256,
            ),
        )
        return regions, calls, callees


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
    try:
        dtype, shape, evidence = tensor_signature(view, defs, tensor)
    except CommunicationContractError:
        from tensorflow.python.framework import dtypes

        if not info.dtype:
            raise
        dtype = dtypes.as_dtype(info.dtype).name
        shape = _shape_from_tensor_info(info)
        evidence = "observed"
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


def _check_interface_placeholders(view: GraphView, interface: ModelInterfaceSpec) -> None:
    for item in interface.inputs:
        node = view.node(parse_tensor(item.tensor)[0])
        if node is None or node.op not in _PLACEHOLDER_OPS:
            op = node.op if node is not None else "<missing>"
            raise CommunicationContractError(
                f"interface input {item.name!r} points at {item.tensor!r} "
                f"produced by {op!r}; serving inputs must be placeholders"
            )


def _check_shared_interface_inputs(
    candidate: CutCandidate, interface: ModelInterfaceSpec
) -> None:
    infra = frozenset(candidate.shared_infrastructure_nodes)
    for item in interface.inputs:
        producer = parse_tensor(item.tensor)[0]
        if producer in infra:
            raise CommunicationCapabilityError(
                f"interface input {item.name!r} is part of shared infrastructure; "
                "its duplicate cannot be fed consistently on both sides"
            )


def _discover_regions(
    candidate: CutCandidate,
    view: GraphView,
    defs: Mapping[str, Any],
    interface: ModelInterfaceSpec,
) -> tuple[InvocationRegion, ...]:
    host = candidate.host
    regions: list[InvocationRegion] = []
    for side in candidate.sides:
        if side.id == host:
            continue
        members = frozenset(side.nodes)
        for component in _weak_components(view, members):
            inputs = _region_inputs(
                candidate, view, defs, interface, component, side.id
            )
            outputs = _region_outputs(
                candidate, view, defs, interface, component, side.id
            )
            if not inputs and not outputs:
                continue
            if inputs and not outputs:
                raise CommunicationCapabilityError(
                    "region "
                    f"{component[0]!r} on target {side.id!r} consumes inputs but "
                    "exposes no observable output"
                )
            for tensor in inputs + outputs:
                if tensor.dtype not in SUPPORTED_DTYPES:
                    raise CommunicationCapabilityError(
                        f"region {component[0]!r} transfers dtype "
                        f"{tensor.dtype!r}; schema v1 supports "
                        f"{sorted(SUPPORTED_DTYPES)}"
                    )
            regions.append(
                InvocationRegion(
                    target=side.id,
                    anchor=_region_anchor(side.id, component, inputs, outputs),
                    nodes=component,
                    inputs=inputs,
                    outputs=outputs,
                )
            )
    regions.sort(key=lambda region: (region.target, region.anchor))
    _check_region_visibility(candidate, regions)
    _check_control_between_regions(view, regions)
    return tuple(regions)


def _weak_components(view: GraphView, members: frozenset[str]) -> list[tuple[str, ...]]:
    parent = {name: name for name in members}

    def find(name: str) -> str:
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    for edge in view.edges:
        if edge.control:
            continue
        if edge.source in members and edge.target in members:
            left, right = find(edge.source), find(edge.target)
            if left != right:
                parent[max(left, right)] = min(left, right)
    groups: dict[str, list[str]] = {}
    for name in sorted(members):
        groups.setdefault(find(name), []).append(name)
    return [tuple(group) for _, group in sorted(groups.items())]


def _region_inputs(
    candidate: CutCandidate,
    view: GraphView,
    defs: Mapping[str, Any],
    interface: ModelInterfaceSpec,
    component: tuple[str, ...],
    target: str,
) -> tuple[RegionTensor, ...]:
    members = frozenset(component)
    tensors: set[str] = set()
    for edge in candidate.boundary_edges:
        if edge.target_side != target or edge.target not in members:
            continue
        if edge.control:
            raise CommunicationCapabilityError(
                f"control edge {edge.source!r} -> {edge.target!r} crosses the "
                "communication boundary; schema v1 transfers data tensors only"
            )
        tensors.add(canonical_tensor(edge.tensor))
    for item in interface.inputs:
        producer = parse_tensor(item.tensor)[0]
        if producer not in members:
            continue
        if any(
            canonical_tensor(edge.tensor) == item.tensor and edge.target in members
            for edge in view.outgoing(producer)
        ):
            tensors.add(item.tensor)
    return tuple(
        _region_tensor(view, defs, tensor) for tensor in sorted(tensors)
    )


def _region_outputs(
    candidate: CutCandidate,
    view: GraphView,
    defs: Mapping[str, Any],
    interface: ModelInterfaceSpec,
    component: tuple[str, ...],
    target: str,
) -> tuple[RegionTensor, ...]:
    members = frozenset(component)
    tensors: set[str] = set()
    for edge in candidate.boundary_edges:
        if edge.source_side != target or edge.source not in members:
            continue
        if edge.control:
            raise CommunicationCapabilityError(
                f"control edge {edge.source!r} -> {edge.target!r} crosses the "
                "communication boundary; schema v1 transfers data tensors only"
            )
        tensors.add(canonical_tensor(edge.tensor))
    for item in interface.outputs:
        if parse_tensor(item.tensor)[0] in members:
            tensors.add(item.tensor)
    ordered = sorted(
        tensors,
        key=lambda tensor: (
            parse_tensor(tensor)[0],
            parse_tensor(tensor)[1],
            tensor,
        ),
    )
    return tuple(_region_tensor(view, defs, tensor) for tensor in ordered)


def _region_tensor(
    view: GraphView, defs: Mapping[str, Any], tensor: str
) -> RegionTensor:
    dtype, shape, evidence = tensor_signature(view, defs, tensor)
    return RegionTensor(
        tensor=tensor, dtype=dtype, shape=shape, evidence=evidence
    )


def _region_anchor(
    target: str,
    nodes: tuple[str, ...],
    inputs: tuple[RegionTensor, ...],
    outputs: tuple[RegionTensor, ...],
) -> str:
    payload = {
        "target": target,
        "nodes": list(nodes),
        "inputs": [item.tensor for item in inputs],
        "outputs": [item.tensor for item in outputs],
    }
    return hashlib.sha256(stable_json_bytes(payload)).hexdigest()


def _call_for_region(
    region: InvocationRegion,
    candidate: CutCandidate,
    view: GraphView,
    interface: ModelInterfaceSpec,
) -> RemoteCallSpec:
    anchor = hashlib.sha256(
        stable_json_bytes(
            {
                "caller": candidate.host,
                "callee": region.target,
                "region": region.anchor,
            }
        )
    ).hexdigest()
    call_id = f"call_{anchor[:16]}"
    call_node = f"annc/remote_call/{call_id}"
    signature = f"annc_remote_{call_id}"
    members = frozenset(region.nodes)
    consumers_by_tensor: dict[str, set[TensorConsumer]] = {}
    for edge in view.edges:
        if edge.target in members:
            consumers_by_tensor.setdefault(
                canonical_tensor(edge.tensor), set()
            ).add(
                TensorConsumer(
                    node=edge.target, index=edge.index, control=edge.control
                )
            )

    inputs: list[CallInput] = []
    for index, tensor in enumerate(region.inputs):
        source_node = parse_tensor(tensor.tensor)[0]
        inside = source_node in members
        inputs.append(
            CallInput(
                name=f"input_{index:04d}",
                caller_tensor=tensor.tensor,
                callee_tensor=(
                    tensor.tensor
                    if inside
                    else f"annc/remote_input/{call_id}/{index}"
                ),
                dtype=tensor.dtype,
                shape=tensor.shape,
                evidence=tensor.evidence,
                consumers=tuple(
                    sorted(consumers_by_tensor.get(tensor.tensor, ()), key=TensorConsumer.sort_key)
                ),
            )
        )

    outputs: list[CallOutput] = []
    host_members = frozenset(candidate.side_nodes(candidate.host))
    for index, tensor in enumerate(region.outputs):
        source = tensor.tensor
        public_outputs = tuple(
            item.name for item in interface.outputs if item.tensor == source
        )
        consumers = tuple(
            sorted(
                {
                    TensorConsumer(node=edge.target, index=edge.index, control=edge.control)
                    for edge in view.outgoing(parse_tensor(source)[0])
                    if canonical_tensor(edge.tensor) == source
                    and edge.target in host_members
                },
                key=TensorConsumer.sort_key,
            )
        )
        outputs.append(
            CallOutput(
                name=f"output_{index:04d}",
                callee_source_tensor=source,
                callee_tensor=f"annc/remote_output/{call_id}/{index}",
                caller_tensor=f"{call_node}:{index}",
                dtype=tensor.dtype,
                shape=tensor.shape,
                evidence=tensor.evidence,
                consumers=consumers,
                public_outputs=public_outputs,
            )
        )
    return RemoteCallSpec(
        id=call_id,
        caller=candidate.host,
        callee=region.target,
        origin_anchor=region.anchor,
        call_node=call_node,
        callee_signature=signature,
        inputs=tuple(inputs),
        outputs=tuple(outputs),
    )


def _check_control_between_regions(
    view: GraphView, regions: tuple[InvocationRegion, ...]
) -> None:
    region_of = {
        name: (region.target, region.anchor)
        for region in regions
        for name in region.nodes
    }
    for edge in view.edges:
        if not edge.control:
            continue
        source = region_of.get(edge.source)
        target = region_of.get(edge.target)
        if source is not None and target is not None and source != target:
            raise CommunicationCapabilityError(
                f"control edge {edge.source!r} -> {edge.target!r} crosses "
                "invocation regions; control dependencies stay inside one call"
            )


def _check_region_visibility(
    candidate: CutCandidate,
    regions: tuple[InvocationRegion, ...],
) -> None:
    """Every cross-target data edge must be visible in exactly one region."""
    covered: dict[tuple[str, str, int], int] = {}
    for region in regions:
        for tensor in region.inputs:
            name, port = parse_tensor(tensor.tensor)
            covered[(name, tensor.tensor, port)] = (
                covered.get((name, tensor.tensor, port), 0) + 1
            )
        for tensor in region.outputs:
            name, port = parse_tensor(tensor.tensor)
            covered[(name, tensor.tensor, port)] = (
                covered.get((name, tensor.tensor, port), 0) + 1
            )
    for edge in candidate.boundary_edges:
        if edge.control:
            continue
        tensor = canonical_tensor(edge.tensor)
        name, port = parse_tensor(tensor)
        key = (name, tensor, port)
        if covered.get(key, 0) != 1:
            raise CommunicationCapabilityError(
                f"boundary tensor {tensor!r} is covered "
                f"{covered.get(key, 0)} times by invocation regions"
            )
