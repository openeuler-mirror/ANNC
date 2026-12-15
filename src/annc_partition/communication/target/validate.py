"""Independent checks for target communication plans."""

from __future__ import annotations

import hashlib
from collections import deque
from typing import Any, Mapping

from annc_partition.common.errors import (
    CommunicationCapabilityError,
    CommunicationContractError,
    stable_json_bytes,
)
from annc_partition.communication.target.plan import (
    TargetCall,
    TargetCommunicationPlan,
    BoundaryTensor,
    ControlEdgeRef,
    TensorConsumerRef,
)
from annc_partition.communication.contracts import (
    check_model_tags, check_public_inputs, plan_contracts, resolve_target_interface,
)
from annc_partition.reader.tensors import (
    canonical_tensor,
    merge_tensor_shapes,
    node_defs,
    parse_tensor,
    tensor_signature,
)
from annc_partition.partition.partition import CutCandidate, ValidatedPlan
from annc_partition.partition.spec import spec_sha256
from annc_partition.reader.graph import GraphView
from annc_partition.reader.interface import ModelInterfaceSpec
from annc_partition.reader.reader import SavedModelFile


class TargetCommunicationPlanValidator:
    """Recompute a completed plan from the source graph and validated cut."""

    def validate(
        self,
        model: SavedModelFile,
        validated: ValidatedPlan,
        plan: TargetCommunicationPlan,
        *,
        custom_ops: Any = None,
    ) -> None:
        if validated.report.errors:
            raise CommunicationContractError("target plan requires a validated partition")
        candidate = validated.candidate
        if (
            plan.graph_sha256 != model.sha256
            or plan.graph_sha256 != validated.graph_sha256
            or plan.graph_sha256 != candidate.spec.graph_sha256
        ):
            raise CommunicationContractError(
                "target plan graph SHA256 does not match the validated model"
            )
        check_model_tags(model, validated)
        if plan.tags != tuple(sorted(model.tags)):
            raise CommunicationContractError("target plan tags do not match the selected MetaGraph")
        if plan.partition_spec_sha256 != spec_sha256(candidate.spec):
            raise CommunicationContractError(
                "target plan PartitionSpec SHA256 does not match"
            )
        if plan.host != candidate.host:
            raise CommunicationContractError(
                "target plan host does not match the validated partition"
            )
        targets = sorted(
            side.id for side in candidate.sides if side.id != candidate.host
        )
        if len(candidate.sides) != 2 or len(targets) != 1:
            raise CommunicationCapabilityError(
                "target planner requires exactly one host and one non-host target"
            )
        if [call.callee for call in plan.calls] != targets:
            raise CommunicationContractError(
                "target calls do not cover exactly the non-host targets"
            )

        custom_ops = plan_contracts(validated, custom_ops)
        view = GraphView.from_graph_def(
            model.graph_def, label=model.path, custom_ops=custom_ops
        )
        defs = node_defs(model.graph_def)
        interface = resolve_target_interface(model, validated, view, defs, custom_ops)
        check_public_inputs(candidate, interface, view)
        if plan.interface != interface:
            raise CommunicationContractError(
                "target plan interface differs from the resolved model interface"
            )

        for call in plan.calls:
            _validate_call(call, candidate, view, defs, interface)
        _check_call_cycles(plan, candidate, view)


def _validate_call(
    call: TargetCall,
    candidate: CutCandidate,
    view: GraphView,
    defs: Mapping[str, Any],
    interface: ModelInterfaceSpec,
) -> None:
    if call.caller != candidate.host:
        raise CommunicationContractError(
            f"target call {call.id!r} has the wrong caller target"
        )
    target_nodes = tuple(sorted(candidate.side_nodes(call.callee)))
    if call.nodes != target_nodes:
        raise CommunicationContractError(
            f"target call {call.id!r} does not preserve the "
            "original target node set"
        )
    expected_inputs, expected_outputs = _expected_boundaries(
        candidate, call.callee, view, defs, interface
    )
    if call.inputs != expected_inputs:
        raise CommunicationContractError(
            f"target call {call.id!r} inputs do not match "
            "recomputed graph boundaries"
        )
    if call.outputs != expected_outputs:
        raise CommunicationContractError(
            f"target call {call.id!r} outputs do not match "
            "recomputed graph boundaries"
        )
    expected_control_inputs, expected_control_outputs = _expected_control_edges(
        candidate, call.callee, view
    )
    if call.control_inputs != expected_control_inputs:
        raise CommunicationContractError(
            f"target call {call.id!r} control_inputs do not match "
            "recomputed graph boundaries"
        )
    if call.control_outputs != expected_control_outputs:
        raise CommunicationContractError(
            f"target call {call.id!r} control_outputs do not match "
            "recomputed graph boundaries"
        )
    id_payload = {
        "caller": call.caller,
        "callee": call.callee,
        "nodes": list(call.nodes),
        "inputs": [item.tensor for item in call.inputs],
        "outputs": [item.tensor for item in call.outputs],
        "control_inputs": [edge.to_json_dict() for edge in call.control_inputs],
        "control_outputs": [edge.to_json_dict() for edge in call.control_outputs],
    }
    digest = hashlib.sha256(stable_json_bytes(id_payload)).hexdigest()[:16]
    expected_id = f"target_{digest}"
    if call.id != expected_id:
        raise CommunicationContractError(
            f"target call id {call.id!r} does not match its contract"
        )


def _expected_boundaries(
    candidate: CutCandidate,
    target: str,
    view: GraphView,
    defs: Mapping[str, Any],
    interface: ModelInterfaceSpec,
) -> tuple[tuple[BoundaryTensor, ...], tuple[BoundaryTensor, ...]]:
    host_nodes = frozenset(candidate.side_nodes(candidate.host))
    target_nodes = frozenset(candidate.side_nodes(target))
    infrastructure = frozenset(candidate.shared_infrastructure_nodes)
    inputs: dict[str, dict[str, Any]] = {}
    outputs: dict[str, dict[str, Any]] = {}
    for edge in view.edges:
        if edge.control or edge.source in infrastructure or edge.target in infrastructure:
            continue
        source_side = (
            candidate.host
            if edge.source in host_nodes
            else target if edge.source in target_nodes else None
        )
        target_side = (
            candidate.host
            if edge.target in host_nodes
            else target if edge.target in target_nodes else None
        )
        if source_side == candidate.host and target_side == target:
            _add_fact(inputs, edge.tensor, edge.target, edge.index, None, view, defs)
        elif source_side == target and target_side == candidate.host:
            _add_fact(outputs, edge.tensor, edge.target, edge.index, None, view, defs)

    for item in interface.inputs:
        producer, _ = parse_tensor(item.tensor)
        if producer in target_nodes:
            _add_fact(
                inputs,
                item.tensor,
                None,
                None,
                item.name,
                view,
                defs,
                item.dtype,
                item.shape,
                item.evidence,
            )
            tensor = canonical_tensor(item.tensor)
            for edge in view.outgoing(producer):
                if (
                    not edge.control
                    and edge.target in target_nodes
                    and canonical_tensor(edge.tensor) == tensor
                ):
                    _add_fact(
                        inputs, item.tensor, edge.target, edge.index, None, view, defs
                    )
    for item in interface.outputs:
        producer, _ = parse_tensor(item.tensor)
        if producer in target_nodes:
            _add_fact(
                outputs,
                item.tensor,
                None,
                None,
                item.name,
                view,
                defs,
                item.dtype,
                item.shape,
                item.evidence,
            )

    return _freeze_facts(inputs), _freeze_facts(outputs)


def _expected_control_edges(
    candidate: CutCandidate, target: str, view: GraphView
) -> tuple[tuple[ControlEdgeRef, ...], tuple[ControlEdgeRef, ...]]:
    """Recompute control boundaries from source edges, not candidate claims."""
    caller_nodes = frozenset(candidate.side_nodes(candidate.host))
    callee_nodes = frozenset(candidate.side_nodes(target))
    inputs, outputs = [], []
    for edge in view.edges:
        if not edge.control:
            continue
        if edge.source in caller_nodes and edge.target in callee_nodes:
            inputs.append(ControlEdgeRef(edge.source, edge.target, edge.index))
        elif edge.source in callee_nodes and edge.target in caller_nodes:
            outputs.append(ControlEdgeRef(edge.source, edge.target, edge.index))
    return tuple(sorted(inputs)), tuple(sorted(outputs))


def _check_call_cycles(
    plan: TargetCommunicationPlan,
    candidate: CutCandidate,
    view: GraphView,
) -> None:
    """Reject a plan whose call can depend on one of its own outputs.

    The object is the plan, not the cut: upstream producers, downstream
    consumers and both control endpoints are read from the call contract, and
    the callee node set is the one the plan declares. The source graph is only
    used to expand the caller-side path between a consumer and a producer;
    shared infrastructure is skipped exactly as the cut validator skips it.
    With one call per target this reachability is complete; a future
    multi-call plan must also carry call-to-call edges.
    """
    callee_nodes = frozenset(
        name for call in plan.calls for name in call.nodes
    )
    callers = (
        frozenset(view.nodes)
        - callee_nodes
        - frozenset(candidate.shared_infrastructure_nodes)
    )
    adjacency: dict[str, set[str]] = {}
    for edge in view.edges:
        if edge.source in callers and edge.target in callers:
            adjacency.setdefault(edge.source, set()).add(edge.target)
    for call in plan.calls:
        upstream = _call_upstream(call, callers)
        downstream = _call_downstream(call, callers)
        if not upstream or not downstream:
            continue
        if _reachable_from(adjacency, downstream, upstream):
            raise CommunicationCapabilityError(
                f"target call {call.id!r} depends on its own "
                "output: a caller node downstream of the call also feeds it"
            )


def _call_upstream(
    call: TargetCall, callers: frozenset[str]
) -> set[str]:
    """Caller-side nodes this call reads: input producers and control sources."""
    nodes = set()
    for item in call.inputs:
        producer, _ = parse_tensor(item.tensor)
        if producer in callers:
            nodes.add(producer)
    for edge in call.control_inputs:
        if edge.source in callers:
            nodes.add(edge.source)
    return nodes


def _call_downstream(
    call: TargetCall, callers: frozenset[str]
) -> set[str]:
    """Caller-side nodes this call wakes: output consumers and control targets."""
    nodes = set()
    for item in call.outputs:
        for consumer in item.consumers:
            if consumer.node in callers:
                nodes.add(consumer.node)
    for edge in call.control_outputs:
        if edge.target in callers:
            nodes.add(edge.target)
    return nodes


def _reachable_from(
    adjacency: Mapping[str, set[str]],
    starts: set[str],
    targets: set[str],
) -> bool:
    """Whether any start reaches any target over caller-side edges."""
    seen = set(starts)
    queue = deque(starts)
    while queue:
        node = queue.popleft()
        if node in targets:
            return True
        for nxt in sorted(adjacency.get(node, ())):
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    return False


def _add_fact(
    facts: dict[str, dict[str, Any]],
    tensor: str,
    consumer: str | None,
    index: int | None,
    public_name: str | None,
    view: GraphView,
    defs: Mapping[str, Any],
    declared_dtype: str | None = None,
    declared_shape: Any = None,
    declared_evidence: str = "observed",
) -> None:
    ref = canonical_tensor(tensor)
    record = facts.get(ref)
    if record is None:
        dtype, shape, evidence = tensor_signature(
            view, defs, ref, fallback_dtype=declared_dtype,
            fallback_evidence=declared_evidence,
        )
        if declared_dtype is not None and dtype != declared_dtype:
            raise CommunicationContractError(
                f"interface dtype conflicts with source graph for {ref!r}"
            )
        record = {
            "dtype": dtype,
            "shape": merge_tensor_shapes(shape, declared_shape, ref),
            "evidence": evidence,
            "consumers": set(),
            "public_names": set(),
        }
        facts[ref] = record
    elif declared_dtype is not None and record["dtype"] != declared_dtype:
        raise CommunicationContractError(
            f"interface dtype conflicts with source graph for {ref!r}"
        )
    else:
        record["shape"] = merge_tensor_shapes(record["shape"], declared_shape, ref)
    if consumer is not None and index is not None:
        record["consumers"].add(TensorConsumerRef(node=consumer, index=index))
    if public_name is not None:
        record["public_names"].add(public_name)


def _freeze_facts(facts: dict[str, dict[str, Any]]) -> tuple[BoundaryTensor, ...]:
    result = []
    for tensor, record in sorted(facts.items()):
        result.append(
            BoundaryTensor(
                name=parse_tensor(tensor)[0],
                tensor=tensor,
                dtype=record["dtype"],
                shape=record["shape"],
                evidence=record["evidence"],
                consumers=tuple(sorted(record["consumers"])),
                public_names=tuple(sorted(record["public_names"])),
            )
        )
    return tuple(result)
