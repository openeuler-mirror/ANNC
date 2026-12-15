"""Plan whole-target calls from validated graph boundaries."""

from __future__ import annotations

import hashlib
import logging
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
from annc_partition.communication.target.validate import (
    TargetCommunicationPlanValidator,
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

logger = logging.getLogger(__name__)


class TargetCommunicationPlanner:
    """Generate a plan-only caller contract; no graph is modified here."""

    def plan(
        self,
        model: SavedModelFile,
        validated: ValidatedPlan,
        *,
        custom_ops: Any = None,
    ) -> TargetCommunicationPlan:
        candidate = validated.candidate
        _check_model_identity(model, validated, candidate)
        check_model_tags(model, validated)
        caller, targets = _resolve_targets(candidate)
        custom_ops = plan_contracts(validated, custom_ops)
        view = GraphView.from_graph_def(
            model.graph_def, label=model.path, custom_ops=custom_ops
        )
        defs = node_defs(model.graph_def)
        interface = resolve_target_interface(model, validated, view, defs, custom_ops)
        check_public_inputs(candidate, interface, view)

        target = targets[0]
        call_inputs = _collect_inputs(candidate, view, interface, target, defs)
        call_outputs = _collect_outputs(candidate, view, interface, target, defs)
        control_inputs, control_outputs = _collect_control_edges(candidate, target)
        if not call_outputs and not control_outputs:
            raise CommunicationCapabilityError(
                f"target {target!r} has no observable output for a "
                "target call"
            )
        nodes = tuple(sorted(candidate.side_nodes(target)))
        call_id = _call_id(
            caller, target, nodes, call_inputs, call_outputs,
            control_inputs, control_outputs,
        )
        call = TargetCall(
            id=call_id,
            caller=caller,
            callee=target,
            nodes=nodes,
            inputs=call_inputs,
            outputs=call_outputs,
            control_inputs=control_inputs,
            control_outputs=control_outputs,
        )
        plan = TargetCommunicationPlan(
            graph_sha256=model.sha256,
            tags=tuple(sorted(model.tags)),
            partition_spec_sha256=spec_sha256(candidate.spec),
            host=caller,
            interface=interface,
            calls=(call,),
        )
        TargetCommunicationPlanValidator().validate(
            model, validated, plan, custom_ops=custom_ops
        )
        logger.info(
            "target plan: calls=%d targets=%s",
            len(plan.calls),
            ",".join(call.callee for call in plan.calls),
        )
        return plan


def _resolve_targets(candidate: CutCandidate) -> tuple[str, tuple[str, ...]]:
    if len(candidate.sides) != 2:
        raise CommunicationCapabilityError(
            "target planner supports exactly two targets; got "
            f"{sorted(side.id for side in candidate.sides)}"
        )
    targets = tuple(
        sorted(side.id for side in candidate.sides if side.id != candidate.host)
    )
    if len(targets) != 1:
        raise CommunicationCapabilityError(
            "target planner requires one host and one non-host target"
        )
    return candidate.host, targets


def _check_model_identity(
    model: SavedModelFile, validated: ValidatedPlan, candidate: CutCandidate
) -> None:
    if validated.graph_sha256 != model.sha256:
        raise CommunicationContractError(
            "validated plan graph SHA256 does not match the supplied model"
        )
    if candidate.spec.graph_sha256 != model.sha256:
        raise CommunicationContractError(
            "PartitionSpec graph SHA256 does not match the supplied model"
        )
    if validated.report.errors:
        raise CommunicationContractError(
            "target planning requires a partition with no errors"
        )


def _collect_inputs(
    candidate: CutCandidate,
    view: GraphView,
    interface: ModelInterfaceSpec,
    target: str,
    defs: Mapping[str, Any],
) -> tuple[BoundaryTensor, ...]:
    facts: dict[str, dict[str, Any]] = {}
    for edge in candidate.boundary_edges:
        if edge.control:
            continue
        if edge.source_side != candidate.host or edge.target_side != target:
            continue
        tensor = canonical_tensor(edge.tensor)
        record = _get_tensor_fact(
            facts, tensor, edge.dtype, edge.shape, edge.evidence, view, defs
        )
        _merge_edge_consumer(record, edge.target, edge.index)

    target_nodes = frozenset(candidate.side_nodes(target))
    for item in interface.inputs:
        tensor = canonical_tensor(item.tensor)
        producer, _ = parse_tensor(tensor)
        if producer not in target_nodes:
            continue
        record = _get_tensor_fact(
            facts, tensor, item.dtype, item.shape, item.evidence, view, defs
        )
        record["public_names"].add(item.name)
        for edge in view.outgoing(producer):
            if (
                not edge.control
                and edge.target in target_nodes
                and canonical_tensor(edge.tensor) == tensor
            ):
                _merge_edge_consumer(record, edge.target, edge.index)

    return tuple(
        _boundary_tensor(tensor, record)
        for tensor, record in sorted(facts.items())
    )


def _collect_outputs(
    candidate: CutCandidate,
    view: GraphView,
    interface: ModelInterfaceSpec,
    target: str,
    defs: Mapping[str, Any],
) -> tuple[BoundaryTensor, ...]:
    facts: dict[str, dict[str, Any]] = {}
    for edge in candidate.boundary_edges:
        if edge.control:
            continue
        if edge.source_side != target or edge.target_side != candidate.host:
            continue
        tensor = canonical_tensor(edge.tensor)
        record = _get_tensor_fact(
            facts, tensor, edge.dtype, edge.shape, edge.evidence, view, defs
        )
        _merge_edge_consumer(record, edge.target, edge.index)

    target_nodes = frozenset(candidate.side_nodes(target))
    for item in interface.outputs:
        tensor = canonical_tensor(item.tensor)
        producer, _ = parse_tensor(tensor)
        if producer not in target_nodes:
            continue
        record = _get_tensor_fact(
            facts, tensor, item.dtype, item.shape, item.evidence, view, defs
        )
        record["public_names"].add(item.name)

    result = []
    for tensor, record in sorted(facts.items()):
        result.append(_boundary_tensor(tensor, record))
    return tuple(result)


def _collect_control_edges(
    candidate: CutCandidate, target: str
) -> tuple[tuple[ControlEdgeRef, ...], tuple[ControlEdgeRef, ...]]:
    inputs, outputs = [], []
    for edge in candidate.boundary_edges:
        if not edge.control:
            continue
        if edge.source_side == candidate.host and edge.target_side == target:
            inputs.append(ControlEdgeRef(edge.source, edge.target, edge.index))
        elif edge.source_side == target and edge.target_side == candidate.host:
            outputs.append(ControlEdgeRef(edge.source, edge.target, edge.index))
    return tuple(sorted(inputs)), tuple(sorted(outputs))


def _get_tensor_fact(
    facts: dict[str, dict[str, Any]],
    tensor: str,
    declared_dtype: str | None,
    declared_shape: Any,
    declared_evidence: str,
    view: GraphView,
    defs: Mapping[str, Any],
) -> dict[str, Any]:
    observed_dtype, observed_shape, evidence = tensor_signature(
        view, defs, tensor, fallback_dtype=declared_dtype,
        fallback_evidence=declared_evidence,
    )
    if declared_dtype is not None and declared_dtype != observed_dtype:
        raise CommunicationContractError(
            f"boundary tensor {tensor!r} dtype {declared_dtype!r} conflicts "
            f"with graph dtype {observed_dtype!r}"
        )
    shape = merge_tensor_shapes(observed_shape, declared_shape, tensor)
    record = facts.get(tensor)
    if record is None:
        record = {
            "name": parse_tensor(tensor)[0],
            "dtype": observed_dtype,
            "shape": shape,
            "evidence": evidence,
            "consumers": set(),
            "public_names": set(),
        }
        facts[tensor] = record
    else:
        if record["dtype"] != observed_dtype:
            raise CommunicationContractError(
                f"boundary tensor {tensor!r} has conflicting dtype evidence"
            )
        record["shape"] = merge_tensor_shapes(record["shape"], shape, tensor)
    return record


def _merge_edge_consumer(record: dict[str, Any], node: str, index: int) -> None:
    record["consumers"].add(TensorConsumerRef(node=node, index=index))


def _boundary_tensor(tensor: str, record: dict[str, Any]) -> BoundaryTensor:
    return BoundaryTensor(
        name=record["name"],
        tensor=tensor,
        dtype=record["dtype"],
        shape=record["shape"],
        evidence=record["evidence"],
        consumers=tuple(sorted(record["consumers"])),
        public_names=tuple(sorted(record["public_names"])),
    )


def _call_id(
    caller: str,
    callee: str,
    nodes: tuple[str, ...],
    inputs: tuple[BoundaryTensor, ...],
    outputs: tuple[BoundaryTensor, ...],
    control_inputs: tuple[ControlEdgeRef, ...],
    control_outputs: tuple[ControlEdgeRef, ...],
) -> str:
    payload = {
        "caller": caller,
        "callee": callee,
        "nodes": list(nodes),
        "inputs": [item.tensor for item in inputs],
        "outputs": [item.tensor for item in outputs],
        "control_inputs": [edge.to_json_dict() for edge in control_inputs],
        "control_outputs": [edge.to_json_dict() for edge in control_outputs],
    }
    digest = hashlib.sha256(stable_json_bytes(payload)).hexdigest()
    return f"target_{digest[:16]}"
