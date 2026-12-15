"""Independent checks for the rewritten caller of a target call.

Plan-level identity, boundary recomputation and cycle checks stay owned by
``TargetCommunicationPlanValidator``; this module runs that validator first
and then independently decodes the materialized SavedModels to verify every
generated node, rewritten edge, attribute and zero-SignatureDef contract of
the caller against the operator description left next to the model. The I/O
file is read back and compared, value by value, with what the description
prescribes for the tensors the caller must expose.
"""

from __future__ import annotations

import logging
from typing import Any, Mapping

from annc_partition.common.errors import (
    CommunicationCapabilityError,
    CommunicationContractError,
    stable_json_bytes,
)
from annc_partition.communication.target.op_spec import (
    CommunicationOpSpec,
    attribute_value,
    decode_standard_json,
    io_file_document,
    is_node_name,
    read_attr,
    resolve_options,
)
from annc_partition.communication.target.plan import (
    TargetCall,
    TargetCommunicationPlan,
)
from annc_partition.communication.target.transform import (
    plan_call_node,
    plan_control_ref,
    plan_node_inputs,
    plan_output_tensor,
)
from annc_partition.communication.target.validate import (
    TargetCommunicationPlanValidator,
)
from annc_partition.communication.plan import FORBIDDEN_PLAN_KEYS
from annc_partition.communication.tensors import canonical_tensor, parse_tensor
from annc_partition.communication.transform import ConnectedModel, ConnectedPlan
from annc_partition.communication.validate import _error, _parse_connected
from annc_partition.partition.partition import ValidatedPlan
from annc_partition.reader.reader import SavedModelFile
from annc_partition.validate import ValidationReport

logger = logging.getLogger(__name__)


class TargetCallConnectedValidator:
    """Validate a plan together with its rewritten models.

    ``op_spec`` is the operator description left next to the model; when it is
    omitted the conventional file is read. ``options`` supplies the
    integers the description sources from options, keyed by callee target and
    described attribute name.
    """

    def validate(
        self,
        model: SavedModelFile,
        validated: ValidatedPlan,
        connected: ConnectedPlan,
        *,
        op_spec: CommunicationOpSpec | None = None,
        options: Mapping[str, Mapping[str, int]] | None = None,
    ) -> ValidationReport:
        op_spec = CommunicationOpSpec.require(model, op_spec)
        plan = connected.plan
        entries: list[Any] = []
        try:
            TargetCommunicationPlanValidator().validate(model, validated, plan)
        except (CommunicationContractError, CommunicationCapabilityError) as exc:
            _error(entries, "communication_contract_mismatch", "plan", str(exc))
        self._check_environment(plan.to_json_dict(), entries)
        self._check_models(
            model, validated, plan, connected, entries, op_spec, options
        )
        report = ValidationReport.build(entries)
        logger.debug(
            "target call connected validation: errors=%d warnings=%d info=%d",
            len(report.errors),
            len(report.warnings),
            len(report.info),
        )
        return report

    @staticmethod
    def _check_environment(payload: Any, entries: list[Any], path: str = "$") -> None:
        """The plan must stay free of endpoints, credentials and timeouts."""
        if isinstance(payload, dict):
            for key, value in payload.items():
                if key in FORBIDDEN_PLAN_KEYS:
                    _error(
                        entries,
                        "communication_plan_environment",
                        f"{path}.{key}",
                        "the communication plan must not carry endpoints, "
                        "credentials, timeouts or a transport name",
                    )
                TargetCallConnectedValidator._check_environment(
                    value, entries, f"{path}.{key}"
                )
        elif isinstance(payload, list):
            for index, value in enumerate(payload):
                TargetCallConnectedValidator._check_environment(
                    value, entries, f"{path}[{index}]"
                )

    @staticmethod
    def _check_models(
        model: SavedModelFile,
        validated: ValidatedPlan,
        plan: TargetCommunicationPlan,
        connected: ConnectedPlan,
        entries: list[Any],
        op_spec: CommunicationOpSpec,
        options: Mapping[str, Mapping[str, int]] | None,
    ) -> None:
        expected = {plan.host} | {call.callee for call in plan.calls}
        targets = {item.target for item in connected.models}
        if targets != expected:
            _error(
                entries,
                "communication_callee_mismatch",
                "models",
                f"connected targets {sorted(targets)} differ from {sorted(expected)}",
            )
        metas: dict[str, Any] = {}
        by_target: dict[str, ConnectedModel] = {}
        for item in connected.models:
            by_target[item.target] = item
            try:
                _, meta = _parse_connected(item, model)
            except CommunicationContractError as exc:
                _error(entries, "communication_saved_model", item.target, str(exc))
                continue
            metas[item.target] = meta
            _check_references(meta.graph_def, item.target, entries)

        if plan.host in metas:
            _check_caller_interface(
                model, by_target[plan.host], metas[plan.host], plan, entries, op_spec
            )
        for call in plan.calls:
            if call.caller in metas:
                _check_caller_graph(
                    plan, call, metas[call.caller], entries, op_spec, options
                )


def _check_references(graph_def: Any, target: str, entries: list[Any]) -> None:
    names = {node.name for node in graph_def.node}
    for node in graph_def.node:
        for ref in node.input:
            base = canonical_tensor(ref[1:] if ref.startswith("^") else ref).rsplit(":", 1)[0]
            if base not in names:
                _error(
                    entries,
                    "communication_graph_reference",
                    node.name,
                    f"{target}: references unresolved input {ref!r}",
                )


def _check_io_file(
    connected_model: ConnectedModel,
    op_spec: CommunicationOpSpec,
    tags: tuple[str, ...],
    inputs: list[str],
    outputs: list[str],
    subject: str,
    entries: list[Any],
) -> None:
    """The I/O file is the one the description describes, in canonical JSON."""
    code = "communication_signature_mismatch"
    expected_name = op_spec.io_file.filename
    if connected_model.io_file is None:
        _error(entries, code, subject, f"the I/O file {expected_name!r} is missing")
        return
    name, raw = connected_model.io_file
    if name != expected_name:
        _error(
            entries,
            code,
            subject,
            f"I/O file is named {name!r}; the description declares {expected_name!r}",
        )
    try:
        actual = decode_standard_json(raw, f"{subject}: {name}")
    except CommunicationContractError as exc:
        _error(entries, code, subject, str(exc))
        return
    expected = io_file_document(
        op_spec.io_file, tags=tags, inputs=tuple(inputs), outputs=tuple(outputs)
    )
    if stable_json_bytes(actual) != stable_json_bytes(expected):
        _error(
            entries,
            code,
            subject,
            f"{name} differs from the description at "
            f"{_first_difference(expected, actual)}",
        )
    elif raw != stable_json_bytes(actual):
        _error(entries, code, subject, f"{name} is not in canonical form")


def _first_difference(expected: Any, actual: Any, path: str = "$") -> str:
    """Where two decoded JSON values first differ, as a JSON path."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        for key in sorted(set(expected) | set(actual)):
            if key not in actual:
                return f"{path}.{key}, which is missing"
            if key not in expected:
                return f"{path}.{key}, which the description does not declare"
            if stable_json_bytes(expected[key]) != stable_json_bytes(actual[key]):
                return _first_difference(expected[key], actual[key], f"{path}.{key}")
    elif isinstance(expected, list) and isinstance(actual, list):
        for index in range(max(len(expected), len(actual))):
            if index >= len(actual):
                return f"{path}[{index}], which is missing"
            if index >= len(expected):
                return f"{path}[{index}], which the description does not declare"
            if stable_json_bytes(expected[index]) != stable_json_bytes(actual[index]):
                return _first_difference(expected[index], actual[index], f"{path}[{index}]")
    return f"{path}: {actual!r}"


def _check_caller_interface(
    model: SavedModelFile,
    connected_model: ConnectedModel,
    meta: Any,
    plan: TargetCommunicationPlan,
    entries: list[Any],
    op_spec: CommunicationOpSpec,
) -> None:
    """Zero SignatureDef on the caller; the I/O file names the public tensors."""
    subject = f"caller {plan.host}"
    if meta.signature_def:
        _error(
            entries,
            "communication_signature_mismatch",
            subject,
            f"caller must not carry SignatureDef entries: {sorted(meta.signature_def)}",
        )
    ports = {
        canonical_tensor(output.tensor): plan_output_tensor(
            plan_call_node(op_spec, call), index
        )
        for call in plan.calls
        for index, output in enumerate(call.outputs)
    }
    expected_inputs = [canonical_tensor(item.tensor) for item in plan.interface.inputs]
    expected_outputs = [
        ports.get(canonical_tensor(item.tensor), canonical_tensor(item.tensor))
        for item in plan.interface.outputs
    ]
    _check_io_file(
        connected_model, op_spec, model.tags, expected_inputs, expected_outputs,
        subject, entries,
    )


def _check_caller_graph(
    plan: TargetCommunicationPlan,
    call: TargetCall,
    meta: Any,
    entries: list[Any],
    op_spec: CommunicationOpSpec,
    options: Mapping[str, Mapping[str, int]] | None,
) -> None:
    nodes = {node.name: node for node in meta.graph_def.node}
    call_node = plan_call_node(op_spec, call)
    if not is_node_name(call_node):
        _error(
            entries,
            "communication_call_node_mismatch",
            call.id,
            f"generated node name {call_node!r} is not a valid TensorFlow node name",
        )
    node = nodes.get(call_node)
    if node is None:
        _error(
            entries,
            "communication_call_node_mismatch",
            call.id,
            f"caller node {call_node!r} is missing",
        )
    else:
        if node.op != op_spec.call_op.op_type:
            _error(
                entries,
                "communication_call_node_mismatch",
                call.id,
                f"caller node uses op {node.op!r}, the description declares "
                f"{op_spec.call_op.op_type!r}",
            )
        if [_normalise_ref(ref) for ref in node.input] != [
            _normalise_ref(ref) for ref in plan_node_inputs(call)
        ]:
            _error(
                entries,
                "communication_call_node_mismatch",
                call.id,
                "call node inputs differ from the plan order",
            )
        _check_call_attrs(node, call, op_spec, options, entries)
    retained = {parse_tensor(item.tensor)[0] for item in plan.interface.inputs}
    leaked = sorted((set(call.nodes) - retained) & set(nodes))
    if leaked:
        _error(
            entries,
            "communication_caller_graph",
            leaked[0],
            f"caller graph still contains {len(leaked)} node(s) of call {call.id!r}",
        )
    for index, output in enumerate(call.outputs):
        for consumer in output.consumers:
            target = nodes.get(consumer.node)
            if target is None:
                _error(
                    entries,
                    "communication_caller_graph",
                    consumer.node,
                    f"consumer of output {index} of call {call.id!r} is missing "
                    "from the caller",
                )
            elif consumer.index >= len(target.input) or (
                target.input[consumer.index] != plan_output_tensor(call_node, index)
            ):
                _error(
                    entries,
                    "communication_caller_graph",
                    consumer.node,
                    f"input #{consumer.index} does not read output {index} of "
                    f"call {call.id!r}",
                )
    checked_control_targets: set[str] = set()
    for edge in call.control_outputs:
        target = nodes.get(edge.target)
        if target is None:
            _error(
                entries,
                "communication_caller_graph",
                edge.target,
                f"control consumer of call {call.id!r} is missing from the caller",
            )
            continue
        if f"^{edge.source}" in target.input:
            _error(
                entries,
                "communication_caller_graph",
                edge.target,
                f"still carries original control edge ^{edge.source}",
            )
        if edge.target in checked_control_targets:
            continue
        checked_control_targets.add(edge.target)
        control_ref = plan_control_ref(call_node)
        count = sum(1 for ref in target.input if ref == control_ref)
        if count != 1:
            _error(
                entries,
                "communication_caller_graph",
                edge.target,
                f"expected exactly one control dependency {control_ref!r}; "
                f"found {count}",
            )


def _normalise_ref(ref: str) -> str:
    return ref if ref.startswith("^") else canonical_tensor(ref)


def _check_call_attrs(
    node: Any,
    call: TargetCall,
    op_spec: CommunicationOpSpec,
    options: Mapping[str, Mapping[str, int]] | None,
    entries: list[Any],
) -> None:
    """The call node carries exactly the described attributes, each with its derived value."""

    def fault(message: str) -> None:
        _error(entries, "communication_call_node_mismatch", call.id, message)

    declared = tuple(spec.name for spec in op_spec.call_op.attributes)
    extra = sorted(set(node.attr) - set(declared))
    if extra:
        fault(f"call node carries attributes the description does not define: {extra}")
    missing = [key for key in declared if key not in node.attr]
    if missing:
        fault(f"call node lacks the attribute(s) {missing}")
        return
    option_value = resolve_options(op_spec, call, options)
    for spec in op_spec.call_op.attributes:
        try:
            actual = read_attr(node.attr[spec.name], spec.proto, label=spec.name)
            expected = attribute_value(call, spec, option_value.get(spec.name))
        except CommunicationContractError as exc:
            fault(str(exc))
            continue
        if actual != expected:
            fault(f"{spec.name} attribute differs from the call")
