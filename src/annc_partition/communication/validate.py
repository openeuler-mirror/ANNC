"""Independent validation of the communication plan and both rewritten graphs."""

from __future__ import annotations

import logging
from typing import Any, Mapping

from annc_partition.common.errors import (
    CommunicationContractError,
    PartitionResolveError,
)
from annc_partition.communication.plan import (
    FORBIDDEN_PLAN_KEYS,
    SUPPORTED_DTYPES,
    CommunicationPlan,
    InvocationRegion,
    RemoteCallSpec,
    TensorConsumer,
    normalise_shape,
)
from annc_partition.communication.lower import plan_contracts
from annc_partition.communication.tensors import (
    canonical_tensor,
    node_defs,
    parse_tensor,
    tensor_signature,
)
from annc_partition.communication.transform import ConnectedModel, ConnectedPlan
from annc_partition.partition.partition import CutCandidate, ValidatedPlan
from annc_partition.partition.spec import spec_sha256
from annc_partition.reader.graph import GraphView
from annc_partition.reader.interface import resolve_explicit_interface
from annc_partition.reader.reader import SavedModelFile
from annc_partition.validate.validator import ReportEntry, ValidationReport

logger = logging.getLogger(__name__)


class CommunicationValidator:
    """Recompute coverage, contracts, signatures and graph references."""

    def validate(
        self,
        model: SavedModelFile,
        validated: ValidatedPlan,
        connected: ConnectedPlan,
        *,
        custom_ops: Any = None,
    ) -> ValidationReport:
        custom_ops = plan_contracts(validated, custom_ops)
        plan = connected.plan
        candidate = validated.candidate
        view = GraphView.from_graph_def(
            model.graph_def, label=model.path, custom_ops=custom_ops
        )
        defs = node_defs(model.graph_def)
        entries: list[ReportEntry] = []

        self._check_identity(model, candidate, plan, entries)
        self._check_environment(plan.to_json_dict(), entries)
        self._check_callees(candidate, plan, entries)
        trusted = self._check_resolved_interface(
            model, validated, plan, entries, custom_ops=custom_ops
        )
        if trusted:
            try:
                self._check_generated_regions(candidate, view, defs, plan, entries)
                self._check_calls(candidate, view, defs, plan, entries)
                self._check_models(model, validated, connected, entries)
            except CommunicationContractError as exc:
                _error(
                    entries,
                    "communication_contract_mismatch",
                    "contract",
                    f"dependent contract check failed: {exc}",
                )
        else:
            logger.debug(
                "skipping interface-dependent checks: the explicit interface "
                "is not trusted"
            )
        report = ValidationReport.build(entries)
        logger.debug(
            "communication validation report: errors=%d warnings=%d info=%d",
            len(report.errors),
            len(report.warnings),
            len(report.info),
        )
        return report

    def _check_identity(
        self,
        model: SavedModelFile,
        candidate: CutCandidate,
        plan: CommunicationPlan,
        entries: list[ReportEntry],
    ) -> None:
        if plan.graph_sha256 != model.sha256:
            _error(
                entries,
                "communication_graph_mismatch",
                "graph_sha256",
                f"plan binds {plan.graph_sha256} but the model is {model.sha256}",
            )
        expected = spec_sha256(candidate.spec)
        if plan.partition_spec_sha256 != expected:
            _error(
                entries,
                "communication_graph_mismatch",
                "partition_spec_sha256",
                f"plan binds {plan.partition_spec_sha256} but the effective spec "
                f"is {expected}",
            )
        if not plan.calls:
            _error(
                entries,
                "communication_contract_mismatch",
                "calls",
                "plan contains no remote call",
            )

    def _check_environment(
        self, payload: Any, entries: list[ReportEntry], path: str = "$"
    ) -> None:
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
                self._check_environment(value, entries, f"{path}.{key}")
        elif isinstance(payload, list):
            for index, value in enumerate(payload):
                self._check_environment(value, entries, f"{path}[{index}]")

    def _check_callees(
        self,
        candidate: CutCandidate,
        plan: CommunicationPlan,
        entries: list[ReportEntry],
    ) -> None:
        declared = {side.id for side in candidate.sides}
        for callee in plan.callees:
            if callee.target not in declared:
                _error(
                    entries,
                    "communication_callee_mismatch",
                    callee.target,
                    "generated callee target is not declared",
                )
            if callee.model_sha256 != candidate.spec.graph_sha256:
                _error(
                    entries,
                    "communication_callee_mismatch",
                    callee.target,
                    "generated callee identity must bind the source graph hash",
                )
        call_targets = {call.callee for call in plan.calls}
        known = {callee.target for callee in plan.callees}
        for target in sorted(call_targets - known):
            _error(
                entries,
                "communication_callee_mismatch",
                target,
                "call targets an undeclared callee identity",
            )
        ids = [call.id for call in plan.calls]
        if len(set(ids)) != len(ids):
            _error(
                entries,
                "communication_call_id",
                "calls",
                "call ids are not unique",
            )
        for call in plan.calls:
            _check_call_names(call, entries)

    def _check_resolved_interface(
        self,
        model: SavedModelFile,
        validated: ValidatedPlan,
        plan: CommunicationPlan,
        entries: list[ReportEntry],
        *,
        custom_ops: Any = None,
    ) -> bool:
        """Compare spec, bound and plan interfaces; return whether they agree."""
        spec = validated.candidate.spec
        bound = validated.resolved_interface
        if spec.interface is None:
            if bound is not None or plan.interface.source == "explicit":
                _error(
                    entries,
                    "communication_interface_mismatch",
                    "interface",
                    "model.interface is absent but the plan uses an explicit "
                    "interface",
                )
                return False
            return True
        if bound is None:
            _error(
                entries,
                "communication_interface_mismatch",
                "interface",
                "model.interface is declared but no resolved explicit "
                "interface is carried by the validated plan",
            )
            return False
        try:
            expected = resolve_explicit_interface(
                model, spec.interface, custom_ops=custom_ops
            )
        except (PartitionResolveError, CommunicationContractError) as exc:
            _error(
                entries,
                "communication_interface_mismatch",
                "interface",
                f"explicit interface cannot be recomputed: {exc}",
            )
            return False
        expected_payload = expected.to_json_dict()
        trusted = True
        bound_payload = bound.to_json_dict()
        if bound_payload != expected_payload:
            differences = _interface_differences(
                expected_payload, bound_payload
            )
            _error(
                entries,
                "communication_interface_mismatch",
                "interface",
                "resolved interface differs from the recomputed explicit "
                "interface: " + "; ".join(differences[:6]),
            )
            trusted = False
        actual_payload = plan.interface.to_json_dict()
        if actual_payload != expected_payload:
            differences = _interface_differences(
                expected_payload, actual_payload
            )
            _error(
                entries,
                "communication_interface_mismatch",
                "interface",
                "plan interface differs from the recomputed explicit interface: "
                + "; ".join(differences[:6]),
            )
            trusted = False
        return trusted

    def _check_generated_regions(
        self,
        candidate: CutCandidate,
        view: GraphView,
        defs: Mapping[str, Any],
        plan: CommunicationPlan,
        entries: list[ReportEntry],
    ) -> None:
        side_of = {
            name: side.id for side in candidate.sides for name in side.nodes
        }
        computed: list[InvocationRegion] = []
        for side in candidate.sides:
            if side.id == candidate.host:
                continue
            members = frozenset(side.nodes)
            for component in _weak_components(view, members):
                inputs = _region_tensor_set(
                    candidate,
                    view,
                    defs,
                    component,
                    side.id,
                    plan.interface,
                    direction="in",
                )
                outputs = _region_tensor_set(
                    candidate,
                    view,
                    defs,
                    component,
                    side.id,
                    plan.interface,
                    direction="out",
                )
                if not inputs and not outputs:
                    continue
                computed.append(
                    InvocationRegion(
                        target=side.id,
                        anchor=_region_anchor(side.id, component, inputs, outputs),
                        nodes=component,
                        inputs=inputs,
                        outputs=outputs,
                    )
                )
        expected = {
            (region.target, region.anchor): region for region in computed
        }
        claimed = {
            (region.target, region.anchor): region for region in plan.regions
        }
        if set(expected) != set(claimed):
            _error(
                entries,
                "communication_region_coverage",
                "regions",
                "claim differs from recomputed regions; "
                f"missing={sorted(set(expected) - set(claimed))[:5]} "
                f"unexpected={sorted(set(claimed) - set(expected))[:5]}",
            )
        covered: set[str] = set()
        for region in plan.regions:
            for name in region.nodes:
                if side_of.get(name) != region.target:
                    _error(
                        entries,
                        "communication_region_coverage",
                        name,
                        f"region nodes must belong to {region.target!r}",
                    )
                if name in covered:
                    _error(
                        entries,
                        "communication_region_coverage",
                        name,
                        "node appears in more than one invocation region",
                    )
                covered.add(name)
            if region.target == candidate.host:
                _error(
                    entries,
                    "communication_region_coverage",
                    region.target,
                    "the host target must not host a remote invocation region",
                )
            recomputed = expected.get((region.target, region.anchor))
            if recomputed is not None:
                _compare_region(region, recomputed, entries)
        expected_nodes = {
            name
            for side in candidate.sides
            if side.id != candidate.host
            for name in side.nodes
        }
        missing = sorted(expected_nodes - covered)
        if missing:
            _error(
                entries,
                "communication_region_coverage",
                "regions",
                f"{len(missing)} non-host compute node(s) are outside every "
                f"region: {missing[:10]}",
            )
        self._check_region_dag(
            view, side_of, candidate.host, plan.regions, entries
        )
        region_anchors = {region.anchor for region in plan.regions}
        for call in plan.calls:
            if call.origin_anchor not in region_anchors:
                _error(
                    entries,
                    "communication_contract_mismatch",
                    call.id,
                    "generated call has no matching invocation region",
                )
        for region in plan.regions:
            matches = [
                call
                for call in plan.calls
                if call.origin_anchor == region.anchor
                and call.callee == region.target
            ]
            if len(matches) != 1:
                _error(
                    entries,
                    "communication_contract_mismatch",
                    region.anchor,
                    f"region must map to exactly one call, found {len(matches)}",
                )

    def _check_region_dag(
        self,
        view: GraphView,
        side_of: Mapping[str, str],
        host: str,
        regions: tuple[InvocationRegion, ...],
        entries: list[ReportEntry],
    ) -> None:
        region_of = {
            name: (region.target, region.anchor)
            for region in regions
            for name in region.nodes
        }
        host_regions = _host_components(view, side_of, host)
        adjacency: dict[tuple[str, str], set[tuple[str, str]]] = {}
        for edge in view.edges:
            source = region_of.get(edge.source) or host_regions.get(edge.source)
            target = region_of.get(edge.target) or host_regions.get(edge.target)
            if source is None or target is None or source == target:
                continue
            adjacency.setdefault(source, set()).add(target)
        cycle = _find_cycle(adjacency)
        if cycle:
            _error(
                entries,
                "communication_region_cycle",
                "regions",
                "the invocation-region graph has a directed cycle: "
                + " -> ".join(f"{target}:{anchor[:8]}" for target, anchor in cycle),
            )

    def _check_calls(
        self,
        candidate: CutCandidate,
        view: GraphView,
        defs: Mapping[str, Any],
        plan: CommunicationPlan,
        entries: list[ReportEntry],
    ) -> None:
        side_of = {
            name: side.id for side in candidate.sides for name in side.nodes
        }
        for region in plan.regions:
            calls = [
                call
                for call in plan.calls
                if call.origin_anchor == region.anchor
                and call.callee == region.target
            ]
            if len(calls) != 1:
                continue
            call = calls[0]
            _check_input_contract(
                call, region, candidate, view, entries
            )
            _check_output_contract(
                call, region, candidate, view, side_of, plan, entries
            )

    def _check_models(
        self,
        model: SavedModelFile,
        validated: ValidatedPlan,
        connected: ConnectedPlan,
        entries: list[ReportEntry],
    ) -> None:
        plan = connected.plan
        for item in connected.models:
            try:
                saved_model, meta = _parse_connected(item, model)
            except CommunicationContractError as exc:
                _error(
                    entries,
                    "communication_saved_model",
                    item.target,
                    str(exc),
                )
                continue
            graph_def = meta.graph_def
            names = {node.name for node in graph_def.node}
            for node in graph_def.node:
                for ref in node.input:
                    base = canonical_tensor(
                        ref[1:] if ref.startswith("^") else ref
                    ).rsplit(":", 1)[0]
                    if base not in names:
                        _error(
                            entries,
                            "communication_graph_reference",
                            node.name,
                            f"references unresolved input {ref!r}",
                        )
            if item.target == plan.calls[0].caller:
                self._check_caller_model(
                    item, meta, validated, plan, entries
                )
            else:
                self._check_callee_model(item, meta, validated, plan, entries)

    def _check_caller_model(
        self,
        item: ConnectedModel,
        meta: Any,
        validated: ValidatedPlan,
        plan: CommunicationPlan,
        entries: list[ReportEntry],
    ) -> None:
        signature = meta.signature_def.get(plan.interface.signature_name)
        if signature is None:
            _error(
                entries,
                "communication_signature_mismatch",
                item.target,
                f"caller signature {plan.interface.signature_name!r} is missing",
            )
        else:
            _check_signature(
                signature,
                {name: (tensor, dtype, shape) for name, tensor, dtype, shape in (
                    (entry.name, entry.tensor, entry.dtype, entry.shape)
                    for entry in plan.interface.inputs
                )},
                _caller_output_bindings(plan),
                entries,
                f"caller {item.target}",
            )
        names = {node.name for node in meta.graph_def.node}
        for call in plan.calls:
            if call.caller != item.target:
                continue
            node = next(
                (node for node in meta.graph_def.node if node.name == call.call_node),
                None,
            )
            if node is None:
                _error(
                    entries,
                    "communication_call_node_mismatch",
                    call.id,
                    f"caller node {call.call_node!r} is missing",
                )
                continue
            if node.op != "AnncRemoteCall":
                _error(
                    entries,
                    "communication_call_node_mismatch",
                    call.id,
                    f"caller node uses op {node.op!r}",
                )
            if [canonical_tensor(ref) for ref in node.input] != [
                canonical_tensor(input_item.caller_tensor)
                for input_item in call.inputs
            ]:
                _error(
                    entries,
                    "communication_call_node_mismatch",
                    call.id,
                    "call node inputs differ from the plan order",
                )
            _check_call_attrs(node, call, plan, entries)
            if node.attr.get("call_id") is None or (
                node.attr["call_id"].s.decode("utf-8", errors="replace")
                != call.id
            ):
                _error(
                    entries,
                    "communication_call_node_mismatch",
                    call.id,
                    "call node call_id attribute differs from the plan",
                )
        callee_nodes = {
            name for name in validated.candidate.side_nodes(
                plan.calls[0].callee
            )
        } - set(validated.candidate.shared_infrastructure_nodes)
        leaked = sorted(callee_nodes & names)
        if leaked:
            _error(
                entries,
                "communication_caller_graph",
                leaked[0],
                f"caller graph still contains {len(leaked)} callee compute "
                "node(s)",
            )
        for call in plan.calls:
            if call.caller != item.target:
                continue
            for output in call.outputs:
                producer = parse_tensor(output.callee_source_tensor)[0]
                if (
                    producer in callee_nodes
                    and producer not in {
                        parse_tensor(value.tensor)[0]
                        for value in plan.interface.inputs
                    }
                    and producer in names
                ):
                    _error(
                        entries,
                        "communication_caller_graph",
                        producer,
                        "caller keeps a callee tensor instead of the call output",
                    )

    def _check_callee_model(
        self,
        item: ConnectedModel,
        meta: Any,
        validated: ValidatedPlan,
        plan: CommunicationPlan,
        entries: list[ReportEntry],
    ) -> None:
        names = {node.name for node in meta.graph_def.node}
        host_nodes = {
            name
            for name in validated.candidate.side_nodes(
                validated.candidate.host
            )
        } - set(validated.candidate.shared_infrastructure_nodes)
        leaked = sorted(host_nodes & names)
        if leaked:
            _error(
                entries,
                "communication_callee_graph",
                leaked[0],
                f"callee graph contains {len(leaked)} host compute node(s)",
            )
        for call in plan.calls:
            if call.callee != item.target:
                continue
            signature = meta.signature_def.get(call.callee_signature)
            if signature is None:
                _error(
                    entries,
                    "communication_signature_mismatch",
                    call.callee_signature,
                    "callee call signature is missing",
                )
                continue
            _check_signature(
                signature,
                {
                    input_item.name: (
                        input_item.callee_tensor,
                        input_item.dtype,
                        input_item.shape,
                    )
                    for input_item in call.inputs
                },
                {
                    output_item.name: (
                        output_item.callee_tensor,
                        output_item.dtype,
                        output_item.shape,
                    )
                    for output_item in call.outputs
                },
                entries,
                f"callee {item.target} {call.id}",
            )
            for input_item in call.inputs:
                producer = parse_tensor(input_item.callee_tensor)[0]
                if producer not in names:
                    _error(
                        entries,
                        "communication_callee_graph",
                        input_item.name,
                        f"callee input tensor {input_item.callee_tensor!r} is "
                        "missing",
                    )
                    continue
                node = next(
                    node
                    for node in meta.graph_def.node
                    if node.name == producer
                )
                if node.op not in {"Placeholder", "PlaceholderWithDefault"}:
                    _error(
                        entries,
                        "communication_callee_graph",
                        input_item.name,
                        f"callee input producer uses op {node.op!r}; call inputs "
                        "must be fed at placeholders",
                    )
            for output_item in call.outputs:
                node = next(
                    (
                        node
                        for node in meta.graph_def.node
                        if node.name == parse_tensor(output_item.callee_tensor)[0]
                    ),
                    None,
                )
                if node is None:
                    _error(
                        entries,
                        "communication_callee_graph",
                        output_item.name,
                        "callee output alias is missing",
                    )
                elif node.op != "Identity":
                    _error(
                        entries,
                        "communication_callee_graph",
                        output_item.name,
                        f"callee output alias uses op {node.op!r}",
                    )
                elif not node.input or canonical_tensor(node.input[0]) != (
                    output_item.callee_source_tensor
                ):
                    _error(
                        entries,
                        "communication_callee_graph",
                        output_item.name,
                        "callee output alias does not reference the original "
                        "tensor",
                    )


def _check_input_contract(
    call: RemoteCallSpec,
    region: InvocationRegion,
    candidate: CutCandidate,
    view: GraphView,
    entries: list[ReportEntry],
) -> None:
    members = frozenset(region.nodes)
    expected = {item.tensor for item in region.inputs}
    claimed = {item.caller_tensor for item in call.inputs}
    if expected != claimed:
        _error(
            entries,
            "communication_contract_mismatch",
            call.id,
            f"call inputs differ from the region; missing="
            f"{sorted(expected - claimed)[:5]} unexpected="
            f"{sorted(claimed - expected)[:5]}",
        )
    if [item.caller_tensor for item in call.inputs] != [
        item.tensor for item in region.inputs
    ]:
        _error(
            entries,
            "communication_contract_mismatch",
            call.id,
            "call input order differs from the deterministic region order",
        )
    region_map = {item.tensor: item for item in region.inputs}
    for item in call.inputs:
        region_item = region_map.get(item.caller_tensor)
        if region_item is not None and (
            item.dtype != region_item.dtype
            or normalise_shape(item.shape) != normalise_shape(region_item.shape)
            or item.evidence != region_item.evidence
        ):
            _error(
                entries,
                "communication_contract_mismatch",
                item.name,
                "input dtype/shape/evidence differs from the invocation region",
            )
        if item.dtype not in SUPPORTED_DTYPES:
            _error(
                entries,
                "communication_dtype_unsupported",
                item.name,
                f"dtype {item.dtype!r} is outside the v1 transport matrix",
            )
        if item.evidence not in {"observed", "declared"}:
            _error(
                entries,
                "communication_contract_mismatch",
                item.name,
                f"dtype/shape evidence {item.evidence!r} is not recognised",
            )
        consumers = {
            TensorConsumer(node=edge.target, index=edge.index, control=edge.control)
            for edge in view.edges
            if edge.target in members
            and canonical_tensor(edge.tensor) == item.caller_tensor
        }
        if consumers != set(item.consumers):
            _error(
                entries,
                "communication_contract_mismatch",
                item.name,
                "input consumer mapping differs from the graph",
            )


def _check_output_contract(
    call: RemoteCallSpec,
    region: InvocationRegion,
    candidate: CutCandidate,
    view: GraphView,
    side_of: Mapping[str, str],
    plan: CommunicationPlan,
    entries: list[ReportEntry],
) -> None:
    expected = {item.tensor for item in region.outputs}
    claimed = {item.callee_source_tensor for item in call.outputs}
    if expected != claimed:
        _error(
            entries,
            "communication_contract_mismatch",
            call.id,
            f"call outputs differ from the region; missing="
            f"{sorted(expected - claimed)[:5]} unexpected="
            f"{sorted(claimed - expected)[:5]}",
        )
    if [item.callee_source_tensor for item in call.outputs] != [
        item.tensor for item in region.outputs
    ]:
        _error(
            entries,
            "communication_contract_mismatch",
            call.id,
            "call output order differs from the deterministic region order",
        )
    host = candidate.host
    region_map = {item.tensor: item for item in region.outputs}
    for index, item in enumerate(call.outputs):
        region_item = region_map.get(item.callee_source_tensor)
        if region_item is not None and (
            item.dtype != region_item.dtype
            or normalise_shape(item.shape) != normalise_shape(region_item.shape)
            or item.evidence != region_item.evidence
        ):
            _error(
                entries,
                "communication_contract_mismatch",
                item.name,
                "output dtype/shape/evidence differs from the invocation region",
            )
        if item.caller_tensor != f"{call.call_node}:{index}":
            _error(
                entries,
                "communication_contract_mismatch",
                item.name,
                "caller output must bind the call node port in order",
            )
        if item.dtype not in SUPPORTED_DTYPES:
            _error(
                entries,
                "communication_dtype_unsupported",
                item.name,
                f"dtype {item.dtype!r} is outside the v1 transport matrix",
            )
        expected_consumers = {
            TensorConsumer(node=edge.target, index=edge.index, control=edge.control)
            for edge in view.outgoing(parse_tensor(item.callee_source_tensor)[0])
            if canonical_tensor(edge.tensor) == item.callee_source_tensor
            and side_of.get(edge.target) == host
        }
        if expected_consumers != set(item.consumers):
            _error(
                entries,
                "communication_contract_mismatch",
                item.name,
                "output consumer mapping differs from the graph",
            )
        expected_public = tuple(
            output.name
            for output in plan.interface.outputs
            if output.tensor == item.callee_source_tensor
        )
        if expected_public != item.public_outputs:
            _error(
                entries,
                "communication_contract_mismatch",
                item.name,
                "public output mapping differs from the interface",
            )


def _check_call_names(call: RemoteCallSpec, entries: list[ReportEntry]) -> None:
    if not call.id.startswith("call_"):
        _error(
            entries,
            "communication_call_id",
            call.id,
            "call id must use the call_ prefix",
        )
    if call.call_node != f"annc/remote_call/{call.id}":
        _error(
            entries,
            "communication_call_id",
            call.id,
            "call node name is not derived from the call id",
        )
    if call.callee_signature != f"annc_remote_{call.id}":
        _error(
            entries,
            "communication_call_id",
            call.id,
            "callee signature name is not derived from the call id",
        )
    for index, item in enumerate(call.inputs):
        expected = (
            item.callee_tensor
            if item.callee_tensor == item.caller_tensor
            else f"annc/remote_input/{call.id}/{index}"
        )
        if item.callee_tensor != expected:
            _error(
                entries,
                "communication_call_id",
                item.name,
                "callee input name is not derived from the call id and port",
            )
    for index, item in enumerate(call.outputs):
        if item.callee_tensor != f"annc/remote_output/{call.id}/{index}":
            _error(
                entries,
                "communication_call_id",
                item.name,
                "callee output alias is not derived from the call id and port",
            )


def _check_call_attrs(
    node: Any,
    call: RemoteCallSpec,
    plan: CommunicationPlan,
    entries: list[ReportEntry],
) -> None:
    from tensorflow.python.framework import dtypes

    expected_inputs = [
        dtypes.as_dtype(item.dtype).as_datatype_enum for item in call.inputs
    ]
    expected_outputs = [
        dtypes.as_dtype(item.dtype).as_datatype_enum for item in call.outputs
    ]
    actual_inputs = list(node.attr["Tinputs"].list.type) if "Tinputs" in node.attr else []
    actual_outputs = (
        list(node.attr["Toutputs"].list.type) if "Toutputs" in node.attr else []
    )
    if actual_inputs != expected_inputs or actual_outputs != expected_outputs:
        _error(
            entries,
            "communication_call_node_mismatch",
            call.id,
            "call node Tinputs/Toutputs differ from the plan",
        )
    shapes = (
        list(node.attr["output_shapes"].list.shape)
        if "output_shapes" in node.attr
        else []
    )
    if len(shapes) != len(call.outputs):
        _error(
            entries,
            "communication_call_node_mismatch",
            call.id,
            "call node output_shapes count differs from the plan",
        )
        return
    for item, shape in zip(call.outputs, shapes):
        actual = (
            None
            if shape.unknown_rank
            else tuple(dim.size if dim.size >= 0 else None for dim in shape.dim)
        )
        if actual != normalise_shape(item.shape):
            _error(
                entries,
                "communication_call_node_mismatch",
                call.id,
                f"output_shapes for {item.name!r} differs from the plan",
            )
    plan_attr = node.attr.get("communication_plan_sha256")
    if plan_attr is None or (
        plan_attr.s.decode("utf-8", errors="replace") != plan.sha256()
    ):
        _error(
            entries,
            "communication_call_node_mismatch",
            call.id,
            "call node communication_plan_sha256 attribute differs from the "
            "plan hash",
        )


def _interface_differences(
    expected: Mapping[str, Any], actual: Mapping[str, Any]
) -> list[str]:
    differences: list[str] = []
    for key in ("signature_name", "source"):
        if expected.get(key) != actual.get(key):
            differences.append(f"{key}: {actual.get(key)!r} != {expected.get(key)!r}")
    for direction in ("inputs", "outputs"):
        expected_items = expected.get(direction, [])
        actual_items = actual.get(direction, [])
        if len(expected_items) != len(actual_items):
            differences.append(
                f"{direction} length: {len(actual_items)} != {len(expected_items)}"
            )
            continue
        for index, (expected_item, actual_item) in enumerate(
            zip(expected_items, actual_items)
        ):
            for field in ("name", "tensor", "dtype", "shape", "evidence"):
                if expected_item.get(field) != actual_item.get(field):
                    differences.append(
                        f"{direction}[{index}].{field}: "
                        f"{actual_item.get(field)!r} != {expected_item.get(field)!r}"
                    )
    return differences or ["interface differs"]


def _check_signature(
    signature: Any,
    inputs: Mapping[str, tuple[str, str, Any]],
    outputs: Mapping[str, tuple[str, str, Any]],
    entries: list[ReportEntry],
    subject: str,
) -> None:
    if set(signature.inputs) != set(inputs):
        _error(
            entries,
            "communication_signature_mismatch",
            subject,
            f"signature inputs {sorted(signature.inputs)} differ from "
            f"{sorted(inputs)}",
        )
    if set(signature.outputs) != set(outputs):
        _error(
            entries,
            "communication_signature_mismatch",
            subject,
            f"signature outputs {sorted(signature.outputs)} differ from "
            f"{sorted(outputs)}",
        )
    for name, (tensor, dtype, shape) in sorted(inputs.items()):
        _check_tensor_info(signature.inputs.get(name), tensor, dtype, shape, entries, subject)
    for name, (tensor, dtype, shape) in sorted(outputs.items()):
        _check_tensor_info(signature.outputs.get(name), tensor, dtype, shape, entries, subject)


def _check_tensor_info(
    info: Any,
    tensor: str,
    dtype: str,
    shape: Any,
    entries: list[ReportEntry],
    subject: str,
) -> None:
    if info is None:
        return
    from tensorflow.python.framework import dtypes

    if canonical_tensor(info.name) != canonical_tensor(tensor):
        _error(
            entries,
            "communication_signature_mismatch",
            subject,
            f"signature tensor {info.name!r} differs from {tensor!r}",
        )
    if info.dtype and dtypes.as_dtype(info.dtype).name != dtype:
        _error(
            entries,
            "communication_signature_mismatch",
            subject,
            f"signature dtype for {tensor!r} differs from {dtype}",
        )
    actual = _shape_from_info(info)
    if actual != normalise_shape(shape):
        _error(
            entries,
            "communication_signature_mismatch",
            subject,
            f"signature shape for {tensor!r} differs from the plan",
        )


def _shape_from_info(info: Any) -> tuple[int | None, ...] | None:
    if not info.HasField("tensor_shape") or info.tensor_shape.unknown_rank:
        return None
    return tuple(
        dim.size if dim.size >= 0 else None for dim in info.tensor_shape.dim
    )


def _caller_output_bindings(
    plan: CommunicationPlan,
) -> dict[str, tuple[str, str, Any]]:
    bindings: dict[str, tuple[str, str, Any]] = {}
    call_outputs = {
        output.callee_source_tensor: output
        for call in plan.calls
        for output in call.outputs
    }
    for item in plan.interface.outputs:
        output = call_outputs.get(item.tensor)
        tensor = output.caller_tensor if output is not None else item.tensor
        bindings[item.name] = (tensor, item.dtype, item.shape)
    return bindings


def _parse_connected(
    connected: ConnectedModel, source: SavedModelFile
) -> tuple[Any, Any]:
    from google.protobuf.message import DecodeError
    from tensorflow.core.protobuf import saved_model_pb2

    saved_model = saved_model_pb2.SavedModel()
    try:
        saved_model.ParseFromString(connected.saved_model_bytes)
    except DecodeError as exc:
        raise CommunicationContractError(
            f"{connected.target}: transformed SavedModel does not decode ({exc})"
        ) from exc
    index = source.meta_graph_index
    if index >= len(saved_model.meta_graphs):
        raise CommunicationContractError(
            f"{connected.target}: transformed SavedModel lost its MetaGraph"
        )
    return saved_model, saved_model.meta_graphs[index]


def _weak_components(
    view: GraphView, members: frozenset[str]
) -> list[tuple[str, ...]]:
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


def _region_tensor_set(
    candidate: CutCandidate,
    view: GraphView,
    defs: Mapping[str, Any],
    component: tuple[str, ...],
    target: str,
    interface: Any,
    *,
    direction: str,
):
    from annc_partition.communication.plan import RegionTensor

    members = frozenset(component)
    tensors: set[str] = set()
    for edge in candidate.boundary_edges:
        if direction == "in" and (
            edge.target_side != target or edge.target not in members
        ):
            continue
        if direction == "out" and (
            edge.source_side != target or edge.source not in members
        ):
            continue
        if edge.control:
            continue
        tensors.add(canonical_tensor(edge.tensor))
    if direction == "in":
        for item in interface.inputs:
            producer = parse_tensor(item.tensor)[0]
            if producer in members and any(
                canonical_tensor(edge.tensor) == item.tensor
                and edge.target in members
                for edge in view.outgoing(producer)
            ):
                tensors.add(item.tensor)
    else:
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
    result = []
    for tensor in ordered:
        dtype, shape, evidence = tensor_signature(view, defs, tensor)
        result.append(
            RegionTensor(
                tensor=tensor, dtype=dtype, shape=shape, evidence=evidence
            )
        )
    return tuple(result)


def _compare_region(
    claimed: InvocationRegion,
    recomputed: InvocationRegion,
    entries: list[ReportEntry],
) -> None:
    if claimed.nodes != recomputed.nodes:
        _error(
            entries,
            "communication_region_coverage",
            claimed.anchor,
            "claimed region nodes differ from the recomputed component",
        )
    _compare_region_tensors(
        claimed.inputs, recomputed.inputs, claimed.anchor, "input", entries
    )
    _compare_region_tensors(
        claimed.outputs, recomputed.outputs, claimed.anchor, "output", entries
    )


def _compare_region_tensors(
    claimed: tuple[Any, ...],
    recomputed: tuple[Any, ...],
    subject: str,
    direction: str,
    entries: list[ReportEntry],
) -> None:
    claimed_map = {item.tensor: item for item in claimed}
    recomputed_map = {item.tensor: item for item in recomputed}
    if set(claimed_map) != set(recomputed_map):
        _error(
            entries,
            "communication_contract_mismatch",
            subject,
            f"{direction} tensors differ; missing="
            f"{sorted(set(recomputed_map) - set(claimed_map))[:5]} "
            f"unexpected={sorted(set(claimed_map) - set(recomputed_map))[:5]}",
        )
    for tensor in sorted(set(claimed_map) & set(recomputed_map)):
        left, right = claimed_map[tensor], recomputed_map[tensor]
        if left.dtype != right.dtype or normalise_shape(left.shape) != normalise_shape(
            right.shape
        ):
            _error(
                entries,
                "communication_contract_mismatch",
                tensor,
                f"{direction} dtype/shape differs from the graph",
            )


def _region_anchor(
    target: str,
    nodes: tuple[str, ...],
    inputs: tuple[Any, ...],
    outputs: tuple[Any, ...],
) -> str:
    import hashlib

    from annc_partition.common.errors import stable_json_bytes

    payload = {
        "target": target,
        "nodes": list(nodes),
        "inputs": [item.tensor for item in inputs],
        "outputs": [item.tensor for item in outputs],
    }
    return hashlib.sha256(stable_json_bytes(payload)).hexdigest()


def _host_components(
    view: GraphView, side_of: Mapping[str, str], host: str
) -> dict[str, tuple[str, str]]:
    members = frozenset(
        name for name, side in side_of.items() if side == host
    )
    mapping: dict[str, tuple[str, str]] = {}
    for component in _weak_components(view, members):
        anchor = _region_anchor(host, component, (), ())
        for name in component:
            mapping[name] = (host, anchor)
    return mapping


def _find_cycle(
    adjacency: Mapping[Any, set[Any]],
) -> list[Any] | None:
    nodes = sorted(adjacency)
    state: dict[Any, int] = {node: 0 for node in nodes}
    stack: list[Any] = []
    positions: dict[Any, int] = {}

    def visit(node: Any) -> list[Any] | None:
        state[node] = 1
        positions[node] = len(stack)
        stack.append(node)
        for neighbour in sorted(adjacency.get(node, ())):
            if state.get(neighbour, 0) == 1:
                return stack[positions[neighbour]:] + [neighbour]
            if state.get(neighbour, 0) == 0:
                found = visit(neighbour)
                if found:
                    return found
        stack.pop()
        positions.pop(node, None)
        state[node] = 2
        return None

    for node in nodes:
        if state[node] == 0:
            found = visit(node)
            if found:
                return found
    return None


def _error(
    entries: list[ReportEntry],
    code: str,
    subject: str,
    message: str,
) -> None:
    entries.append(
        ReportEntry(
            severity="error", code=code, subject=subject, message=message
        )
    )
