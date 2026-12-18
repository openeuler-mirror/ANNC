"""Rewrite caller and callee SavedModel copies from a target-granularity plan.

This module is the downstream materializer paired with the planner's
operator-independent plan (``plan.py``). The plan carries boundaries only;
every operator, attribute and node name this stage writes comes from the
operator description left next to the model (``CommunicationOpSpec``), and
the caller-supplied integers come from ``options``. The rewrite rules are
the tool's own.

caller
    Host computation and shared infrastructure stay. Each call becomes one
    node named ``<node_name_prefix><call.id>`` whose op is the described
    operator, whose inputs are the ordered boundary tensors followed by the
    deduplicated control sources, and whose attributes are, for every
    described attribute, its literal or its value derived from the plan.
    Host consumers of call outputs read ``<call_node>:<index>``; host control
    consumers of ``control_outputs`` are rewritten at their original input
    indices to ``^<call_node>`` and then deduplicated per node. Public inputs
    whose producer belonged to the callee are reconstructed as host
    Placeholders. All ``SignatureDef`` entries are cleared and the described
    I/O file is rendered from the model's tags, its public input tensors and
    its public output tensors.

callee
    The single target call keeps its ``nodes`` plus shared infrastructure.
    When the call has data inputs, the described entry chain is inserted:
    each declared node in order, with its inputs, device and attributes
    materialised from the description (literal attributes as written, derived
    attributes read from the call; a ``list(string)`` source appends the
    described suffix after every entry). Callee data consumers are
    rewritten to ``<fanout>:<index>``, incoming cross-target control edges are
    dropped after data rewrites, outputs remain on their original tensors
    without extra Identity aliases, all ``SignatureDef`` entries are cleared,
    and the described I/O file is rendered from the model's tags, the entry
    head and the call's output tensors. The file's name and layout are the
    description's (``io_file``), never this module's.
"""

from __future__ import annotations

import hashlib
import logging
from typing import Any, Mapping

from annc_partition.common.errors import CommunicationTransformError
from annc_partition.common.graph_metadata import filter_collections
from annc_partition.communication.target.binding import InputLayout, bind_inputs
from annc_partition.communication.target.op_spec import (
    CommunicationOpSpec,
    call_node_name,
    io_file_bytes,
    is_node_name,
    resolve_options,
    set_attr,
)
from annc_partition.communication.target.plan import (
    TargetCall,
    TargetCommunicationPlan,
)
from annc_partition.communication.tensors import canonical_tensor, parse_tensor
from annc_partition.communication.transform import (
    ConnectedModel,
    ConnectedPlan,
    _original_signatures,
    _placeholder,
    _reject_dangling,
    _replace_nodes,
    _rewrite_inputs,
)
from annc_partition.partition.partition import ValidatedPlan
from annc_partition.reader.reader import SavedModelFile

logger = logging.getLogger(__name__)


class TargetCallTransformer:
    """Materialize a validated plan without touching input.

    ``op_spec`` is the operator description left next to the model; when it is
    omitted the conventional file is read. ``options`` supplies the
    integers the description sources from options, keyed by callee target and
    described attribute name.
    """

    def connect(
        self,
        model: SavedModelFile,
        validated: ValidatedPlan,
        plan: TargetCommunicationPlan,
        *,
        op_spec: CommunicationOpSpec | None = None,
        options: Mapping[str, Mapping[str, int]] | None = None,
    ) -> ConnectedPlan:
        op_spec = CommunicationOpSpec.require(model, op_spec)
        callers = {call.caller for call in plan.calls}
        if callers != {plan.host}:
            raise CommunicationTransformError(
                f"every call must come from the host target {plan.host!r}; "
                f"callers are {sorted(callers)}"
            )
        layouts = {call.id: bind_inputs(call, op_spec) for call in plan.calls}
        models: list[ConnectedModel] = [
            _caller_model(model, validated, plan, plan.host, op_spec, options, layouts)
        ]
        for callee in sorted({call.callee for call in plan.calls}):
            models.append(
                _callee_model(model, validated, plan, callee, op_spec, layouts)
            )
        logger.debug(
            "connected target call plan: callers=%s targets=%s",
            ",".join(sorted(callers)),
            ",".join(sorted(item.target for item in models)),
        )
        return ConnectedPlan(plan=plan, models=tuple(models))


def plan_call_node(op_spec: CommunicationOpSpec, call: TargetCall) -> str:
    """The generated node name for one call, from the described convention."""
    return call_node_name(op_spec.call_op.node_name_prefix, call.id)


def plan_node_inputs(call: TargetCall, layout: InputLayout | None = None) -> tuple[str, ...]:
    """Data inputs followed by deduplicated control input references."""
    controls = tuple(
        f"^{node}" for node in sorted({edge.source for edge in call.control_inputs})
    )
    data = layout.caller if layout is not None else call.inputs
    return tuple(item.tensor for item in data) + controls


def plan_output_tensor(call_node: str, port: int) -> str:
    """Generated tensor corresponding to ``call.outputs[port]``."""
    return f"{call_node}:{port}"


def plan_control_ref(call_node: str) -> str:
    """Replacement source for every outgoing control edge."""
    return f"^{call_node}"


def plan_caller_retained_nodes(call: TargetCall) -> tuple[str, ...]:
    """Public input producers that must survive caller-side replacement."""
    return tuple(sorted({
        parse_tensor(item.tensor)[0]
        for item in call.inputs
        if item.public_names and parse_tensor(item.tensor)[0] in frozenset(call.nodes)
    }))


def _caller_stream(
    plan: TargetCommunicationPlan,
    present: set[str],
    mapping: dict[str, str],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    inputs: list[str] = []
    for item in plan.interface.inputs:
        tensor = canonical_tensor(item.tensor)
        if parse_tensor(tensor)[0] not in present:
            raise CommunicationTransformError(
                f"caller input tensor {item.tensor!r} is not materialised"
            )
        inputs.append(tensor)
    outputs: list[str] = []
    for item in plan.interface.outputs:
        tensor = canonical_tensor(item.tensor)
        if parse_tensor(tensor)[0] not in present:
            tensor = mapping.get(tensor, "")
            if not tensor:
                raise CommunicationTransformError(
                    f"caller output tensor {item.tensor!r} has no caller binding"
                )
        outputs.append(canonical_tensor(tensor))
    return tuple(inputs), tuple(outputs)


def _call_node(
    call: TargetCall, op_spec: CommunicationOpSpec, option_value: Any, layout: InputLayout
) -> Any:
    """The caller-side node: the described op, plan wiring and derived attributes."""
    from tensorflow.core.framework import node_def_pb2

    node = node_def_pb2.NodeDef()
    node.name = plan_call_node(op_spec, call)
    node.op = op_spec.call_op.op_type
    node.input.extend(plan_node_inputs(call, layout))
    for spec in op_spec.call_op.attributes:
        set_attr(
            node.attr[spec.name],
            spec.proto,
            layout.value(call, spec, option_value.get(spec.name)),
        )
    return node


def _deduplicate_control_inputs(node: Any) -> None:
    """Keep all data inputs verbatim and drop duplicate control dependencies."""
    seen_controls: set[str] = set()
    rebuilt: list[str] = []
    for ref in node.input:
        if ref.startswith("^"):
            if ref in seen_controls:
                continue
            seen_controls.add(ref)
        rebuilt.append(ref)
    if len(rebuilt) != len(node.input):
        del node.input[:]
        node.input.extend(rebuilt)


def _caller_model(
    source: SavedModelFile,
    validated: ValidatedPlan,
    plan: TargetCommunicationPlan,
    caller: str,
    op_spec: CommunicationOpSpec,
    options: Mapping[str, Mapping[str, int]] | None,
    layouts: Mapping[str, InputLayout],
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
    reserved = set(original_nodes)

    additions: list[Any] = []
    call_nodes: list[str] = []
    mapping: dict[str, str] = {}
    for call in calls:
        replaced = sorted(set(call.nodes) & keep)
        if replaced:
            raise CommunicationTransformError(
                f"call {call.id!r} replaces {len(replaced)} node(s) kept on "
                f"{caller!r}, e.g. {replaced[:3]}"
            )
        option_value = resolve_options(op_spec, call, options)
        call_node = plan_call_node(op_spec, call)
        if not is_node_name(call_node):
            raise CommunicationTransformError(
                f"generated node name {call_node!r} for call {call.id!r} is not "
                "a valid TensorFlow node name"
            )
        if call_node in reserved:
            raise CommunicationTransformError(
                f"generated node {call_node!r} collides with a source graph node"
            )
        control_ref = plan_control_ref(call_node)
        for index, output in enumerate(call.outputs):
            mapping[canonical_tensor(output.tensor)] = plan_output_tensor(call_node, index)
        layout = layouts[call.id]
        for helper in layout.helpers:
            if helper.name in reserved:
                raise CommunicationTransformError(
                    f"generated node {helper.name!r} collides with a source graph node"
                )
            reserved.add(helper.name)
            additions.append(helper)
        additions.append(_call_node(call, op_spec, option_value, layout))
        reserved.add(call_node)
        call_nodes.append(call_node)
        _rewrite_control_outputs(call, graph_def, keep, control_ref)

    boundary_inputs: list[str] = []
    added_placeholders: set[str] = set()
    for item in plan.interface.inputs:
        producer, port = parse_tensor(item.tensor)
        if producer in original_nodes and producer not in keep:
            if port != 0:
                raise CommunicationTransformError(
                    f"interface input {item.name!r} uses output port {port} of "
                    f"{producer!r}; only port 0 can be exposed by a placeholder"
                )
            if producer not in added_placeholders:
                additions.append(_placeholder(producer, item.dtype, item.shape))
                added_placeholders.add(producer)
            boundary_inputs.append(item.tensor)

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
    meta.ClearField("signature_def")
    inputs, outputs = _caller_stream(plan, keep, mapping)
    io = io_file_bytes(
        op_spec.io_file, tags=source.tags, inputs=inputs, outputs=outputs,
        caller_outputs=tuple(item.tensor for item in plan.interface.outputs),
    )
    removed_collections = filter_collections(meta, keep)
    data = saved_model.SerializeToString(deterministic=True)
    return ConnectedModel(
        target=caller,
        saved_model_bytes=data,
        sha256=hashlib.sha256(data).hexdigest(),
        signature_names=(),
        signatures_removed=original_signatures,
        collections_removed=removed_collections,
        boundary_inputs=tuple(sorted(set(boundary_inputs))),
        call_ids=tuple(call.id for call in calls),
        call_nodes=tuple(call_nodes),
        io_file=(op_spec.io_file.filename, io),
    )


def _rewrite_control_outputs(
    call: TargetCall, graph_def: Any, keep: set[str], control_ref: str
) -> None:
    """Rewrite control consumers at their original indices, then deduplicate."""
    kept_by_name = {node.name: node for node in graph_def.node if node.name in keep}
    touched: set[str] = set()
    for edge in call.control_outputs:
        node = kept_by_name.get(edge.target)
        if node is None:
            raise CommunicationTransformError(
                f"control edge {edge.source!r} -> {edge.target!r} of call "
                f"{call.id!r} ends at a node that is not kept on {call.caller!r}"
            )
        if edge.index >= len(node.input) or node.input[edge.index] != f"^{edge.source}":
            raise CommunicationTransformError(
                f"{edge.target!r} input #{edge.index} is not the control edge "
                f"^{edge.source} recorded by call {call.id!r}"
            )
        node.input[edge.index] = control_ref
        touched.add(edge.target)
    # Rewrite before deduplicating so multi-source control fan-in does not
    # shift later indices.
    for name in sorted(touched):
        _deduplicate_control_inputs(kept_by_name[name])


def _entry_nodes(
    call: TargetCall, op_spec: CommunicationOpSpec, layout: InputLayout
) -> tuple[Any, ...]:
    """Materialise the described entry chain for one call, in declared order."""
    from tensorflow.core.framework import node_def_pb2

    built: list[Any] = []
    for spec in op_spec.entry.nodes:
        node = node_def_pb2.NodeDef()
        node.name = spec.name
        node.op = spec.op
        if spec.device is not None:
            node.device = spec.device
        node.input.extend(spec.inputs)
        for attribute in spec.attributes:
            set_attr(
                node.attr[attribute.name],
                attribute.proto,
                layout.value(call, attribute),
            )
        built.append(node)
    return tuple(built)


def _callee_model(
    source: SavedModelFile,
    validated: ValidatedPlan,
    plan: TargetCommunicationPlan,
    target: str,
    op_spec: CommunicationOpSpec,
    layouts: Mapping[str, InputLayout],
) -> ConnectedModel:
    calls = tuple(call for call in plan.calls if call.callee == target)
    if len(calls) != 1:
        raise CommunicationTransformError(
            f"target-granularity callee {target!r} expects exactly one call; "
            f"got {len(calls)}"
        )
    call = calls[0]
    saved_model = source.copy_saved_model()
    meta = saved_model.meta_graphs[source.meta_graph_index]
    graph_def = meta.graph_def
    keep = (
        set(validated.candidate.side_nodes(target))
        | set(validated.candidate.shared_infrastructure_nodes)
    )
    flat_nodes: list[Any] = [node for node in graph_def.node if node.name in keep]
    by_name = {node.name: node for node in flat_nodes}

    nodes = set(call.nodes)
    foreign = sorted(nodes - keep)
    if foreign:
        raise CommunicationTransformError(
            f"call {call.id!r} has {len(foreign)} node(s) outside {target!r}, "
            f"e.g. {foreign[:3]}"
        )

    added: dict[str, Any] = {}
    rewrite: dict[str, str] = {}
    entry_inputs: tuple[str, ...] = ()
    boundary_inputs: list[str] = []
    if call.inputs:
        layout = layouts[call.id]
        for entry_node in _entry_nodes(call, op_spec, layout):
            if entry_node.name in by_name or entry_node.name in added:
                raise CommunicationTransformError(
                    f"callee entry node {entry_node.name!r} already exists"
                )
            added[entry_node.name] = entry_node
        head = op_spec.entry.head.name
        entry_inputs = (f"{head}:0",)
        boundary_inputs.append(head)
        fanout = op_spec.entry.fanout.name
        for index, item in enumerate(layout.boundary):
            rewrite[canonical_tensor(item.tensor)] = f"{fanout}:{index}"

    for name, node in by_name.items():
        if name in nodes:
            _rewrite_inputs(node, rewrite)
    _drop_control_inputs(call, by_name)

    call_outputs: list[str] = []
    for output in call.outputs:
        tensor = canonical_tensor(output.tensor)
        if parse_tensor(tensor)[0] not in by_name:
            raise CommunicationTransformError(
                f"callee output tensor {output.tensor!r} is not in {target!r}"
            )
        call_outputs.append(tensor)

    flat_nodes.extend(added.values())
    _replace_nodes(graph_def, flat_nodes)
    _reject_dangling(graph_def, "callee")
    meta.ClearField("signature_def")
    io = io_file_bytes(
        op_spec.io_file, tags=source.tags, inputs=entry_inputs, outputs=tuple(call_outputs)
    )
    removed_collections = filter_collections(meta, set(keep) | set(added))
    data = saved_model.SerializeToString(deterministic=True)
    return ConnectedModel(
        target=target,
        saved_model_bytes=data,
        sha256=hashlib.sha256(data).hexdigest(),
        signature_names=(),
        signatures_removed=_original_signatures(source),
        collections_removed=removed_collections,
        boundary_inputs=tuple(sorted(set(boundary_inputs))),
        call_ids=(call.id,),
        io_file=(op_spec.io_file.filename, io),
    )


def _drop_control_inputs(call: TargetCall, by_name: dict[str, Any]) -> None:
    """Remove control inputs whose source is outside the callee graph."""
    dropped: dict[str, list[int]] = {}
    for edge in call.control_inputs:
        node = by_name.get(edge.target)
        if node is None:
            raise CommunicationTransformError(
                f"control edge {edge.source!r} -> {edge.target!r} of call "
                f"{call.id!r} ends at a node that is not kept on {call.callee!r}"
            )
        if edge.index >= len(node.input) or node.input[edge.index] != f"^{edge.source}":
            raise CommunicationTransformError(
                f"{edge.target!r} input #{edge.index} is not the control edge "
                f"^{edge.source} recorded by call {call.id!r}"
            )
        dropped.setdefault(edge.target, []).append(edge.index)
    for name, indexes in dropped.items():
        # Highest slot first so earlier recorded indices stay valid.
        for index in sorted(indexes, reverse=True):
            del by_name[name].input[index]
