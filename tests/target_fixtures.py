"""Shared pieces of the target-call rewrite tests.

Everything here is synthetic. The names are read from the all-synthetic
operator description, never spelled in Python, and the plan is the one the
planner in the tree hands over.

This module requires TensorFlow: loading the description checks dtype
names and the helpers decode SavedModel protos. Consumers import it only
inside their ``if HAS_TF:`` blocks and skip their classes without it, so
collection never fails where TensorFlow is absent.
"""

from __future__ import annotations

import copy
from dataclasses import replace

from tensorflow.core.protobuf import saved_model_pb2

from annc_partition.communication.target import TargetCommunicationPlanner
from annc_partition.communication.target.op_spec import (
    append_suffix,
    attribute_value,
    read_attr,
)
from annc_partition.partition import PartitionSpecResolver, PartitionUnitSpec, ValidatedPlan
from annc_partition.validate import PartitionValidator
from tests.op_spec_fixture import SYNTHETIC_TARGET, load_call_op_spec
from tests.partition_fixtures import complete_spec, fixture_hardware

SPEC = load_call_op_spec(SYNTHETIC_TARGET)


def _attribute(spec, source):
    """The first described call attribute fed by ``source``."""
    return next(item for item in spec.call_op.attributes if item.source == source)


#: Described spellings, in the order the description carries them.
CALL_OP = SPEC.call_op.op_type
IN_TYPES, OUT_TYPES = (
    _attribute(SPEC, source).name for source in ("input_dtypes", "output_dtypes")
)
CALL_FIELDS = _attribute(SPEC, "input_tensors")  # carries a suffix
SIZE = _attribute(SPEC, "option").name
ROUTE, SOURCE_ROUTE = [item.name for item in SPEC.call_op.attributes if item.template]
MODE = next(item for item in SPEC.call_op.attributes if item.is_literal).name
HEAD, PACK, MERGE = (node.name for node in SPEC.entry.nodes)
HEAD_OP, PACK_OP, MERGE_OP = (node.op for node in SPEC.entry.nodes)
PACK_DEVICE = SPEC.entry.nodes[1].device
MERGE_DEVICE = SPEC.entry.fanout.device
MERGE_FIELDS = next(item for item in SPEC.entry.fanout.attributes if item.suffix)
SUFFIX = MERGE_FIELDS.suffix
STRICT = next(
    item.name
    for item in SPEC.entry.fanout.attributes
    if item.is_literal and item.proto == "bool"
)


# Single-stage target split:
#   input -> cpu/pre -> (gpu/gemm(w/read), gpu/out, gpu/pub) -> cpu/post
#   plus cpu/coef -> gpu/mul -> gpu/out, and host-only cpu/only.
SINGLE_TARGET = [
    {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1, "shape": [-1, 4]}},
    {"name": "w", "op": "VariableV2", "attrs": {"dtype": 1, "shape": [4, 4]}},
    {"name": "w/read", "op": "ReadVariableOp", "inputs": ["w"], "attrs": {"dtype": 1}},
    {"name": "cpu/pre", "op": "Identity", "inputs": ["input"],
     "attrs": {"T": 1, "_output_shapes": [[-1, 4]]}},
    {"name": "cpu/coef", "op": "Const",
     "attrs": {"dtype": 1, "value": {"dtype": 1, "floats": [2.0]}}},
    {"name": "gpu/gemm", "op": "MatMul", "inputs": ["cpu/pre", "w/read"], "attrs": {"T": 1}},
    {"name": "gpu/mul", "op": "Mul", "inputs": ["gpu/gemm", "cpu/coef"], "attrs": {"T": 1}},
    {"name": "gpu/out", "op": "Identity", "inputs": ["gpu/mul"], "attrs": {"T": 1}},
    {"name": "gpu/pub", "op": "Identity", "inputs": ["gpu/gemm"], "attrs": {"T": 1}},
    {"name": "cpu/post", "op": "Identity", "inputs": ["gpu/out"], "attrs": {"T": 1}},
    {"name": "cpu/only", "op": "Identity", "inputs": ["input"], "attrs": {"T": 1}},
]
SINGLE_TARGET_SIGNATURE = {
    "name": "serving_default",
    "inputs": {"x": ("input:0", 1)},
    "outputs": {
        "y_host": ("cpu/only:0", 1),
        "y_post": ("cpu/post:0", 1),
        "y_pub": ("gpu/pub:0", 1),
    },
}
GPU_UNITS = (PartitionUnitSpec("scope", "gpu"),)


def cut(model, units=GPU_UNITS):
    """The model cut into a host and one target, independently validated."""
    spec = complete_spec(model, {"cpu": (), "gpu": tuple(units)})
    hardware = fixture_hardware(("cpu", "gpu"))
    resolver = PartitionSpecResolver(model, hardware=hardware)
    candidate = resolver.resolve(spec)
    report = PartitionValidator().validate(
        candidate, resolver.view, model.graph_def, model.meta_graph, hardware=hardware
    )
    if report.errors:
        raise AssertionError(report.serialize())
    return ValidatedPlan(
        candidate=candidate,
        report=report,
        graph_sha256=model.sha256,
        tags=model.tags,
        model=model,
        hardware=hardware,
    )


def target_plan(model, validated):
    """The plan upstream hands over."""
    return TargetCommunicationPlanner().plan(model, validated)


def options(plan, size=8, spec=SPEC):
    """One integer for every attribute the description sources from options."""
    names = [item.name for item in spec.call_op.attributes if item.source == "option"]
    return {call.callee: {name: size for name in names} for call in plan.calls}


def unchecked(obj, **changes):
    """A copy of ``obj`` that skips its own checks, to reach the stage's guards."""
    clone = copy.copy(obj)
    for name, value in changes.items():
        object.__setattr__(clone, name, value)
    return clone


def side(connected, target):
    """The rewritten nodes of one side, by name, with its MetaGraphDef."""
    saved_model = saved_model_pb2.SavedModel()
    saved_model.ParseFromString(connected.model(target).saved_model_bytes)
    meta = saved_model.meta_graphs[0]
    return {node.name: node for node in meta.graph_def.node}, meta


def sides(connected):
    """``side`` of the caller and of the callee."""
    caller, caller_meta = side(connected, "cpu")
    callee, callee_meta = side(connected, "gpu")
    return caller, caller_meta, callee, callee_meta


def edited(model, edit):
    """A copy of one rewritten model whose graph ``edit`` has tampered with."""
    saved_model = saved_model_pb2.SavedModel()
    saved_model.ParseFromString(model.saved_model_bytes)
    meta = saved_model.meta_graphs[0]
    edit({node.name: node for node in meta.graph_def.node}, meta)
    return replace(
        model, saved_model_bytes=saved_model.SerializeToString(deterministic=True)
    )


def drop(meta, name):
    """Remove one node from a MetaGraphDef."""
    kept = [node for node in meta.graph_def.node if node.name != name]
    del meta.graph_def.node[:]
    meta.graph_def.node.extend(kept)


def suffixed(*tensors):
    return [append_suffix(tensor, SUFFIX) for tensor in tensors]


def values(node, attributes):
    """The attributes of ``node`` read back by their described ``proto``."""
    return {
        item.name: read_attr(node.attr[item.name], item.proto, label=item.name)
        for item in attributes
    }


def call_values(call, size=8, spec=SPEC):
    return {item.name: attribute_value(call, item, size) for item in spec.call_op.attributes}


def strings(attr_value):
    return [value.decode() for value in attr_value.list.s]


def types(attr_value):
    return list(attr_value.list.type)
