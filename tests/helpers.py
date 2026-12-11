"""Shared synthetic SavedModel fixtures for the partitioning tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tensorflow.core.protobuf import saved_model_pb2

#: Attributes the fixtures set with a TensorFlow ``DType`` enum.
TYPE_ATTRS = (
    "T", "dtype", "out_type", "DstT", "Tout", "SrcT", "Tin", "Tparams",
    "Tindices", "Tlen", "key_dtype", "value_dtype", "component_types",
    "context_sparse_types", "feature_list_sparse_types", "Tcontext_dense",
    "feature_list_dense_types",
)


def merge_partition_spec(primary, contract):
    """Exhaustive v6 ownership for synthetic multi-call merge fixtures."""
    model = saved_model_pb2.SavedModel.FromString(Path(primary).read_bytes())
    meta = model.meta_graphs[0]
    signature = meta.signature_def["serving_default"]
    host_nodes = {
        tensor.name.split(":", 1)[0] for tensor in signature.inputs.values()
    }
    if any(node.name.startswith("cpu/") for node in meta.graph_def.node):
        host_nodes.update(
            node.name for node in meta.graph_def.node if node.name.startswith("cpu/")
        )
    calls = contract.get("calls", [])
    nodes = {node.name: node for node in meta.graph_def.node}
    for call in calls:
        boundary = nodes[call["primary_call"]]
        host_nodes.update(
            ref.lstrip("^").split(":", 1)[0]
            for ref in boundary.input
            if not ref.startswith("^")
        )
    host_units = [
        {"kind": "node", "id": name}
        for name in sorted(host_nodes)
        if not name.startswith("cpu/")
    ]
    if any(node.name.startswith("cpu/") for node in meta.graph_def.node):
        host_units.append({"kind": "scope", "id": "cpu"})
    return {"schema_version": 6, "model": {}, "partition": {"targets": [
        {"id": "cpu", "machine_id": "cpu", "devices": [
            {"device_id": "cpu", "units": host_units}]},
        {"id": "gpu", "machine_id": "gpu", "devices": [
            {"device_id": "gpu", "units": [
                {"kind": "scope", "id": call["namespace"]} for call in calls
            ]}] }],
        "host": "cpu"}}


def merge_hardware_payload():
    """Rich CPU/GPU facts matching the two-target merge CLI fixture."""
    return {"schema_version": 1, "host_device_id": "cpu",
            "cpu": {"value_source": "estimated", "devices": [
                {"id": "cpu", "physical_node_id": "cpu"}]},
            "xpu": {"value_source": "estimated", "devices": [
                {"id": "gpu", "physical_node_id": "gpu", "kind": "gpu"}]},
            "communication": {"physical_nodes": [{"id": "cpu"}, {"id": "gpu"}],
                "links": [{"id": "cpu-gpu", "endpoint_device_ids": ["cpu", "gpu"], "directed": True}]}}


def run_merge_cli(test, primary, secondary, destination, *, split=False, extra=()):
    """Invoke the shared merge CLI fixture and leave result checks to each suite."""
    import json
    import subprocess
    import sys
    contract, partition, hardware = (test.root / name for name in ("merge.json", "partition.json", "hardware.json"))
    contract.write_text(json.dumps(test.config))
    hardware.write_text(json.dumps(merge_hardware_payload()))
    args = ["-g", "scope"]
    if split:
        partition.write_text(json.dumps(merge_partition_spec(primary, test.config)))
        args = ["-c", str(partition)]
    return subprocess.run([sys.executable, "-m", "annc_partition", str(primary), "--merge", "--merge-model",
                           str(secondary), "--merge-config", str(contract), "--merge-output", str(destination),
                           "--hardware", str(hardware), "-o", str(test.root / "split"), *args, *extra],
                          env=test.env, capture_output=True, text=True, timeout=180)


def run_python(test, script, *args):
    """Execute an E2E fixture/probe with the test's isolated environment."""
    import subprocess
    import sys
    result = subprocess.run([sys.executable, "-c", script, *map(str, args)], env=test.env,
                            capture_output=True, text=True, timeout=120)
    test.assertEqual(result.returncode, 0, result.stderr)
    return result.stdout


def build_model(
    nodes: list[dict[str, Any]],
    tags: list[str] | None = None,
    signature: dict[str, Any] | None = None,
) -> bytes:
    """Build one SavedModel protobuf bytes from node specs.

    ``signature`` is optional and shaped as
    ``{"name": "serving_default", "inputs": {"x": ("input:0", 1)},
    "outputs": {"y": ("out:0", 1)}}``.
    """
    model = saved_model_pb2.SavedModel()
    model.saved_model_schema_version = 1
    meta = model.meta_graphs.add()
    meta.meta_info_def.tags.extend(tags if tags is not None else ["serve"])
    if signature is not None:
        name = signature.get("name", "serving_default")
        entry = meta.signature_def[name]
        entry.method_name = "tensorflow/serving/predict"
        for key, (tensor, dtype) in signature.get("inputs", {}).items():
            entry.inputs[key].name = tensor
            entry.inputs[key].dtype = dtype
        for key, (tensor, dtype) in signature.get("outputs", {}).items():
            entry.outputs[key].name = tensor
            entry.outputs[key].dtype = dtype
    for spec in nodes:
        node = meta.graph_def.node.add()
        node.name = spec["name"]
        node.op = spec["op"]
        node.device = spec.get("device", "")
        node.input.extend(spec.get("inputs", ()))
        for key, value in spec.get("attrs", {}).items():
            is_type = key in TYPE_ATTRS
            if is_type and isinstance(value, (list, tuple)):
                # A list-valued type attribute, as a custom op's contract may name.
                node.attr[key].list.type.extend(value)
            elif is_type:
                node.attr[key].type = value
            elif key in ("InputTypes", "OutputTypes"):
                node.attr[key].list.type.extend(value)
            elif key in ("NameList",):
                node.attr[key].list.s.extend(value)
            elif key == "_output_shapes":
                for shape_spec in value:
                    shape = node.attr[key].list.shape.add()
                    for dim in shape_spec:
                        shape.dim.add().size = dim
            elif key in ("num_split", "num", "N", "Ncontext_sparse", "Ncontext_dense",
                         "Nfeature_list_sparse", "Nfeature_list_dense",
                         "group_size", "group_key", "instance_key"):
                node.attr[key].i = value
            elif key in ("transpose_a", "transpose_b", "adj_x", "adj_y"):
                node.attr[key].b = bool(value)
            elif key in ("data_format", "padding"):
                node.attr[key].s = (
                    value.encode("utf-8") if isinstance(value, str) else value
                )
            elif key == "shape":
                for dim in value:
                    node.attr[key].shape.dim.add().size = dim
            elif key == "_class":
                node.attr[key].list.s.extend(value)
            elif key == "f":
                node.attr[key].func.name = value
            elif key == "value":
                tensor = node.attr[key].tensor
                tensor.dtype = value["dtype"]
                for dim in value.get("shape", ()):
                    tensor.tensor_shape.dim.add().size = dim
                if "ints" in value:
                    tensor.int_val.extend(value["ints"])
                if "floats" in value:
                    tensor.float_val.extend(value["floats"])
            else:
                raise ValueError(f"unsupported attr {key!r} in fixture")
    return model.SerializeToString()


def write_model(
    directory: str | Path,
    nodes: list[dict[str, Any]],
    name: str = "model.pb",
    tags: list[str] | None = None,
    signature: dict[str, Any] | None = None,
) -> str:
    """Write one synthetic model and return its path."""
    path = Path(directory) / name
    path.write_bytes(build_model(nodes, tags, signature))
    return str(path)


def inference_signature(
    nodes: list[dict[str, Any]], name: str = "serving_default"
) -> dict[str, Any]:
    """Build a deterministic serving signature for synthetic inference graphs."""
    consumed = {
        ref.lstrip("^").rsplit(":", 1)[0]
        for spec in nodes
        for ref in spec.get("inputs", ())
    }
    excluded = {
        "Assign",
        "AssignAdd",
        "AssignSub",
        "AssignVariableOp",
        "Const",
        "NoOp",
        "Placeholder",
        "PlaceholderWithDefault",
        "ReadVariableOp",
        "RestoreV2",
        "SaveV2",
        "VarHandleOp",
        "Variable",
        "VariableV2",
    }

    def dtype(spec: dict[str, Any]) -> int:
        attrs = spec.get("attrs", {})
        for key in ("T", "dtype", "out_type", "DstT", "Tout"):
            if key in attrs:
                return attrs[key]
        output_types = attrs.get("OutputTypes", ())
        return output_types[0] if output_types else 1

    placeholders = sorted(
        (
            spec
            for spec in nodes
            if spec["op"] in {"Placeholder", "PlaceholderWithDefault"}
        ),
        key=lambda spec: spec["name"],
    )
    outputs = sorted(
        (
            spec
            for spec in nodes
            if spec["name"] not in consumed and spec["op"] not in excluded
        ),
        key=lambda spec: spec["name"],
    )

    def input_name(index: int) -> str:
        return "x" if len(placeholders) == 1 else chr(ord("a") + index)

    def output_name(index: int) -> str:
        return "y" if len(outputs) == 1 else f"y{index + 1}"

    return {
        "name": name,
        "inputs": {
            input_name(index): (f"{spec['name']}:0", dtype(spec))
            for index, spec in enumerate(placeholders)
        },
        "outputs": {
            output_name(index): (f"{spec['name']}:0", dtype(spec))
            for index, spec in enumerate(outputs)
        },
    }


def write_inference_model(
    directory: str | Path,
    nodes: list[dict[str, Any]],
    name: str = "model.pb",
    tags: list[str] | None = None,
    signature: dict[str, Any] | None = None,
) -> str:
    """Write one synthetic model with an explicit deterministic public interface."""
    return write_model(
        directory,
        nodes,
        name=name,
        tags=tags,
        signature=signature or inference_signature(nodes),
    )


ACYCLIC_PIPELINE = [
    {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
    {"name": "gpu/gemm", "op": "MatMul", "inputs": ["input", "input"],
     "device": "/device:GPU:0", "attrs": {"T": 1}},
    {"name": "gpu/out", "op": "Identity", "inputs": ["gpu/gemm"],
     "device": "/device:GPU:0", "attrs": {"T": 1}},
    {"name": "cpu/out", "op": "Identity", "inputs": ["input"], "attrs": {"T": 1}},
]


def write_merge_pair(directory: str | Path) -> tuple[str, str, dict[str, Any]]:
    """Write a synthetic named-field caller/callee pair and its eight-field contract."""
    primary = write_model(directory, [
        {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
        {"name": "cpu/prep", "op": "Identity", "inputs": ["input"], "attrs": {"T": 1}},
        {"name": "stub", "op": "NamedFieldCall", "inputs": ["cpu/prep"], "attrs": {"NameList": [b"feature"], "OutputTypes": [1]}},
    ], name="a.pb", signature={"inputs": {"x": ("input:0", 1)}, "outputs": {"y": ("stub:0", 1)}})
    secondary = write_model(directory, [
        {"name": "gin", "op": "NamedFieldInputs", "attrs": {"NameList": [b"feature:0"]}},
        {"name": "gpu/body", "op": "Square", "inputs": ["gin"], "attrs": {"T": 1}},
        {"name": "gpu/out", "op": "Identity", "inputs": ["gpu/body"], "attrs": {"T": 1}},
    ], name="b.pb")
    # Public synthetic boundary protocol, removed before TF execution.
    for path, op_name, attr_name in ((primary, "NamedFieldCall", "OutputTypes"), (secondary, "NamedFieldInputs", "T")):
        model = saved_model_pb2.SavedModel.FromString(Path(path).read_bytes())
        meta = model.meta_graphs[0]
        op = meta.meta_info_def.stripped_op_list.op.add(name=op_name)
        op.output_arg.add(name="values", type_list_attr=attr_name)
        if op_name == "NamedFieldInputs":
            meta.graph_def.node[0].attr["T"].list.type.append(1)
        Path(path).write_bytes(model.SerializeToString(deterministic=True))
    contract = {"primary_call": "stub", "secondary_inputs": "gin", "secondary_output": "gpu/out:0",
                   "metadata_owner": "primary", "non_owner_metadata": "reject", "resources": "none",
                   "allow_unknown_signatures": True, "colocation_policy": "reject"}
    return primary, secondary, contract


def add_identity_outputs(meta, name="multi", inputs=("gin", "gin")):
    """Add float32 IdentityN outputs to a synthetic MetaGraph."""
    node = meta.graph_def.node.add(name=name, op="IdentityN", input=inputs)
    node.attr["T"].list.type.extend([1] * len(inputs))


def write_multi_merge_pair(directory, count=3):
    """Independent synthetic invocations with one shared callee definition."""
    import copy
    Path(directory).mkdir(parents=True, exist_ok=True)
    primary, secondary, contract = write_merge_pair(directory)
    model = saved_model_pb2.SavedModel.FromString(Path(primary).read_bytes())
    meta = model.meta_graphs[0]
    template = list(meta.graph_def.node)
    calls = [{"primary_call": "stub", "namespace": "g0"}]
    for index in range(1, count):
        names = {n.name: n.name + f"_{index}" for n in template}
        for old in template:
            node = copy.deepcopy(old)
            node.name = names[old.name]
            node.input[:] = [names[r] for r in old.input]
            meta.graph_def.node.add().CopyFrom(node)
        sig = meta.signature_def["serving_default"]
        sig.inputs[f"x{index}"].CopyFrom(sig.inputs["x"])
        sig.inputs[f"x{index}"].name = names["input"] + ":0"
        sig.outputs[f"y{index}"].CopyFrom(sig.outputs["y"])
        sig.outputs[f"y{index}"].name = names["stub"] + ":0"
        calls.append({"primary_call": names["stub"], "namespace": f"g{index}"})
    Path(primary).write_bytes(model.SerializeToString(deterministic=True))
    contract.pop("primary_call")
    contract.update(calls=calls, variable_policy="auto", external_resources="reject")
    return primary, secondary, contract


def add_merge_parameter(meta):
    """Add a scalar parameter, its initializer and a typed VariableDef."""
    from tensorflow.core.framework import variable_pb2
    var = meta.graph_def.node.add(name="weight", op="VarHandleOp")
    var.attr["dtype"].type = 1
    var.attr["shape"].shape.SetInParent()
    var.attr["shared_name"].s = b"weight"
    initial = meta.graph_def.node.add(name="initial", op="Const")
    initial.attr["dtype"].type = 1
    initial.attr["value"].tensor.dtype = 1
    initial.attr["value"].tensor.float_val.append(2.)
    init = meta.graph_def.node.add(name="init", op="AssignVariableOp", input=["weight", "initial"])
    init.attr["dtype"].type = 1
    read = meta.graph_def.node.add(name="read", op="ReadVariableOp", input=["weight"])
    read.attr["dtype"].type = 1
    out = next(n for n in meta.graph_def.node if n.name == "gpu/out")
    out.op = "Mul"
    out.input.append("read")
    definition = variable_pb2.VariableDef(variable_name="weight:0", initializer_name="init",
                                         initial_value_name="initial:0", snapshot_name="read:0", is_resource=True)
    meta.collection_def["variables"].bytes_list.value.append(definition.SerializeToString())
    meta.collection_def["serving_init_op"].node_list.value.append("init")
