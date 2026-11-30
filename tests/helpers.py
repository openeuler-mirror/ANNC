"""Shared synthetic SavedModel fixtures for the partitioning tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tensorflow.core.protobuf import saved_model_pb2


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
            if key in ("T", "dtype", "out_type", "DstT", "Tout"):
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
            elif key in ("num_split", "num"):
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
