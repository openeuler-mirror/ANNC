"""Tensor helpers: reader re-exports plus wire-protobuf constructors."""

from __future__ import annotations

from typing import Any

from annc_partition.reader.tensors import (
    canonical_tensor,
    dtype_supported,
    node_defs,
    normalise_shape,
    observed_dtype,
    observed_shape,
    parse_tensor,
    serialisable_dtype,
    shape_from_json,
    shape_to_json,
    tensor_node,
    tensor_port,
    tensor_ref,
    tensor_signature,
)

__all__ = [
    "canonical_tensor",
    "dtype_supported",
    "node_defs",
    "normalise_shape",
    "observed_dtype",
    "observed_shape",
    "parse_tensor",
    "serialisable_dtype",
    "shape_from_json",
    "shape_to_json",
    "tensor_info",
    "tensor_node",
    "tensor_port",
    "tensor_ref",
    "tensor_shape_proto",
    "tensor_signature",
]


def tensor_shape_proto(shape: tuple[int | None, ...] | None) -> Any:
    from tensorflow.core.framework import tensor_shape_pb2

    proto = tensor_shape_pb2.TensorShapeProto()
    if shape is None:
        proto.unknown_rank = True
        return proto
    for dim in shape:
        proto.dim.add().size = -1 if dim is None else int(dim)
    return proto


def tensor_info(tensor: str, dtype: str, shape: tuple[int | None, ...] | None) -> Any:
    from tensorflow.core.protobuf import meta_graph_pb2
    from tensorflow.python.framework import dtypes

    info = meta_graph_pb2.TensorInfo()
    info.name = tensor
    info.dtype = dtypes.as_dtype(dtype).as_datatype_enum
    info.tensor_shape.CopyFrom(tensor_shape_proto(shape))
    return info
