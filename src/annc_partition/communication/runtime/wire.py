"""TensorProto conversion and contract checks shared by caller and callee."""

from __future__ import annotations

from typing import Any, Iterable

from annc_partition.communication.plan import SUPPORTED_DTYPES


class WireError(RuntimeError):
    """Runtime value does not satisfy the static contract."""


class WireMessageTooLarge(WireError):
    """Serialized payload exceeds the configured message limit."""


def to_proto(value: Any) -> Any:
    import tensorflow as tf

    try:
        return tf.make_tensor_proto(value)
    except (TypeError, ValueError) as exc:
        raise WireError(f"cannot encode tensor value ({exc})") from exc


def from_proto(proto: Any) -> Any:
    import tensorflow as tf

    try:
        return tf.make_ndarray(proto)
    except (TypeError, ValueError) as exc:
        raise WireError(f"cannot decode TensorProto ({exc})") from exc


def proto_size(proto: Any) -> int:
    return int(proto.ByteSize())


def check_proto(
    proto: Any,
    dtype: str,
    shape: tuple[int | None, ...] | None,
    where: str,
) -> None:
    from tensorflow.python.framework import dtypes

    try:
        actual_dtype = dtypes.as_dtype(proto.dtype).name
    except TypeError as exc:
        raise WireError(f"{where}: unsupported TensorProto dtype") from exc
    if actual_dtype != dtype:
        raise WireError(
            f"{where}: dtype {actual_dtype!r} differs from contract {dtype!r}"
        )
    if dtype not in SUPPORTED_DTYPES:
        raise WireError(f"{where}: dtype {dtype!r} is outside the wire matrix")
    actual_shape = _shape(proto)
    if shape is None:
        return
    if actual_shape is None:
        raise WireError(f"{where}: runtime rank is unknown; contract has rank {len(shape)}")
    if len(actual_shape) != len(shape):
        raise WireError(
            f"{where}: rank {len(actual_shape)} differs from contract rank "
            f"{len(shape)}"
        )
    for index, (expected, actual) in enumerate(zip(shape, actual_shape)):
        if expected is not None and expected != actual:
            raise WireError(
                f"{where}: dimension {index} is {actual}, contract requires "
                f"{expected}"
            )


def _shape(proto: Any) -> tuple[int, ...] | None:
    if not proto.HasField("tensor_shape") or proto.tensor_shape.unknown_rank:
        return None
    return tuple(dim.size for dim in proto.tensor_shape.dim)


def check_supported(dtypes_: Iterable[str]) -> None:
    unsupported = sorted(set(dtypes_) - set(SUPPORTED_DTYPES))
    if unsupported:
        raise WireError(
            f"unsupported wire dtypes {unsupported}; schema v1 supports "
            f"{sorted(SUPPORTED_DTYPES)}"
        )
