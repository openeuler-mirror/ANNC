"""Explicit public interface declarations for signature-less SavedModels."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from annc_partition.common.errors import PartitionSpecError

_TENSOR_RE = re.compile(r"^(?P<node>[^:]+)(?::(?P<port>\d+))?$")


def normalise_tensor(value: Any, label: str) -> str:
    """Return one canonical ``node:port`` data tensor reference."""
    if not isinstance(value, str) or not value:
        raise PartitionSpecError(f"{label} must be a non-empty tensor reference")
    if value.startswith("^"):
        raise PartitionSpecError(f"{label} must not be a control reference")
    match = _TENSOR_RE.fullmatch(value)
    if match is None:
        raise PartitionSpecError(f"{label} {value!r} is not a tensor reference")
    node = match.group("node")
    port = int(match.group("port") or 0)
    return f"{node}:{port}"


def normalise_dtype(value: Any, label: str) -> str:
    """Normalise one TensorFlow dtype name and reject non-tensor handles."""
    if not isinstance(value, str) or not value:
        raise PartitionSpecError(
            f"{label} must be a non-empty TensorFlow dtype name"
        )
    try:
        from tensorflow.python.framework import dtypes

        dtype = dtypes.as_dtype(value)
    except (TypeError, ValueError):
        raise PartitionSpecError(
            f"{label} {value!r} is not a TensorFlow dtype name"
        ) from None
    name = dtype.name
    if name in {"resource", "variant"} or name.endswith("_ref"):
        raise PartitionSpecError(
            f"{label} {value!r} is not a serialisable tensor dtype"
        )
    return name


def normalise_shape(
    value: Any, label: str
) -> tuple[int | None, ...] | None:
    """Normalise a declared shape; ``None`` means unknown rank."""
    if value is None:
        return None
    if not isinstance(value, (list, tuple)):
        raise PartitionSpecError(f"{label} must be null or a list of dimensions")
    dims: list[int | None] = []
    for index, dim in enumerate(value):
        where = f"{label}[{index}]"
        if dim is None:
            dims.append(None)
            continue
        if isinstance(dim, bool) or not isinstance(dim, int):
            raise PartitionSpecError(
                f"{where} must be a non-negative integer or null"
            )
        if dim < 0:
            raise PartitionSpecError(
                f"{where} must be a non-negative integer or null"
            )
        dims.append(dim)
    return tuple(dims)


def _normalise_name(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise PartitionSpecError(f"{label} must be a non-empty string")
    return value


@dataclass(frozen=True)
class ExplicitTensorSpec:
    """One declared public input or output for a signature-less model."""

    name: str
    tensor: str
    dtype: str
    shape: tuple[int | None, ...] | None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "name", _normalise_name(self.name, "model.interface.name")
        )
        object.__setattr__(
            self,
            "tensor",
            normalise_tensor(self.tensor, "model.interface.tensor"),
        )
        object.__setattr__(
            self,
            "dtype",
            normalise_dtype(self.dtype, "model.interface.dtype"),
        )
        object.__setattr__(
            self,
            "shape",
            normalise_shape(self.shape, "model.interface.shape"),
        )

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "tensor": self.tensor,
            "dtype": self.dtype,
            "shape": None if self.shape is None else list(self.shape),
        }

    @classmethod
    def from_payload(cls, payload: Any, label: str) -> "ExplicitTensorSpec":
        if not isinstance(payload, dict):
            raise PartitionSpecError(f"{label} must be an object")
        unknown = sorted(
            set(payload) - {"name", "tensor", "dtype", "shape"}
        )
        if unknown:
            raise PartitionSpecError(f"{label} has unknown fields {unknown}")
        if "shape" not in payload:
            raise PartitionSpecError(f"{label}.shape is required")
        return cls(
            name=_normalise_name(payload.get("name"), f"{label}.name"),
            tensor=normalise_tensor(payload.get("tensor"), f"{label}.tensor"),
            dtype=normalise_dtype(payload.get("dtype"), f"{label}.dtype"),
            shape=normalise_shape(payload.get("shape"), f"{label}.shape"),
        )


@dataclass(frozen=True)
class ExplicitInterfaceSpec:
    """Declared public inputs and outputs for one signature-less MetaGraph."""

    inputs: tuple[ExplicitTensorSpec, ...]
    outputs: tuple[ExplicitTensorSpec, ...]

    def __post_init__(self) -> None:
        for direction, items in (
            ("inputs", self.inputs),
            ("outputs", self.outputs),
        ):
            if not isinstance(items, (tuple, list)) or not items:
                raise PartitionSpecError(
                    f"model.interface.{direction} must be a non-empty list"
                )
            names = [item.name for item in items]
            if len(set(names)) != len(names):
                raise PartitionSpecError(
                    f"model.interface.{direction} contains duplicate names"
                )
            object.__setattr__(
                self,
                direction,
                tuple(sorted(items, key=lambda item: item.name)),
            )

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "inputs": [item.to_json_dict() for item in self.inputs],
            "outputs": [item.to_json_dict() for item in self.outputs],
        }

    @classmethod
    def from_payload(
        cls, payload: Any, label: str = "model.interface"
    ) -> "ExplicitInterfaceSpec":
        if not isinstance(payload, dict):
            raise PartitionSpecError(f"{label} must be an object")
        unknown = sorted(set(payload) - {"inputs", "outputs"})
        if unknown:
            raise PartitionSpecError(f"{label} has unknown fields {unknown}")
        parsed: dict[str, tuple[ExplicitTensorSpec, ...]] = {}
        for direction in ("inputs", "outputs"):
            value = payload.get(direction)
            if not isinstance(value, list) or not value:
                raise PartitionSpecError(
                    f"{label}.{direction} must be a non-empty list"
                )
            items = tuple(
                ExplicitTensorSpec.from_payload(
                    entry, f"{label}.{direction}[{index}]"
                )
                for index, entry in enumerate(value)
            )
            names = [item.name for item in items]
            duplicates = sorted(
                {name for name in names if names.count(name) > 1}
            )
            if duplicates:
                raise PartitionSpecError(
                    f"{label}.{direction} contains duplicate names {duplicates}"
                )
            parsed[direction] = items
        return cls(inputs=parsed["inputs"], outputs=parsed["outputs"])
