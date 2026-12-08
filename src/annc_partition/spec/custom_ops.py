"""Customer-supplied contracts for operators TensorFlow does not register.

One customop contract describes one operator; ``config/customop/customop-spec.json``
is the template. A contract is side information, never a substitute for the
graph: its ``io`` section supplies the output dtypes a node does not carry
itself and is the explicit evidence that lets a custom operator's output cross
a partition boundary. Placement, cost and execution stay the planner's business
and are not read here. Operators that TensorFlow registers are not described.

``io.output_types_attr`` names the node attribute that stores the output types,
as an OpDef's ``type_attr`` does; ``io.output_dtypes`` lists them per port when
the operator fixes them instead.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from annc_partition.common.errors import PartitionSpecError, stable_json_bytes

logger = logging.getLogger(__name__)

#: Conventional directory of contracts, looked up next to the SavedModel.
CUSTOM_OP_DIRNAME = "customop"
SCHEMA_VERSION = 1
SPEC_KIND = "custom_op"

_Fail = Callable[[str], PartitionSpecError]


@dataclass(frozen=True)
class CustomOpSpec:
    """The ``io`` facts of one operator contract that the split relies on."""

    op_type: str
    #: Dtype of every output port when the operator fixes them, else empty.
    output_dtypes: tuple[str, ...]
    #: Node attribute storing the output types instead, so nodes may differ.
    output_types_attr: str | None = None

    def to_json_dict(self) -> dict[str, Any]:
        """The facts as normalised content; they identify an in-memory catalog."""
        if self.output_types_attr is not None:
            io: dict[str, Any] = {"output_types_attr": self.output_types_attr}
        else:
            io = {"output_dtypes": list(self.output_dtypes)}
        return {"op_type": self.op_type, "io": io}

    @classmethod
    def from_payload(cls, payload: Any, *, source: str = "") -> "CustomOpSpec":
        """Validate one decoded contract where the split reads it.

        Every other key belongs to the template's other sections and is left
        alone, so the template may grow without this loader changing.
        """

        def fail(message: str) -> PartitionSpecError:
            return PartitionSpecError(f"{source}{message}")

        if not isinstance(payload, dict):
            raise fail("contract must be a JSON object")
        for field, expected in (
            ("schema_version", SCHEMA_VERSION),
            ("spec_kind", SPEC_KIND),
        ):
            actual = payload.get(field)
            # JSON true would equal 1; only the proper type identifies a version.
            if isinstance(actual, bool) or actual != expected:
                raise fail(f"{field} must be {expected!r}, got {actual!r}")
        op_type = payload.get("op_type")
        if not isinstance(op_type, str) or not op_type.strip():
            raise fail("op_type must be a non-empty operator name")
        io = payload.get("io")
        if not isinstance(io, dict):
            raise fail("io must be a JSON object")
        dtypes = _output_dtypes(io.get("output_dtypes"), fail)
        attribute = io.get("output_types_attr")
        if (dtypes is None) == (attribute is None):
            raise fail("io takes either output_dtypes or output_types_attr")
        if dtypes is None and (not isinstance(attribute, str) or not attribute.strip()):
            raise fail("io.output_types_attr must be a non-empty attribute name")
        return cls(
            op_type=op_type, output_dtypes=dtypes or (), output_types_attr=attribute
        )


@dataclass(frozen=True)
class CustomOpCatalog:
    """Operator contracts, ordered by operator name."""

    ops: tuple[CustomOpSpec, ...]
    path: str | None = None
    sha256: str | None = None

    def get(self, op: str) -> CustomOpSpec | None:
        return next((spec for spec in self.ops if spec.op_type == op), None)

    def to_json_dict(self) -> dict[str, Any]:
        """Audit record: where the contracts came from and which ops they name."""
        return {
            "path": self.path,
            "sha256": self.sha256,
            "ops": [spec.op_type for spec in self.ops],
        }

    @classmethod
    def load(cls, path: str | Path) -> "CustomOpCatalog":
        """Read one contract file, or every ``*.json`` contract in a directory."""
        source = Path(path)
        if source.is_dir():
            files = sorted(item for item in source.glob("*.json") if item.is_file())
            if not files:
                raise PartitionSpecError(
                    f"{source}: no custom op contract (*.json) found"
                )
            documents = ((item.name, _read(item)) for item in files)
        else:
            documents = ((str(source), _read(source)),)
        return cls.from_documents(documents, path=str(source))

    @classmethod
    def from_documents(
        cls, documents: Iterable[tuple[str, bytes]], *, path: str | None = None
    ) -> "CustomOpCatalog":
        """Decode named contract documents; a malformed one is a spec error."""
        decoded = []
        for name, raw in documents:
            try:
                decoded.append((name, json.loads(raw)))
            except ValueError as exc:
                raise PartitionSpecError(f"{name}: cannot read JSON ({exc})") from exc
        return cls._collect(decoded, path)

    @classmethod
    def from_payloads(
        cls, payloads: Sequence[Any], *, path: str | None = None
    ) -> "CustomOpCatalog":
        """Validate decoded contracts and normalise their order."""
        return cls._collect([("custom op contract", item) for item in payloads], path)

    @classmethod
    def discover(
        cls, model_path: str | Path, path: str | Path | None = None
    ) -> "CustomOpCatalog | None":
        """Return the contracts in effect for one model, or ``None`` when absent.

        An explicit path wins, be it one contract or a directory of them.
        Otherwise the ``customop`` directory next to the SavedModel is read
        when it holds contracts. No contracts means no described ops.
        """
        if path is None:
            path = Path(model_path).parent / CUSTOM_OP_DIRNAME
            if not any(item.is_file() for item in path.glob("*.json")):
                logger.debug("custom ops: no contracts next to %s", model_path)
                return None
        return cls.load(path)

    @classmethod
    def _collect(
        cls, items: Sequence[tuple[str, Any]], path: str | None
    ) -> "CustomOpCatalog":
        described: dict[str, CustomOpSpec] = {}
        for name, payload in items:
            spec = CustomOpSpec.from_payload(payload, source=f"{name}: ")
            if spec.op_type in described:
                raise PartitionSpecError(
                    f"{name}: contract describes {spec.op_type!r} more than once"
                )
            described[spec.op_type] = spec
        ops = tuple(described[name] for name in sorted(described))
        # A catalog is identified by what the split reads, whatever the files.
        content = stable_json_bytes([spec.to_json_dict() for spec in ops])
        logger.info("custom ops: %d described operator(s)", len(ops))
        return cls(ops=ops, path=path, sha256=hashlib.sha256(content).hexdigest())


def _read(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError as exc:
        raise PartitionSpecError(f"{path}: cannot read JSON ({exc})") from exc


def _output_dtypes(value: Any, fail: _Fail) -> tuple[str, ...] | None:
    """Normalise ``io.output_dtypes``; ``None`` when the contract leaves it out."""
    if value is None:
        return None
    from tensorflow.python.framework import dtypes

    if not isinstance(value, list) or not value or not all(
        isinstance(item, str) and item for item in value
    ):
        raise fail(f"io.output_dtypes must list dtype names, got {value!r}")
    try:
        return tuple(dtypes.as_dtype(item).name for item in value)
    except (TypeError, ValueError):
        raise fail(
            f"io.output_dtypes {value!r} are not TensorFlow dtype names"
        ) from None
