"""Small configurable op-type hints; these are never kernel capabilities."""
from __future__ import annotations

from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any

from annc_partition.common.errors import PartitionSpecError
from annc_partition.hardware import read_json


@dataclass(frozen=True)
class OpAffinity:
    cpu: tuple[str, ...]
    gpu: tuple[str, ...]

    @classmethod
    def load(cls, path: str | Path | None = None) -> OpAffinity:
        if path is None:
            import json
            payload = json.loads(files(__package__).joinpath("op-affinity.json").read_text())
        else:
            payload = read_json(path)
        return cls.from_payload(payload)

    @classmethod
    def from_payload(cls, payload: Any) -> OpAffinity:
        if not isinstance(payload, dict) or set(payload) != {"cpu", "gpu"}:
            raise PartitionSpecError("op affinity requires only cpu and gpu lists")
        normalized = {}
        for kind in ("cpu", "gpu"):
            items = payload[kind]
            if not isinstance(items, list) or any(not isinstance(op, str) or not op.strip() for op in items):
                raise PartitionSpecError(f"op affinity {kind} must list non-empty op types")
            normalized[kind] = tuple(sorted(set(items)))
        overlap = set(normalized["cpu"]) & set(normalized["gpu"])
        if overlap:
            raise PartitionSpecError(f"op affinity types occur in both groups: {sorted(overlap)}")
        return cls(**normalized)

    def preference(self, op: str) -> str | None:
        return "cpu" if op in self.cpu else "gpu" if op in self.gpu else None
