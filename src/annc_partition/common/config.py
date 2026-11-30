"""Packaged defaults that callers may override through PartitionSpec."""

from __future__ import annotations

import json
from functools import lru_cache
from importlib.resources import files

_INFRASTRUCTURE_FILE = "infrastructure.json"


@lru_cache(maxsize=None)
def default_init_collections() -> tuple[str, ...]:
    """Initialization collection keys seeded into the infrastructure closure."""
    raw = files("annc_partition.common").joinpath(_INFRASTRUCTURE_FILE).read_text(
        encoding="utf-8"
    )
    payload = json.loads(raw)
    collections = payload.get("init_collections")
    if not isinstance(collections, list) or not all(
        isinstance(name, str) and name for name in collections
    ):
        raise RuntimeError(
            f"{_INFRASTRUCTURE_FILE}: init_collections must be a list of "
            "non-empty strings"
        )
    return tuple(sorted(dict.fromkeys(collections)))
