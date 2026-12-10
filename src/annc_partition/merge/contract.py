"""Strict single-boundary and explicit multi-call expansion contracts."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


class MergeError(ValueError):
    """A merge cannot be established from the supplied static evidence."""


ALIASES = ("primary", "secondary")


def fail(code: str, subject: str, message: str) -> None:
    raise MergeError(f"{code}: {subject}: {message}")


def reference(value: Any) -> tuple[str, str]:
    if not isinstance(value, str) or "::" not in value:
        fail("merge_reference", str(value), "expected primary::node:port or secondary::node:port")
    alias, tensor = value.split("::", 1)
    if alias not in ALIASES or re.fullmatch(r"[^:^\s]+:[0-9]+", tensor) is None:
        fail("merge_reference", value, "invalid model alias or explicit tensor/operation reference")
    return alias, tensor


def canonical(ref: str) -> str:
    if ref.startswith("^"):
        return ref
    return ref if ":" in ref else ref + ":0"


def base(ref: str) -> str:
    return ref.lstrip("^").split(":", 1)[0]


def _pairs(items: list[tuple[str, Any]]) -> dict:
    result = {}
    for key, value in items:
        if key in result:
            fail("merge_config", key, "duplicate JSON key")
        result[key] = value
    return result


def load_contract(path: str) -> dict:
    try:
        c = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_pairs)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise MergeError(f"merge_config: {path}: {exc}") from exc
    required = {"primary_call", "secondary_inputs", "secondary_output", "metadata_owner",
                "non_owner_metadata", "resources", "allow_unknown_signatures", "colocation_policy"}
    multi = isinstance(c, dict) and "calls" in c
    if multi:
        required = required - {"primary_call"} | {"calls", "variable_policy", "external_resources"}
    if not isinstance(c, dict) or set(c) != required:
        fail("merge_config", path, f"required keys {sorted(required)}; unknown keys rejected")
    choices = {"metadata_owner": ALIASES, "non_owner_metadata": ("reject", "discard"),
               "resources": ("none", "primary", "secondary", "graph_only"),
               "colocation_policy": ("reject", "drop_deleted")}
    if multi:
        choices.update(variable_policy=("auto", "share", "isolate"),
                       external_resources=("reject", "preserve"))
        calls = c["calls"]
        if not isinstance(calls, list) or not calls:
            fail("merge_config", "calls", "expected a nonempty call list")
        names, scopes = set(), []
        for call in calls:
            if not isinstance(call, dict) or set(call) != {"primary_call", "namespace"}:
                fail("merge_config", "calls", "each call needs primary_call and namespace")
            for key in ("primary_call", "namespace"):
                value = call[key]
                if not isinstance(value, str) or re.fullmatch(r"[A-Za-z0-9.][A-Za-z0-9_./-]*", value) is None or value.endswith("/"):
                    fail("merge_config", key, "expected a nonempty graph operation path")
            if call["primary_call"] in names:
                fail("merge_config", "calls", "duplicate primary_call")
            scope = call["namespace"]
            if scope == "annc_shared_g" or scope.startswith("annc_shared_g/"):
                fail("merge_config", "namespace", "annc_shared_g is reserved for shared parameters")
            if any(scope == s or scope.startswith(s + "/") or s.startswith(scope + "/") for s in scopes):
                fail("merge_config", "namespace", "duplicate or nested namespaces")
            names.add(call["primary_call"])
            scopes.append(scope)
    for key, values in choices.items():
        if not isinstance(c[key], str) or c[key] not in values:
            fail("merge_config", key, f"expected one of {values}")
    if type(c["allow_unknown_signatures"]) is not bool:
        fail("merge_config", "allow_unknown_signatures", "expected boolean")
    for key in (("secondary_inputs",) if multi else ("primary_call", "secondary_inputs")):
        if not isinstance(c[key], str) or re.fullmatch(r"[^:^\s]+", c[key]) is None:
            fail("merge_config", key, "expected an operation name without port or control prefix")
    reference("secondary::" + c["secondary_output"] if isinstance(c["secondary_output"], str) else None)
    return c
