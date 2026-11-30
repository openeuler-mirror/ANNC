"""Deployment configuration: endpoints stay outside the communication plan."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from annc_partition.common.errors import PlannerError
from annc_partition.partition.spec import is_valid_target_id

SCHEMA_VERSION = 1


class DeploymentConfigError(PlannerError):
    """Deployment input is missing, inconsistent or unsupported."""


@dataclass(frozen=True)
class SecurityConfig:
    mode: str  # insecure


@dataclass(frozen=True)
class CallEndpoint:
    endpoint: str
    timeout_ms: int
    max_message_bytes: int
    security: SecurityConfig

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "endpoint": self.endpoint,
            "timeout_ms": self.timeout_ms,
            "max_message_bytes": self.max_message_bytes,
            "security": {"mode": self.security.mode},
        }


@dataclass(frozen=True)
class CalleeListen:
    listen_address: str
    max_workers: int
    max_message_bytes: int = 67108864


@dataclass(frozen=True)
class DeploymentConfig:
    target: str
    communication_plan: str
    transport: str
    calls: tuple[tuple[str, CallEndpoint], ...]
    max_inflight_requests: int
    callee: CalleeListen | None
    saved_model: str | None
    base_dir: Path

    def call(self, call_id: str) -> CallEndpoint | None:
        return next(
            (endpoint for key, endpoint in self.calls if key == call_id), None
        )

    def plan_path(self) -> Path:
        return _resolve(self.base_dir, self.communication_plan)

    def saved_model_dir(self) -> Path:
        if self.saved_model is not None:
            return _resolve(self.base_dir, self.saved_model)
        return self.plan_path().parent / self.target

    def to_json_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "target": self.target,
            "communication_plan": self.communication_plan,
            "transport": self.transport,
            "max_inflight_requests": self.max_inflight_requests,
        }
        if self.calls:
            payload["calls"] = {
                call_id: endpoint.to_json_dict()
                for call_id, endpoint in self.calls
            }
        if self.callee is not None:
            payload["callee"] = {
                "listen_address": self.callee.listen_address,
                "max_workers": self.callee.max_workers,
                "max_message_bytes": self.callee.max_message_bytes,
            }
        if self.saved_model is not None:
            payload["saved_model"] = self.saved_model
        return payload


def load_deployment_config(path: str | Path) -> DeploymentConfig:
    file_path = Path(path)
    if not file_path.is_file():
        raise DeploymentConfigError(f"{path}: deployment config not found")
    try:
        payload = json.loads(file_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DeploymentConfigError(
            f"{path}: cannot read deployment config ({exc})"
        ) from exc
    return deployment_config_from_payload(
        payload, source=str(path), base_dir=file_path.parent.resolve()
    )


def deployment_config_from_payload(
    payload: Any, *, source: str = "<memory>", base_dir: Path | None = None
) -> DeploymentConfig:
    if not isinstance(payload, dict):
        raise DeploymentConfigError(
            f"{source}: deployment config must be a JSON object"
        )
    unknown = sorted(
        set(payload)
        - {
            "schema_version",
            "target",
            "communication_plan",
            "transport",
            "calls",
            "callee",
            "saved_model",
            "max_inflight_requests",
        }
    )
    if unknown:
        raise DeploymentConfigError(
            f"{source}: unknown deployment fields {unknown}"
        )
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise DeploymentConfigError(
            f"{source}: schema_version must be {SCHEMA_VERSION}"
        )
    target = payload.get("target")
    if not isinstance(target, str) or not is_valid_target_id(target):
        raise DeploymentConfigError(
            f"{source}: target must be a safe target id"
        )
    plan = payload.get("communication_plan")
    if not isinstance(plan, str) or not plan:
        raise DeploymentConfigError(
            f"{source}: communication_plan must be a non-empty path"
        )
    transport = payload.get("transport", "grpc")
    if transport != "grpc":
        raise DeploymentConfigError(
            f"{source}: transport must be 'grpc' in schema v1"
        )
    calls = _parse_calls(payload.get("calls"), source)
    max_inflight = payload.get("max_inflight_requests", 32)
    if isinstance(max_inflight, bool) or not isinstance(max_inflight, int) or max_inflight <= 0:
        raise DeploymentConfigError(
            f"{source}: max_inflight_requests must be a positive integer"
        )
    callee = _parse_callee(payload.get("callee"), source, max_inflight)
    saved_model = payload.get("saved_model")
    if saved_model is not None and (
        not isinstance(saved_model, str) or not saved_model
    ):
        raise DeploymentConfigError(
            f"{source}: saved_model must be a non-empty path"
        )
    return DeploymentConfig(
        target=target,
        communication_plan=plan,
        transport=transport,
        calls=calls,
        max_inflight_requests=max_inflight,
        callee=callee,
        saved_model=saved_model,
        base_dir=(base_dir or Path.cwd()).resolve(),
    )


def _parse_calls(
    value: Any, source: str
) -> tuple[tuple[str, CallEndpoint], ...]:
    if value is None:
        return ()
    if not isinstance(value, dict):
        raise DeploymentConfigError(f"{source}: calls must be an object")
    parsed: dict[str, CallEndpoint] = {}
    for call_id, entry in value.items():
        label = f"{source}: calls[{call_id!r}]"
        if not isinstance(call_id, str) or not call_id.startswith("call_"):
            raise DeploymentConfigError(f"{label}: call id must start with call_")
        if not isinstance(entry, dict):
            raise DeploymentConfigError(f"{label} must be an object")
        unknown = sorted(
            set(entry) - {"endpoint", "timeout_ms", "max_message_bytes", "security"}
        )
        if unknown:
            raise DeploymentConfigError(f"{label} has unknown fields {unknown}")
        endpoint = entry.get("endpoint")
        if not isinstance(endpoint, str) or not endpoint:
            raise DeploymentConfigError(f"{label}.endpoint must be non-empty")
        timeout_ms = entry.get("timeout_ms")
        if (
            isinstance(timeout_ms, bool)
            or not isinstance(timeout_ms, int)
            or timeout_ms <= 0
        ):
            raise DeploymentConfigError(
                f"{label}.timeout_ms must be a positive integer"
            )
        max_message = entry.get("max_message_bytes")
        if (
            isinstance(max_message, bool)
            or not isinstance(max_message, int)
            or max_message <= 0
        ):
            raise DeploymentConfigError(
                f"{label}.max_message_bytes must be a positive integer"
            )
        security = entry.get("security", {"mode": "insecure"})
        if not isinstance(security, dict):
            raise DeploymentConfigError(f"{label}.security must be an object")
        unknown = sorted(set(security) - {"mode"})
        if unknown:
            raise DeploymentConfigError(
                f"{label}.security has unknown fields {unknown}"
            )
        mode = security.get("mode", "insecure")
        if mode != "insecure":
            raise DeploymentConfigError(
                f"{label}.security.mode {mode!r} is not supported in schema v1"
            )
        parsed[call_id] = CallEndpoint(
            endpoint=endpoint,
            timeout_ms=timeout_ms,
            max_message_bytes=max_message,
            security=SecurityConfig(mode=mode),
        )
    return tuple((key, parsed[key]) for key in sorted(parsed))


def _parse_callee(
    value: Any, source: str, max_inflight: int
) -> CalleeListen | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise DeploymentConfigError(f"{source}: callee must be an object")
    unknown = sorted(set(value) - {"listen_address", "max_workers", "max_message_bytes"})
    if unknown:
        raise DeploymentConfigError(
            f"{source}: callee has unknown fields {unknown}"
        )
    address = value.get("listen_address")
    if not isinstance(address, str) or not address:
        raise DeploymentConfigError(
            f"{source}: callee.listen_address must be non-empty"
        )
    max_workers = value.get("max_workers", max_inflight)
    if (
        isinstance(max_workers, bool)
        or not isinstance(max_workers, int)
        or max_workers <= 0
    ):
        raise DeploymentConfigError(
            f"{source}: callee.max_workers must be a positive integer"
        )
    max_message = value.get("max_message_bytes", 67108864)
    if (
        isinstance(max_message, bool)
        or not isinstance(max_message, int)
        or max_message <= 0
    ):
        raise DeploymentConfigError(
            f"{source}: callee.max_message_bytes must be a positive integer"
        )
    return CalleeListen(
        listen_address=address,
        max_workers=max_workers,
        max_message_bytes=max_message,
    )


def _resolve(base: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else base / path
