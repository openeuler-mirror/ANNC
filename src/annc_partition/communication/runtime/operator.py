"""Caller operator-library loading and C++ runtime registration."""

from __future__ import annotations

import ctypes
import logging
from dataclasses import dataclass
from pathlib import Path

from annc_partition.communication.plan import CommunicationPlan
from annc_partition.communication.runtime.client import RemoteExecutionClient
from annc_partition.communication.runtime.config import DeploymentConfig

logger = logging.getLogger(__name__)


class OperatorLibraryError(RuntimeError):
    """The AnncRemoteCall library or its native configuration failed."""


@dataclass(frozen=True)
class CallerRuntime:
    """One loaded operator library with every call registered natively."""

    library_path: str
    library: object
    plan_sha256: str
    call_ids: tuple[str, ...]


def load_caller_runtime(
    library_path: str | Path,
    plan: CommunicationPlan,
    config: DeploymentConfig,
    *,
    handshake: bool = True,
) -> CallerRuntime:
    """Load the C++ operator library and register every outbound call."""
    path = Path(library_path)
    if not path.is_file():
        raise OperatorLibraryError(f"{path}: AnncRemoteCall library not found")
    calls = [call for call in plan.calls if call.caller == config.target]
    if not calls:
        raise OperatorLibraryError(
            f"target {config.target!r} is not a caller in the plan"
        )
    known = {call.id for call in calls}
    configured = {call_id for call_id, _ in config.calls}
    missing = sorted(known - configured)
    unexpected = sorted(configured - known)
    if missing or unexpected:
        raise OperatorLibraryError(
            "deployment calls must cover caller calls exactly; "
            f"missing={missing[:5]} unexpected={unexpected[:5]}"
        )

    import tensorflow as tf

    try:
        library = tf.load_op_library(str(path))
    except (OSError, RuntimeError) as exc:
        raise OperatorLibraryError(
            f"{path}: tf.load_op_library failed ({exc})"
        ) from exc
    native = _native(path)
    plan_hash = plan.sha256()
    for call in calls:
        endpoint = config.call(call.id)
        if endpoint is None:
            raise OperatorLibraryError(
                f"{call.id}: deployment config has no endpoint"
            )
        _configure_call(
            native,
            plan_hash,
            config.target,
            call.id,
            endpoint.endpoint,
            endpoint.timeout_ms,
            endpoint.max_message_bytes,
        )
    if handshake:
        _handshake(plan, config, calls)
    logger.info(
        "caller %s loaded %s: calls=%s",
        config.target,
        path,
        ",".join(call.id for call in calls),
    )
    return CallerRuntime(
        library_path=str(path),
        library=library,
        plan_sha256=plan_hash,
        call_ids=tuple(call.id for call in calls),
    )


def _native(path: Path) -> ctypes.CDLL:
    try:
        library = ctypes.CDLL(str(path))
    except OSError as exc:
        raise OperatorLibraryError(
            f"{path}: cannot load native symbols ({exc})"
        ) from exc
    library.AnncRemoteConfigureCall.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_ulonglong,
        ctypes.POINTER(ctypes.c_char_p),
    ]
    library.AnncRemoteConfigureCall.restype = ctypes.c_int
    library.AnncRemoteReset.argtypes = []
    library.AnncRemoteReset.restype = None
    return library


def _configure_call(
    library: ctypes.CDLL,
    plan_sha256: str,
    target: str,
    call_id: str,
    endpoint: str,
    timeout_ms: int,
    max_message_bytes: int,
) -> None:
    error = ctypes.c_char_p()
    status = library.AnncRemoteConfigureCall(
        plan_sha256.encode("utf-8"),
        target.encode("utf-8"),
        call_id.encode("utf-8"),
        endpoint.encode("utf-8"),
        int(timeout_ms),
        int(max_message_bytes),
        ctypes.byref(error),
    )
    if status != 0:
        message = error.value.decode("utf-8") if error.value else "unknown error"
        raise OperatorLibraryError(f"{call_id}: {message}")


def _handshake(
    plan: CommunicationPlan,
    config: DeploymentConfig,
    calls: list,
) -> None:
    endpoints = {
        call.callee: config.call(call.id) for call in calls
    }
    for callee, endpoint in sorted(endpoints.items()):
        if endpoint is None:
            continue
        client = RemoteExecutionClient(
            endpoint.endpoint,
            plan.sha256(),
            timeout_ms=endpoint.timeout_ms,
            max_message_bytes=endpoint.max_message_bytes,
        )
        try:
            response = client.get_capabilities()
        finally:
            client.close()
        missing = sorted(
            call.id
            for call in calls
            if call.callee == callee and call.id not in set(response.call_ids)
        )
        if missing:
            raise OperatorLibraryError(
                f"{callee}: callee does not expose calls {missing}"
            )
