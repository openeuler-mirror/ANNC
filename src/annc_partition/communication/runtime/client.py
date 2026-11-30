"""Python gRPC caller used by readiness checks and cross-process tests."""

from __future__ import annotations

import logging
import uuid
from typing import Any, Mapping, Sequence

import grpc

from annc_partition.communication.plan import RemoteCallSpec
from annc_partition.communication.proto import annc_remote_pb2 as pb
from annc_partition.communication.runtime.grpc_stub import (
    PROTOCOL_VERSION,
    RemoteExecutionStub,
)
from annc_partition.communication.runtime.wire import (
    WireError,
    check_proto,
    to_proto,
)

logger = logging.getLogger(__name__)


class RemoteCallFailed(RuntimeError):
    """Successful RPC whose payload violates the contract."""


class RemoteExecutionClient:
    """Synchronous caller for one callee endpoint."""

    def __init__(
        self,
        endpoint: str,
        plan_sha256: str,
        *,
        timeout_ms: int = 5000,
        max_message_bytes: int = 67108864,
    ) -> None:
        self.endpoint = endpoint
        self.plan_sha256 = plan_sha256
        self.timeout_ms = timeout_ms
        self.max_message_bytes = max_message_bytes
        self._channel = grpc.insecure_channel(
            endpoint,
            options=[
                ("grpc.max_receive_message_length", max_message_bytes),
                ("grpc.max_send_message_length", max_message_bytes),
            ],
        )
        self._stub = RemoteExecutionStub(self._channel)

    def close(self) -> None:
        self._channel.close()

    def get_capabilities(self) -> pb.GetCapabilitiesResponse:
        try:
            response = self._stub.GetCapabilities(
                pb.GetCapabilitiesRequest(
                    protocol_version=PROTOCOL_VERSION,
                    communication_plan_sha256=self.plan_sha256,
                ),
                timeout=self.timeout_ms / 1000,
            )
        except grpc.RpcError as exc:
            raise RemoteCallFailed(
                f"GetCapabilities failed: {exc.code()} {exc.details()}"
            ) from exc
        if response.protocol_version != PROTOCOL_VERSION:
            raise RemoteCallFailed(
                f"callee protocol_version {response.protocol_version} is not "
                f"{PROTOCOL_VERSION}"
            )
        if response.communication_plan_sha256 != self.plan_sha256:
            raise RemoteCallFailed("callee reports a different plan hash")
        return response

    def invoke(
        self,
        call: RemoteCallSpec,
        inputs: Mapping[str, Any] | Sequence[Any],
        *,
        request_id: str | None = None,
        timeout_ms: int | None = None,
    ) -> pb.InvokeResponse:
        request_id = request_id or uuid.uuid4().hex
        values = self._ordered_inputs(call, inputs)
        request = pb.InvokeRequest(
            protocol_version=PROTOCOL_VERSION,
            communication_plan_sha256=self.plan_sha256,
            call_id=call.id,
            request_id=request_id,
            inputs=[
                pb.InputTensor(name=item.name, tensor=to_proto(value))
                for item, value in zip(call.inputs, values)
            ],
        )
        try:
            response = self._stub.Invoke(
                request,
                timeout=(timeout_ms or self.timeout_ms) / 1000,
            )
        except grpc.RpcError as exc:
            raise RemoteCallFailed(
                f"{call.id} failed: {exc.code()} {exc.details()}"
            ) from exc
        return self._check_response(call, response, request_id)

    def _ordered_inputs(
        self,
        call: RemoteCallSpec,
        inputs: Mapping[str, Any] | Sequence[Any],
    ) -> list[Any]:
        if isinstance(inputs, Mapping):
            missing = [item.name for item in call.inputs if item.name not in inputs]
            if missing:
                raise WireError(f"{call.id}: missing inputs {missing}")
            return [inputs[item.name] for item in call.inputs]
        values = list(inputs)
        if len(values) != len(call.inputs):
            raise WireError(
                f"{call.id}: expected {len(call.inputs)} inputs, got {len(values)}"
            )
        return values

    def _check_response(
        self, call: RemoteCallSpec, response: Any, request_id: str
    ) -> pb.InvokeResponse:
        if response.protocol_version != PROTOCOL_VERSION:
            raise RemoteCallFailed("response protocol_version mismatch")
        if response.communication_plan_sha256 != self.plan_sha256:
            raise RemoteCallFailed("response plan hash mismatch")
        if response.call_id != call.id or response.request_id != request_id:
            raise RemoteCallFailed("response identity does not match the request")
        if len(response.outputs) != len(call.outputs):
            raise RemoteCallFailed(
                f"{call.id}: expected {len(call.outputs)} outputs, got "
                f"{len(response.outputs)}"
            )
        for item, actual in zip(call.outputs, response.outputs):
            if actual.name != item.name:
                raise RemoteCallFailed(
                    f"{call.id}: output {actual.name!r} != {item.name!r}"
                )
            try:
                check_proto(actual.tensor, item.dtype, item.shape, item.name)
            except WireError as exc:
                raise RemoteCallFailed(str(exc)) from exc
        return response
