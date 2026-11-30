"""Minimal gRPC bindings for the versioned wire protocol."""

from __future__ import annotations

from typing import Any

import grpc

from annc_partition.communication.proto import annc_remote_pb2 as pb

SERVICE_NAME = "annc.remote.v1.RemoteExecution"
PROTOCOL_VERSION = 1

_GET_CAPABILITIES = f"/{SERVICE_NAME}/GetCapabilities"
_INVOKE = f"/{SERVICE_NAME}/Invoke"


def _parse_capabilities_request(data: bytes) -> Any:
    return pb.GetCapabilitiesRequest.FromString(data)


def _parse_capabilities_response(data: bytes) -> Any:
    return pb.GetCapabilitiesResponse.FromString(data)


def _parse_invoke_request(data: bytes) -> Any:
    return pb.InvokeRequest.FromString(data)


def _parse_invoke_response(data: bytes) -> Any:
    return pb.InvokeResponse.FromString(data)


def _serialize(message: Any) -> bytes:
    return message.SerializeToString()


class RemoteExecutionStub:
    """Synchronous client for one callee channel."""

    def __init__(self, channel: grpc.Channel) -> None:
        self.GetCapabilities = channel.unary_unary(
            _GET_CAPABILITIES,
            request_serializer=_serialize,
            response_deserializer=_parse_capabilities_response,
        )
        self.Invoke = channel.unary_unary(
            _INVOKE,
            request_serializer=_serialize,
            response_deserializer=_parse_invoke_response,
        )


def add_remote_execution_servicer_to_server(
    servicer: Any, server: grpc.Server
) -> None:
    """Register a Python servicer without generated gRPC stubs."""
    handlers = {
        "GetCapabilities": grpc.unary_unary_rpc_method_handler(
            servicer.GetCapabilities,
            request_deserializer=_parse_capabilities_request,
            response_serializer=_serialize,
        ),
        "Invoke": grpc.unary_unary_rpc_method_handler(
            servicer.Invoke,
            request_deserializer=_parse_invoke_request,
            response_serializer=_serialize,
        ),
    }
    server.add_generic_rpc_handlers(
        (
            grpc.method_handlers_generic_handler(
                SERVICE_NAME, handlers
            ),
        )
    )
