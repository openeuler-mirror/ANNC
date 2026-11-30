"""Callee runtime: immutable feed/fetch maps over one TF1 Session."""

from __future__ import annotations

import hashlib
import logging
import threading
import uuid
from concurrent import futures
from pathlib import Path
from typing import Any

import grpc

from annc_partition.communication.plan import CommunicationPlan, RemoteCallSpec
from annc_partition.communication.proto import annc_remote_pb2 as pb
from annc_partition.communication.runtime.config import DeploymentConfig
from annc_partition.communication.runtime.grpc_stub import (
    PROTOCOL_VERSION,
    add_remote_execution_servicer_to_server,
)
from annc_partition.communication.runtime.wire import (
    WireError,
    WireMessageTooLarge,
    check_proto,
    from_proto,
    proto_size,
    to_proto,
)
from annc_partition.communication.tensors import canonical_tensor

logger = logging.getLogger(__name__)


class CalleeRuntimeError(RuntimeError):
    """Callee cannot load its model or serve the planned calls."""


class RemoteExecutionService:
    """Serve exactly the call ids registered in the communication plan."""

    def __init__(self, plan: CommunicationPlan, config: DeploymentConfig) -> None:
        self.plan = plan
        self.config = config
        self.calls = {
            call.id: call
            for call in plan.calls
            if call.callee == config.target
        }
        if not self.calls:
            raise CalleeRuntimeError(
                f"target {config.target!r} is not a callee in the plan"
            )
        self._plan_sha256 = plan.sha256()
        self._session: Any = None
        self._graph: Any = None
        self._feeds: dict[str, tuple[str, ...]] = {}
        self._fetches: dict[str, tuple[str, ...]] = {}
        self._model_sha256: str | None = None
        self._server: grpc.Server | None = None
        self._executor: futures.ThreadPoolExecutor | None = None
        self._inflight = threading.BoundedSemaphore(
            config.max_inflight_requests
        )
        self._port = 0

    @property
    def port(self) -> int:
        return self._port

    @property
    def model_sha256(self) -> str:
        if self._model_sha256 is None:
            raise CalleeRuntimeError("service is not loaded")
        return self._model_sha256

    def load(self) -> None:
        """Import the callee SavedModel, restore variables and map calls."""
        import tensorflow as tf
        from tensorflow.core.protobuf import saved_model_pb2

        model_dir = self.config.saved_model_dir()
        model_path = model_dir / "saved_model.pb"
        if not model_path.is_file():
            raise CalleeRuntimeError(f"{model_path}: callee SavedModel not found")
        data = model_path.read_bytes()
        saved_model = saved_model_pb2.SavedModel()
        try:
            saved_model.ParseFromString(data)
        except Exception as exc:
            raise CalleeRuntimeError(
                f"{model_path}: cannot decode SavedModel ({exc})"
            ) from exc
        self._model_sha256 = hashlib.sha256(data).hexdigest()
        meta = self._select_meta(saved_model)
        signatures = {
            call.callee_signature: meta.signature_def.get(call.callee_signature)
            for call in self.calls.values()
        }
        missing = sorted(
            call.callee_signature
            for call in self.calls.values()
            if signatures[call.callee_signature] is None
        )
        if missing:
            raise CalleeRuntimeError(
                f"{model_dir}: missing callee signatures {missing}"
            )
        self._check_signatures(signatures)
        tags = list(meta.meta_info_def.tags)
        graph = tf.Graph()
        with graph.as_default():
            session = tf.compat.v1.Session(graph=graph)
            tf.compat.v1.saved_model.loader.load(session, tags, str(model_dir))
        for call in self.calls.values():
            signature = signatures[call.callee_signature]
            feeds = tuple(
                canonical_tensor(signature.inputs[item.name].name)
                for item in call.inputs
            )
            fetches = tuple(
                canonical_tensor(signature.outputs[item.name].name)
                for item in call.outputs
            )
            self._feeds[call.id] = feeds
            self._fetches[call.id] = fetches
            for tensor in feeds + fetches:
                try:
                    graph.get_tensor_by_name(tensor)
                except KeyError as exc:
                    raise CalleeRuntimeError(
                        f"{tensor!r} is absent from the loaded callee graph"
                    ) from exc
        self._graph = graph
        self._session = session
        logger.info(
            "callee %s loaded: model=%s calls=%s",
            self.config.target,
            self._model_sha256,
            ",".join(sorted(self.calls)),
        )

    def _select_meta(self, saved_model: Any) -> Any:
        signatures = {call.callee_signature for call in self.calls.values()}
        matches = [
            meta
            for meta in saved_model.meta_graphs
            if signatures <= set(meta.signature_def)
        ]
        if len(matches) != 1:
            raise CalleeRuntimeError(
                "cannot identify one MetaGraph containing every planned "
                f"signature; matched {len(matches)}"
            )
        return matches[0]

    def _check_signatures(self, signatures: dict[str, Any]) -> None:
        for call in self.calls.values():
            signature = signatures[call.callee_signature]
            expected_inputs = {item.name: item for item in call.inputs}
            expected_outputs = {item.name: item for item in call.outputs}
            if set(signature.inputs) != set(expected_inputs):
                raise CalleeRuntimeError(
                    f"{call.callee_signature}: signature inputs "
                    f"{sorted(signature.inputs)} differ from the plan"
                )
            if set(signature.outputs) != set(expected_outputs):
                raise CalleeRuntimeError(
                    f"{call.callee_signature}: signature outputs "
                    f"{sorted(signature.outputs)} differ from the plan"
                )
            for name, item in expected_inputs.items():
                tensor = canonical_tensor(signature.inputs[name].name)
                if tensor != canonical_tensor(item.callee_tensor):
                    raise CalleeRuntimeError(
                        f"{call.callee_signature}: input {name!r} binds "
                        f"{tensor!r}, plan requires {item.callee_tensor!r}"
                    )
            for name, item in expected_outputs.items():
                tensor = canonical_tensor(signature.outputs[name].name)
                if tensor != canonical_tensor(item.callee_tensor):
                    raise CalleeRuntimeError(
                        f"{call.callee_signature}: output {name!r} binds "
                        f"{tensor!r}, plan requires {item.callee_tensor!r}"
                    )

    def GetCapabilities(self, request: Any, context: Any) -> Any:
        if request.protocol_version != PROTOCOL_VERSION:
            context.abort(
                grpc.StatusCode.FAILED_PRECONDITION,
                f"protocol_version {request.protocol_version} != {PROTOCOL_VERSION}",
            )
        if request.communication_plan_sha256 not in ("", self._plan_sha256):
            context.abort(
                grpc.StatusCode.FAILED_PRECONDITION,
                "communication plan hash mismatch",
            )
        if self._session is None:
            context.abort(
                grpc.StatusCode.FAILED_PRECONDITION,
                "callee model is not loaded",
            )
        dtypes = sorted(
            {
                item.dtype
                for call in self.calls.values()
                for item in (*call.inputs, *call.outputs)
            }
        )
        return pb.GetCapabilitiesResponse(
            protocol_version=PROTOCOL_VERSION,
            communication_plan_sha256=self._plan_sha256,
            model_sha256=self._model_sha256 or "",
            call_ids=sorted(self.calls),
            dtypes=dtypes,
            supports_unknown_shape=True,
            supports_cancel=False,
            max_message_bytes=(
                self.config.callee.max_message_bytes
                if self.config.callee is not None
                else 0
            ),
            real_remote=True,
        )

    def Invoke(self, request: Any, context: Any) -> Any:
        if request.protocol_version != PROTOCOL_VERSION:
            context.abort(
                grpc.StatusCode.FAILED_PRECONDITION,
                f"protocol_version {request.protocol_version} != {PROTOCOL_VERSION}",
            )
        if request.communication_plan_sha256 != self._plan_sha256:
            context.abort(
                grpc.StatusCode.FAILED_PRECONDITION,
                "communication plan hash mismatch",
            )
        call = self.calls.get(request.call_id)
        if call is None:
            context.abort(
                grpc.StatusCode.FAILED_PRECONDITION,
                f"call id {request.call_id!r} is not registered",
            )
        if not request.request_id:
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                "request_id is required",
            )
        if not self._inflight.acquire(blocking=False):
            context.abort(
                grpc.StatusCode.RESOURCE_EXHAUSTED,
                "max_inflight_requests is exhausted",
            )
        try:
            return self._invoke(call, request, context)
        finally:
            self._inflight.release()

    def _invoke(
        self, call: RemoteCallSpec, request: Any, context: Any
    ) -> Any:
        import tensorflow as tf

        remaining = context.time_remaining()
        if remaining is not None and remaining <= 0:
            context.abort(
                grpc.StatusCode.DEADLINE_EXCEEDED,
                f"{call.id}: deadline exceeded before execution",
            )
        try:
            arrays = self._validate_inputs(call, request)
            options = None
            if remaining is not None:
                options = tf.compat.v1.RunOptions(
                    timeout_in_ms=max(1, int(remaining * 1000))
                )
            values = self._session.run(
                self._fetches[call.id],
                feed_dict={
                    tensor: value
                    for tensor, value in zip(self._feeds[call.id], arrays)
                },
                options=options,
            )
            outputs = []
            for item, value in zip(call.outputs, values):
                proto = to_proto(value)
                check_proto(proto, item.dtype, item.shape, item.name)
                outputs.append(pb.OutputTensor(name=item.name, tensor=proto))
        except WireMessageTooLarge as exc:
            context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, f"{call.id}: {exc}")
        except WireError as exc:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"{call.id}: {exc}")
        except tf.errors.DeadlineExceededError:
            context.abort(
                grpc.StatusCode.DEADLINE_EXCEEDED,
                f"{call.id}: Session.run exceeded the deadline",
            )
        except tf.errors.OpError as exc:
            logger.exception(
                "callee %s call %s request %s failed in TensorFlow",
                self.config.target,
                call.id,
                request.request_id,
            )
            context.abort(
                grpc.StatusCode.INTERNAL,
                f"{call.id}: TensorFlow execution failed: {exc}",
            )
        logger.debug(
            "callee %s call %s request %s completed",
            self.config.target,
            call.id,
            request.request_id,
        )
        return pb.InvokeResponse(
            protocol_version=PROTOCOL_VERSION,
            communication_plan_sha256=self._plan_sha256,
            call_id=call.id,
            request_id=request.request_id,
            outputs=outputs,
        )

    def _validate_inputs(
        self, call: RemoteCallSpec, request: Any
    ) -> list[Any]:
        if len(request.inputs) != len(call.inputs):
            raise WireError(
                f"expected {len(call.inputs)} input(s), got "
                f"{len(request.inputs)}"
            )
        limit = (
            self.config.callee.max_message_bytes
            if self.config.callee is not None
            else None
        )
        total = 0
        arrays = []
        for expected, actual in zip(call.inputs, request.inputs):
            if actual.name != expected.name:
                raise WireError(
                    f"input name {actual.name!r} differs from contract "
                    f"{expected.name!r}"
                )
            total += proto_size(actual.tensor)
            if limit is not None and total > limit:
                raise WireMessageTooLarge(
                    f"input payload exceeds max_message_bytes={limit}"
                )
            check_proto(actual.tensor, expected.dtype, expected.shape, expected.name)
            arrays.append(from_proto(actual.tensor))
        return arrays

    def start(self) -> int:
        """Start the gRPC server; returns the bound port."""
        if self._session is None:
            raise CalleeRuntimeError("load() must run before start()")
        callee = self.config.callee
        if callee is None:
            raise CalleeRuntimeError("deployment config has no callee section")
        self._executor = futures.ThreadPoolExecutor(
            max_workers=callee.max_workers,
            thread_name_prefix="annc-remote",
        )
        options = [
            ("grpc.max_receive_message_length", callee.max_message_bytes),
            ("grpc.max_send_message_length", callee.max_message_bytes),
        ]
        server = grpc.server(self._executor, options=options)
        add_remote_execution_servicer_to_server(self, server)
        self._port = server.add_insecure_port(callee.listen_address)
        if self._port == 0:
            raise CalleeRuntimeError(
                f"cannot bind {callee.listen_address!r}"
            )
        server.start()
        self._server = server
        logger.info(
            "callee %s listening on %s (port %d)",
            self.config.target,
            callee.listen_address,
            self._port,
        )
        return self._port

    def serve(self) -> None:
        self.load()
        self.start()
        self.serve_after_start()

    def serve_after_start(self) -> None:
        if self._server is None:
            raise CalleeRuntimeError("gRPC server did not start")
        self._server.wait_for_termination()

    def stop(self, grace: float = 0.0) -> None:
        if self._server is not None:
            self._server.stop(grace)
            self._server = None
        if self._session is not None:
            self._session.close()
            self._session = None
        if self._executor is not None:
            self._executor.shutdown(wait=False)
            self._executor = None


def new_request_id() -> str:
    return uuid.uuid4().hex
