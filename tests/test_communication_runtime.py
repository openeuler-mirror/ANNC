"""Runtime configuration, wire conversion and callee/client edge cases."""

from __future__ import annotations

import contextlib
import io
import json
import logging
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from annc_partition.common import log
from annc_partition.common.errors import CommunicationContractError
from annc_partition.communication import (
    CommunicationInserter,
    ConnectedPlan,
)
from annc_partition.communication.runtime import (
    DeploymentConfigError,
    OperatorLibraryError,
    RemoteCallFailed,
    RemoteExecutionClient,
    RemoteExecutionService,
    deployment_config_from_payload,
    load_caller_runtime,
)
from annc_partition.communication.runtime.wire import (
    WireError,
    WireMessageTooLarge,
    check_proto,
    check_supported,
    from_proto,
    to_proto,
)
from annc_partition.output import OutputError, write_partitioned_model
from annc_partition.partition import (
    PartitionSpec,
    PartitionSpecResolver,
    PartitionUnitSpec,
    TargetSpec,
    ValidatedPlan,
)
from annc_partition.reader import SavedModelReader
from annc_partition.validate import PartitionValidator

try:
    import tensorflow  # noqa: F401

    HAS_TF = True
except ImportError:
    HAS_TF = False

if HAS_TF:
    try:
        from tests.helpers import write_inference_model
    except ImportError:
        from helpers import write_inference_model


class _Abort(Exception):
    def __init__(self, code, details):
        super().__init__(details)
        self.code = code
        self.details = details


class _Context:
    def abort(self, code, details):
        raise _Abort(code, details)

    def time_remaining(self):
        return 5.0


def _validated(model, targets):
    spec = PartitionSpec(
        graph_sha256=model.sha256,
        targets=tuple(
            TargetSpec(
                id=target_id,
                units=tuple(
                    PartitionUnitSpec(kind="scope", id=scope)
                    for scope in scopes
                ),
            )
            for target_id, scopes in targets
        ),
        host="cpu",
        unassigned="cpu",
        tags=("serve",),
    )
    resolver = PartitionSpecResolver(model)
    candidate = resolver.resolve(spec)
    report = PartitionValidator().validate(
        candidate, resolver.view, model.graph_def, model.meta_graph
    )
    if report.errors:
        raise AssertionError(report.serialize())
    return ValidatedPlan(
        candidate=candidate,
        report=report,
        graph_sha256=model.sha256,
        tags=model.tags,
    )


def _model(directory, nodes, name="model.pb"):
    return SavedModelReader().read(
        write_inference_model(directory, nodes, name=name)
    )


def _simple_connected(directory):
    nodes = [
        {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
        {"name": "cpu/prep", "op": "Identity", "inputs": ["input"],
         "attrs": {"T": 1}},
        {"name": "gpu/out", "op": "Identity", "inputs": ["cpu/prep"],
         "attrs": {"T": 1}},
    ]
    model = _model(directory, nodes, name="runtime.pb")
    validated = _validated(model, [("cpu", ()), ("gpu", ("gpu",))])
    connected = CommunicationInserter().insert(model, validated)
    return model, validated, connected


def _callee_config(base_dir):
    return deployment_config_from_payload(
        {
            "schema_version": 1,
            "target": "gpu",
            "communication_plan": "communication-plan.json",
            "transport": "grpc",
            "callee": {"listen_address": "127.0.0.1:0", "max_workers": 2},
            "max_inflight_requests": 2,
        },
        base_dir=base_dir,
    )


@unittest.skipUnless(HAS_TF, "TensorFlow is not installed")
class DeploymentConfigTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.directory = Path(self._tmp.name)

    def _payload(self):
        return {
            "schema_version": 1,
            "target": "cpu",
            "communication_plan": "plan/communication-plan.json",
            "transport": "grpc",
            "calls": {
                "call_0123456789abcdef": {
                    "endpoint": "dns:///gpu:50051",
                    "timeout_ms": 10,
                    "max_message_bytes": 100,
                }
            },
            "callee": {"listen_address": "0.0.0.0:50051"},
            "saved_model": "cpu-model",
            "max_inflight_requests": 3,
        }

    def test_paths_and_roundtrip(self):
        config = deployment_config_from_payload(
            self._payload(), base_dir=self.directory
        )
        self.assertEqual(
            config.plan_path(),
            self.directory / "plan" / "communication-plan.json",
        )
        self.assertEqual(
            config.saved_model_dir(), self.directory / "cpu-model"
        )
        self.assertIsNotNone(config.call("call_0123456789abcdef"))
        self.assertIsNone(config.call("call_missing"))
        again = deployment_config_from_payload(
            config.to_json_dict(), base_dir=self.directory
        )
        self.assertEqual(again.to_json_dict(), config.to_json_dict())

    def test_default_saved_model_directory_is_the_target(self):
        payload = self._payload()
        payload.pop("saved_model")
        config = deployment_config_from_payload(payload, base_dir=self.directory)
        self.assertEqual(
            config.saved_model_dir(),
            self.directory / "plan" / "cpu",
        )

    def test_invalid_values_are_rejected(self):
        cases = [
            ({"schema_version": 2}, "schema_version"),
            ({"target": "GPU"}, "target"),
            ({"calls": {"bad": {}}}, "call_"),
            (
                {
                    "calls": {
                        "call_x": {
                            "endpoint": "x",
                            "timeout_ms": 0,
                            "max_message_bytes": 1,
                        }
                    }
                },
                "timeout_ms",
            ),
            (
                {
                    "calls": {
                        "call_x": {
                            "endpoint": "x",
                            "timeout_ms": 1,
                            "max_message_bytes": 0,
                        }
                    }
                },
                "max_message_bytes",
            ),
            ({"max_inflight_requests": 0}, "max_inflight_requests"),
            ({"callee": {"listen_address": "x", "max_workers": 0}}, "max_workers"),
        ]
        for changes, pattern in cases:
            payload = self._payload()
            payload.update(changes)
            with self.assertRaisesRegex(DeploymentConfigError, pattern):
                deployment_config_from_payload(payload)


@unittest.skipUnless(HAS_TF, "TensorFlow is not installed")
class WireEdgeTests(unittest.TestCase):
    def test_string_tensor_roundtrip(self):
        import numpy as np

        value = np.array([b"a", b"bc"], dtype=object)
        proto = to_proto(value)
        check_proto(proto, "string", (2,), "input_0000")
        self.assertTrue(np.array_equal(from_proto(proto), value))

    def test_unknown_rank_contract_accepts_any_rank(self):
        import numpy as np

        proto = to_proto(np.ones((2, 2), dtype=np.float32))
        check_proto(proto, "float32", None, "input_0000")

    def test_unsupported_dtype_and_message_size(self):
        with self.assertRaisesRegex(WireError, "unsupported wire dtypes"):
            check_supported(["float32", "float64"])
        self.assertIsInstance(WireMessageTooLarge("x"), WireError)


@unittest.skipUnless(HAS_TF, "TensorFlow is not installed")
class ClientEdgeTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.directory = Path(self._tmp.name)
        self.model, self.validated, self.connected = _simple_connected(
            self.directory
        )
        self.call = self.connected.plan.calls[0]
        self.client = RemoteExecutionClient(
            "127.0.0.1:1", self.connected.plan.sha256()
        )
        self.addCleanup(self.client.close)

    def test_input_order_helpers(self):
        import numpy as np

        value = np.ones((2, 2), dtype=np.float32)
        self.assertEqual(
            self.client._ordered_inputs(self.call, [value]), [value]
        )
        self.assertEqual(
            self.client._ordered_inputs(self.call, {self.call.inputs[0].name: value}),
            [value],
        )
        with self.assertRaisesRegex(WireError, "missing inputs"):
            self.client._ordered_inputs(self.call, {})
        with self.assertRaisesRegex(WireError, "expected 1"):
            self.client._ordered_inputs(self.call, [])

    def test_response_identity_and_contract_checks(self):
        import numpy as np
        from annc_partition.communication.proto import annc_remote_pb2 as pb
        from annc_partition.communication.runtime.grpc_stub import PROTOCOL_VERSION

        output = self.call.outputs[0]
        response = pb.InvokeResponse(
            protocol_version=PROTOCOL_VERSION,
            communication_plan_sha256=self.connected.plan.sha256(),
            call_id=self.call.id,
            request_id="r1",
            outputs=[
                pb.OutputTensor(
                    name=output.name,
                    tensor=to_proto(np.ones((2, 2), dtype=np.float32)),
                )
            ],
        )
        self.client._check_response(self.call, response, "r1")
        with self.assertRaisesRegex(RemoteCallFailed, "identity"):
            self.client._check_response(self.call, response, "r2")
        tampered = pb.InvokeResponse()
        tampered.CopyFrom(response)
        tampered.outputs[0].name = "wrong"
        with self.assertRaisesRegex(RemoteCallFailed, "wrong"):
            self.client._check_response(self.call, tampered, "r1")


@unittest.skipUnless(HAS_TF, "TensorFlow is not installed")
class CalleeEdgeTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.directory = Path(self._tmp.name)
        self.model, self.validated, self.connected = _simple_connected(
            self.directory
        )
        self.config = _callee_config(self.directory)
        self.service = RemoteExecutionService(self.connected.plan, self.config)
        self.call = self.connected.plan.calls[0]

    def test_capabilities_abort_before_load_and_on_identity_mismatch(self):
        from annc_partition.communication.proto import annc_remote_pb2 as pb
        from annc_partition.communication.runtime.grpc_stub import PROTOCOL_VERSION

        context = _Context()
        with self.assertRaises(_Abort) as caught:
            self.service.GetCapabilities(
                pb.GetCapabilitiesRequest(
                    protocol_version=PROTOCOL_VERSION,
                    communication_plan_sha256=self.connected.plan.sha256(),
                ),
                context,
            )
        self.assertEqual(caught.exception.code.name, "FAILED_PRECONDITION")
        with self.assertRaises(_Abort) as caught:
            self.service.GetCapabilities(
                pb.GetCapabilitiesRequest(
                    protocol_version=99,
                    communication_plan_sha256=self.connected.plan.sha256(),
                ),
                context,
            )
        self.assertEqual(caught.exception.code.name, "FAILED_PRECONDITION")

    def test_invoke_aborts_unknown_call_and_bad_plan(self):
        from annc_partition.communication.proto import annc_remote_pb2 as pb
        from annc_partition.communication.runtime.grpc_stub import PROTOCOL_VERSION

        context = _Context()
        with self.assertRaises(_Abort) as caught:
            self.service.Invoke(
                pb.InvokeRequest(
                    protocol_version=PROTOCOL_VERSION,
                    communication_plan_sha256=self.connected.plan.sha256(),
                    call_id="call_unknown",
                    request_id="r1",
                ),
                context,
            )
        self.assertEqual(caught.exception.code.name, "FAILED_PRECONDITION")
        with self.assertRaises(_Abort):
            self.service.Invoke(
                pb.InvokeRequest(
                    protocol_version=PROTOCOL_VERSION,
                    communication_plan_sha256="0" * 64,
                    call_id=self.call.id,
                    request_id="r1",
                ),
                context,
            )

    def test_input_validation_rejects_count_name_dtype_and_size(self):
        import numpy as np
        from annc_partition.communication.proto import annc_remote_pb2 as pb

        value = to_proto(np.ones((2, 2), dtype=np.float32))
        wrong_count = pb.InvokeRequest(inputs=[])
        with self.assertRaisesRegex(WireError, "expected 1"):
            self.service._validate_inputs(self.call, wrong_count)
        wrong_name = pb.InvokeRequest(
            inputs=[pb.InputTensor(name="other", tensor=value)]
        )
        with self.assertRaisesRegex(WireError, "name"):
            self.service._validate_inputs(self.call, wrong_name)
        wrong_dtype = pb.InvokeRequest(
            inputs=[pb.InputTensor(name=self.call.inputs[0].name, tensor=to_proto(
                np.ones((2, 2), dtype=np.int32)
            ))]
        )
        with self.assertRaisesRegex(WireError, "dtype"):
            self.service._validate_inputs(self.call, wrong_dtype)
        payload = replace(
            self.config,
            callee=replace(self.config.callee, max_message_bytes=1),
        )
        service = RemoteExecutionService(self.connected.plan, payload)
        too_large = pb.InvokeRequest(
            inputs=[pb.InputTensor(name=self.call.inputs[0].name, tensor=value)]
        )
        with self.assertRaises(WireMessageTooLarge):
            service._validate_inputs(self.call, too_large)

    def test_signature_mismatch_is_rejected(self):
        from tensorflow.core.protobuf import saved_model_pb2

        saved_model = saved_model_pb2.SavedModel()
        saved_model.ParseFromString(
            self.connected.model("gpu").saved_model_bytes
        )
        meta = self.service._select_meta(saved_model)
        signature = meta.signature_def[self.call.callee_signature]
        signature.inputs[self.call.inputs[0].name].name = "wrong:0"
        with self.assertRaisesRegex(Exception, "binds"):
            self.service._check_signatures(
                {self.call.callee_signature: signature}
            )

    def test_select_meta_requires_every_signature(self):
        from tensorflow.core.protobuf import saved_model_pb2

        saved_model = saved_model_pb2.SavedModel()
        saved_model.ParseFromString(
            self.connected.model("gpu").saved_model_bytes
        )
        saved_model.meta_graphs[0].signature_def.clear()
        with self.assertRaisesRegex(Exception, "cannot identify"):
            self.service._select_meta(saved_model)


@unittest.skipUnless(HAS_TF, "TensorFlow is not installed")
class OperatorEdgeTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.directory = Path(self._tmp.name)
        self.model, self.validated, self.connected = _simple_connected(
            self.directory
        )

    def test_missing_library_is_rejected(self):
        config = deployment_config_from_payload(
            {
                "schema_version": 1,
                "target": "cpu",
                "communication_plan": "communication-plan.json",
                "transport": "grpc",
                "calls": {
                    self.connected.plan.calls[0].id: {
                        "endpoint": "127.0.0.1:1",
                        "timeout_ms": 1,
                        "max_message_bytes": 1,
                    }
                },
            },
            base_dir=self.directory,
        )
        with self.assertRaisesRegex(OperatorLibraryError, "not found"):
            load_caller_runtime(
                self.directory / "missing.so",
                self.connected.plan,
                config,
            )

    def test_target_must_be_the_caller(self):
        config = deployment_config_from_payload(
            {
                "schema_version": 1,
                "target": "gpu",
                "communication_plan": "communication-plan.json",
                "transport": "grpc",
                "callee": {"listen_address": "127.0.0.1:0"},
            },
            base_dir=self.directory,
        )
        dummy = self.directory / "dummy.so"
        dummy.write_bytes(b"")
        with self.assertRaisesRegex(OperatorLibraryError, "not a caller"):
            load_caller_runtime(dummy, self.connected.plan, config)


@unittest.skipUnless(HAS_TF, "TensorFlow is not installed")
class CommunicationOutputTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.directory = Path(self._tmp.name)

    def test_connected_output_writes_plan_and_manifest(self):
        model, validated, connected = _simple_connected(self.directory)
        output = write_partitioned_model(
            model, validated, self.directory / "out", connected=connected
        )
        self.assertTrue((output / "communication-plan.json").is_file())
        manifest = json.loads((output / "output-manifest.json").read_text())
        self.assertIn("communication", manifest)
        self.assertTrue(manifest["communication"]["validated"])
        self.assertEqual(
            manifest["communication"]["states"],
            {
                "partition_validated": True,
                "communication_validated": True,
                "runtime_ready": False,
                "numerically_validated": False,
            },
        )
        self.assertFalse(manifest["deployable"])
        self.assertEqual(
            set(manifest["sides"]), {"cpu", "gpu"}
        )

    def test_connected_output_rejects_unsafe_target(self):
        model, validated, connected = _simple_connected(self.directory)
        unsafe = replace(connected.models[0], target="shared")
        tampered = ConnectedPlan(
            plan=connected.plan, models=(unsafe,) + connected.models[1:]
        )
        with self.assertRaisesRegex(OutputError, "safe output"):
            write_partitioned_model(
                model, validated, self.directory / "bad", connected=tampered
            )
        self.assertFalse((self.directory / "bad").exists())


class RuntimeEntryPointTests(unittest.TestCase):
    def setUp(self):
        self.stderr = io.StringIO()
        self.addCleanup(self._reset_logging)

    @staticmethod
    def _reset_logging() -> None:
        logger = logging.getLogger(log.LOGGER_NAME)
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
        logger.setLevel(logging.NOTSET)
        logger.propagate = True

    def test_missing_deployment_config_is_reported_through_logger(self):
        from annc_partition.communication.runtime.__main__ import main

        with contextlib.redirect_stderr(self.stderr):
            code = main(["--config", "/definitely/missing-deployment.json"])
        self.assertEqual(code, 2)
        output = self.stderr.getvalue()
        self.assertIn(
            "[annc] error: communication.runtime.__main__: ", output
        )
        self.assertIn("deployment config not found", output)


if __name__ == "__main__":
    unittest.main()
