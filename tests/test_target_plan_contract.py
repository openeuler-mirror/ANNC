"""Serialization and consistency checks for the Target plan contract."""

import hashlib
import unittest
from dataclasses import replace

from annc_partition.common.errors import CommunicationContractError, stable_json_bytes
from annc_partition.communication.target.plan import (
    BoundaryTensor, ControlEdgeRef, TargetCall, TargetCommunicationPlan, TensorConsumerRef,
)
from annc_partition.reader.interface import InterfaceTensor, ModelInterfaceSpec


def _sample_plan() -> TargetCommunicationPlan:
    interface = ModelInterfaceSpec(
        signature_name="serving_default",
        source="signature",
        inputs=(InterfaceTensor("x", "input:0", "float32", None, "observed"),),
        outputs=(InterfaceTensor("y", "gpu/out:0", "float32", None, "observed"),),
    )
    call = TargetCall(
        id="target_0123456789abcdef",
        caller="cpu",
        callee="gpu",
        nodes=("gpu/out",),
        inputs=(
            BoundaryTensor(
                name="cpu/prep",
                tensor="cpu/prep:0",
                dtype="float32",
                shape=None,
                evidence="observed",
                consumers=(TensorConsumerRef("gpu/out", 0),),
            ),
        ),
        outputs=(
            BoundaryTensor(
                name="gpu/out",
                tensor="gpu/out:0",
                dtype="float32",
                shape=None,
                evidence="observed",
                public_names=("y",),
            ),
        ),
        control_inputs=(),
        control_outputs=(),
    )
    return TargetCommunicationPlan(
        graph_sha256="a" * 64,
        partition_spec_sha256="b" * 64,
        tags=("serve",),
        host="cpu",
        interface=interface,
        calls=(call,),
    )


class TargetCommunicationContractTests(unittest.TestCase):
    def test_plan_round_trips_deterministically(self):
        plan = _sample_plan()
        decoded = TargetCommunicationPlan.from_bytes(plan.serialize())
        self.assertEqual(decoded, plan)
        self.assertEqual(decoded.serialize(), plan.serialize())
        self.assertEqual(decoded.sha256(), plan.sha256())

    def test_decode_preserves_ports_fanout_and_control_slots(self):
        payload = _sample_plan().to_json_dict()
        call = payload["calls"][0]
        call["inputs"][0].update(
            name="cpu/split", tensor="cpu/split:1",
            consumers=[{"node": "gpu/out", "index": i} for i in (0, 1)],
        )
        call["control_inputs"] = [{"source": "cpu/flag", "target": "gpu/out", "index": 2}]
        call["outputs"][0]["consumers"] = [{"node": "cpu/out", "index": 0}]

        raw = stable_json_bytes(payload)
        plan = TargetCommunicationPlan.from_bytes(raw)
        self.assertEqual(plan.serialize(), raw)
        self.assertEqual(plan.sha256(), hashlib.sha256(raw).hexdigest())
        decoded, = plan.calls
        self.assertEqual(decoded.inputs[0].tensor, "cpu/split:1")
        self.assertEqual(decoded.inputs[0].consumers, (
            TensorConsumerRef("gpu/out", 0), TensorConsumerRef("gpu/out", 1),
        ))
        self.assertEqual(decoded.control_inputs, (ControlEdgeRef("cpu/flag", "gpu/out", 2),))
        self.assertEqual(decoded.outputs[0].consumers, (TensorConsumerRef("cpu/out", 0),))
        self.assertEqual(decoded.outputs[0].public_names, ("y",))

    def test_decode_rejects_inconsistent_public_tensor_metadata(self):
        for fields, message in (
            ({"dtype": "int32"}, "public alias dtype"),
            ({"dtype": "float32_ref"}, "unsupported dtype"),
            ({"dtype": "resource"}, "unsupported dtype"),
            ({"dtype": "variant"}, "unsupported dtype"),
        ):
            payload = _sample_plan().to_json_dict()
            payload["calls"][0]["outputs"][0].update(fields)
            with self.subTest(fields=fields), self.assertRaisesRegex(CommunicationContractError, message):
                TargetCommunicationPlan.from_json_dict(payload)
        payload = _sample_plan().to_json_dict()
        payload["interface"]["outputs"][0]["shape"] = [8, 4]
        payload["calls"][0]["outputs"][0]["shape"] = [None, 4]
        TargetCommunicationPlan.from_json_dict(payload)
        payload["calls"][0]["outputs"][0]["shape"] = [None, 3]
        with self.assertRaisesRegex(CommunicationContractError, "conflicting shape"):
            TargetCommunicationPlan.from_json_dict(payload)

    def test_rejects_foreign_fields_at_each_level(self):
        for path in ((), ("interface",), ("interface", "inputs", 0), ("calls", 0),
                     ("calls", 0, "inputs", 0), ("calls", 0, "inputs", 0, "consumers", 0)):
            payload = _sample_plan().to_json_dict()
            item = payload
            for key in path:
                item = item[key]
            item["op"] = "ExampleCall"
            with self.subTest(path=path), self.assertRaisesRegex(
                CommunicationContractError, "unexpected fields"
            ):
                TargetCommunicationPlan.from_json_dict(payload)

    def test_rejects_wrong_identity_version_or_deployment_claim(self):
        for key, value in (
            ("schema_version", 2), ("schema_version", 4),
            ("schema_version", True), ("granularity", "region"),
            ("deployable", True), ("graph_sha256", "bad"), ("host", "gpu"),
        ):
            payload = _sample_plan().to_json_dict()
            payload[key] = value
            with self.subTest(key=key), self.assertRaises(CommunicationContractError):
                TargetCommunicationPlan.from_json_dict(payload)
        for raw in (b"{", b"\xff"):
            with self.assertRaises(CommunicationContractError):
                TargetCommunicationPlan.from_bytes(raw)

    def test_rejects_missing_edges_duplicate_calls_and_wrong_tensor_metadata(self):
        payload = _sample_plan().to_json_dict()
        del payload["calls"][0]["control_inputs"]
        with self.assertRaisesRegex(CommunicationContractError, "control_inputs"):
            TargetCommunicationPlan.from_json_dict(payload)
        plan = _sample_plan()
        with self.assertRaisesRegex(CommunicationContractError, "unique ids"):
            replace(plan, calls=plan.calls * 2)
        for key, value in (
            ("tensor", "cpu/prep"), ("tensor", "^cpu/prep:0"), ("name", "wrong"),
            ("shape", [-1]), ("shape", [True]), ("evidence", "unknown"),
            ("consumers", [{"node": "gpu/out", "index": -1}]),
            ("consumers", [{"node": "cpu/other", "index": 1}]),
            ("public_names", ["missing"]),
        ):
            payload = plan.to_json_dict()
            payload["calls"][0]["inputs"][0][key] = value
            with self.subTest(key=key), self.assertRaises(CommunicationContractError):
                TargetCommunicationPlan.from_json_dict(payload)

    def test_control_edges_cannot_replace_data_slots_or_reverse_direction(self):
        call = _sample_plan().calls[0]
        for edge in (ControlEdgeRef("cpu/flag", "gpu/out", 0),
                     ControlEdgeRef("gpu/out", "cpu/flag", 1)):
            with self.assertRaises(CommunicationContractError):
                replace(call, control_inputs=(edge,))
