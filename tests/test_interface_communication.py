"""Communication and output audits for explicit model interfaces."""

from __future__ import annotations
from tests.partition_fixtures import fixture_hardware


import hashlib
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from annc_partition.communication import (
    CommunicationInserter,
    CommunicationValidator,
)
from annc_partition.partition import (
    ExplicitInterfaceSpec,
    ExplicitTensorSpec,
    GraphPartitioner,
)
from annc_partition.reader import SavedModelReader
from annc_partition.reader.interface import ModelInterfaceSpec

NODES = [
    {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
    {"name": "cpu/prep", "op": "Identity", "inputs": ["input"], "attrs": {"T": 1}},
    {"name": "gpu/mm", "op": "Identity", "inputs": ["cpu/prep"], "attrs": {"T": 1}},
    {
        "name": "gpu/out",
        "op": "Identity",
        "inputs": ["gpu/mm"],
        "attrs": {"T": 1, "_output_shapes": [[2, 3]]},
    },
]


def _write_model(directory, nodes, **kwargs):
    try:
        from tests.helpers import write_model
    except ImportError:  # discovered as top-level modules under coverage
        from helpers import write_model

    return write_model(directory, nodes, **kwargs)


def _interface():
    return ExplicitInterfaceSpec(
        inputs=(ExplicitTensorSpec("x", "input:0", "float32", None),),
        outputs=(ExplicitTensorSpec("y", "gpu/out:0", "float32", (2, 3)),),
    )


def _payload(path):
    return {
        "schema_version": 6,
        "model": {
            "graph_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            "tags": ["serve"],
            "interface": _interface().to_json_dict(),
        },
        "partition": {
            "targets": [
                {"id": "cpu", "machine_id": "cpu", "devices": [{"device_id": "cpu", "units": [
                        {"kind": "node", "id": "input"},
                        {"kind": "scope", "id": "cpu"},
                    ]}]},
                {"id": "gpu", "machine_id": "gpu", "devices": [{"device_id": "gpu", "units": [{"kind": "scope", "id": "gpu"}]}]},
            ],
            "host": "cpu",

        },
    }


class ExplicitCommunicationTests(unittest.TestCase):
    def setUp(self):
        self._directory = tempfile.TemporaryDirectory()
        self.addCleanup(self._directory.cleanup)
        self.path = _write_model(self._directory.name, NODES)
        self.model = SavedModelReader().read(self.path)
        self.spec_path = Path(self._directory.name) / "spec.json"
        self.spec_path.write_text(json.dumps(_payload(self.path)))
        self.validated = GraphPartitioner(hardware=fixture_hardware()).design(
            self.model, config_path=str(self.spec_path), prune_dead=True
        )

    def test_plan_carries_resolved_interface(self):
        self.assertIsNotNone(self.validated.resolved_interface)
        self.assertEqual(self.validated.resolved_interface.source, "explicit")

    def test_communication_uses_explicit_source(self):
        connected = CommunicationInserter().insert(self.model, self.validated)
        self.assertEqual(connected.plan.interface.source, "explicit")
        self.assertEqual(
            connected.model("cpu").signature_names, ("serving_default",)
        )
        self.assertEqual(
            connected.model("gpu").signature_names,
            (connected.plan.calls[0].callee_signature,),
        )
        self.assertFalse(connected.report.errors)

    def test_validator_detects_tampered_interface(self):
        connected = CommunicationInserter().insert(self.model, self.validated)
        tampered_interface = ModelInterfaceSpec(
            signature_name=connected.plan.interface.signature_name,
            inputs=connected.plan.interface.inputs,
            outputs=tuple(
                replace(item, dtype="float64")
                for item in connected.plan.interface.outputs
            ),
            source="explicit",
        )
        tampered = replace(
            connected,
            plan=replace(connected.plan, interface=tampered_interface),
        )
        report = CommunicationValidator().validate(
            self.model, self.validated, tampered
        )
        self.assertIn(
            "communication_interface_mismatch",
            {entry.code for entry in report.errors},
        )

    def test_validator_detects_missing_resolved_interface(self):
        connected = CommunicationInserter().insert(self.model, self.validated)
        unbound = replace(self.validated, resolved_interface=None)
        report = CommunicationValidator().validate(
            self.model, unbound, connected
        )
        self.assertIn(
            "communication_interface_mismatch",
            {entry.code for entry in report.errors},
        )

    def test_validator_reports_illegal_plan_tensor_without_raising(self):
        connected = CommunicationInserter().insert(self.model, self.validated)
        for tensor in ("gpu/out:1", "missing:0"):
            outputs = (
                replace(connected.plan.interface.outputs[0], tensor=tensor),
            )
            tampered = replace(
                connected,
                plan=replace(
                    connected.plan,
                    interface=replace(connected.plan.interface, outputs=outputs),
                ),
            )
            report = CommunicationValidator().validate(
                self.model, self.validated, tampered
            )
            self.assertIn(
                "communication_interface_mismatch",
                {entry.code for entry in report.errors},
            )

    def test_validator_detects_tampered_resolved_interface(self):
        connected = CommunicationInserter().insert(self.model, self.validated)
        bad_resolved = replace(
            self.validated.resolved_interface,
            outputs=(
                replace(
                    self.validated.resolved_interface.outputs[0], name="other"
                ),
            ),
        )
        report = CommunicationValidator().validate(
            self.model,
            replace(self.validated, resolved_interface=bad_resolved),
            connected,
        )
        self.assertIn(
            "communication_interface_mismatch",
            {entry.code for entry in report.errors},
        )

    def test_non_zero_public_output_port_reaches_communication(self):
        nodes = [
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
            {
                "name": "cpu/prep",
                "op": "Identity",
                "inputs": ["input"],
                "attrs": {"T": 1},
            },
            {
                "name": "gpu/topk",
                "op": "TopKV2",
                "inputs": ["cpu/prep", "gpu/k"],
                "attrs": {"T": 1},
            },
            {
                "name": "gpu/k",
                "op": "Const",
                "attrs": {"dtype": 3, "value": {"dtype": 3, "ints": [1]}},
            },
        ]
        path = _write_model(
            self._directory.name, nodes, name="topk.pb"
        )
        model = SavedModelReader().read(path)
        payload = {
            "schema_version": 6,
            "model": {
                "graph_sha256": hashlib.sha256(
                    Path(path).read_bytes()
                ).hexdigest(),
                "tags": ["serve"],
                "interface": {
                    "inputs": [
                        {
                            "name": "x",
                            "tensor": "input:0",
                            "dtype": "float32",
                            "shape": None,
                        }
                    ],
                    "outputs": [
                        {
                            "name": "y",
                            "tensor": "gpu/topk:1",
                            "dtype": "int32",
                            "shape": None,
                        }
                    ],
                },
            },
            "partition": {
                "targets": [
                    {"id": "cpu", "machine_id": "cpu", "devices": [{"device_id": "cpu", "units": [
                            {"kind": "node", "id": "input"},
                            {"kind": "scope", "id": "cpu"},
                        ]}]},
                    {"id": "gpu", "machine_id": "gpu", "devices": [{"device_id": "gpu", "units": [{"kind": "scope", "id": "gpu"}]}]},
                ],
                "host": "cpu",

            },
        }
        spec_path = Path(self._directory.name) / "topk-spec.json"
        spec_path.write_text(json.dumps(payload))
        validated = GraphPartitioner(hardware=fixture_hardware()).design(
            model, config_path=str(spec_path), prune_dead=True
        )
        connected = CommunicationInserter().insert(model, validated)
        self.assertFalse(connected.report.errors)
        self.assertEqual(connected.plan.interface.outputs[0].tensor, "gpu/topk:1")
        self.assertEqual(connected.plan.interface.outputs[0].dtype, "int32")
        self.assertEqual(
            connected.model("cpu").signature_names, ("serving_default",)
        )


if __name__ == "__main__":
    unittest.main()
