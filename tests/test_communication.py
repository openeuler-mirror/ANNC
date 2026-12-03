"""Communication contracts, graph rewriting and independent validation."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from annc_partition.common.errors import (
    CommunicationCapabilityError,
    CommunicationContractError,
)
from annc_partition.communication import (
    CommunicationGraphTransformer,
    CommunicationInserter,
    CommunicationPlanner,
    CommunicationValidator,
    ConnectedPlan,
    ModelInterfaceSpec,
)
from annc_partition.communication.plan import CommunicationPlan
from annc_partition.communication.runtime import (
    DeploymentConfigError,
    RemoteExecutionClient,
    RemoteExecutionService,
    deployment_config_from_payload,
)
from annc_partition.communication.runtime.wire import (
    WireError,
    check_proto,
    from_proto,
    to_proto,
)
from annc_partition.partition import (
    GraphPartitioner,
    PartitionSpec,
    PartitionSpecResolver,
    PartitionUnitSpec,
    TargetSpec,
    ValidatedPlan,
)
from annc_partition.output import write_partitioned_model
from annc_partition.reader import SavedModelReader
from annc_partition.validate import PartitionValidator

try:
    import tensorflow  # noqa: F401

    HAS_TF = True
except ImportError:
    HAS_TF = False

if HAS_TF:
    try:
        from tests.helpers import build_model, write_inference_model, write_model
    except ImportError:  # discovered as top-level modules
        from helpers import build_model, write_inference_model, write_model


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
    return SavedModelReader().read(write_inference_model(directory, nodes, name=name))


def _node_map(saved_model_bytes):
    from tensorflow.core.protobuf import saved_model_pb2

    saved_model = saved_model_pb2.SavedModel()
    saved_model.ParseFromString(saved_model_bytes)
    meta = saved_model.meta_graphs[0]
    return {node.name: node for node in meta.graph_def.node}, meta


@unittest.skipUnless(HAS_TF, "TensorFlow is not installed")
class CommunicationPipelineTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.directory = Path(self._tmp.name)

    def _inserter(self):
        return CommunicationInserter()

    def test_custom_output_ports_use_their_consumers_input_types(self):
        nodes = [
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "custom", "op": "UnregisteredPair", "inputs": ["input"],
             "attrs": {"T": 1}},
            {"name": "gpu/select", "op": "SelectV2",
             "inputs": ["custom:1", "custom", "custom:0"], "attrs": {"T": 3}},
        ]
        model = _model(self.directory, nodes)
        plan = _validated(model, [("cpu", ()), ("gpu", ("gpu",))])
        call, = self._inserter().insert(model, plan).plan.calls
        self.assertEqual(
            {item.caller_tensor: item.dtype for item in call.inputs},
            {"custom:0": "int32", "custom:1": "bool"},
        )

    def test_custom_and_cast_outputs_share_a_typed_call(self):
        model = _model(self.directory, [
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "cast", "op": "Cast", "inputs": ["input"], "attrs": {"DstT": 3}},
            {"name": "custom", "op": "Unregistered", "inputs": ["input"]},
            {"name": "gpu/add", "op": "AddV2", "inputs": ["custom", "cast"],
             "attrs": {"T": 3}},
        ])
        plan = _validated(model, [("cpu", ()), ("gpu", ("gpu",))])
        call, = self._inserter().insert(model, plan).plan.calls
        self.assertEqual(
            {item.caller_tensor: item.dtype for item in call.inputs},
            {"cast:0": "int32", "custom:0": "int32"},
        )

    def test_variadic_consumers_resolve_flat_input_ports(self):
        from tensorflow.core.framework import graph_pb2

        from annc_partition.reader.graph import GraphView
        from annc_partition.reader.tensors import boundary_dtype, node_defs

        graph = graph_pb2.GraphDef()
        graph.node.add(name="custom", op="UnregisteredPair")
        concat = graph.node.add(name="concat", op="ConcatV2")
        concat.input.extend(["custom:0", "custom:0", "custom:1"])
        concat.attr["N"].i = 2
        concat.attr["T"].type = 1
        concat.attr["Tidx"].type = 3
        identity = graph.node.add(name="identity", op="IdentityN")
        identity.input.extend(["custom:0", "custom:1"])
        identity.attr["T"].list.type.extend([1, 3])

        view = GraphView.from_graph_def(graph)
        defs = node_defs(graph)
        source = view.nodes["custom"]
        self.assertEqual(boundary_dtype(view, defs, source, 0), "float32")
        self.assertEqual(boundary_dtype(view, defs, source, 1), "int32")
        identity.attr["T"].list.type[1] = 9
        self.assertIsNone(boundary_dtype(view, defs, source, 1))

    def test_custom_ports_can_be_typed_by_explicit_port_metadata(self):
        for producer, consumer in [
            ({"OutputTypes": [3, 10]}, {}),
            ({}, {"InputTypes": [10]}),
        ]:
            with self.subTest(producer=producer, consumer=consumer):
                model = _model(self.directory, [
                    {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
                    {"name": "pair", "op": "UnregisteredPair", "inputs": ["input"],
                     "attrs": producer},
                    {"name": "gpu/use", "op": "UnregisteredUse", "inputs": ["pair:1"],
                     "attrs": {**consumer, "OutputTypes": [1]}},
                ])
                plan = _validated(model, [("cpu", ()), ("gpu", ("gpu",))])
                call, = self._inserter().insert(model, plan).plan.calls
                self.assertEqual(
                    [(item.caller_tensor, item.dtype) for item in call.inputs],
                    [("pair:1", "bool")],
                )

    def test_custom_crossing_requires_consistent_transferable_evidence(self):
        cases = [
            ({"T": 1}, {}, {}),
            ({"OutputTypes": [1]}, {"T": 3}, {"T": 1}),
            ({}, {"T": 3}, {"T": 1}),
            ({"OutputTypes": [20]}, {"T": 20}, {"T": 20}),
        ]
        for source, remote, local in cases:
            with self.subTest(source=source, remote=remote, local=local):
                model = _model(self.directory, [
                    {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
                    {"name": "custom", "op": "Unregistered", "inputs": ["input"],
                     "attrs": source},
                    {"name": "gpu/use", "op": "Identity", "inputs": ["custom"],
                     "attrs": remote},
                    {"name": "local", "op": "Identity", "inputs": ["custom:0"],
                     "attrs": local},
                ])
                spec = PartitionSpec(
                    graph_sha256=model.sha256, host="cpu", unassigned="cpu",
                    targets=(TargetSpec(id="cpu", units=()), TargetSpec(
                        id="gpu", units=(PartitionUnitSpec(kind="scope", id="gpu"),))),
                )
                resolver = PartitionSpecResolver(model)
                report = PartitionValidator().validate(
                    resolver.resolve(spec), resolver.view, model.graph_def, model.meta_graph
                )
                self.assertIn(("custom_crossing", "custom"),
                              {(e.code, e.subject) for e in report.errors})

    def test_two_target_host_device_host_rewrite(self):
        nodes = [
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "cpu/prep", "op": "Identity", "inputs": ["input"],
             "attrs": {"T": 1}},
            {"name": "gpu/mm", "op": "MatMul",
             "inputs": ["cpu/prep", "cpu/prep"], "attrs": {"T": 1}},
            {"name": "gpu/out", "op": "Identity", "inputs": ["gpu/mm"],
             "attrs": {"T": 1}},
            {"name": "cpu/post", "op": "Identity", "inputs": ["gpu/out"],
             "attrs": {"T": 1}},
        ]
        model = _model(self.directory, nodes)
        original = Path(model.path).read_bytes()
        validated = _validated(
            model, [("cpu", ()), ("gpu", ("gpu",))]
        )
        connected = self._inserter().insert(model, validated)
        plan = connected.plan

        self.assertEqual(len(plan.calls), 1)
        call = plan.calls[0]
        self.assertEqual(call.caller, "cpu")
        self.assertEqual(call.callee, "gpu")
        self.assertEqual(call.inputs[0].caller_tensor, "cpu/prep:0")
        self.assertEqual(call.outputs[0].callee_source_tensor, "gpu/out:0")
        self.assertNotIn("endpoint", plan.serialize().decode())

        caller, caller_meta = _node_map(connected.model("cpu").saved_model_bytes)
        self.assertNotIn("gpu/mm", caller)
        self.assertNotIn("gpu/out", caller)
        self.assertEqual(caller[call.call_node].op, "AnncRemoteCall")
        self.assertEqual(
            list(caller[call.call_node].input), ["cpu/prep:0"]
        )
        self.assertEqual(
            list(caller["cpu/post"].input), [call.outputs[0].caller_tensor]
        )
        signature = caller_meta.signature_def["serving_default"]
        self.assertEqual(
            signature.outputs["y"].name,
            "cpu/post:0",
        )

        callee, callee_meta = _node_map(connected.model("gpu").saved_model_bytes)
        placeholder = call.inputs[0].callee_tensor
        self.assertEqual(callee[placeholder].op, "Placeholder")
        alias = call.outputs[0].callee_tensor
        self.assertEqual(callee[alias].op, "Identity")
        self.assertEqual(list(callee[alias].input), ["gpu/out:0"])
        self.assertIn(call.callee_signature, callee_meta.signature_def)
        self.assertTrue(connected.report.errors == ())
        self.assertEqual(Path(model.path).read_bytes(), original)

    def test_callee_public_output_binds_call_port(self):
        nodes = [
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "cpu/prep", "op": "Identity", "inputs": ["input"],
             "attrs": {"T": 1}},
            {"name": "gpu/out", "op": "Identity", "inputs": ["cpu/prep"],
             "attrs": {"T": 1}},
        ]
        model = _model(self.directory, nodes, name="callee-out.pb")
        validated = _validated(
            model, [("cpu", ()), ("gpu", ("gpu",))]
        )
        connected = self._inserter().insert(
            model,
            validated,
        )
        caller, caller_meta = _node_map(connected.model("cpu").saved_model_bytes)
        call = connected.plan.calls[0]
        self.assertEqual(
            caller_meta.signature_def["serving_default"].outputs["y"].name,
            f"{call.call_node}:0",
        )
        self.assertNotIn("gpu/out", caller)

    def test_multiple_regions_become_multiple_calls(self):
        nodes = [
            {"name": "x1", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "x2", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "cpu/a", "op": "Identity", "inputs": ["x1"],
             "attrs": {"T": 1}},
            {"name": "cpu/b", "op": "Identity", "inputs": ["x2"],
             "attrs": {"T": 1}},
            {"name": "gpu/r1", "op": "Identity", "inputs": ["cpu/a"],
             "attrs": {"T": 1}},
            {"name": "gpu/r2", "op": "Identity", "inputs": ["cpu/b"],
             "attrs": {"T": 1}},
        ]
        model = _model(self.directory, nodes, name="regions.pb")
        validated = _validated(
            model, [("cpu", ()), ("gpu", ("gpu",))]
        )
        connected = self._inserter().insert(
            model,
            validated,
        )
        self.assertEqual(len(connected.plan.calls), 2)
        self.assertEqual(len(connected.plan.regions), 2)
        callee, callee_meta = _node_map(connected.model("gpu").saved_model_bytes)
        self.assertEqual(
            sorted(callee_meta.signature_def),
            sorted(call.callee_signature for call in connected.plan.calls),
        )

    def test_nonzero_output_port_gets_an_identity_alias(self):
        nodes = [
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "cpu/prep", "op": "Identity", "inputs": ["input"],
             "attrs": {"T": 1}},
            {"name": "gpu/split", "op": "SplitV",
             "inputs": ["cpu/prep", "cpu/prep", "cpu/prep"],
             "attrs": {"T": 1, "OutputTypes": [1, 1],
                       "_output_shapes": [[2], [2]]}},
            {"name": "cpu/post", "op": "Identity", "inputs": ["gpu/split:1"],
             "attrs": {"T": 1}},
        ]
        model = _model(self.directory, nodes, name="port.pb")
        validated = _validated(
            model, [("cpu", ()), ("gpu", ("gpu",))]
        )
        connected = self._inserter().insert(
            model,
            validated,
        )
        call = connected.plan.calls[0]
        self.assertEqual(call.outputs[0].callee_source_tensor, "gpu/split:1")
        callee, _ = _node_map(connected.model("gpu").saved_model_bytes)
        alias = call.outputs[0].callee_tensor
        self.assertEqual(list(callee[alias].input), ["gpu/split:1"])
        caller, _ = _node_map(connected.model("cpu").saved_model_bytes)
        self.assertEqual(
            list(caller[call.call_node].input), ["cpu/prep:0"]
        )

    def test_one_region_supports_ordered_multiple_inputs(self):
        nodes = [
            {"name": "x1", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "x2", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "cpu/a", "op": "Identity", "inputs": ["x1"],
             "attrs": {"T": 1}},
            {"name": "cpu/b", "op": "Identity", "inputs": ["x2"],
             "attrs": {"T": 1}},
            {"name": "gpu/mm", "op": "MatMul",
             "inputs": ["cpu/a", "cpu/b"], "attrs": {"T": 1}},
            {"name": "gpu/out", "op": "Identity", "inputs": ["gpu/mm"],
             "attrs": {"T": 1}},
            {"name": "cpu/post", "op": "Identity", "inputs": ["gpu/out"],
             "attrs": {"T": 1}},
        ]
        model = _model(self.directory, nodes, name="multi-input.pb")
        validated = _validated(
            model, [("cpu", ()), ("gpu", ("gpu",))]
        )
        connected = self._inserter().insert(
            model,
            validated,
        )
        call = connected.plan.calls[0]
        self.assertEqual(
            [item.caller_tensor for item in call.inputs],
            ["cpu/a:0", "cpu/b:0"],
        )
        caller, _ = _node_map(connected.model("cpu").saved_model_bytes)
        self.assertEqual(
            list(caller[call.call_node].input),
            ["cpu/a:0", "cpu/b:0"],
        )

    def test_one_region_supports_ordered_multiple_outputs(self):
        nodes = [
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "cpu/prep", "op": "Identity", "inputs": ["input"],
             "attrs": {"T": 1}},
            {"name": "gpu/a", "op": "Identity", "inputs": ["cpu/prep"],
             "attrs": {"T": 1}},
            {"name": "gpu/b", "op": "Identity", "inputs": ["gpu/a"],
             "attrs": {"T": 1}},
            {"name": "cpu/out1", "op": "Identity", "inputs": ["gpu/a"],
             "attrs": {"T": 1}},
            {"name": "cpu/out2", "op": "Identity", "inputs": ["gpu/b"],
             "attrs": {"T": 1}},
        ]
        model = _model(self.directory, nodes, name="multi-output.pb")
        validated = _validated(
            model, [("cpu", ()), ("gpu", ("gpu",))]
        )
        connected = self._inserter().insert(
            model,
            validated,
        )
        call = connected.plan.calls[0]
        self.assertEqual(len(call.outputs), 2)
        self.assertEqual(
            [item.callee_source_tensor for item in call.outputs],
            ["gpu/a:0", "gpu/b:0"],
        )
        callee, _ = _node_map(connected.model("gpu").saved_model_bytes)
        for item in call.outputs:
            self.assertEqual(callee[item.callee_tensor].op, "Identity")

    def test_read_only_variable_reads_stay_inside_the_callee(self):
        nodes = [
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "gpu/v", "op": "VariableV2",
             "attrs": {"dtype": 1, "_class": [b"loc:@gpu/v"]}},
            {"name": "gpu/v/init", "op": "Const", "attrs": {"dtype": 1}},
            {"name": "gpu/v/Assign", "op": "Assign",
             "inputs": ["gpu/v", "gpu/v/init"],
             "attrs": {"T": 1, "_class": [b"loc:@gpu/v"]}},
            {"name": "gpu/v/read", "op": "Identity", "inputs": ["gpu/v"],
             "attrs": {"T": 1, "_class": [b"loc:@gpu/v"]}},
            {"name": "gpu/mm", "op": "MatMul",
             "inputs": ["input", "gpu/v/read"], "attrs": {"T": 1}},
            {"name": "gpu/out", "op": "Identity", "inputs": ["gpu/mm"],
             "attrs": {"T": 1}},
        ]
        model = _model(self.directory, nodes, name="variable.pb")
        validated = _validated(
            model, [("cpu", ()), ("gpu", ("gpu",))]
        )
        connected = self._inserter().insert(
            model,
            validated,
        )
        call = connected.plan.calls[0]
        self.assertEqual(len(call.inputs), 1)
        self.assertEqual(len(call.outputs), 1)
        callee, callee_meta = _node_map(
            connected.model("gpu").saved_model_bytes
        )
        self.assertIn("gpu/v/read", callee)
        signature = callee_meta.signature_def[call.callee_signature]
        self.assertEqual(set(signature.inputs), {"input_0000"})

    def test_dead_variable_update_is_pruned_before_communication(self):
        nodes = [
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "cpu/prep", "op": "Identity", "inputs": ["input"],
             "attrs": {"T": 1}},
            {"name": "gpu/v", "op": "VariableV2",
             "attrs": {"dtype": 1, "_class": [b"loc:@gpu/v"]}},
            {"name": "gpu/v/init", "op": "Const", "attrs": {"dtype": 1}},
            {"name": "gpu/v/Assign", "op": "Assign",
             "inputs": ["gpu/v", "gpu/v/init"],
             "attrs": {"T": 1, "_class": [b"loc:@gpu/v"]}},
            {"name": "gpu/v/read", "op": "Identity", "inputs": ["gpu/v"],
             "attrs": {"T": 1, "_class": [b"loc:@gpu/v"]}},
            {"name": "gpu/mm", "op": "MatMul",
             "inputs": ["cpu/prep", "gpu/v/read"], "attrs": {"T": 1}},
            {"name": "gpu/out", "op": "Identity", "inputs": ["gpu/mm"],
             "attrs": {"T": 1}},
            {"name": "gpu/mm/Assign", "op": "Assign",
             "inputs": ["gpu/v", "gpu/mm"],
             "attrs": {"T": 1, "_class": [b"loc:@gpu/v"]}},
        ]
        signature = {
            "inputs": {"x": ("input:0", 1)},
            "outputs": {"y": ("gpu/out:0", 1)},
        }
        model = SavedModelReader().read(
            write_model(
                Path(self.directory),
                nodes,
                name="dead-update.pb",
                signature=signature,
            )
        )
        config_path = Path(self.directory) / "dead-update.json"
        config_path.write_text(
            json.dumps(
                {
                    "schema_version": 5,
                    "model": {"graph_sha256": model.sha256, "tags": ["serve"]},
                    "partition": {
                        "targets": [
                            {"id": "cpu", "units": []},
                            {"id": "gpu", "units": [
                                {"kind": "scope", "id": "gpu"},
                            ]},
                        ],
                        "host": "cpu",
                        "unassigned": "cpu",
                    },
                }
            )
        )
        plan = GraphPartitioner().design(
            model, config_path=config_path, prune_dead=True
        )
        connected = self._inserter().insert(
            model,
            plan,
        )
        call = connected.plan.calls[0]
        self.assertEqual(len(call.inputs), 1)
        self.assertEqual(len(call.outputs), 1)
        self.assertIn("gpu/mm/Assign", plan.pruned_nodes)
        caller, _ = _node_map(connected.model("cpu").saved_model_bytes)
        callee, _ = _node_map(connected.model("gpu").saved_model_bytes)
        self.assertNotIn("gpu/mm/Assign", caller)
        self.assertNotIn("gpu/mm/Assign", callee)
        self.assertIn("gpu/v/read", callee)

    def test_unsupported_dtype_is_a_capability_error(self):
        nodes = [
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 2}},
            {"name": "cpu/prep", "op": "Identity", "inputs": ["input"],
             "attrs": {"T": 2}},
            {"name": "gpu/out", "op": "Identity", "inputs": ["cpu/prep"],
             "attrs": {"T": 2}},
        ]
        model = _model(self.directory, nodes, name="float64.pb")
        validated = _validated(
            model, [("cpu", ()), ("gpu", ("gpu",))]
        )
        with self.assertRaisesRegex(
            CommunicationCapabilityError, "dtype 'float64'"
        ):
            self._inserter().insert(
                model,
                validated,
                )

    def test_three_targets_are_outside_the_first_version(self):
        nodes = [
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "cpu/prep", "op": "Identity", "inputs": ["input"],
             "attrs": {"T": 1}},
            {"name": "gpu/mid", "op": "Identity", "inputs": ["cpu/prep"],
             "attrs": {"T": 1}},
            {"name": "npu/out", "op": "Identity", "inputs": ["gpu/mid"],
             "attrs": {"T": 1}},
        ]
        model = _model(self.directory, nodes, name="three.pb")
        validated = _validated(
            model,
            [("cpu", ()), ("gpu", ("gpu",)), ("npu", ("npu",))],
        )
        with self.assertRaisesRegex(
            CommunicationCapabilityError, "exactly two targets"
        ):
            CommunicationPlanner().plan(
                model,
                validated,
            )

    def test_control_boundary_is_rejected(self):
        nodes = [
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "cpu/prep", "op": "Identity", "inputs": ["input"],
             "attrs": {"T": 1}},
            {"name": "gpu/out", "op": "Identity",
             "inputs": ["cpu/prep", "^cpu/prep"], "attrs": {"T": 1}},
        ]
        model = _model(self.directory, nodes, name="control.pb")
        validated = _validated(
            model, [("cpu", ()), ("gpu", ("gpu",))]
        )
        with self.assertRaisesRegex(
            CommunicationCapabilityError, "control edge"
        ):
            CommunicationPlanner().plan(
                model,
                validated,
                )

    def test_signature_interface_is_selected_by_name(self):
        nodes = [
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "cpu/prep", "op": "Identity", "inputs": ["input"],
             "attrs": {"T": 1}},
            {"name": "gpu/out", "op": "Identity", "inputs": ["cpu/prep"],
             "attrs": {"T": 1}},
        ]
        path = write_model(self.directory, nodes, name="signed.pb")
        _add_signature(path, "serving_default", {"x": "input:0"}, {"y": "gpu/out:0"})
        model = SavedModelReader().read(path)
        validated = _validated(
            model, [("cpu", ()), ("gpu", ("gpu",))]
        )
        connected = self._inserter().insert(
            model,
            validated,
        )
        self.assertEqual(connected.plan.interface.source, "signature")
        caller, caller_meta = _node_map(connected.model("cpu").saved_model_bytes)
        self.assertEqual(
            caller_meta.signature_def["serving_default"].outputs["y"].name,
            connected.plan.calls[0].outputs[0].caller_tensor,
        )


@unittest.skipUnless(HAS_TF, "TensorFlow is not installed")
class CommunicationValidatorTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.directory = Path(self._tmp.name)
        nodes = [
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "cpu/prep", "op": "Identity", "inputs": ["input"],
             "attrs": {"T": 1}},
            {"name": "gpu/out", "op": "Identity", "inputs": ["cpu/prep"],
             "attrs": {"T": 1}},
            {"name": "cpu/post", "op": "Identity", "inputs": ["gpu/out"],
             "attrs": {"T": 1}},
        ]
        self.model = _model(self.directory, nodes, name="validate.pb")
        self.validated = _validated(
            self.model, [("cpu", ()), ("gpu", ("gpu",))]
        )
        self.connected = CommunicationInserter().insert(
            self.model,
            self.validated,
        )

    def _tampered(self, **changes):
        plan = replace(self.connected.plan, **changes)
        return ConnectedPlan(
            plan=plan, models=self.connected.models, report=None
        )

    def test_clean_plan_has_no_errors(self):
        report = CommunicationValidator().validate(
            self.model, self.validated, self.connected
        )
        self.assertEqual(report.errors, ())

    def test_graph_hash_mismatch_is_reported(self):
        tampered = self._tampered(graph_sha256="0" * 64)
        report = CommunicationValidator().validate(
            self.model, self.validated, tampered
        )
        self.assertIn(
            "communication_graph_mismatch",
            {entry.code for entry in report.errors},
        )

    def test_call_id_and_signature_names_are_recomputed(self):
        call = self.connected.plan.calls[0]
        tampered_call = replace(call, callee_signature="wrong")
        tampered = self._tampered(calls=(tampered_call,))
        report = CommunicationValidator().validate(
            self.model, self.validated, tampered
        )
        self.assertIn(
            "communication_call_id",
            {entry.code for entry in report.errors},
        )

    def test_region_tensor_mismatch_is_reported(self):
        region = self.connected.plan.regions[0]
        tampered_region = replace(region, anchor="x" * 64)
        tampered = self._tampered(regions=(tampered_region,))
        report = CommunicationValidator().validate(
            self.model, self.validated, tampered
        )
        self.assertIn(
            "communication_region_coverage",
            {entry.code for entry in report.errors},
        )


@unittest.skipUnless(HAS_TF, "TensorFlow is not installed")
class RuntimeConfigTests(unittest.TestCase):
    def _payload(self, **overrides):
        payload = {
            "schema_version": 1,
            "target": "cpu",
            "communication_plan": "communication-plan.json",
            "transport": "grpc",
            "calls": {
                "call_0123456789abcdef": {
                    "endpoint": "dns:///gpu:50051",
                    "timeout_ms": 5000,
                    "max_message_bytes": 1024,
                }
            },
            "max_inflight_requests": 4,
        }
        payload.update(overrides)
        return payload

    def test_config_keeps_endpoints_out_of_the_plan_boundary(self):
        config = deployment_config_from_payload(self._payload())
        self.assertEqual(config.target, "cpu")
        self.assertEqual(config.calls[0][0], "call_0123456789abcdef")
        self.assertEqual(config.calls[0][1].security.mode, "insecure")
        self.assertNotIn("endpoint", json.dumps({"plan": "unchanged"}))

    def test_config_rejects_unknown_fields_and_unsafe_transport(self):
        with self.assertRaisesRegex(DeploymentConfigError, "unknown"):
            deployment_config_from_payload(
                self._payload(extra=True)
            )
        with self.assertRaisesRegex(DeploymentConfigError, "transport"):
            deployment_config_from_payload(self._payload(transport="memory"))
        with self.assertRaisesRegex(DeploymentConfigError, "security"):
            payload = self._payload()
            payload["calls"]["call_0123456789abcdef"]["security"] = {
                "mode": "tls"
            }
            deployment_config_from_payload(payload)

    def test_callee_config_requires_a_listen_address(self):
        payload = self._payload()
        payload.pop("calls")
        payload["callee"] = {"max_workers": 2}
        with self.assertRaisesRegex(DeploymentConfigError, "listen_address"):
            deployment_config_from_payload(payload)


@unittest.skipUnless(HAS_TF, "TensorFlow is not installed")
class WireTests(unittest.TestCase):
    def test_tensor_proto_roundtrip_and_dynamic_shape_check(self):
        import numpy as np

        value = np.ones((2, 3), dtype=np.float32)
        proto = to_proto(value)
        check_proto(proto, "float32", (None, 3), "input_0000")
        self.assertTrue(np.array_equal(from_proto(proto), value))
        with self.assertRaisesRegex(WireError, "dimension 1"):
            check_proto(proto, "float32", (None, 4), "input_0000")
        with self.assertRaisesRegex(WireError, "dtype"):
            check_proto(proto, "int32", (None, 3), "input_0000")

    def test_proto_module_roundtrips_identity(self):
        from annc_partition.communication.proto import annc_remote_pb2 as pb

        request = pb.InvokeRequest(
            protocol_version=1,
            communication_plan_sha256="a" * 64,
            call_id="call_x",
            request_id="r1",
        )
        parsed = pb.InvokeRequest.FromString(request.SerializeToString())
        self.assertEqual(parsed, request)


@unittest.skipUnless(HAS_TF, "TensorFlow is not installed")
class CalleeContractTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.directory = Path(self._tmp.name)
        nodes = [
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "cpu/prep", "op": "Identity", "inputs": ["input"],
             "attrs": {"T": 1}},
            {"name": "gpu/out", "op": "Identity", "inputs": ["cpu/prep"],
             "attrs": {"T": 1}},
        ]
        self.model = _model(self.directory, nodes, name="callee-contract.pb")
        validated = _validated(
            self.model, [("cpu", ()), ("gpu", ("gpu",))]
        )
        self.connected = CommunicationInserter().insert(
            self.model,
            validated,
        )
        self.config = deployment_config_from_payload(
            {
                "schema_version": 1,
                "target": "gpu",
                "communication_plan": "communication-plan.json",
                "transport": "grpc",
                "callee": {"listen_address": "127.0.0.1:0", "max_workers": 2},
                "max_inflight_requests": 2,
            },
            base_dir=self.directory,
        )
        self.service = RemoteExecutionService(self.connected.plan, self.config)

    def test_service_selects_the_meta_graph_with_every_signature(self):
        from tensorflow.core.protobuf import saved_model_pb2

        saved_model = saved_model_pb2.SavedModel()
        saved_model.ParseFromString(
            self.connected.model("gpu").saved_model_bytes
        )
        meta = self.service._select_meta(saved_model)
        signatures = {
            call.callee_signature: meta.signature_def[call.callee_signature]
            for call in self.connected.plan.calls
        }
        self.service._check_signatures(signatures)

    def test_service_without_matching_calls_is_rejected(self):
        config = deployment_config_from_payload(
            {
                "schema_version": 1,
                "target": "cpu",
                "communication_plan": "communication-plan.json",
                "transport": "grpc",
                "callee": {"listen_address": "127.0.0.1:0"},
            },
            base_dir=self.directory,
        )
        with self.assertRaisesRegex(Exception, "not a callee"):
            RemoteExecutionService(self.connected.plan, config)


@unittest.skipUnless(
    HAS_TF and os.environ.get("ANNC_PARTITION_TEST_REMOTE") == "1",
    "set ANNC_PARTITION_TEST_REMOTE=1 to run the gRPC loopback test",
)
class RemoteLoopbackTests(unittest.TestCase):
    def test_python_client_and_callee_service_roundtrip(self):
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            nodes = [
                {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
                {"name": "cpu/prep", "op": "Identity", "inputs": ["input"],
                 "attrs": {"T": 1}},
                {"name": "gpu/mm", "op": "MatMul",
                 "inputs": ["cpu/prep", "cpu/prep"], "attrs": {"T": 1}},
                {"name": "gpu/out", "op": "Identity", "inputs": ["gpu/mm"],
                 "attrs": {"T": 1}},
            ]
            model = _model(directory, nodes, name="loopback.pb")
            validated = _validated(
                model, [("cpu", ()), ("gpu", ("gpu",))]
            )
            connected = CommunicationInserter().insert(
                model,
                validated,
                )
            (directory / "communication-plan.json").write_bytes(
                connected.plan.serialize()
            )
            callee_dir = directory / "gpu"
            callee_dir.mkdir()
            (callee_dir / "saved_model.pb").write_bytes(
                connected.model("gpu").saved_model_bytes
            )
            config = deployment_config_from_payload(
                {
                    "schema_version": 1,
                    "target": "gpu",
                    "communication_plan": "communication-plan.json",
                    "transport": "grpc",
                    "callee": {
                        "listen_address": "127.0.0.1:0",
                        "max_workers": 2,
                    },
                    "max_inflight_requests": 2,
                },
                base_dir=directory,
            )
            service = RemoteExecutionService(connected.plan, config)
            service.load()
            port = service.start()
            client = RemoteExecutionClient(
                f"127.0.0.1:{port}", connected.plan.sha256()
            )
            try:
                capabilities = client.get_capabilities()
                self.assertTrue(capabilities.real_remote)
                call = connected.plan.calls[0]
                value = np.ones((2, 2), dtype=np.float32)
                response = client.invoke(call, [value])
                actual = from_proto(response.outputs[0].tensor)
                self.assertTrue(np.allclose(actual, value @ value))
            finally:
                client.close()
                service.stop()


@unittest.skipUnless(
    HAS_TF and os.environ.get("ANNC_PARTITION_TEST_DLRM"),
    "set ANNC_PARTITION_TEST_DLRM to the DLRM saved_model.pb to run",
)
class DlrmCommunicationTests(unittest.TestCase):
    def test_dlrm_prunes_training_updates_and_builds_one_remote_call(self):
        model_path = Path(os.environ["ANNC_PARTITION_TEST_DLRM"])
        if model_path.is_dir():
            model_path = model_path / "saved_model.pb"
        config_path = (
            Path(__file__).resolve().parent.parent
            / "config"
            / "partition"
            / "dlrm-mlp-gpu.json"
        )
        payload = json.loads(config_path.read_text())
        model = SavedModelReader().read(str(model_path))
        if model.sha256 != payload["model"]["graph_sha256"]:
            self.skipTest(
                "ANNC_PARTITION_TEST_DLRM does not match "
                "config/partition/dlrm-mlp-gpu.json graph_sha256"
            )
        plan = GraphPartitioner().design(
            model, config_path=config_path, prune_dead=True
        )
        self.assertIsNot(plan.model, model)
        self.assertTrue(
            any("AssignMovingAvg" in name for name in plan.pruned_nodes)
        )
        self.assertFalse(
            any(
                "AssignMovingAvg" in node.name
                for node in plan.model.graph_def.node
            )
        )
        connected = CommunicationInserter().insert(
            model,
            plan,
        )
        self.assertEqual(len(connected.plan.calls), 1)
        call = connected.plan.calls[0]
        self.assertEqual(len(call.inputs), 2)
        self.assertEqual(len(call.outputs), 1)
        self.assertEqual(
            sorted(tuple(item.shape) for item in call.inputs),
            [(None, 13), (None, 416)],
        )
        self.assertEqual(call.outputs[0].shape, (None, 1))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            write_partitioned_model(
                plan.model, plan, out, connected=connected
            )
            manifest = json.loads(
                (out / "output-manifest.json").read_text()
            )
            self.assertFalse(manifest["deployable"])
            self.assertGreater(manifest["pruning"]["dead_node_count"], 0)
            self.assertTrue(
                manifest["communication"]["states"]["communication_validated"]
            )
            self.assertFalse(
                manifest["communication"]["states"]["numerically_validated"]
            )
            import tensorflow as tf

            targets = ["gpu"]
            op_library = os.environ.get("ANNC_PARTITION_OP_LIBRARY")
            if op_library:
                tf.load_op_library(op_library)
                targets.append("cpu")
            for target in targets:
                with tf.Graph().as_default() as graph:
                    with tf.compat.v1.Session(graph=graph) as session:
                        tf.compat.v1.saved_model.loader.load(
                            session, ["serve"], str(out / target)
                        )


def _add_signature(path, name, inputs, outputs):
    from tensorflow.core.framework import types_pb2
    from tensorflow.core.protobuf import saved_model_pb2

    data = Path(path).read_bytes()
    saved_model = saved_model_pb2.SavedModel()
    saved_model.ParseFromString(data)
    signature = saved_model.meta_graphs[0].signature_def[name]
    signature.method_name = "tensorflow/serving/predict"
    for key, tensor in inputs.items():
        signature.inputs[key].name = tensor
        signature.inputs[key].dtype = types_pb2.DT_FLOAT
    for key, tensor in outputs.items():
        signature.outputs[key].name = tensor
        signature.outputs[key].dtype = types_pb2.DT_FLOAT
    Path(path).write_bytes(saved_model.SerializeToString())


if __name__ == "__main__":
    unittest.main()
