"""Explicit model interface binding, pruning and communication checks."""

from __future__ import annotations


import hashlib
import tempfile
import unittest
from pathlib import Path

from annc_partition.common.errors import (
    PartitionResolveError,
    PartitionSpecError,
)
from annc_partition.partition.prune import prune_dead_nodes
from annc_partition.partition.spec import (
    ExplicitInterfaceSpec,
    ExplicitTensorSpec,
    spec_from_payload,
)
from annc_partition.reader import (
    SavedModelReader,
    interface_from_fetches,
    resolve_explicit_interface,
)
from annc_partition.reader.interface import (
    InterfaceTensor,
    ModelInterfaceSpec,
    ResolvedInterface,
    interface_mapping_sha256,
)


def _write_model(directory, nodes, **kwargs):
    try:
        from tests.helpers import write_model
    except ImportError:  # discovered as top-level modules under coverage
        from helpers import write_model

    return write_model(directory, nodes, **kwargs)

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
    {
        "name": "train/update",
        "op": "Identity",
        "inputs": ["input"],
        "attrs": {"T": 1},
    },
]


def _interface(inputs=None, outputs=None):
    return ExplicitInterfaceSpec(
        inputs=tuple(
            inputs
            or [ExplicitTensorSpec("x", "input:0", "float32", None)]
        ),
        outputs=tuple(
            outputs
            or [ExplicitTensorSpec("y", "gpu/out:0", "float32", (2, 3))]
        ),
    )


def _payload(path, interface=None, schema_version=6):
    return {
        "schema_version": schema_version,
        "model": {
            "graph_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            "tags": ["serve"],
            "interface": (interface or _interface()).to_json_dict(),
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


class ExplicitInterfaceTests(unittest.TestCase):
    def setUp(self):
        self._directory = tempfile.TemporaryDirectory()
        self.addCleanup(self._directory.cleanup)
        self.path = _write_model(self._directory.name, NODES)
        self.model = SavedModelReader().read(self.path)

    def test_binding_normalises_and_marks_declared(self):
        resolved = resolve_explicit_interface(self.model, _interface())
        self.assertIsInstance(resolved, ResolvedInterface)
        self.assertEqual(resolved.signature_name, "serving_default")
        self.assertEqual(resolved.source, "explicit")
        self.assertEqual(resolved.inputs[0].tensor, "input:0")
        self.assertEqual(resolved.inputs[0].evidence, "declared")
        self.assertEqual(resolved.outputs[0].shape, (2, 3))
        self.assertEqual(
            resolved.to_json_dict()["outputs"][0]["evidence"], "declared"
        )

    def test_binding_sorts_and_allows_output_aliases(self):
        interface = _interface(
            inputs=[ExplicitTensorSpec("x", "input", "float32", None)],
            outputs=[
                ExplicitTensorSpec("y2", "gpu/out", "float32", (2, 3)),
                ExplicitTensorSpec("y1", "gpu/out", "float32", (2, 3)),
            ],
        )
        resolved = resolve_explicit_interface(self.model, interface)
        self.assertEqual([item.name for item in resolved.inputs], ["x"])
        self.assertEqual([item.name for item in resolved.outputs], ["y1", "y2"])

    def test_binding_rejects_existing_signature(self):
        signature_path = _write_model(
            self._directory.name,
            NODES,
            name="signed.pb",
            signature={
                "name": "serving_default",
                "inputs": {"x": ("input:0", 1)},
                "outputs": {"y": ("gpu/out:0", 1)},
            },
        )
        model = SavedModelReader().read(signature_path)
        with self.assertRaisesRegex(PartitionResolveError, "SignatureDef"):
            resolve_explicit_interface(model, _interface())

    def test_binding_rejects_unknown_tensor(self):
        interface = _interface(
            inputs=[ExplicitTensorSpec("x", "missing", "float32", None)]
        )
        with self.assertRaisesRegex(PartitionResolveError, "unknown node"):
            resolve_explicit_interface(self.model, interface)

    def test_binding_rejects_control_reference(self):
        with self.assertRaises(PartitionSpecError):
            ExplicitTensorSpec("x", "^input:0", "float32", None)

    def test_binding_rejects_non_placeholder_input(self):
        interface = _interface(
            inputs=[ExplicitTensorSpec("x", "cpu/prep", "float32", None)]
        )
        with self.assertRaisesRegex(PartitionResolveError, "placeholders"):
            resolve_explicit_interface(self.model, interface)

    def test_binding_rejects_invalid_output_port(self):
        interface = _interface(
            outputs=[ExplicitTensorSpec("y", "gpu/out:1", "float32", None)]
        )
        with self.assertRaisesRegex(PartitionResolveError, "port 1"):
            resolve_explicit_interface(self.model, interface)

    def test_binding_accepts_non_zero_output_port(self):
        nodes = [
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
            {
                "name": "topk",
                "op": "TopKV2",
                "inputs": ["input", "input"],
                "attrs": {"T": 1},
            },
        ]
        path = _write_model(self._directory.name, nodes, name="topk.pb")
        model = SavedModelReader().read(path)
        interface = ExplicitInterfaceSpec(
            inputs=(ExplicitTensorSpec("x", "input:0", "float32", None),),
            outputs=(ExplicitTensorSpec("y", "topk:1", "int32", None),),
        )
        resolved = resolve_explicit_interface(model, interface)
        self.assertEqual(resolved.outputs[0].tensor, "topk:1")
        self.assertEqual(resolved.outputs[0].dtype, "int32")

    def test_binding_accepts_split_from_number_attr(self):
        nodes = [
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
            {
                "name": "split",
                "op": "Split",
                "inputs": ["input", "input"],
                "attrs": {"T": 1, "num_split": 2},
            },
        ]
        path = _write_model(self._directory.name, nodes, name="split.pb")
        model = SavedModelReader().read(path)
        interface = ExplicitInterfaceSpec(
            inputs=(ExplicitTensorSpec("x", "input:0", "float32", None),),
            outputs=(ExplicitTensorSpec("y", "split:1", "float32", None),),
        )
        resolved = resolve_explicit_interface(model, interface)
        self.assertEqual(resolved.outputs[0].tensor, "split:1")
        self.assertEqual(resolved.outputs[0].dtype, "float32")

    def test_binding_rejects_dtype_conflict_and_unknown_dtype(self):
        interface = _interface(
            outputs=[ExplicitTensorSpec("y", "gpu/out:0", "float64", (2, 3))]
        )
        with self.assertRaisesRegex(PartitionResolveError, "observes"):
            resolve_explicit_interface(self.model, interface)

        nodes = [
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "raw", "op": "Identity", "inputs": ["input"]},
        ]
        path = _write_model(self._directory.name, nodes, name="raw.pb")
        model = SavedModelReader().read(path)
        interface = ExplicitInterfaceSpec(
            inputs=(ExplicitTensorSpec("x", "input:0", "float32", None),),
            outputs=(ExplicitTensorSpec("y", "raw:0", "float32", None),),
        )
        with self.assertRaisesRegex(PartitionResolveError, "observable dtype"):
            resolve_explicit_interface(model, interface)

    def test_binding_shape_compatibility_matrix(self):
        for shape in ((2, None), (None, 3), None):
            interface = _interface(
                outputs=[
                    ExplicitTensorSpec("y", "gpu/out:0", "float32", shape)
                ]
            )
            resolved = resolve_explicit_interface(self.model, interface)
            self.assertEqual(resolved.outputs[0].shape, shape)
        for shape in ((2,), (2, 4)):
            interface = _interface(
                outputs=[
                    ExplicitTensorSpec("y", "gpu/out:0", "float32", shape)
                ]
            )
            with self.assertRaisesRegex(PartitionResolveError, "shape"):
                resolve_explicit_interface(self.model, interface)

    def test_interface_tensor_json_roundtrip_and_errors(self):
        tensor = InterfaceTensor(
            "x", "input:0", "float32", (2, None), "declared"
        )
        self.assertEqual(
            InterfaceTensor.from_json_dict(tensor.to_json_dict()), tensor
        )
        with self.assertRaisesRegex(Exception, "name"):
            InterfaceTensor.from_json_dict({"tensor": "input:0"})
        with self.assertRaisesRegex(Exception, "object"):
            InterfaceTensor.from_json_dict([])

    def test_model_interface_json_roundtrip_and_source_validation(self):
        interface = ModelInterfaceSpec(
            signature_name="serving_default",
            inputs=(InterfaceTensor("x", "input:0", "float32", None, "declared"),),
            outputs=(InterfaceTensor("y", "gpu/out:0", "float32", (2, 3), "declared"),),
            source="explicit",
        )
        payload = interface.to_json_dict()
        self.assertEqual(ModelInterfaceSpec.from_json_dict(payload), interface)
        self.assertEqual(interface.input("x").tensor, "input:0")
        self.assertIsNone(interface.input("missing"))
        self.assertEqual(interface.output("y").name, "y")
        self.assertIsNone(interface.output("missing"))
        invalid = dict(payload, source="other")
        with self.assertRaisesRegex(Exception, "source"):
            ModelInterfaceSpec.from_json_dict(invalid)
        with self.assertRaisesRegex(Exception, "lists"):
            ModelInterfaceSpec.from_json_dict(
                {"signature_name": "s", "inputs": {}, "outputs": []}
            )

    def test_fetches_validate_names_ports_and_feed_frontier(self):
        nodes = [
            {'name': 'original', 'op': 'Placeholder', 'attrs': {'dtype': 1}},
            {'name': 'optional', 'op': 'PlaceholderWithDefault', 'inputs': ['original'],
             'attrs': {'dtype': 1}},
            {'name': 'weights', 'op': 'Const', 'attrs': {'dtype': 1}},
            {'name': 'split', 'op': 'Split', 'inputs': ['weights', 'optional'],
             'attrs': {'num_split': 2, 'T': 1}},
        ]
        model = SavedModelReader().read(_write_model(self._directory.name, nodes))
        spec = interface_from_fetches(model, ('split:1',))
        self.assertEqual([t.tensor for t in spec.inputs], ['optional:0'])
        self.assertEqual(spec.outputs[0].name, 'split:1')
        for values, error in [
            (('^split',), 'control reference'),
            (('split:2',), 'requests port 2'),
            (('absent',), 'unknown node'),
            (('a=split', 'a=split:1'), 'duplicate names'),
            (('weights',), 'no reachable placeholder'),
        ]:
            with self.subTest(values=values), self.assertRaisesRegex(
                (PartitionResolveError, PartitionSpecError), error
            ):
                interface_from_fetches(model, values)

    def test_arity_fallbacks_for_missing_attributes(self):
        nodes = [
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
            {
                "name": "split",
                "op": "Split",
                "inputs": ["input", "input"],
                "attrs": {"T": 1},
            },
        ]
        path = _write_model(self._directory.name, nodes, name="split.pb")
        model = SavedModelReader().read(path)
        interface = ExplicitInterfaceSpec(
            inputs=(ExplicitTensorSpec("x", "input:0", "float32", None),),
            outputs=(ExplicitTensorSpec("y", "split:0", "float32", None),),
        )
        resolved = resolve_explicit_interface(model, interface)
        self.assertEqual(resolved.outputs[0].tensor, "split:0")

    def test_unregistered_op_without_dtype_is_rejected(self):
        nodes = [
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "custom", "op": "NotRegistered", "inputs": ["input"]},
        ]
        path = _write_model(self._directory.name, nodes, name="custom.pb")
        model = SavedModelReader().read(path)
        interface = ExplicitInterfaceSpec(
            inputs=(ExplicitTensorSpec("x", "input:0", "float32", None),),
            outputs=(ExplicitTensorSpec("y", "custom:0", "float32", None),),
        )
        with self.assertRaisesRegex(PartitionResolveError, "observable dtype"):
            resolve_explicit_interface(model, interface)

    def test_mapping_hash_ignores_source_and_evidence(self):
        first = ModelInterfaceSpec(
            signature_name="serving_default",
            inputs=(InterfaceTensor("x", "input:0", "float32", None, "declared"),),
            outputs=(InterfaceTensor("y", "gpu/out:0", "float32", (2, 3), "declared"),),
            source="explicit",
        )
        second = ModelInterfaceSpec(
            signature_name="other",
            inputs=(InterfaceTensor("x", "input:0", "float32", None, "observed"),),
            outputs=(InterfaceTensor("y", "gpu/out:0", "float32", (2, 3), "observed"),),
            source="signature",
        )
        self.assertEqual(
            interface_mapping_sha256(first), interface_mapping_sha256(second)
        )


class ExplicitPruningTests(unittest.TestCase):
    def setUp(self):
        self._directory = tempfile.TemporaryDirectory()
        self.addCleanup(self._directory.cleanup)
        self.path = _write_model(self._directory.name, NODES)
        self.model = SavedModelReader().read(self.path)
        self.spec = spec_from_payload(_payload(self.path))

    def test_explicit_roots_prune_unreachable_nodes(self):
        resolved = resolve_explicit_interface(self.model, self.spec.interface)
        pruned, dead = prune_dead_nodes(
            self.model, self.spec, resolved_interface=resolved
        )
        self.assertIn("train/update", dead)
        self.assertEqual(pruned.sha256, self.model.sha256)

    def test_no_interface_keeps_zero_signature_model_unpruned(self):
        payload = _payload(self.path)
        del payload["model"]["interface"]
        spec = spec_from_payload(payload)
        pruned, dead = prune_dead_nodes(self.model, spec)
        self.assertEqual(dead, ())
        self.assertIs(pruned, self.model)

    def test_interface_requires_resolved_object(self):
        with self.assertRaisesRegex(PartitionResolveError, "resolved explicit"):
            prune_dead_nodes(self.model, self.spec)


if __name__ == "__main__":
    unittest.main()
