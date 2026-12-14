"""Request interfaces and tensor-port-specific entry traversal."""
from tensorflow.core.protobuf import meta_graph_pb2

from annc_partition.common.errors import PartitionSpecError
from annc_partition.partition.scope.request import entry_prefix, request_inputs
from annc_partition.reader.interface import resolve_explicit_interface
from annc_partition.spec.interface import ExplicitInterfaceSpec, ExplicitTensorSpec

from .support import ScopeModelTestCase, node


class RequestTests(ScopeModelTestCase):
    def test_identity_n_preserves_request_ports_and_first_processing_frontier(self):
        view = self.graph(self.model([
            node("x", "Placeholder"), node("z", "Placeholder"),
            node("alias", "IdentityN", "x", "z"),
            node("first", "Decode", "alias:0"), node("unrelated", "Decode", "alias:1"),
            node("stop", "StopGradient", "x"), node("second", "Decode", "stop"),
            node("control", "Decode", "^x"), node("later", "Decode", "first")]))
        prefix, frontier = entry_prefix(view, ("x:0",), set())
        self.assertEqual(frontier, {"first", "second"})
        self.assertEqual(prefix, {"x", "alias", "stop", "first", "second"})

    def test_serving_default_selects_public_inputs_among_signatures(self):
        view = self.graph(self.model([node("x", "Placeholder"), node("z", "Placeholder")]))
        meta = meta_graph_pb2.MetaGraphDef()
        for key, tensor in (("serving_default", "x"), ("alternate", "z:0")):
            signature = meta.signature_def[key]
            signature.method_name = "tensorflow/serving/predict"
            signature.inputs["x"].name = tensor
        self.assertEqual(request_inputs(view, set(), meta), ("x:0",))

    def test_sole_signature_selects_inputs_and_multiple_named_signatures_fail(self):
        view = self.graph(self.model([node("x", "Placeholder"), node("z", "Placeholder")]))
        meta = meta_graph_pb2.MetaGraphDef()
        signature = meta.signature_def["one"]
        signature.method_name = "tensorflow/serving/predict"
        signature.inputs["x"].name = "x"
        self.assertEqual(request_inputs(view, set(), meta), ("x:0",))
        meta.signature_def["two"].CopyFrom(signature)
        with self.assertRaisesRegex(PartitionSpecError, "exactly one SignatureDef"):
            request_inputs(view, set(), meta)

    def test_signature_rejects_sparse_composite_and_nonzero_or_intermediate_ports(self):
        view = self.graph(self.model([node("x", "Placeholder"), node("y", "Identity", "x")]))
        for configure in (
            lambda info: setattr(info, "name", "x:1"),
            lambda info: setattr(info, "name", "y:0"),
            lambda info: setattr(info.coo_sparse, "values_tensor_name", "x:0"),
            lambda info: info.composite_tensor.SetInParent(),
        ):
            meta = meta_graph_pb2.MetaGraphDef()
            info = meta.signature_def["serving_default"].inputs["x"]
            configure(info)
            with self.assertRaises(PartitionSpecError):
                request_inputs(view, set(), meta)

    def test_request_inputs_reject_shared_or_non_source_placeholder(self):
        view = self.graph(self.model([
            node("x", "Placeholder"), node("y", "Placeholder", "x"), node("use", "Decode", "y")]))
        meta = meta_graph_pb2.MetaGraphDef()
        meta.signature_def["serving_default"].inputs["x"].name = "x:0"
        with self.assertRaisesRegex(PartitionSpecError, "nonshared source Placeholder"):
            request_inputs(view, {"x"}, meta)
        meta.signature_def["serving_default"].inputs["x"].name = "y:0"
        with self.assertRaisesRegex(PartitionSpecError, "source Placeholder"):
            request_inputs(view, set(), meta)

    def test_validated_explicit_declaration_selects_inputs_without_a_signature(self):
        model = self.model([node("x", "Placeholder", dtype=1), node("work", "Identity", "x")])
        declaration = ExplicitInterfaceSpec(
            (ExplicitTensorSpec("x", "x:0", "float32", None),),
            (ExplicitTensorSpec("out", "work:0", "float32", None),))
        resolve_explicit_interface(model, declaration)
        self.assertEqual(request_inputs(self.graph(model), set(), interface=declaration), ("x:0",))

    def test_missing_signature_inputs_and_ambiguous_fallback_are_rejected(self):
        view = self.graph(self.model([node("x", "Placeholder"), node("z", "Placeholder")]))
        meta = meta_graph_pb2.MetaGraphDef()
        meta.signature_def["serving_default"].method_name = "tensorflow/serving/predict"
        with self.assertRaisesRegex(PartitionSpecError, "no request inputs"):
            request_inputs(view, set(), meta)
        with self.assertRaisesRegex(PartitionSpecError, "one nonshared Placeholder"):
            request_inputs(view, set())
        self.assertEqual(request_inputs(view, {"z"}), ("x:0",))

    def test_entry_prefix_ignores_control_and_shared_branches_and_requires_data_frontier(self):
        view = self.graph(self.model([
            node("x", "Placeholder"), node("shared", "Decode", "x"),
            node("control", "Decode", "^x"), node("alias", "Identity", "x"),
            node("work", "Decode", "alias")]))
        prefix, frontier = entry_prefix(view, ("x:0",), {"shared"})
        self.assertEqual(frontier, {"work"})
        self.assertEqual(prefix, {"x", "alias", "work"})
        with self.assertRaisesRegex(PartitionSpecError, "no substantive data processing frontier"):
            entry_prefix(view, ("x:0",), {"shared", "work"})
