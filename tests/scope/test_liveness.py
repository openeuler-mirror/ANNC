"""Inactive filtering preserves metadata and unknown graph effects."""
from annc_partition.partition.scope.liveness import analyze_live_nodes

from .support import ScopeModelTestCase, node


class ScopeLivenessTests(ScopeModelTestCase):
    def test_only_disconnected_pure_components_without_references_are_inactive(self):
        model = self.model([node("request", "Placeholder"),
                            node("result", "Identity", "request"),
                            node("metadata/value", "Const"),
                            node("side_effect", "UnknownCustom"),
                            node("dead/constant", "Const"),
                            node("dead/identity", "Identity", "dead/constant")])
        model.meta_graph.signature_def["serving_default"].outputs["result"].name = "result:0"
        model.meta_graph.collection_def["custom_nodes"].node_list.value.append("metadata/value")
        result = analyze_live_nodes(self.graph(model), model.meta_graph)
        self.assertEqual(result.live, {"request", "result", "metadata/value", "side_effect"})
        self.assertEqual(result.inactive, {"dead/constant", "dead/identity"})

    def test_unknown_fetches_without_an_active_core_preserve_everything(self):
        model = self.model([node("a/value", "Const"), node("b/value", "Const")])
        result = analyze_live_nodes(self.graph(model), model.meta_graph)
        self.assertEqual(result.live, {"a/value", "b/value"})
        self.assertFalse(result.inactive)

    def test_colocation_reference_keeps_disconnected_peer_live(self):
        model = self.model([node("request", "Placeholder"), node("result", "Identity", "request"),
                            node("peer", "Const", **{"_class": [b"loc:@result"]}),
                            node("dead", "Const")])
        model.meta_graph.signature_def["serving_default"].outputs["result"].name = "result:0"
        result = analyze_live_nodes(self.graph(model), model.meta_graph)
        self.assertIn("peer", result.live)
        self.assertEqual(result.inactive, {"dead"})

    def test_sparse_composite_saver_asset_and_payload_references_are_roots(self):
        names = ("values", "indices", "dense_shape", "component", "filename",
                 "save", "restore", "asset", "payload", "opaque", "dead")
        model = self.model([node("request", "Placeholder"), node("result", "Identity", "request"),
                            *(node(name, "Const") for name in names)])
        meta = model.meta_graph
        signature = meta.signature_def["serving_default"]
        signature.outputs["result"].name = "result:0"
        sparse = signature.inputs["sparse"].coo_sparse
        sparse.values_tensor_name = "values:0"
        sparse.indices_tensor_name = "indices:0"
        sparse.dense_shape_tensor_name = "dense_shape:0"
        signature.inputs["composite"].composite_tensor.components.add().name = "component:0"
        meta.saver_def.filename_tensor_name = "filename:0"
        meta.saver_def.save_tensor_name = "save:0"
        meta.saver_def.restore_op_name = "restore"
        meta.asset_file_def.add().tensor_info.name = "asset:0"
        meta.collection_def["custom_bytes"].bytes_list.value.append(b"serialized payload:0")
        meta.collection_def["custom_any"].any_list.value.add(value=b"serialized opaque:0")
        before = meta.SerializeToString(deterministic=True)

        result = analyze_live_nodes(self.graph(model), meta)

        self.assertEqual(result.inactive, {"dead"})
        self.assertEqual(meta.SerializeToString(deterministic=True), before)

    def test_opaque_payload_matches_complete_tensor_tokens_without_short_substrings(self):
        model = self.model([node("request", "Placeholder"),
                            node("result", "Identity", "request"),
                            node("metadata/value", "Const"), node("value", "Const"),
                            node("a", "Const"), node("b", "Const"), node("data", "Const"),
                            node("data_value", "Const")])
        meta = model.meta_graph
        meta.signature_def["serving_default"].outputs["result"].name = "result:0"
        meta.collection_def["opaque"].bytes_list.value.extend([
            b"serialized metadata/value:0; data_value; random\x00a\xff",
            b"control reference ^a",
            b"tensor reference b:0",
        ])

        result = analyze_live_nodes(self.graph(model), meta)

        self.assertIn("metadata/value", result.live)
        self.assertIn("data_value", result.live)
        self.assertIn("a", result.live)
        self.assertIn("b", result.live)
        self.assertEqual(result.inactive, {"value", "data"})

    def test_without_serving_outputs_active_input_components_remain_live(self):
        model = self.model([node("request", "Placeholder"), node("work", "Identity", "request"),
                            node("potential_feed", "Identity"), node("dead", "Const")])
        result = analyze_live_nodes(self.graph(model), model.meta_graph)
        self.assertEqual(result.live, {"request", "work", "potential_feed"})
        self.assertEqual(result.inactive, {"dead"})

    def test_collection_tensor_and_control_references_keep_metadata_nodes_live(self):
        for reference in ("metadata/value:0", "^metadata/value"):
            with self.subTest(reference=reference):
                model = self.model([node("request", "Placeholder"),
                                    node("result", "Identity", "request"),
                                    node("metadata/value", "Const"), node("dead", "Const")])
                meta = model.meta_graph
                meta.signature_def["serving_default"].outputs["result"].name = "result:0"
                meta.collection_def["custom_nodes"].node_list.value.append(reference)
                result = analyze_live_nodes(self.graph(model), meta)
                self.assertIn("metadata/value", result.live)
                self.assertEqual(result.inactive, {"dead"})
