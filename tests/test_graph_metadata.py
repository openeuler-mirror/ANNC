"""Shared graph-metadata filtering policies for both export paths."""

from __future__ import annotations

import unittest

from annc_partition.common.graph_metadata import (
    control_flow_refs,
    filter_collections,
    reference_present,
    tensor_node,
    tensor_port,
)

try:
    from tensorflow.core.protobuf import control_flow_pb2, meta_graph_pb2

    HAS_TF = True
except ImportError:
    HAS_TF = False


class TensorReferenceTests(unittest.TestCase):
    def test_nodes_ports_and_placeholder_references(self):
        self.assertEqual(tensor_node("^scope/producer:3"), "scope/producer")
        self.assertEqual(tensor_node("plain"), "plain")
        self.assertEqual(tensor_port("scope/producer:3"), 3)
        self.assertEqual(tensor_port("plain"), 0)
        self.assertEqual(tensor_port("2"), 0)
        self.assertEqual(tensor_port("2:0"), 0)
        self.assertEqual(tensor_port("producer:unknown"), 0)
        present = {"boundary", "original"}
        placeholders = {"boundary"}
        self.assertTrue(reference_present("boundary:0", present, placeholders))
        self.assertFalse(reference_present("boundary:1", present, placeholders))
        self.assertTrue(reference_present("original:3", present, placeholders))
        self.assertFalse(reference_present("absent:0", present, placeholders))


@unittest.skipUnless(HAS_TF, "TensorFlow is not installed")
class GraphMetadataTests(unittest.TestCase):
    def _meta(self):
        meta = meta_graph_pb2.MetaGraphDef()
        meta.graph_def.node.add(name="boundary", op="Placeholder")
        meta.graph_def.node.add(name="default", op="PlaceholderWithDefault")
        meta.graph_def.node.add(name="original", op="Identity")
        return meta

    def test_node_lists_and_contexts_keep_distinct_port_policies(self):
        source = self._meta()
        source.collection_def["tensors"].node_list.value.extend([
            "boundary:0", "boundary:1", "default:4", "original:3", "absent:0",
        ])
        source.collection_def["z_missing"].node_list.value.append("absent:0")
        source.collection_def["a_missing"].node_list.value.append("absent:1")
        source.collection_def["empty"].SetInParent()
        cond = control_flow_pb2.CondContextDef(pred_name="boundary:1")
        loop = control_flow_pb2.WhileContextDef(pivot_name="default:4")
        source.collection_def["cond_context"].bytes_list.value.append(
            cond.SerializeToString(deterministic=True)
        )
        source.collection_def["while_context"].bytes_list.value.append(
            loop.SerializeToString(deterministic=True)
        )
        for strict in (False, True):
            with self.subTest(check_placeholder_ports=strict):
                meta = meta_graph_pb2.MetaGraphDef()
                meta.CopyFrom(source)
                removed = filter_collections(
                    meta, {"boundary", "default", "original"},
                    check_placeholder_ports=strict,
                )
                expected = ("a_missing", "empty", "z_missing")
                if strict:
                    expected = (
                        "a_missing", "cond_context", "empty",
                        "while_context", "z_missing",
                    )
                self.assertEqual(removed, expected)
                self.assertIsInstance(removed, tuple)
                self.assertEqual(list(meta.collection_def["tensors"].node_list.value),
                                 ["boundary:0", "original:3"] if strict else
                                 ["boundary:0", "boundary:1", "default:4", "original:3"])

    def test_bytes_and_value_collections_preserve_existing_policy(self):
        for strict in (False, True):
            with self.subTest(check_placeholder_ports=strict):
                meta = self._meta()
                meta.collection_def["variables"].bytes_list.value.append(b"absent:9")
                meta.collection_def["asset_filepaths"].node_list.value.append("absent:0")
                opaque = [b"\xff", b"plain", b"boundary:7", b"absent/path:0"]
                meta.collection_def["opaque"].bytes_list.value.extend(opaque)
                meta.collection_def["missing_bytes"].bytes_list.value.append(b"absent:0")
                meta.collection_def["integers"].int64_list.value.append(7)
                meta.collection_def["floats"].float_list.value.append(1.25)
                meta.collection_def["any"].any_list.value.add(type_url="opaque")
                removed = filter_collections(
                    meta, {"boundary", "default", "original"},
                    check_placeholder_ports=strict,
                )
                self.assertEqual(removed, ("missing_bytes",))
                self.assertEqual(list(meta.collection_def["opaque"].bytes_list.value),
                                 opaque[:-1])
                self.assertEqual(list(meta.collection_def["variables"].bytes_list.value),
                                 [b"absent:9"])
                self.assertEqual(list(meta.collection_def["asset_filepaths"].node_list.value),
                                 ["absent:0"])
                self.assertEqual(list(meta.collection_def["integers"].int64_list.value), [7])
                self.assertEqual(list(meta.collection_def["floats"].float_list.value), [1.25])
                self.assertEqual(meta.collection_def["any"].any_list.value[0].type_url,
                                 "opaque")

    def test_nested_context_references_and_parse_failures(self):
        context = control_flow_pb2.CondContextDef(
            context_name="context-label-is-not-a-reference", pred_name="original:0",
            branch=1,
        )
        context.values_def.external_values["boundary:0"] = "default:0"
        context.nested_contexts.add().while_ctxt.pivot_name = "nested:0"
        self.assertEqual(control_flow_refs(context),
                         {"original:0", "boundary:0", "default:0", "nested:0"})
        raw = context.SerializeToString(deterministic=True)
        invalid = b"\xff"
        for strict in (False, True):
            for nested_present in (False, True):
                with self.subTest(strict=strict, nested_present=nested_present):
                    meta = self._meta()
                    meta.collection_def["cond_context"].bytes_list.value.extend([raw, invalid])
                    present = {"boundary", "default", "original"}
                    if nested_present:
                        present.add("nested")
                    removed = filter_collections(
                        meta, present, check_placeholder_ports=strict,
                    )
                    self.assertEqual(removed, ())
                    self.assertEqual(
                        list(meta.collection_def["cond_context"].bytes_list.value),
                        [raw, invalid] if nested_present else [invalid],
                    )

    def test_repeated_context_names_are_references(self):
        loop = control_flow_pb2.WhileContextDef(
            context_name="loop-label-is-not-a-reference",
            loop_enter_names=["Enter:0"], loop_exit_names=["Exit:0", "Exit_1:0"],
        )
        self.assertEqual(control_flow_refs(loop), {"Enter:0", "Exit:0", "Exit_1:0"})
        raw = loop.SerializeToString(deterministic=True)
        for exits_present in (True, False):
            with self.subTest(exits_present=exits_present):
                meta = self._meta()
                meta.collection_def["while_context"].bytes_list.value.append(raw)
                present = {"Enter"} | ({"Exit", "Exit_1"} if exits_present else set())
                removed = filter_collections(meta, present)
                # A loop whose exits were pruned must not stay in the export.
                self.assertEqual(removed, () if exits_present else ("while_context",))


if __name__ == "__main__":
    unittest.main()
