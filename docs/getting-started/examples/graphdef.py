"""Compare item scores from the original GraphDef with those from the compiled graph.

Run from the directory containing this file:
    python3 graphdef.py --pipeline /path/to/annc-tf-pipeline --fused-op /path/to/libannc_fused_op.so
"""

import argparse
import ctypes
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import tensorflow as tf


OUTPUT = "item_embedding/scores:0"


def write_model(path):
    with tf.Graph().as_default() as graph, tf.name_scope("item_embedding"):
        items = tf.compat.v1.placeholder(tf.string, [None], name="items")
        weights = tf.compat.v1.placeholder(tf.float32, [7, 2], name="weights")
        # This hash-bucket lookup matches a built-in ANNC fusion rule.
        column = tf.expand_dims(items, -1)
        shape = tf.raw_ops.Shape(input=column)
        positions = tf.where(tf.not_equal(column, ""))
        ids = tf.strings.to_hash_bucket_fast(tf.gather_nd(column, positions), 7)
        unique_ids, inverse = tf.unique(ids)
        vectors = tf.raw_ops.SparseSegmentMean(
            data=tf.gather(weights, unique_ids),
            indices=inverse,
            segment_ids=tf.cast(positions[:, 0], tf.int32),
            name="embedding_lookup_sparse/mean",
        )
        rows = tf.reshape(vectors, tf.stack([shape[0], 2]))
        tf.reduce_sum(rows, axis=1, name="scores")
        path.write_bytes(graph.as_graph_def(add_shapes=True).SerializeToString())


def predict(path):
    graph_def = tf.compat.v1.GraphDef()
    graph_def.ParseFromString(path.read_bytes())
    with tf.Graph().as_default() as graph:
        tf.import_graph_def(graph_def, name="")
    feeds = {
        "item_embedding/items:0": ["a", "", "b"],
        "item_embedding/weights:0": np.arange(14, dtype=np.float32).reshape(7, 2),
    }
    trace = tf.compat.v1.RunMetadata()
    options = tf.compat.v1.RunOptions(
        trace_level=tf.compat.v1.RunOptions.FULL_TRACE, output_partition_graphs=True
    )
    with tf.compat.v1.Session(graph=graph) as session:
        scores = session.run(OUTPUT, feeds, options=options, run_metadata=trace)
    # A fused node in the graph may lie outside the path used to compute scores.
    # Only count nodes that also appear in this prediction's execution trace.
    fused = {
        node.name for part in trace.partition_graphs for node in part.node
        if node.op == "ANNCFused"
    }
    ran = {n.node_name for d in trace.step_stats.dev_stats for n in d.node_stats}
    return scores, fused & ran


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pipeline",
        default=os.environ.get("ANNC_PIPELINE_PATH"),
        help="path to annc-tf-pipeline (default: ANNC_PIPELINE_PATH)",
    )
    parser.add_argument(
        "--fused-op",
        default=os.environ.get("ANNC_FUSED_OP_PATH"),
        help="path to libannc_fused_op.so (default: ANNC_FUSED_OP_PATH)",
    )
    args = parser.parse_args()
    if not args.pipeline or not args.fused_op:
        parser.error(
            "specify --pipeline and --fused-op or set their environment variables"
        )

    work = Path(tempfile.mkdtemp(prefix="annc-graphdef-"))
    original, compiled = work / "model.pb", work / "rewritten.pb"
    write_model(original)
    baseline, _ = predict(original)
    print(f"原图 {original}，预测分数 {baseline.tolist()}", flush=True)

    subprocess.run(
        [
            args.pipeline,
            "--input_graphdef", str(original),
            "--output_tensor", OUTPUT,
            "--output_graphdef", str(compiled),
            "--work_dir", str(work),
        ],
        check=True,
    )
    # The Ascend TF 1.15 wheel needs its runtime symbols visible to the plugin.
    runtime = Path(tf.sysconfig.get_lib()) / "python/_pywrap_tensorflow_internal.so"
    ctypes.CDLL(str(runtime), mode=ctypes.RTLD_GLOBAL)
    tf.load_op_library(args.fused_op)
    scores, fused = predict(compiled)
    np.testing.assert_array_equal(scores, baseline)
    if not fused:
        raise RuntimeError("新图返回了预测分数，但执行记录中没有 ANNC 融合节点。")
    print(f"新图 {compiled}，预测分数 {scores.tolist()}")
    print(f"预测结果一致，ANNC 实际执行了 {len(fused)} 个融合节点。")


if __name__ == "__main__":
    main()
