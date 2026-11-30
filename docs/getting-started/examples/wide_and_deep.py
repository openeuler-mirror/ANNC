"""Compare Wide & Deep predictions and samples per second on one fixed batch."""

import argparse
import ctypes
import os
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import tensorflow as tf
from google.protobuf import text_format
from tensorflow.core.protobuf.saved_model_pb2 import SavedModel


BATCH = 96
BATCHES_PER_ROUND = 50
CONFIG = Path(__file__).resolve().parents[3] / "tensorflow_addons/session_config.pbtxt"


def create_session(use_annc):
    config = tf.compat.v1.ConfigProto()
    text_format.Parse(CONFIG.read_text(), config)
    if not use_annc:
        rewrite = config.graph_options.rewrite_options
        rewrite.optimizers.remove("ANNCOptimizer")
        rewrite.custom_optimizers.remove(
            next(opt for opt in rewrite.custom_optimizers if opt.name == "ANNCOptimizer")
        )
    return tf.compat.v1.Session(graph=tf.Graph(), config=config)


def load_prediction(session, model, meta, inputs):
    with session.graph.as_default():
        saver = tf.compat.v1.train.import_meta_graph(meta, clear_devices=True)
        # Python's MetaGraph importer drops shape annotations needed by ANNC.
        # Restore TensorFlow's inferred shapes before the first Session.run.
        for node in session.graph.as_graph_def(add_shapes=True).node:
            op = session.graph.get_operation_by_name(node.name)
            op._set_attr("_output_shapes", node.attr["_output_shapes"])
        saver.restore(session, str(model / "variables/variables"))
        for name in ("saved_model_main_op", "legacy_init_op"):
            for op in session.graph.get_collection(name):
                session.run(op)
    signature = meta.signature_def["serving_default"]
    feeds = {signature.inputs[key].name: value for key, value in inputs.items()}
    outputs = {key: info.name for key, info in signature.outputs.items()}

    def predict(**kwargs):
        return session.run(outputs, feed_dict=feeds, **kwargs)

    return predict


def trace_prediction(predict):
    options = tf.compat.v1.RunOptions(
        trace_level=tf.compat.v1.RunOptions.FULL_TRACE, output_partition_graphs=True
    )
    metadata = tf.compat.v1.RunMetadata()
    values = predict(options=options, run_metadata=metadata)
    executed = {n.node_name for d in metadata.step_stats.dev_stats for n in d.node_stats}
    fused = {
        n.name for g in metadata.partition_graphs for n in g.node if n.op == "ANNCFused"
    }
    return values, fused & executed


def measure_round(predict):
    start = perf_counter()
    for _ in range(BATCHES_PER_ROUND):
        predict()
    return perf_counter() - start


def compare(model):
    saved = SavedModel()
    saved.ParseFromString((model / "saved_model.pb").read_bytes())
    (meta,) = [m for m in saved.meta_graphs if "serve" in m.meta_info_def.tags]
    rng = np.random.RandomState(2026)
    inputs = {
        "C%d" % i: rng.randint(1, 10000, BATCH).astype(str) for i in range(1, 27)
    }
    inputs.update({"I%d" % i: rng.rand(BATCH).astype(np.float32) for i in range(1, 14)})
    tf.compat.v1.disable_eager_execution()
    lib = Path(tf.sysconfig.get_lib()) / "python/_pywrap_tensorflow_internal.so"
    ctypes.CDLL(str(lib), mode=ctypes.RTLD_GLOBAL)
    tf.load_op_library(os.environ["ANNC_FUSED_OP_PATH"])
    tf.load_library(str(Path(os.environ["ANNC_LIB_DIR"]) / "libannc_optimizer.so"))
    with create_session(False) as native, create_session(True) as optimized:
        baseline = load_prediction(native, model, meta, inputs)
        annc = load_prediction(optimized, model, meta, inputs)
        expected, native_fusions = trace_prediction(baseline)
        actual, annc_fusions = trace_prediction(annc)
        if native_fusions or not annc_fusions:
            raise RuntimeError("预期只有 ANNC 组执行融合算子，请检查插件和模型。")
        if expected.keys() != actual.keys():
            raise ValueError("两组返回的预测项不同。")
        for name in expected:
            left, right = expected[name], actual[name]
            if left.shape != right.shape or left.shape[0] != BATCH:
                raise ValueError("预测结果的形状与输入批次不符。")
            if not np.isfinite(left).all() or not np.isfinite(right).all():
                raise ValueError("预测结果中出现了非有限值。")
            np.testing.assert_allclose(right, left, rtol=1e-5, atol=1e-6)
            print("第一条样本的预测分数：TensorFlow %.6f，ANNC %.6f" % (left.flat[0], right.flat[0]))
        print("预测结果一致：%d 条样本，ANNC 执行了 %d 个融合节点。" % (BATCH, len(annc_fusions)))
        timings = {baseline: [], annc: []}
        for _ in range(10):
            baseline()
            annc()
        for i in range(6):
            for predict in ((baseline, annc) if i % 2 == 0 else (annc, baseline)):
                timings[predict].append(measure_round(predict))
        samples_per_round = BATCH * BATCHES_PER_ROUND
        native_rate = samples_per_round / median(timings[baseline])
        annc_rate = samples_per_round / median(timings[annc])
        print(f"每秒处理样本数：原生 TensorFlow {native_rate:,.0f} 条，ANNC {annc_rate:,.0f} 条")
        print(f"吞吐量变化：{annc_rate / native_rate - 1:+.1%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="directory containing saved_model.pb")
    model_path = parser.parse_args().model.resolve()
    with TemporaryDirectory(prefix="annc-wide-deep-") as work:
        os.environ["ANNC_WORK_DIR"] = work
        os.environ["ANNC_FUSED_PROFILE"] = "0"
        compare(model_path)
