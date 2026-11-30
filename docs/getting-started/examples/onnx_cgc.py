"""Compare the two scores and inference latency of the CGC model on CPU and ANNC."""

import argparse
import ctypes
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import onnxruntime as ort
import onnxruntime.capi.onnxruntime_pybind11_state as rtpy


BATCH_SIZE = 4
SCORES = ["Sigmoid_9:0", "Sigmoid_10:0"]


def create_session(model, providers, profile_dir=None):
    options = ort.SessionOptions()
    # Use the same CPU set for both providers, including in containers.
    options.intra_op_num_threads = len(os.sched_getaffinity(0))
    if profile_dir is not None:
        options.enable_profiling = True
        options.profile_file_prefix = str(Path(profile_dir) / "cgc")
    return ort.InferenceSession(str(model), options, providers=providers)


def mean_latency_ms(session, feeds):
    for _ in range(10):
        session.run(SCORES, feeds)
    start = perf_counter()
    for _ in range(100):
        session.run(SCORES, feeds)
    return (perf_counter() - start) * 1000 / 100


def compare(model):
    runtime = Path(rtpy.__file__).with_name("libonnxruntime.so.1.26.0")
    ctypes.CDLL(str(runtime), mode=ctypes.RTLD_GLOBAL)
    rtpy.register_execution_provider_library(
        "AnncExecutionProvider", os.environ["ANNC_EP_LIBRARY"]
    )
    providers = ["AnncExecutionProvider", "CPUExecutionProvider"]

    cpu = create_session(model, ["CPUExecutionProvider"])
    rng = np.random.default_rng(2026)
    feeds = {
        item.name: rng.random((BATCH_SIZE, *item.shape[1:]), dtype=np.float32)
        for item in cpu.get_inputs()
    }
    reference = np.column_stack(cpu.run(SCORES, feeds))
    cpu_ms = mean_latency_ms(cpu, feeds)
    del cpu

    with TemporaryDirectory() as directory:
        traced = create_session(model, providers, profile_dir=directory)
        scores = np.column_stack(traced.run(SCORES, feeds))
        events = json.loads(Path(traced.end_profiling()).read_text())
        del traced
    executed = {
        event["name"]
        for event in events
        if event.get("cat") == "Node"
        and event.get("args", {}).get("provider") == "AnncExecutionProvider"
    }
    if not executed:
        raise RuntimeError("本次预测没有 ANNC 节点执行，请检查插件路径和矩阵乘融合开关。")
    if not (np.isfinite(reference).all() and np.isfinite(scores).all()):
        raise ValueError("预测结果中出现了非有限值。")
    np.testing.assert_allclose(scores, reference, rtol=1e-3, atol=1e-7)
    for name, expected, actual in zip(SCORES, reference[0], scores[0]):
        print(f"第一条样本 {name} 评分：CPU {expected:.6f}，ANNC {actual:.6f}")
    print(f"{BATCH_SIZE} 条样本的两项评分均一致，实际执行了 {len(executed)} 个 ANNC 融合节点。")

    # Measure with profiling off for both sessions.
    annc = create_session(model, providers)
    annc_ms = mean_latency_ms(annc, feeds)
    print(f"每批平均延迟：CPU {cpu_ms:.3f} ms，ANNC {annc_ms:.3f} ms")
    print(f"延迟降低比例：{1 - annc_ms / cpu_ms:+.1%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="path to model4.onnx")
    compare(parser.parse_args().model)
