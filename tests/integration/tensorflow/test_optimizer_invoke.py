"""Exercise the optimizer's real process invocation with a fake pipeline."""

import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[3]

RUNNER = r"""
import ctypes
import json
from pathlib import Path
import sys

import numpy as np
import tensorflow as tensorflow

runtime = json.loads(Path(sys.argv[1]).read_text())
if runtime["preload"]:
    sdk = Path(tensorflow.sysconfig.get_lib())
    libraries = (
        ("libtensorflow_framework.so.1", "python/_pywrap_tensorflow_internal.so")
        if tensorflow.__version__.startswith("1.")
        else ("libtensorflow_framework.so.2", "libtensorflow_cc.so.2")
    )
    for library in libraries:
        ctypes.CDLL(str(sdk / library), mode=ctypes.RTLD_GLOBAL)
tensorflow.load_library(runtime["optimizer"])

tf = tensorflow.compat.v1 if hasattr(tensorflow, "compat") else tensorflow
tf.disable_eager_execution()
with tf.Graph().as_default():
    x = tf.placeholder(tf.float32, shape=[2], name="input")
    y = tf.math.add(x, [3.0, 4.0], name="add")
    result = tf.identity(y, name="result")
    config = tf.ConfigProto()
    rewrite = config.graph_options.rewrite_options
    rewrite.min_graph_nodes = -1
    rewrite.meta_optimizer_iterations = rewrite.ONE
    rewrite.optimizers.append("ANNCOptimizer")
    rewrite.custom_optimizers.add().name = "ANNCOptimizer"
    with tf.Session(config=config) as session:
        actual = session.run(result, feed_dict={x: [1.0, 2.0]})
np.testing.assert_array_equal(actual, [4.0, 6.0])
print("INVOKE_RUNNER_OK")
"""

PIPELINE = r"""#!/bin/sh
printf '%s\n' "$@" > "$INVOKE_CAPTURE"
printf '%s' "${LD_PRELOAD-<unset>}" > "$INVOKE_PRELOAD"
printf 'INVOKE_PIPELINE_STDOUT\n'
printf 'INVOKE_PIPELINE_STDERR\n' >&2
input=
output=
while [ "$#" -gt 0 ]; do
  case "$1" in
    --input_graphdef) input=$2; shift 2 ;;
    --output_graphdef) output=$2; shift 2 ;;
    *) shift ;;
  esac
done
case "$INVOKE_MODE" in
  fail) exit 7 ;;
  timeout) exec sleep 10 ;;
esac
cp -- "$input" "$output"
"""

FAIL_DEV_NULL = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <string.h>
#include <sys/types.h>

static int reject_dev_null(const char* path) {
  if (path && strcmp(path, "/dev/null") == 0) {
    errno = ENOENT;
    return 1;
  }
  return 0;
}

static int call_open(const char* symbol, const char* path, int flags,
                     va_list args) {
  int (*real_open)(const char*, int, ...) = dlsym(RTLD_NEXT, symbol);
  int needs_mode = flags & O_CREAT;
#ifdef O_TMPFILE
  needs_mode = needs_mode || (flags & O_TMPFILE) == O_TMPFILE;
#endif
  if (needs_mode) {
    mode_t mode = va_arg(args, mode_t);
    return real_open(path, flags, mode);
  }
  return real_open(path, flags);
}

int open(const char* path, int flags, ...) {
  if (reject_dev_null(path)) return -1;
  va_list args;
  va_start(args, flags);
  int result = call_open("open", path, flags, args);
  va_end(args);
  return result;
}

int open64(const char* path, int flags, ...) {
  if (reject_dev_null(path)) return -1;
  va_list args;
  va_start(args, flags);
  int result = call_open("open64", path, flags, args);
  va_end(args);
  return result;
}
"""


def require_environment(condition, reason):
    if not condition:
        if os.environ.get("ANNC_REQUIRE_E2E") == "1":
            pytest.fail(reason)
        pytest.skip(reason)


@pytest.fixture(scope="module")
def runtime():
    build = Path(os.environ.get("ANNC_BUILD_DIR", ROOT / "build")).resolve()
    runtime_file = build / "tests/tensorflow-runtime.json"
    require_environment(runtime_file.is_file(), "Configure BUILD_TESTING with TF enabled")
    config = json.loads(runtime_file.read_text())
    for name in ("python", "optimizer", "fused_op"):
        require_environment(Path(config[name]).is_file(), f"Missing {config[name]}")
    return config


def run_invoke(runtime, tmp_path, name, mode="success", verbose=False,
               preload=None, timeout=None):
    case = tmp_path / name
    case.mkdir()
    runner = case / "runner.py"
    runner.write_text(RUNNER)
    runtime_file = case / "runtime.json"
    runtime_file.write_text(json.dumps(runtime))
    pipeline = case / "annc-tf-pipeline"
    pipeline.write_text(PIPELINE)
    pipeline.chmod(0o755)
    capture = case / "arguments.txt"
    preload_capture = case / "preload.txt"

    env = dict(
        os.environ,
        ANNC_ENABLE="1",
        ANNC_V2_REWRITE_INPROC="0",
        ANNC_PIPELINE_PATH=str(pipeline),
        ANNC_FUSED_OP_PATH=runtime["fused_op"],
        ANNC_WORK_DIR=str(case / "work"),
        ANNC_KEEP_TEMPS="1",
        INVOKE_CAPTURE=str(capture),
        INVOKE_PRELOAD=str(preload_capture),
        INVOKE_MODE=mode,
        TF_CPP_MIN_LOG_LEVEL="0",
    )
    env.pop("ANNC_VERBOSE", None)
    if verbose:
        env["ANNC_VERBOSE"] = "1"
    if timeout is not None:
        env["ANNC_TIMEOUT"] = str(timeout)
    else:
        env.pop("ANNC_TIMEOUT", None)
    if preload is not None:
        old_preload = env.get("LD_PRELOAD")
        env["LD_PRELOAD"] = str(preload) + (":" + old_preload if old_preload else "")

    result = subprocess.run(
        [runtime["python"], str(runner), str(runtime_file)],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "INVOKE_RUNNER_OK" in output
    assert capture.is_file(), "InvokePipeline was not called\n" + output
    arguments = capture.read_text().splitlines()
    for flag in ("--input_graphdef", "--output_graphdef"):
        path = Path(arguments[arguments.index(flag) + 1])
        try:
            path.unlink()
        except FileNotFoundError:
            pass
    return output, arguments, preload_capture.read_text()


@pytest.mark.parametrize("verbose", [False, True], ids=["quiet", "verbose"])
def test_invoke_arguments_and_output_redirection(runtime, tmp_path, verbose):
    output, arguments, _ = run_invoke(
        runtime, tmp_path, "verbose" if verbose else "quiet", verbose=verbose
    )
    assert ("INVOKE_PIPELINE_STDOUT" in output) is verbose
    assert ("INVOKE_PIPELINE_STDERR" in output) is verbose
    assert ("--verbose" in arguments) is verbose
    for flag in ("--input_graphdef", "--output_graphdef", "--work_dir",
                 "--keep_temps", "--output_tensor"):
        assert flag in arguments


@pytest.mark.parametrize(
    "mode, diagnostic",
    [("fail", "process exited with code: 7"), ("timeout", "timed out after 1s")],
)
def test_invoke_failures_return_original_graph(runtime, tmp_path, mode, diagnostic):
    output, _, _ = run_invoke(runtime, tmp_path, mode, mode=mode, timeout=1)
    assert diagnostic in output


def test_invoke_continues_when_dev_null_is_unavailable(runtime, tmp_path):
    require_environment(shutil.which("cc"), "A C compiler is required")
    source = tmp_path / "fail_dev_null.c"
    source.write_text(FAIL_DEV_NULL)
    wrapper = tmp_path / "fail_dev_null.so"
    subprocess.run(
        ["cc", "-shared", "-fPIC", str(source), "-ldl", "-o", str(wrapper)],
        check=True,
        capture_output=True,
        text=True,
    )
    output, _, child_preload = run_invoke(
        runtime, tmp_path, "no-dev-null", preload=wrapper
    )
    assert "Cannot open /dev/null for annc-tf-pipeline output" in output
    assert "INVOKE_PIPELINE_STDOUT" in output
    assert "INVOKE_PIPELINE_STDERR" in output
    assert child_preload == "<unset>"
