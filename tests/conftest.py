"""Route-aware skips shared by every pytest suite here.

``ANNC_ENABLE_TF2ATIR_V2`` selects which TensorFlow route a build provides: a
V2 build routes the AArch64 GEMM pipeline and the JIT exclusively through V2
lowering, so tests of the legacy (V1) route cannot run there. Like the
FileCheck runner, which decides from the RUN lines, this module decides
without touching the tests: the tables below list what the V1 route owns, and
on a V2 build those tests are skipped instead of failing. The reverse
direction needs no table: V2 tests skip by themselves on V1 builds because
``pb2stablehlo`` and the V2 passes are not built.

A route skip is not a missing prerequisite, so ``ANNC_REQUIRE_E2E=1`` does not
turn it into a failure.
"""

import os
from fnmatch import fnmatch
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parent
V2_SWITCH = "ANNC_ENABLE_TF2ATIR_V2"

# Paths are relative to tests/: whole files (the last component may be a glob)
# and, per file, individual test names.
V1_ONLY_FILES = (
    # annc-tf2atir, --atir-op-fusion and annc-converter, or the legacy
    # AArch64 GEMM pipeline behind --annc-aarch64-gemm-pipeline.
    "e2e/kernel_context/test_tensorflow_*.py",
    "integration/tensorflow/test_tf_acceptance.py",
    "integration/jit/test_jit_prepack.py",
)
V1_ONLY_TESTS = {
    "integration/cmake/test_gemm_microkernel_availability.py": (
        "test_ordinary_codegen_without_host_packing",
        "test_jit_prepack_respects_host_sizing_capability",
        "test_sve_prepacked_leaf_reports_missing_archive",
    ),
    "integration/fusion/test_gemm_epilogue_kernel_compile.py": (
        "test_shared_pipeline_direct_and_prefix_numerics",
        "test_objects_roundtrip_deduplicate_and_link_without_sources",
    ),
}
# Tests inside V1-only files that do not touch the V1 pipeline.
V1_FILE_EXCEPTIONS = {
    "integration/tensorflow/test_tf_acceptance.py": (
        "test_aot_threadpool",
        "test_pipeline_failure_falls_back",
    )
}


def _cmake_cache(build):
    """Return the plain ``KEY=VALUE`` entries of ``<build>/CMakeCache.txt``."""
    cache_file = build / "CMakeCache.txt"
    if not cache_file.is_file():
        return {}
    cache = {}
    for line in cache_file.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith(("#", "//")) and "=" in line:
            key, value = line.split("=", 1)
            cache[key.split(":", 1)[0]] = value
    return cache


def _is_v2_build():
    # tests/e2e/tf/e2e_kp_embedding_patterns.py keeps its own copy: it runs
    # outside pytest.
    build = Path(os.environ.get("ANNC_BUILD_DIR", ROOT / "build")).resolve()
    return _cmake_cache(build).get(V2_SWITCH) == "ON"


def _path_under_tests(path):
    """Posix path relative to tests/, or None when the file lies outside it.

    Collected paths keep symlinks given on the command line, so resolve before
    comparing with the resolved tests/ directory.
    """
    try:
        return Path(path).resolve().relative_to(TESTS).as_posix()
    except ValueError:
        return None


def _is_v1_test(item):
    path = _path_under_tests(item.path)
    if path is None:
        return False
    name = getattr(item, "originalname", None) or item.name
    if name in V1_FILE_EXCEPTIONS.get(path, ()):
        return False
    if name in V1_ONLY_TESTS.get(path, ()):
        return True
    return any(fnmatch(path, pattern) for pattern in V1_ONLY_FILES)


def pytest_collection_modifyitems(config, items):
    if not _is_v2_build():
        return
    skip_v1 = pytest.mark.skip(
        reason="V1 route test; ANNC_ENABLE_TF2ATIR_V2=ON builds provide only the "
        "V2 route"
    )
    for item in items:
        if _is_v1_test(item):
            item.add_marker(skip_v1)
