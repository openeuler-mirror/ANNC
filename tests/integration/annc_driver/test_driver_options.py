"""Argument-contract tests for the annc driver.

The driver links MLIR, so the pytest suite cannot run the binary itself.
``CompilationConfig::parseArgs`` lives in ``annc/tools/annc/DriverOptions.h``
and has no MLIR dependency, so a probe translation unit includes it and drives
the argv handling with the host compiler only.

The cases pin the failure mode this suite exists for: a value-taking option
must not silently keep its default, and the token after it must not be another
option (``annc in.mlir -o --shared`` used to write a file named ``--shared``).
"""

import os
from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[3]
HEADER = ROOT / "annc" / "tools" / "annc" / "DriverOptions.h"

PROBE = r"""
#include "annc/tools/annc/DriverOptions.h"

#include <iostream>

// The driver resolves this from ANNC_KERNEL_LIB_PATH or its install prefix;
// the probe keeps it at "." so every parse below reaches the option layer.
std::string getKernelLibPath() { return "."; }

int main(int argc, char **argv) {
    try {
        CompilationConfig config;
        config.parseArgs(argc, argv);
        std::cout << "input=" << config.inputFile
                  << " output=" << config.outputFile
                  << " shared=" << config.sharedLibrary
                  << " test=" << config.testFile
                  << " kernelLib=" << config.kernelLibPath
                  << " packedRhsC=" << config.packedRhsC << "\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
"""


def _compile(source, binary, cxx):
    command = [
        cxx, "-std=c++17", f"-I{ROOT}", os.fspath(source), "-o", os.fspath(binary)
    ]
    result = subprocess.run(command, text=True, capture_output=True)
    if result.returncode == 0:
        return result
    # GCC 8 still ships std::filesystem in a separate library.
    if "undefined reference" in result.stderr and "filesystem" in result.stderr:
        return subprocess.run(
            command + ["-lstdc++fs"], text=True, capture_output=True
        )
    return result


@pytest.fixture(scope="session")
def probe(tmp_path_factory):
    if not HEADER.is_file():
        pytest.skip(f"driver option header is missing: {HEADER}")
    cxx = os.environ.get("CXX") or shutil.which("c++")
    if not cxx:
        pytest.skip("no C++ compiler available")
    work = tmp_path_factory.mktemp("annc_driver_options")
    source = work / "probe.cpp"
    binary = work / "probe"
    source.write_text(PROBE)
    result = _compile(source, binary, cxx)
    assert result.returncode == 0, result.stdout + result.stderr
    return binary


def run(probe, *args):
    return subprocess.run(
        [os.fspath(probe), *args],
        text=True,
        capture_output=True,
        check=False,
        cwd=probe.parent,
    )


@pytest.mark.parametrize(
    "args,option",
    [
        (("in.mlir", "-o"), "-o"),
        (("in.mlir", "-t"), "-t"),
        (("in.mlir", "--test"), "--test"),
        (("in.mlir", "--kernel-lib-path"), "--kernel-lib-path"),
        (("in.mlir", "--packed-rhs-c"), "--packed-rhs-c"),
        (("in.mlir", "-o", ""), "-o"),
    ],
)
def test_value_option_without_value_fails(probe, args, option):
    result = run(probe, *args)
    assert result.returncode != 0, result.stdout
    assert f"{option} requires a value" in result.stderr


def test_value_option_does_not_swallow_following_option(probe):
    # The old parser took "--shared" as the -o value and built an executable
    # named "--shared" instead of a shared library.
    result = run(probe, "in.mlir", "-o", "--shared")
    assert result.returncode != 0, result.stdout
    assert "-o requires a value" in result.stderr


def test_unknown_short_option_is_not_an_input_file(probe):
    result = run(probe, "-x", "in.mlir")
    assert result.returncode != 0, result.stdout
    assert "unknown option: -x" in result.stderr


@pytest.mark.parametrize(
    "args,expected",
    [
        (("in.mlir",), "input=in.mlir output=in.out shared=0 test=test.c"),
        (
            ("in.mlir", "-o", "out.bin"),
            "input=in.mlir output=out.bin shared=0",
        ),
        (
            ("--shared", "in.mlir"),
            "input=in.mlir output=in.so shared=1",
        ),
        (
            ("in.mlir", "-t", "driver.c"),
            "input=in.mlir output=in.out shared=0 test=driver.c",
        ),
        (
            ("in.mlir", "--kernel-lib-path", "."),
            "input=in.mlir output=in.out shared=0 test=test.c kernelLib=.",
        ),
        (
            ("in.mlir", "--packed-rhs-c", "rhs.c"),
            "input=in.mlir output=in.out shared=0 test=test.c kernelLib=. "
            "packedRhsC=rhs.c",
        ),
    ],
)
def test_accepted_spellings_keep_their_values(probe, args, expected):
    result = run(probe, *args)
    assert result.returncode == 0, result.stderr
    assert expected in result.stdout
