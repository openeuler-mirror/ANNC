#!/usr/bin/env python3
"""Report overall and per-module line coverage for annc_partition.

The tool uses only the standard library. It traces the current process and,
unless --no-subprocess is given, injects a small sitecustomize hook into child
Python processes so CLI end-to-end tests are measured too.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import sys
import tempfile
import unittest
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = ROOT / "src" / "annc_partition"
DEFAULT_TESTS = ROOT / "tests"

_CHILD_HOOK = '''\
"""Coverage hook injected into subprocesses via sitecustomize."""
import atexit
import os
import sys
import time

_source = os.environ.get("ANNC_COVERAGE_SOURCE")
_out_dir = os.environ.get("ANNC_COVERAGE_DIR")
if _source and _out_dir:
    _source = os.path.realpath(_source)
    _executed = set()

    def _tracer(frame, event, arg):
        filename = frame.f_code.co_filename
        if event == "call":
            return _tracer if filename.startswith(_source + os.sep) else None
        if event == "line" and filename.startswith(_source + os.sep):
            _executed.add((filename, frame.f_lineno))
        return _tracer

    sys.settrace(_tracer)

    def _write():
        if not _executed:
            return
        path = os.path.join(
            _out_dir, "child-%d-%d.txt" % (os.getpid(), time.time_ns())
        )
        try:
            with open(path, "w", encoding="utf-8") as handle:
                for filename, lineno in sorted(_executed):
                    handle.write("%s\\t%d\\n" % (filename, lineno))
        except OSError:
            pass

    atexit.register(_write)
'''


@dataclass
class ModuleCoverage:
    """One source file's line coverage."""

    name: str
    total: int
    covered: int
    missing: list[int]

    @property
    def percent(self) -> float:
        return 100.0 if self.total == 0 else self.covered * 100.0 / self.total

    def to_json_dict(self) -> dict[str, object]:
        return {
            "covered": self.covered,
            "total": self.total,
            "percent": round(self.percent, 2),
            "missing": self.missing,
        }


@dataclass
class ChildTracing:
    """Environment overrides installed for child-process tracing."""

    directory: Path
    previous_pythonpath: str | None

    def restore(self) -> None:
        if self.previous_pythonpath is None:
            os.environ.pop("PYTHONPATH", None)
        else:
            os.environ["PYTHONPATH"] = self.previous_pythonpath
        os.environ.pop("ANNC_COVERAGE_SOURCE", None)
        os.environ.pop("ANNC_COVERAGE_DIR", None)


def _is_docstring(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    )


def _excluded_lines(tree: ast.AST, source: str) -> set[int]:
    excluded: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(
            node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            body = getattr(node, "body", ())
            if body and _is_docstring(body[0]):
                excluded.add(body[0].lineno)
        if (
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Name)
            and node.test.id == "TYPE_CHECKING"
        ):
            for child in ast.walk(node):
                if isinstance(child, ast.stmt):
                    excluded.add(child.lineno)
    for lineno, text in enumerate(source.splitlines(), start=1):
        if "# pragma: no cover" in text:
            excluded.add(lineno)
    return excluded


def executable_lines(path: Path) -> set[int]:
    """Approximate executable statement lines using the AST."""
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    excluded = _excluded_lines(tree, source)
    lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.stmt):
            lines.add(node.lineno)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for decorator in node.decorator_list:
                lines.add(decorator.lineno)
    return lines - excluded


def _make_tracer(source_root: str, executed: set[tuple[str, int]]):
    prefix = source_root + os.sep

    def tracer(frame, event, arg):
        filename = frame.f_code.co_filename
        if event == "call":
            return tracer if filename.startswith(prefix) else None
        if event == "line" and filename.startswith(prefix):
            executed.add((filename, frame.f_lineno))
        return tracer

    return tracer


def _enable_child_tracing(source_root: Path, directory: Path) -> ChildTracing:
    site_dir = directory / "site"
    site_dir.mkdir()
    (site_dir / "sitecustomize.py").write_text(_CHILD_HOOK, encoding="utf-8")
    children = directory / "children"
    children.mkdir()
    previous = os.environ.get("PYTHONPATH")
    parts = [str(site_dir)]
    if previous:
        parts.append(previous)
    os.environ["PYTHONPATH"] = os.pathsep.join(parts)
    os.environ["ANNC_COVERAGE_SOURCE"] = str(source_root)
    os.environ["ANNC_COVERAGE_DIR"] = str(children)
    return ChildTracing(children, previous)


def _read_child_data(directory: Path) -> set[tuple[str, int]]:
    executed: set[tuple[str, int]] = set()
    for path in directory.glob("*.txt"):
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line in lines:
            filename, _, lineno = line.rpartition("\t")
            if filename and lineno.isdigit():
                executed.add((filename, int(lineno)))
    return executed


def _collect_coverage(
    source: Path, executed: set[tuple[str, int]]
) -> tuple[list[ModuleCoverage], int, int]:
    by_path: dict[Path, set[int]] = {}
    for filename, lineno in executed:
        try:
            path = Path(filename).resolve()
        except OSError:
            continue
        by_path.setdefault(path, set()).add(lineno)

    modules: list[ModuleCoverage] = []
    total_lines = 0
    total_covered = 0
    for path in sorted(source.rglob("*.py")):
        if "__pycache__" in path.parts or path.name == "__main__.py":
            continue
        lines = executable_lines(path)
        if not lines:
            continue
        covered = lines & by_path.get(path.resolve(), set())
        module = ModuleCoverage(
            name=path.relative_to(source).as_posix(),
            total=len(lines),
            covered=len(covered),
            missing=sorted(lines - covered),
        )
        modules.append(module)
        total_lines += module.total
        total_covered += module.covered
    return modules, total_covered, total_lines


def _percent(covered: int, total: int) -> float:
    return 100.0 if total == 0 else covered * 100.0 / total


def _format_ranges(lines: Iterable[int], limit: int = 12) -> str:
    values = list(lines)
    if not values:
        return "-"
    ranges: list[str] = []
    start = previous = values[0]
    for value in values[1:]:
        if value == previous + 1:
            previous = value
            continue
        ranges.append(f"{start}" if start == previous else f"{start}-{previous}")
        start = previous = value
    ranges.append(f"{start}" if start == previous else f"{start}-{previous}")
    if len(ranges) > limit:
        return ", ".join(ranges[:limit]) + f", ... (+{len(ranges) - limit})"
    return ", ".join(ranges)


def _print_report(
    modules: list[ModuleCoverage],
    covered: int,
    total: int,
    result: unittest.TestResult,
) -> None:
    print()
    print(
        f"tests: {result.testsRun} run, {len(result.failures)} failures, "
        f"{len(result.errors)} errors, {len(result.skipped)} skipped"
    )
    print(
        f"coverage: {covered}/{total} executable lines = "
        f"{_percent(covered, total):.1f}%"
    )
    print()
    width = max((len(module.name) for module in modules), default=8)
    print(f"{'module':<{width}}  {'covered/total':>13}  {'percent':>7}  missing")
    for module in modules:
        print(
            f"{module.name:<{width}}  {module.covered:>6}/{module.total:<6}  "
            f"{module.percent:>6.1f}%  {_format_ranges(module.missing)}"
        )
    print(f"{'TOTAL':<{width}}  {covered:>6}/{total:<6}  "
          f"{_percent(covered, total):>6.1f}%")


def _write_json(
    path: str | Path,
    modules: list[ModuleCoverage],
    covered: int,
    total: int,
    result: unittest.TestResult,
) -> None:
    payload = {
        "tests": {
            "run": result.testsRun,
            "failures": len(result.failures),
            "errors": len(result.errors),
            "skipped": len(result.skipped),
        },
        "total": {
            "covered": covered,
            "total": total,
            "percent": round(_percent(covered, total), 2),
        },
        "modules": {module.name: module.to_json_dict() for module in modules},
    }
    target = Path(path)
    if target.parent != Path("."):
        target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="coverage_report.py",
        description=(
            "Run the annc_partition test suite and report overall and per-module "
            "line coverage. Child Python processes are traced by default so CLI "
            "end-to-end tests are included."
        ),
    )
    parser.add_argument(
        "--source",
        default=str(DEFAULT_SOURCE),
        help="source directory to measure (default: src/annc_partition)",
    )
    parser.add_argument(
        "--tests",
        default=str(DEFAULT_TESTS),
        help="test directory to discover (default: tests)",
    )
    parser.add_argument(
        "--pattern",
        default="test*.py",
        help="unittest discovery pattern (default: test*.py)",
    )
    parser.add_argument(
        "--json",
        metavar="PATH",
        help="write the report as JSON",
    )
    parser.add_argument(
        "--fail-under",
        type=float,
        metavar="PERCENT",
        help="exit non-zero when overall coverage is below PERCENT",
    )
    parser.add_argument(
        "--no-subprocess",
        action="store_true",
        help="skip child-process tracing; faster but undercounts CLI tests",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="show per-test output",
    )
    args = parser.parse_args(argv)

    source = Path(args.source).resolve()
    tests = Path(args.tests).resolve()
    if not source.is_dir():
        print(f"coverage source not found: {source}", file=sys.stderr)
        return 2
    if not tests.is_dir():
        print(f"tests directory not found: {tests}", file=sys.stderr)
        return 2

    executed: set[tuple[str, int]] = set()
    tracer = _make_tracer(str(source), executed)
    child: ChildTracing | None = None
    result: unittest.TestResult | None = None
    with tempfile.TemporaryDirectory(prefix="annc-coverage-") as temporary:
        if not args.no_subprocess:
            child = _enable_child_tracing(source, Path(temporary))
        try:
            sys.settrace(tracer)
            try:
                suite = unittest.TestLoader().discover(
                    str(tests), pattern=args.pattern,
                    top_level_dir=str(tests.parent),
                )
                runner = unittest.TextTestRunner(
                    verbosity=2 if args.verbose else 1
                )
                result = runner.run(suite)
            finally:
                sys.settrace(None)
            if child is not None:
                executed |= _read_child_data(child.directory)
        finally:
            if child is not None:
                child.restore()

    if result is None:
        print("test discovery produced no result", file=sys.stderr)
        return 2

    modules, covered, total = _collect_coverage(source, executed)
    if not modules:
        print(f"no executable source lines found under {source}", file=sys.stderr)
        return 2

    print(f"source: {source}")
    print(f"subprocess tracing: {'off' if args.no_subprocess else 'on'}")
    _print_report(modules, covered, total, result)
    if args.json:
        _write_json(args.json, modules, covered, total, result)

    exit_code = 0 if result.wasSuccessful() else 1
    if args.fail_under is not None:
        overall = _percent(covered, total)
        if overall < args.fail_under:
            print(
                f"coverage {overall:.1f}% is below --fail-under "
                f"{args.fail_under:.1f}%",
                file=sys.stderr,
            )
            exit_code = 1
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
