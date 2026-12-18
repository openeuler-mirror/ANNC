"""Command-line parsing for the annc_partition spike."""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Sequence
from typing import Any, NoReturn

from annc_partition import __version__
from annc_partition.granularity import DEFAULT_GRANULARITY, SplitGranularity
from annc_partition.partition import BUILTIN_HEURISTICS, SketchHeuristic

EPILOG = (
    "The spike validates split designs: one model, one candidate source, "
    "independent validation and communication planning. Execution and numeric "
    "validation run later, so every artifact stays deployable=false."
)


class Cli(argparse.ArgumentParser):
    """Command-line definition that yields structured, key-value options."""

    def __init__(self) -> None:
        super().__init__(
            prog="annc-partition",
            description=(
                "Reads one SavedModel protobuf and resolves a multi-target "
                "split design from a manual config or a built-in heuristic, "
                "then validates it independently."
            ),
            epilog=EPILOG,
        )
        self.add_argument(
            "-V",
            "--version",
            action="version",
            version=__version__,
            help="show program's version number and exit",
        )
        self.add_argument(
            "model",
            metavar="SAVED_MODEL",
            help="SavedModel protobuf file to split",
        )
        source = self.add_mutually_exclusive_group(required=True)
        source.add_argument(
            "-c",
            "--config",
            metavar="PATH",
            help="PartitionSpec JSON file (schema v6); --merge atomically updates its model.graph_sha256 after merging",
        )
        source.add_argument(
            "-g",
            "--heuristic",
            metavar="ID",
            choices=sorted(BUILTIN_HEURISTICS),
            help=f"built-in heuristic id: {sorted(BUILTIN_HEURISTICS)} "
            "(scope uses the supplied framework Hardware)",
        )
        self.add_argument("--fetch", action="append", metavar="[NAME=]NODE[:PORT]",
                          help="public output for a signature-less model; use --skip-finerank-filter for other branches")
        self.add_argument(
            "--skip-finerank-filter", action="store_true",
            help="disable automatic finerank outputs and branch selection; keep inference pruning enabled",
        )
        self.add_argument(
            "--hardware", metavar="PATH",
            help="framework rich v1 Hardware JSON (cpu/xpu/communication) "
            "for machine and device placement",
        )
        self.add_argument("--op-affinity", metavar="PATH", help="optional small cpu/gpu op-type policy JSON")
        self.add_argument("--merge", action="store_true", help="merge two SavedModels using a named-field boundary contract before partitioning")
        self.add_argument("--merge-model", metavar="SAVED_MODEL", help="secondary SavedModel protobuf (requires --merge)")
        self.add_argument("--merge-config", metavar="PATH", help="strict merge contract JSON (requires --merge)")
        self.add_argument("--merge-output", metavar="DIR", help="new, independent directory for merged SavedModel and audit report (requires --merge)")
        sketch = self.add_argument_group("Sketch seed selection and cost model")
        sketch.add_argument("--ops", metavar="OP[,OP...]",
                            help="restrict Sketch seeds to these comma-separated operator types")
        sketch.add_argument("--ignore-device", action="store_true", default=None,
                            help="select Sketch seeds by cost instead of GPU device annotations")
        sketch.add_argument("--threshold", type=int, metavar="NS",
                            help="select cost-based seeds when CPU time minus GPU time exceeds NS (default: 20000)")
        sketch.add_argument("--unknown-dim", type=int, metavar="N",
                            help="positive size assumed for unknown dimensions when estimating cost (default: 1)")
        sketch.add_argument("--cpu-cores", type=int, help="override the CPU count detected by Sketch")
        sketch.add_argument("--cpu-freq-mhz", type=float, help="override the CPU clock detected by Sketch (MHz)")
        sketch.add_argument("--cpu-bandwidth-gbps", type=float, help="CPU memory bandwidth in GB/s (default: 32)")
        sketch.add_argument("--gpu-preset", help="GPU model preset (default: v100)")
        sketch.add_argument("--gpu-cores", type=int, help="override GPU SM count")
        sketch.add_argument("--gpu-freq-mhz", type=float, help="override GPU clock in MHz")
        sketch.add_argument("--gpu-bandwidth-gbps", type=float, help="override GPU memory bandwidth in GB/s")
        sketch.add_argument("--gpu-arch", help="override GPU compute capability, e.g. 8.0")
        self.add_argument(
            "--custom-ops",
            metavar="PATH",
            help="custom op contracts for ops TensorFlow does not register "
            "(config/customop/customop-spec.json), one operator per file; PATH "
            "is one contract or a directory of them, default is the customop "
            "directory next to SAVED_MODEL when present",
        )
        self.add_argument("--merge-recover", action="store_true", help="migrate both checkpoints and verify parameters without importing the inference graph")
        self.add_argument("--merge-verify-load", action="store_true", help="also load the complete merged model (requires --merge-recover)")
        self.add_argument("--merge-validation", metavar="JSON", help="signature inputs and optional expected outputs (requires --merge-recover)")
        self.add_argument("--merge-op-library", action="append", default=[], metavar="PATH", help="explicit custom kernel library for recovery workers (requires --merge-recover)")
        self.add_argument(
            "--granularity",
            choices=[item.value for item in SplitGranularity],
            default=DEFAULT_GRANULARITY.value,
            help="region exports connected models (default); target rewrites "
            "both sides around one call per non-host target, as the operator "
            "description next to SAVED_MODEL says",
        )
        self.add_argument(
            "--plan-only",
            action="store_true",
            help="with --granularity target, write only the operator-independent "
            "communication plan and its audit files: no operator description "
            "is read and no model is generated",
        )
        self.add_argument(
            "--call-option",
            action="append",
            default=[],
            metavar="TARGET=INT",
            help="integer handed to one non-host target for every attribute its "
            "call operator sources from options, e.g. gpu=8 (repeatable; "
            "requires --granularity target without --plan-only)",
        )
        self.add_argument(
            "-o",
            "--output",
            metavar="DIR",
            required=True,
            help="output directory for one subdirectory per target plus "
            "partition-spec.json, validation-report.json, "
            "output-manifest.json and partition-graph.json",
        )
        self.add_argument(
            "-v",
            "--verbose",
            action="count",
            default=0,
            help="increase log detail: -v for progress, -vv for debug",
        )
        self._options: dict[str, Any] = {}

    @property
    def verbosity(self) -> int:
        """Number of -v flags from the last parse."""
        return int(self._options["verbosity"])

    @property
    def verbose(self) -> bool:
        """Whether detailed output was requested."""
        return self.verbosity > 0

    def get_model_path(self) -> str:
        """Return the SavedModel path from the last parse."""
        return self._options["model"]

    def get_config(self) -> str | None:
        """Return the PartitionSpec JSON path, or None for heuristic mode."""
        return self._options["config"]

    def get_heuristic(self) -> str | None:
        """Return the built-in heuristic id, or None for config mode."""
        return self._options["heuristic"]

    def get_hardware(self) -> str | None:
        """Rich Hardware v1 path for partition planning, if given."""
        return self._options["hardware"]

    def get_sketch_options(self) -> dict[str, bool | int | float | str]:
        return self._options["sketch_options"]

    def get_fetches(self) -> tuple[str, ...]:
        return tuple(self._options["fetches"])

    def get_skip_finerank_filter(self) -> bool:
        return self._options["skip_finerank_filter"]

    def get_op_affinity(self) -> str | None:
        """Optional operator-affinity policy path."""
        return self._options["op_affinity"]

    def get_custom_ops(self) -> str | None:
        """Optional path to the custom operator descriptions."""
        return self._options["custom_ops"]

    def get_granularity(self) -> str:
        return self._options["granularity"]

    def get_plan_only(self) -> bool:
        """Whether a target run stops at the plan instead of rewriting models."""
        return self._options["plan_only"]

    def get_call_options(self) -> dict[str, int]:
        """One caller-supplied integer per non-host target, keyed by target."""
        return dict(self._options["call_options"])

    def get_output(self) -> str | None:
        """Return the artifact output directory, or None when unset."""
        return self._options["output"]

    def get_merge_options(self) -> dict[str, Any] | None:
        """Return explicit pre-partition composition options, when enabled."""
        return self._options["merge_options"]

    def error(self, message: str) -> NoReturn:
        """Print the full help when parsing fails."""
        self.print_help(sys.stderr)
        self.exit(2, f"\n[annc] error: {message}\n")

    def parse(self, argv: Sequence[str] | None = None) -> "Cli":
        args = super().parse_args(argv)
        merge_args = (args.merge_model, args.merge_config, args.merge_output)
        if args.merge and not all(merge_args):
            self.error("--merge requires --merge-model, --merge-config and --merge-output")
        if not args.merge and any(x is not None for x in merge_args):
            self.error("--merge-model/--merge-config/--merge-output require --merge")
        sketch_options = {
            key: value for key, value in vars(args).items()
            if value is not None and key in SketchHeuristic.OPTION_NAMES
        }
        if sketch_options and args.heuristic not in {"sketch", "sketch-v2"}:
            option = next(iter(sketch_options)).replace("_", "-")
            self.error(f"--{option} requires --heuristic sketch or sketch-v2")
        if args.merge_recover and not args.merge:
            self.error("--merge-recover requires --merge")
        if (args.merge_validation or args.merge_op_library) and not args.merge_recover:
            self.error("--merge-validation/--merge-op-library require --merge-recover")
        if args.merge_verify_load and not args.merge_recover:
            self.error("--merge-verify-load requires --merge-recover")
        if args.op_affinity is not None and args.heuristic != "scope":
            self.error("--op-affinity requires --heuristic scope")
        target_run = args.granularity == SplitGranularity.TARGET.value
        call_options: dict[str, int] = {}
        for item in args.call_option:
            target, separator, value = item.partition("=")
            if not separator or not target or re.fullmatch(r"-?\d+", value) is None:
                self.error(f"--call-option expects TARGET=INT, got {item!r}")
            if target in call_options:
                self.error(f"--call-option repeats target {target!r}")
            call_options[target] = int(value)
        if args.plan_only and not target_run:
            self.error("--plan-only requires --granularity target")
        if call_options and not (target_run and not args.plan_only):
            self.error("--call-option requires --granularity target without --plan-only")
        self._options = {
            "sketch_options": sketch_options,
            "fetches": args.fetch or [],
            "skip_finerank_filter": args.skip_finerank_filter,
            "model": args.model,
            "config": args.config,
            "heuristic": args.heuristic,
            "output": args.output,
            "verbosity": args.verbose,
            "hardware": args.hardware,
            "op_affinity": args.op_affinity,
            "merge_options": {"secondary": args.merge_model, "contract": args.merge_config, "output": args.merge_output} if args.merge else None,
            "custom_ops": args.custom_ops,
            "granularity": args.granularity,
            "plan_only": args.plan_only,
            "call_options": call_options,
        }
        if args.merge_recover:
            self._options["merge_options"].update(recover=True, validation=args.merge_validation,
                                                  op_libraries=tuple(args.merge_op_library))
            if args.merge_verify_load:
                self._options["merge_options"]["verify_load"] = True
        return self
