"""Command-line parsing for the annc_partition spike."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from typing import Any, NoReturn

from annc_partition import __version__
from annc_partition.partition import BUILTIN_HEURISTICS

EPILOG = (
    "The spike validates split designs: one model, one candidate source, "
    "independent validation and AnncRemoteCall insertion. Execution and numeric "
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
            help="PartitionSpec JSON file (schema v5); --merge atomically updates its model.graph_sha256 after merging",
        )
        source.add_argument(
            "-g",
            "--heuristic",
            metavar="ID",
            choices=sorted(BUILTIN_HEURISTICS),
            help=f"built-in heuristic id: {sorted(BUILTIN_HEURISTICS)} "
            "(scope uses simulated hardware)",
        )
        self.add_argument("--fetch", action="append", metavar="[NAME=]NODE[:PORT]",
                          help="public output for a signature-less model; repeat for multiple outputs")
        self.add_argument("--hardware", metavar="PATH", help="simulated devices/links/host JSON; default is simulated CPU-only")
        self.add_argument("--op-affinity", metavar="PATH", help="optional small cpu/gpu op-type policy JSON")
        self.add_argument("--merge", action="store_true", help="merge two SavedModels using a named-field boundary contract before partitioning")
        self.add_argument("--merge-model", metavar="SAVED_MODEL", help="secondary SavedModel protobuf (requires --merge)")
        self.add_argument("--merge-config", metavar="PATH", help="strict merge contract JSON (requires --merge)")
        self.add_argument("--merge-output", metavar="DIR", help="new, independent directory for merged SavedModel and audit report (requires --merge)")
        self.add_argument(
            "--custom-ops",
            metavar="PATH",
            help="custom op contracts for ops TensorFlow does not register "
            "(config/customop/customop-spec.json), one operator per file; PATH "
            "is one contract or a directory of them, default is the customop "
            "directory next to SAVED_MODEL when present",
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
        """Injected simulated hardware path, if given."""
        return self._options["hardware"]

    def get_fetches(self) -> tuple[str, ...]:
        return tuple(self._options["fetches"])

    def get_op_affinity(self) -> str | None:
        """Optional operator-affinity policy path."""
        return self._options["op_affinity"]

    def get_custom_ops(self) -> str | None:
        """Optional path to the custom operator descriptions."""
        return self._options["custom_ops"]

    def get_output(self) -> str | None:
        """Return the artifact output directory, or None when unset."""
        return self._options["output"]

    def get_merge_options(self) -> dict[str, str] | None:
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
        if (args.hardware is not None or args.op_affinity is not None) and args.heuristic != "scope":
            self.error("--hardware/--op-affinity requires --heuristic scope")
        self._options = {
            "fetches": args.fetch or [],
            "model": args.model,
            "config": args.config,
            "heuristic": args.heuristic,
            "output": args.output,
            "verbosity": args.verbose,
            "hardware": args.hardware,
            "op_affinity": args.op_affinity,
            "merge_options": {"secondary": args.merge_model, "contract": args.merge_config, "output": args.merge_output} if args.merge else None,
            "custom_ops": args.custom_ops,
        }
        return self
