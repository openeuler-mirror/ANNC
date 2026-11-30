#!/usr/bin/env python3
"""Export a SavedModel top-level topology JSON for tools/partition-viewer.html."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from annc_partition.output import model_graph_bytes
from annc_partition.reader import ModelReadError, SavedModelReader

EXIT_OK = 0
EXIT_ERROR = 2


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="export-graph",
        description=(
            "Reads one SavedModel protobuf without executing it and writes a "
            "complete top-level graph topology JSON for the viewer."
        ),
    )
    parser.add_argument("model", metavar="SAVED_MODEL", help="SavedModel protobuf file")
    parser.add_argument(
        "-o",
        "--output",
        metavar="PATH",
        required=True,
        help="destination JSON file for the source graph topology",
    )
    parser.add_argument(
        "-t",
        "--tags",
        metavar="TAGS",
        help="comma-separated MetaGraph tags when the file has multiple MetaGraphs",
    )
    return parser.parse_args(argv)


def _meta_graph_tags(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    tags = [item.strip() for item in raw.split(",") if item.strip()]
    return tags or None


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        model = SavedModelReader().read(
            args.model, tags=_meta_graph_tags(args.tags)
        )
    except ModelReadError as exc:
        print(f"export-graph: {exc}", file=sys.stderr)
        return EXIT_ERROR

    output = Path(args.output)
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(model_graph_bytes(model))
    except OSError as exc:
        print(f"export-graph: {output}: cannot write file ({exc})", file=sys.stderr)
        return EXIT_ERROR

    print(output)
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
