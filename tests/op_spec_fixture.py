"""Access to the synthetic operator-description fixture.

The description is a JSON file, never a Python literal, and spells everything
of its own, down to the operator and the node-name prefix. It uses every way
an attribute gets its value (a literal, a boundary source, a template on both
placeholders, a suffixed tensor list and a run-time option), which proves the
stage follows the file and nothing else.
"""

from __future__ import annotations

from pathlib import Path

from annc_partition.communication.target.op_spec import (
    CALL_OP_SPEC_DIRNAME,
    CALL_OP_SPEC_FILENAME,
    CommunicationOpSpec,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "callcontract"
SYNTHETIC_TARGET = FIXTURES / "synthetic-target.json"


def load_call_op_spec(fixture: str | Path = SYNTHETIC_TARGET) -> CommunicationOpSpec:
    """Load a fixture description in memory."""
    return CommunicationOpSpec.load(fixture)


def write_call_op_spec(directory: str | Path, fixture: str | Path = SYNTHETIC_TARGET) -> Path:
    """Write a fixture where ``CommunicationOpSpec.discover`` looks for it."""
    sidecar = Path(directory) / CALL_OP_SPEC_DIRNAME
    sidecar.mkdir(parents=True, exist_ok=True)
    path = sidecar / CALL_OP_SPEC_FILENAME
    path.write_text(Path(fixture).read_text(encoding="utf-8"), encoding="utf-8")
    return path
