"""Access to the synthetic operator-description fixture.

The description is a JSON file, never a Python literal, and spells everything
of its own, down to the operator and the node-name prefix. It uses every way
an attribute gets its value (a literal, a boundary source, a template on both
placeholders, a suffixed tensor list and a run-time option), which proves the
stage follows the file and nothing else.
"""

from __future__ import annotations

from pathlib import Path

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "callcontract"
SYNTHETIC_TARGET = FIXTURES / "synthetic-target.json"
