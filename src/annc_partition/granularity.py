"""Call granularity used by communication planning after static validation."""

from __future__ import annotations

from enum import Enum


class SplitGranularity(str, Enum):
    """The invocation unit one target is packaged into."""

    REGION = "region"
    """One call per weakly connected region inside a target."""

    TARGET = "target"
    """One call for the whole target; its nodes stay one opaque call."""


DEFAULT_GRANULARITY = SplitGranularity.REGION
