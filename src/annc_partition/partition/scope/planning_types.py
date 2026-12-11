"""Placement data produced by the four-stage Scope planner."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .ingress import RequestIngress


@dataclass(frozen=True)
class PlannedPartition:
    id: str
    machine_id: str
    source_unit_ids: tuple[str, ...]
    members: tuple[str, ...]
    node_devices: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class PlacementPlan:
    partitions: tuple[PlannedPartition, ...]
    host: str
    trace: tuple[dict, ...] = ()
    ingress: RequestIngress | None = None
