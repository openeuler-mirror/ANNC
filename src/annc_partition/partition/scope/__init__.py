"""Whole-scope analysis, placement and standard-spec generation."""
from .affinity import OpAffinity
from .analysis import Constraint, ScopeAnalysis, SelectedUnit, analyze_scopes
from .placement import PlacementPlan, PlannedPartition, place_scopes
from .specification import generate_scope_spec
from .liveness import LiveNodes, analyze_live_nodes
from .request import entry_prefix, request_inputs

__all__ = ["Constraint", "OpAffinity", "PlacementPlan",
           "PlannedPartition", "ScopeAnalysis", "SelectedUnit", "analyze_scopes",
           "generate_scope_spec", "place_scopes", "LiveNodes", "analyze_live_nodes",
           "entry_prefix", "request_inputs"]
