"""Materialize one validated communication plan as independent SavedModels."""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from annc_partition.common.errors import PlannerError, stable_json_bytes
from annc_partition.output.viewer import partition_graph_bytes
from annc_partition.partition import ValidatedPlan, spec_sha256
from annc_partition.partition.spec import is_valid_target_id
from annc_partition.reader import SavedModelFile
from annc_partition.reader.interface import interface_mapping_sha256

if TYPE_CHECKING:
    from annc_partition.communication.transform import ConnectedPlan

logger = logging.getLogger(__name__)

_RESOURCE_DIRS = ("variables", "assets", "assets.extra")


class OutputError(PlannerError):
    """Materialization failure; no partial output is claimed."""


@dataclass(frozen=True)
class SideSummary:
    """Deterministic facts about one written SavedModel side."""

    saved_model_sha256: str
    compute_node_count: int
    infrastructure_node_count: int
    boundary_inputs: tuple[str, ...]
    signatures_removed: tuple[str, ...]
    collections_removed: tuple[str, ...]

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "saved_model_sha256": self.saved_model_sha256,
            "compute_node_count": self.compute_node_count,
            "infrastructure_node_count": self.infrastructure_node_count,
            "boundary_inputs": list(self.boundary_inputs),
            "signatures_removed": list(self.signatures_removed),
            "collections_removed": list(self.collections_removed),
        }


def write_partitioned_model(
    model: SavedModelFile,
    plan: ValidatedPlan,
    output_dir: str | Path,
    *,
    connected: "ConnectedPlan",
    custom_ops: Any = None,
) -> Path:
    """Write connected target models and their audit artifacts atomically."""
    if custom_ops is None:
        custom_ops = getattr(plan, "custom_ops", None)
    source_model = plan.model if plan.model is not None else model
    target = Path(output_dir)
    _ensure_available(target, source_model.path)
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = target.parent / f".{target.name}.tmp-{os.getpid()}"
    if staging.exists():
        shutil.rmtree(staging)
    try:
        staging.mkdir()
        sides = _write_sides(source_model, plan, staging, connected)
        (staging / "partition-spec.json").write_bytes(
            plan.candidate.spec.serialize()
        )
        report_bytes = plan.serialize()
        (staging / "validation-report.json").write_bytes(report_bytes)
        graph_bytes = partition_graph_bytes(source_model, plan)
        (staging / "partition-graph.json").write_bytes(graph_bytes)
        (staging / "communication-plan.json").write_bytes(
            connected.plan.serialize()
        )
        notes = [
            "AnncRemoteCall nodes replace cross-target Placeholder inputs",
            "communication-plan.json is deployment-free; endpoints are supplied "
            "by each container at startup",
            "deployable stays false until a two-container run reports "
            "numerically validated outputs",
        ]
        if plan.pruned_nodes:
            roots = (
                "the resolved public interface"
                if plan.resolved_interface is not None
                else "SignatureDef outputs"
            )
            notes.append(
                f"{len(plan.pruned_nodes)} dead node(s) unreachable from "
                f"{roots} were pruned before partitioning"
            )
        if custom_ops is not None:
            origin = custom_ops.path or "an in-memory description"
            notes.append(
                f"{len(custom_ops.ops)} custom op(s) are described by {origin}; "
                "their declared outputs may cross boundaries"
            )
        manifest = {
            "source": {
                "path": source_model.path,
                "sha256": source_model.sha256,
                "size_bytes": source_model.size_bytes,
            },
            "graph_sha256": plan.graph_sha256,
            "tags": list(plan.tags),
            "host": plan.candidate.host,
            "interface": {
                "source": connected.plan.interface.source,
                "signature_name": connected.plan.interface.signature_name,
                "mapping_sha256": interface_mapping_sha256(
                    connected.plan.interface
                ),
            },
            "partition_spec_sha256": spec_sha256(plan.candidate.spec),
            "validation_report_sha256": hashlib.sha256(report_bytes).hexdigest(),
            "partition_graph_sha256": hashlib.sha256(graph_bytes).hexdigest(),
            "deployable": False,
            "sides": {
                side: summary.to_json_dict()
                for side, (summary, _) in sides.items()
            },
            "resources": {
                side: resources for side, (_, resources) in sides.items()
            },
            "notes": notes,
            "communication": _communication_summary(connected),
        }
        if plan.pruned_nodes:
            manifest["pruning"] = {
                "dead_node_count": len(plan.pruned_nodes),
                "dead_node_sha256": hashlib.sha256(
                    stable_json_bytes(list(plan.pruned_nodes))
                ).hexdigest(),
            }
        if custom_ops is not None:
            manifest["custom_ops"] = custom_ops.to_json_dict()
        (staging / "output-manifest.json").write_bytes(
            stable_json_bytes(manifest)
        )
        if target.exists():
            target.rmdir()
        os.replace(staging, target)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    logger.info("wrote connected SavedModels to %s", target)
    return target


def _communication_summary(connected: "ConnectedPlan") -> dict[str, Any]:
    plan = connected.plan
    summary = {
        "schema_version": plan.schema_version,
        "plan_sha256": plan.sha256(),
        "partition_spec_sha256": plan.partition_spec_sha256,
        "call_count": len(plan.calls),
        "call_ids": [call.id for call in plan.calls],
        "op_names": [call.call_node for call in plan.calls],
        "callees": [callee.to_json_dict() for callee in plan.callees],
        "models": {
            item.target: item.to_json_dict() for item in connected.models
        },
        "states": {
            "partition_validated": True,
            "communication_validated": True,
            "runtime_ready": False,
            "numerically_validated": False,
        },
    }
    if connected.report is not None:
        report_bytes = connected.report.serialize()
        summary["validation_report_sha256"] = hashlib.sha256(
            report_bytes
        ).hexdigest()
        summary["validated"] = not connected.report.errors
    return summary


def _ensure_available(target: Path, model_path: str) -> None:
    source_dir = Path(model_path).parent.resolve()
    if target.resolve() == source_dir:
        raise OutputError(
            f"{target}: output directory must differ from the input model directory"
        )
    if not target.exists():
        return
    if not target.is_dir():
        raise OutputError(f"{target}: exists and is not a directory")
    if any(target.iterdir()):
        raise OutputError(
            f"{target}: refuses to write into an existing non-empty directory"
        )


def _write_sides(
    model: SavedModelFile,
    plan: ValidatedPlan,
    staging: Path,
    connected: "ConnectedPlan",
) -> dict[str, tuple[SideSummary, list[dict[str, Any]]]]:
    results: dict[str, tuple[SideSummary, list[dict[str, Any]]]] = {}
    for item in connected.models:
        side = item.target
        if not is_valid_target_id(side):
            raise OutputError(
                f"target id {side!r} is not a safe output directory name"
            )
        side_dir = staging / side
        side_dir.mkdir()
        (side_dir / "saved_model.pb").write_bytes(item.saved_model_bytes)
        resources = _copy_resources(Path(model.path).parent, side_dir)
        compute = plan.candidate.side_nodes(side)
        summary = SideSummary(
            saved_model_sha256=item.sha256,
            compute_node_count=len(compute),
            infrastructure_node_count=len(
                plan.candidate.shared_infrastructure_nodes
            ),
            boundary_inputs=item.boundary_inputs,
            signatures_removed=item.signatures_removed,
            collections_removed=item.collections_removed,
        )
        if summary.signatures_removed:
            logger.warning(
                "%s: %d SignatureDef(s) removed; see output-manifest.json",
                side,
                len(summary.signatures_removed),
            )
        if summary.collections_removed:
            logger.warning(
                "%s: %d collection(s) removed; see output-manifest.json",
                side,
                len(summary.collections_removed),
            )
        logger.debug(
            "%s: compute=%d infrastructure=%d calls=%d boundary_inputs=%d "
            "resources=%d",
            side,
            summary.compute_node_count,
            summary.infrastructure_node_count,
            len(item.call_ids),
            len(summary.boundary_inputs),
            len(resources),
        )
        results[side] = (summary, resources)
    return results


def _copy_resources(source_dir: Path, side_dir: Path) -> list[dict[str, Any]]:
    copied: list[dict[str, Any]] = []
    for name in _RESOURCE_DIRS:
        source = source_dir / name
        if not source.exists():
            continue
        if not source.is_dir():
            raise OutputError(
                f"{source}: expected a directory for SavedModel resources"
            )
        destination = side_dir / name
        shutil.copytree(source, destination)
        for path in sorted(destination.rglob("*")):
            if not path.is_file():
                continue
            data = path.read_bytes()
            copied.append(
                {
                    "path": str(path.relative_to(side_dir)),
                    "size_bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
            )
    return copied
