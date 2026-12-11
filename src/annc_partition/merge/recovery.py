"""Explicit runtime recovery orchestration; static readers never execute graphs."""

import copy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from annc_partition.merge.contract import base, canonical, fail
from annc_partition.merge.namespace import (
    VARIABLE_COLLECTIONS, VARIABLE_OPS, merge_collections, normalize_startup, rename_metadata, unpack_assets,
)

RESOURCE_DIRS = ("variables", "assets", "assets.extra")


def _file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _copy_verified(source, destination, expected_sha256):
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    if _file_sha256(destination) != expected_sha256:
        fail("merge_recovery_resource", str(source), "resource changed while copying")


def combine_metadata(meta, models, sources, transform, live):
    """Merge only understood runtime metadata, independent of metadata owner."""
    from annc_partition.merge.initialization import definitions
    known_keys = VARIABLE_COLLECTIONS | {"cond_context", "while_context"}
    for alias, model in sources.items():
        definitions(model.meta_graph)
        for key, value in model.meta_graph.collection_def.items():
            kind = value.WhichOneof("kind")
            if kind not in {None, "node_list"} and key not in known_keys and (key, kind) != ("saved_model_assets", "any_list"):
                fail("merge_recovery_metadata", alias + "::" + key, "unknown collection needs an explicit lifecycle implementation")
    result = type(meta)()
    seen = {}
    assets = set()
    for alias, model in models.items():
        current = copy.deepcopy(model.meta_graph)
        if alias == "primary":
            normalize_startup(current)
        current.ClearField("saver_def")
        unpack_assets(current, "merge_recovery_metadata")
        for asset in current.asset_file_def:
            asset.tensor_info.name = canonical(asset.tensor_info.name)
        for key in list(current.collection_def):
            if not current.collection_def[key].WhichOneof("kind"):
                del current.collection_def[key]
        rename_metadata(current, lambda ref: transform(ref, alias, ":" not in ref), None, discard_opaque=False)
        for key, collection in current.collection_def.items():
            if collection.WhichOneof("kind") == "node_list" and any(base(v) not in live for v in collection.node_list.value):
                fail("merge_recovery_metadata", key, "collection references a removed node")
        merge_collections(result, current, seen)
        for asset in current.asset_file_def:
            filename = Path(asset.filename)
            if filename.is_absolute() or ".." in filename.parts or "\\" in asset.filename:
                fail("merge_recovery_asset", asset.filename, "expected a relative asset path")
            asset.filename = f"{alias}/{asset.filename}"
            key = (asset.tensor_info.name, asset.filename)
            if key not in assets:
                result.asset_file_def.append(asset)
                assets.add(key)
    for field in ("collection_def", "asset_file_def", "saver_def"):
        meta.ClearField(field)
    meta.MergeFrom(result)


def _discover(sources, staging):
    discovery = {}
    for alias, model in sources.items():
        parent = Path(model.path).resolve().parent
        inventory = discovery[alias] = {}
        for directory in RESOURCE_DIRS:
            source = parent / directory
            files = []
            if not source.exists():
                inventory[directory] = {"state": "not_found_skipped", "files": files}
                continue
            if not source.is_dir() or source.is_symlink():
                fail("merge_recovery_resource", str(source), "expected a real resource directory")
            for path in sorted(source.rglob("*")):
                if path.is_symlink():
                    fail("merge_recovery_resource", str(path), "symlinked resource trees are not supported")
                if path.is_file():
                    relative = path.relative_to(source)
                    digest = _file_sha256(path)
                    files.append({"path": relative.as_posix(), "sha256": digest, "size": path.stat().st_size})
                    if directory != "variables":
                        _copy_verified(path, staging / directory / alias / relative, digest)
            inventory[directory] = {"state": "discovered", "files": files}
    return discovery


def _targets(sources, config, live):
    result = {}
    call_maps = [call["node_mapping"] for call in config["calls"]]
    for alias, model in sources.items():
        names = [node.name for node in model.graph_def.node if node.op in VARIABLE_OPS]
        mappings = [{name: name for name in names}] if alias == "primary" else call_maps
        result[alias] = {name: sorted({mapping[name] for mapping in mappings} & live) for name in names}
    return result


EVIDENCE = ("source_restore_verified", "bundle_load_verified", "inference_executed", "numerically_validated")


def _worker(action, scratch, plan):
    answer_path = scratch / f"{action}.json"
    try:
        process = subprocess.run([sys.executable, "-m", "annc_partition.merge.recovery_worker",
                                  action, str(answer_path)], input=json.dumps(plan),
                                 capture_output=True, encoding="utf8", errors="replace", timeout=300)
        if not answer_path.is_file():
            raise ValueError(f"worker exited {process.returncode}: {process.stderr[-3000:]}")
        answer = json.loads(answer_path.read_text(encoding="utf8"))
        if not isinstance(answer, dict) or type(answer.get("ok")) is not bool:
            raise ValueError("invalid worker result schema")
        if process.returncode:
            answer.update(ok=False, error=answer.get("error", f"worker exited {process.returncode}"))
        return answer
    except subprocess.TimeoutExpired:
        return dict(ok=False, stage=action, error="recovery worker timed out")
    except (OSError, ValueError) as exc:
        return dict(ok=False, stage=action, error=str(exc))


def run_recovery(staging, sources, config, live, *, validation, op_libraries, blocker=None, verify_load=False):
    """Migrate parameters, verify them, and optionally load the complete model."""
    result = dict.fromkeys(EVIDENCE, False)
    result["full_load_requested"] = bool(verify_load or validation or op_libraries)
    try:
        result["resource_directories"] = _discover(sources, staging)
    except (OSError, ValueError) as exc:
        return dict(result, ok=False, stage="discovery", error=str(exc))
    libraries = [Path(path).resolve() for path in op_libraries]
    result["runtime_dependencies"] = {
        "python": sys.version.split()[0],
        "op_libraries": [{"path": str(p), "sha256": _file_sha256(p) if p.is_file() else None} for p in libraries],
    }
    if blocker:
        return dict(result, ok=False, stage="metadata", error=blocker)
    with TemporaryDirectory(prefix=".recovery-", dir=staging) as scratch:
        source_paths = {}
        try:
            samples = Path(validation).read_bytes() if validation else None
            if samples is not None:
                result["validation_sha256"] = hashlib.sha256(samples).hexdigest()
                samples = samples.decode("utf8")
            for alias, model in sources.items():
                pb = Path(scratch) / alias / "saved_model.pb"
                pb.parent.mkdir()
                pb.write_bytes(model._data)
                source_paths[alias] = str(pb)
                for entry in result["resource_directories"][alias]["variables"]["files"]:
                    relative = Path("variables") / entry["path"]
                    _copy_verified(Path(model.path).resolve().parent / relative, pb.parent / relative, entry["sha256"])
        except (OSError, ValueError) as exc:
            return dict(result, ok=False, stage="snapshot", error=str(exc))
        plan = dict(bundle=str(staging), sources=source_paths, targets=_targets(sources, config, live),
                    validation=samples, op_libraries=list(map(str, libraries)))
        for action in ("migrate", "verify_parameters", *(("verify",) if result["full_load_requested"] else ())):
            result.update(_worker(action, Path(scratch), plan))
            if not result["ok"]:
                return result
    result["files"] = [{"path": path.relative_to(staging).as_posix(), "sha256": _file_sha256(path)}
                       for path in sorted(staging.rglob("*")) if path.is_file()]
    result["bundle_sha256"] = hashlib.sha256(json.dumps(result["files"], sort_keys=True).encode()).hexdigest()
    return result
