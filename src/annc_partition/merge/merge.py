"""Compose named-field model graphs, preserving input bytes and evidence."""

from __future__ import annotations

import copy
import hashlib
import logging
import os
import shutil
import tempfile
from pathlib import Path

from annc_partition.common.errors import stable_json_bytes
from annc_partition.merge.contract import ALIASES, base, canonical, fail, load_contract, reference
from annc_partition.merge.boundary import plan_boundary
from annc_partition.merge.expansion import expand_calls
from annc_partition.merge.namespace import bind_contexts, isolate_resource_names
from annc_partition.merge.recovery import EVIDENCE, RESOURCE_DIRS, combine_metadata, run_recovery
from annc_partition.merge.facts import check_graph, check_new_cycles, op_catalog, serial, signature
from annc_partition.reader import SavedModelReader

logger = logging.getLogger(__name__)
_OP_SIGNATURE_KEYS = {"__saved_model_init_op", "__saved_model_train_op"}


def _binding_map(items: list, by: dict, drops: dict) -> dict:
    result = {}
    for item in items:
        old_alias, old = reference(item["replace"])
        new_alias, new = reference(item["with"])
        for alias, ref in ((old_alias, old), (new_alias, new)):
            if base(ref) not in by[alias]:
                fail("merge_binding", alias + "::" + ref, "node does not exist")
        if base(new) in drops[new_alias]:
            fail("merge_binding", item["with"], "replacement source is scheduled for deletion; binding chains are not supported")
        result[(old_alias, old)] = (new_alias, new)
    return result


def _libraries(target, other) -> None:
    """Identical definitions deduplicate; different same-name definitions fail."""
    for field, key in (("function", lambda x: x.signature.name), ("gradient", lambda x: x.function_name), ("registered_gradients", lambda x: x.registered_op_type)):
        existing = {key(v): v for v in getattr(target, field)}
        for value in getattr(other, field):
            name = key(value)
            if name in existing:
                if serial(existing[name]) != serial(value):
                    fail("merge_function_conflict", name, f"different {field} definitions; explicit pre-renaming required")
            else:
                getattr(target, field).add().CopyFrom(value)
                existing[name] = value


def _mapped_reference(ref, alias, removed, bindings, subject, *, operation=False,
                      error_code="merge_metadata_reference"):
    """Preserve reference kind; an operation needs one unambiguous target."""
    reference(alias + "::" + canonical(ref))
    if operation:
        if ":" in ref:
            fail("merge_reference", subject, "expected a bare operation name")
        targets = {base(target) for (source_alias, source), (_, target) in bindings.items()
                   if source_alias == alias and base(source) == ref}
        if len(targets) > 1:
            fail(error_code, subject, f"operation reference {ref} has ambiguous replacement operations")
        if targets:
            return next(iter(targets))
    else:
        key = (alias, canonical(ref))
        if key in bindings:
            return bindings[key][1]
    if base(ref) in removed:
        fail(error_code, subject, f"reference {alias}::{ref} was deleted without a replacement")
    return ref if operation else canonical(ref)


def _metadata(meta, config, live: set, bindings: dict, audit: dict) -> None:
    owner = config["metadata_owner"]
    removed = set(config["drop_nodes"][owner])
    if "calls" in config:
        bind_contexts(meta, lambda ref: _mapped_reference(ref, owner, removed, bindings,
                                                        "control flow context", operation=":" not in ref))
    for key, collection in meta.collection_def.items():
        if collection.WhichOneof("kind") == "node_list":
            refs = []
            for ref in collection.node_list.value:
                mapped = _mapped_reference(ref, owner, removed, bindings, key, operation=":" not in ref)
                if base(mapped) not in live:
                    fail("merge_collection", key, f"collection references removed node {ref}; no implicit metadata deletion")
                refs.append(mapped)
            del collection.node_list.value[:]
            collection.node_list.value.extend(refs)
    # SaverDef uses operation names as well as tensors. No opaque guessing.
    if meta.HasField("saver_def"):
        for ref in (meta.saver_def.filename_tensor_name, meta.saver_def.save_tensor_name, meta.saver_def.restore_op_name):
            if ref and (base(ref) not in live or base(ref) in removed):
                fail("merge_saver", ref, "owner SaverDef references a removed node")
    for asset in meta.asset_file_def:
        ref = canonical(asset.tensor_info.name)
        asset.tensor_info.name = _mapped_reference(ref, owner, removed, bindings, asset.filename)
        if base(asset.tensor_info.name) not in live:
            fail("merge_asset", asset.filename, "asset tensor references a removed node")
    audit["opaque_metadata"] = sorted(k for k, v in meta.collection_def.items() if v.WhichOneof("kind") != "node_list")


def _primary_signatures(meta, primary, config, merged, bindings, catalog, audit):
    """Preserve the caller interface independently of the resource owner."""
    meta.ClearField("signature_def")
    observations = []
    for name in sorted(primary.signature_def):
        sig = meta.signature_def[name]
        sig.CopyFrom(primary.signature_def[name])
        element_signature = name in _OP_SIGNATURE_KEYS
        if element_signature and (sig.inputs or set(sig.outputs) != {name}):
            fail("merge_signature", name, "operation signature requires its reserved output key and no inputs")
        for direction, infos in (("inputs", sig.inputs), ("outputs", sig.outputs)):
            for key in sorted(infos):
                info = infos[key]
                subject = f"{name}.{direction}.{key}"
                if info.WhichOneof("encoding") != "name":
                    fail("merge_signature", subject, "only dense TensorInfo is supported; signatures are never silently removed")
                operation_reference = element_signature and ":" not in info.name
                old = info.name if operation_reference else canonical(info.name)
                if operation_reference and (info.dtype or (info.HasField("tensor_shape") and
                                                           (not info.tensor_shape.unknown_rank or info.tensor_shape.dim))):
                    fail("merge_signature", subject, "operation reference cannot declare a tensor dtype or known shape")
                info.name = _mapped_reference(old, "primary", set(config["drop_nodes"]["primary"]),
                                              bindings, subject, operation=operation_reference,
                                              error_code="merge_signature")
                if base(info.name) not in merged:
                    fail("merge_signature", subject, f"signature references removed {'operation' if operation_reference else 'tensor'} {info.name}")
                if operation_reference:
                    observations.append({"signature": name, "direction": direction, "key": key,
                                         "original": old, "operation": info.name, "kind": "operation"})
                    continue
                dtype, shape = signature(merged[base(info.name)], canonical(info.name), catalog)
                declared = None
                if info.HasField("tensor_shape") and not info.tensor_shape.unknown_rank:
                    declared = [d.size if d.size >= 0 else None for d in info.tensor_shape.dim]
                if dtype is not None and info.dtype and dtype != info.dtype:
                    fail("merge_signature", subject, "TensorInfo dtype disagrees with graph output")
                if shape is not None and declared is not None:
                    if len(shape) != len(declared) or any(x is not None and y is not None and x != y for x, y in zip(shape, declared)):
                        fail("merge_signature", subject, "TensorInfo shape disagrees with graph output")
                unknown = (dtype is None or not info.dtype or shape is None or declared is None
                           or None in (shape or []) or None in (declared or []))
                observations.append({"signature": name, "direction": direction, "key": key, "kind": "tensor",
                                     "original": old, "tensor": info.name, "dtype": dtype,
                                     "shape": shape, "declared_dtype": info.dtype,
                                     "declared_shape": declared, "unknown": unknown})
    audit["signature_source"] = "primary"
    audit["signature_observations"] = observations


def _resources(models: dict, nodes: dict, config: dict) -> tuple[str | None, list]:
    policy = config["resources"]
    inventory = []
    for alias, model in models.items():
        kept = nodes[alias]
        variable_names = sorted(n.name for n in kept if n.op in {"Variable", "VariableV2", "VarHandleOp"})
        dirs = [name for name in RESOURCE_DIRS if (Path(model.path).parent / name).exists()]
        inventory.append({"model": alias, "variable_nodes": variable_names, "resource_directories": dirs})
        if policy == "none" and (variable_names or dirs or model.meta_graph.asset_file_def):
            fail("merge_resources", alias, "resources=none requires no retained variables, assets or resource directories")
        if policy in ALIASES and alias != policy and (variable_names or dirs or model.meta_graph.asset_file_def):
            fail("merge_resources", alias, "merge supports one resource owner; restore/re-export multiple stateful sources before merging, or use explicit graph_only for static analysis")
    if policy in ALIASES and policy != config["metadata_owner"]:
        fail("merge_resources", policy, "resource and metadata owners must agree to preserve restore/asset references")
    return (policy if policy in ALIASES else None), inventory


def _destination(output: str, paths: list[str], partition_output: str | None) -> Path:
    target = Path(output).resolve()
    for source in paths:
        parent = Path(source).resolve().parent
        if target == parent or target in parent.parents or parent in target.parents:
            fail("merge_output", str(target), "merge directory must be disjoint from both input model directories")
    if partition_output is not None:
        other = Path(partition_output).resolve()
        if target == other or target in other.parents or other in target.parents:
            fail("merge_output", str(target), "merge and partition output directories must be disjoint")
    if target.exists():
        fail("merge_output", str(target), "destination already exists; never overwrite")
    return target


def merge_models(primary: str, secondary: str, contract: str, output: str, *, partition_output: str | None = None,
                 recover: bool = False, validation: str | None = None, op_libraries=(), verify_load: bool = False) -> str:
    """Publish merged/saved_model.pb and merge-report.json before partitioning.

    With recover=True, migrate parameters and verify a standard restore graph.
    verify_load or validation additionally loads the complete model in a fresh process.
    A completed merge remains available if a later partition stage fails.
    """
    config = load_contract(contract)
    if not recover and (validation or op_libraries or verify_load):
        fail("merge_recovery", "options", "validation, op libraries and verify_load require recover=True")
    requested_resources = config["resources"]
    if recover:
        config = {**config, "resources": "graph_only", "_recover": True}
        if "primary_call" in config:
            config.update(calls=[{"primary_call": config.pop("primary_call"), "namespace": "annc_inline_g"}],
                          variable_policy="share", external_resources="preserve")
    target = _destination(output, [primary, secondary], partition_output)
    if target == Path(contract).resolve() or target in Path(contract).resolve().parents:
        fail("merge_output", str(target), "output must not contain the merge contract")
    paths = dict(zip(ALIASES, (primary, secondary)))
    models = {a: SavedModelReader().read(p) for a, p in paths.items()}
    sources = models.copy()
    for alias, model in models.items():
        if model.meta_graph.HasField("object_graph_def") and model.meta_graph.object_graph_def.nodes:
            fail("merge_object_graph", alias, "TF2 object graph/captures require restore-and-re-export; merge supports graph-style SavedModels")
    by = {a: {n.name: n for n in m.graph_def.node} for a, m in models.items()}
    catalog = op_catalog(models)
    for alias, model in models.items():
        check_graph(list(model.graph_def.node), catalog, alias)
    expansion = None
    if "calls" in config:
        models, plan, expansion = expand_calls(config, models, catalog)
        by = {a: {n.name: n for n in m.graph_def.node} for a, m in models.items()}
        catalog = op_catalog(models)
        check_graph(list(models["secondary"].graph_def.node), catalog, "expanded secondary")
    else:
        plan = plan_boundary(config, models, catalog, by=by)
    config = {**config, **plan}
    drops = {a: set(config["drop_nodes"][a]) for a in ALIASES}
    for alias in ALIASES:
        missing = drops[alias] - set(by[alias])
        if missing:
            fail("merge_drop", alias, f"unknown nodes {sorted(missing)}")
    bindings = _binding_map(config["bindings"], by, drops)
    observations = []
    for (alias, old), (new_alias, new) in bindings.items():
        old_type, old_shape = signature(by[alias][base(old)], old, catalog)
        new_type, new_shape = signature(by[new_alias][base(new)], new, catalog)
        if old_type is not None and new_type is not None and old_type != new_type:
            fail("merge_dtype", alias + "::" + old, f"incompatible dtypes {old_type} vs {new_type}; transformations must be explicit")
        if old_type in {20, 21} or new_type in {20, 21} or (old_type or 0) >= 100 or (new_type or 0) >= 100:
            fail("merge_resource_binding", old, "resource, variant and reference tensor seams are not supported")
        if old_shape is not None and new_shape is not None:
            if len(old_shape) != len(new_shape) or any(x is not None and y is not None and x != y for x, y in zip(old_shape, new_shape)):
                fail("merge_shape", old, f"incompatible shapes {old_shape} vs {new_shape}")
        unknown = old_type is None or new_type is None or old_shape is None or new_shape is None or None in (old_shape or []) or None in (new_shape or [])
        if unknown and not config["allow_unknown_signatures"]:
            fail("merge_unknown_signature", old, "dtype/shape not fully observed; explicitly allow_unknown_signatures only for static evidence")
        observations.append({"replace": alias + "::" + old, "with": new_alias + "::" + new, "dtype": [old_type, new_type], "shape": [old_shape, new_shape], "unknown": unknown})
    kept = {a: [copy.deepcopy(n) for n in m.graph_def.node if n.name not in drops[a]] for a, m in models.items()}
    resource_owner, inventory = _resources(models, kept, config)
    resource_renames = isolate_resource_names(kept["primary"], kept["secondary"])
    origins = {}
    uses = {key: 0 for key in bindings}
    for alias, nodes in kept.items():
        for node in nodes:
            if node.name in origins:
                fail("merge_name_collision", node.name, "surviving node names overlap; pre-namespace inputs explicitly")
            origins[node.name] = (alias, node.name)
            for i, ref in enumerate(node.input):
                control = ref.startswith("^")
                key = (alias, canonical(ref))
                if not control and key in bindings:
                    node.input[i] = bindings[key][1]
                    uses[key] += 1
                elif base(ref) in drops[alias]:
                    fail("merge_unmapped", node.name, f"reference to removed node {ref} has no {'control' if control else 'data'} binding")
    merged = kept["primary"] + kept["secondary"]
    live = set(origins)
    class_changes = []
    for node in merged:
        attr = node.attr.get("_class")
        if attr is None:
            continue
        remaining = []
        alias = origins[node.name][0]
        for raw in attr.list.s:
            if not raw.startswith(b"loc:@") or (raw[5:].decode() in live and raw[5:].decode() not in drops[alias]):
                remaining.append(raw)
            elif config["colocation_policy"] == "drop_deleted":
                class_changes.append({"node": node.name, "removed": raw.decode()})
            else:
                fail("merge_colocation", node.name, f"constraint references removed node {raw!r}")
        del attr.list.s[:]
        attr.list.s.extend(remaining)
    check_graph(merged, catalog, "merged")
    check_new_cycles(merged, {a: list(m.graph_def.node) for a, m in models.items()}, origins)
    owner = config["metadata_owner"]
    other = "secondary" if owner == "primary" else "primary"
    other_meta = models[other].meta_graph
    discarded = [field.name for field, _ in other_meta.ListFields() if field.name not in {"graph_def", "meta_info_def", "signature_def"}]
    if discarded and config["non_owner_metadata"] == "reject" and not recover:
        fail("merge_metadata", other, f"non-owner metadata needs explicit discard consent: {discarded}")
    saved = models[owner].copy_saved_model()
    meta = copy.deepcopy(models[owner].meta_graph)
    audit = {"discarded_non_owner_metadata": discarded, "metadata_owner": owner, "resource_inventory": inventory,
             "runtime_resource_renames": resource_renames}
    _metadata(meta, config, live, bindings, audit)
    recovery_blocker = None
    if recover:
        try:
            combine_metadata(meta, models, sources,
                             lambda ref, alias, operation: _mapped_reference(
                                 ref, alias, drops[alias], bindings, "runtime metadata", operation=operation), live)
            audit["discarded_non_owner_metadata"] = []
            audit["runtime_metadata_source"] = "both"
        except (ValueError, TypeError) as exc:
            recovery_blocker = str(exc)
    _primary_signatures(meta, models["primary"].meta_graph, config,
                        {n.name: n for n in merged}, bindings, catalog, audit)
    # Stripped OpDefs are needed to inspect private operators offline.
    del meta.meta_info_def.stripped_op_list.op[:]
    for name in sorted(catalog):
        meta.meta_info_def.stripped_op_list.op.add().CopyFrom(catalog[name])
    del meta.graph_def.node[:]
    meta.graph_def.node.extend(merged)
    _libraries(meta.graph_def.library, models[other].graph_def.library)
    versions = meta.graph_def.versions
    versions.producer = max(m.graph_def.versions.producer for m in models.values())
    versions.min_consumer = max(m.graph_def.versions.min_consumer for m in models.values())
    bad = sorted({v for m in models.values() for v in m.graph_def.versions.bad_consumers})
    del versions.bad_consumers[:]
    versions.bad_consumers.extend(bad)
    del saved.meta_graphs[:]
    saved.meta_graphs.add().CopyFrom(meta)
    data = serial(saved)
    report = {
        "schema_version": 1,
        "sources": {
            alias: {
                "path": model.path,
                "sha256": model.sha256,
                "nodes": len(model.graph_def.node),
                "selected_tags": list(model.tags),
                "metagraph_count": model.meta_graph_count,
            }
            for alias, model in sources.items()
        },
        "contract": config,
        "bindings": observations,
        "binding_consumer_counts": {
            a + "::" + r: n for (a, r), n in uses.items()
        },
        "node_count": len(merged),
        "sha256": hashlib.sha256(data).hexdigest(),
        "colocation_changes": class_changes,
        "metadata": audit,
        "states": {
            "structurally_validated": True,
            "runtime_ready": False,
            "numerically_validated": False,
            "deployable": False,
        },
        "limitations": [
            "Static top-level tensor composition; no implicit encoding, batching or type conversion",
            "Primary signatures are retained; other non-owner metadata is not merged; opaque collections require runtime verification",
            "No variable/resource deduplication or external-service migration",
            "Only selected MetaGraphs are exported; input bytes and resources are immutable",
            "graph_only deliberately does not package checkpoint/assets"
            if config["resources"] == "graph_only"
            else "Resources, if selected, are copied from one explicit owner",
        ],
    }
    if expansion is not None:
        report["expansion"] = expansion
        report["limitations"][2] = "G parameter sharing/isolation follows explicit declarations; no C/G resource identity inference or external-service migration"
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}-", dir=target.parent))
    try:
        (staging / "saved_model.pb").write_bytes(data)
        if recover:
            result = run_recovery(staging, sources, config, live, validation=validation,
                                  op_libraries=op_libraries, blocker=recovery_blocker, verify_load=verify_load)
            report["states"].update({key: result[key] for key in EVIDENCE})
            report["states"]["runtime_ready"] = result["ok"] and result["bundle_load_verified"] and result["inference_executed"]
            if not result.get("ok") and not result.get("parameter_restore_verified"):
                (staging / "saved_model.pb").write_bytes(data)
                variables = staging / "variables"
                if variables.exists() and variables.resolve().parent == staging.resolve():
                    shutil.rmtree(variables)
                (staging / "parameter-plan.json").unlink(missing_ok=True)
                if "parameter_checkpoint_written" in result:
                    result["parameter_checkpoint_written"] = False
                    result["parameter_artifacts_rolled_back"] = True
                    result.pop("startup_pending", None)
            report["recovery"] = {**result, "requested_resources": requested_resources}
            artifact = SavedModelReader().read(str(staging / "saved_model.pb"))
            report.update(sha256=artifact.sha256, node_count=len(artifact.graph_def.node))
            report["limitations"] = ["Direct tensor bindings do not prove external-call execution semantics",
                                     "Runtime evidence is limited to the declared environment and supplied cases",
                                     "Unsupported state or restoration stays a reported failure; deployable=false"]
        if resource_owner is not None:
            for name in RESOURCE_DIRS:
                source = Path(models[resource_owner].path).parent / name
                if source.exists():
                    # Refuse symlinks rather than reading unbounded external trees.
                    if source.is_symlink() or any(p.is_symlink() for p in source.rglob("*")):
                        fail("merge_resources", name, "symlinked resource trees are not supported")
                    shutil.copytree(source, staging / name)
        (staging / "merge-report.json").write_bytes(stable_json_bytes(report))
        if target.exists():
            fail("merge_output", str(target), "destination appeared during merge")
        os.rename(staging, target)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    logger.info("merged %d nodes into %s (deployable=false)", len(merged), target)
    if recover and not report["recovery"].get("ok"):
        fail("merge_recovery", str(target), f"{report['recovery'].get('stage')}: {report['recovery'].get('error')}; candidate and merge-report.json retained")
    return str(target / "saved_model.pb")
