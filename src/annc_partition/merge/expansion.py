"""Plan independent inline copies and reuse the ordinary merge validator."""

import copy
from dataclasses import replace

from annc_partition.merge.boundary import plan_boundary
from annc_partition.merge.contract import fail
from annc_partition.merge.facts import serial
from annc_partition.merge.namespace import (
    mapped_ref, merge_collections, rename_library, rename_metadata, rename_node,
)
from annc_partition.merge.resource_plan import plan_resources


def expand_calls(config, models, catalog):
    """Return a private secondary graph, combined seam plan and audit facts.

    This does not call the reader on generated files or mutate either source.
    Source identities stay in the outer merge report, not in this working copy.
    """
    secondary = models["secondary"]
    indices = {a: {n.name: n for n in m.graph_def.node} for a, m in models.items()}
    by = indices["secondary"]
    plans = [plan_boundary({**config, "primary_call": item["primary_call"]}, models, catalog, by=indices)
             for item in config["calls"]]
    removed = set(plans[0]["drop_nodes"]["secondary"])
    shared, resource_audit = plan_resources(secondary, config, removed)
    if len(config["calls"]) > 1 and secondary.meta_graph.asset_file_def and config["resources"] != "graph_only":
        fail("merge_asset", "calls", "multiple asset TensorInfo mappings require graph_only or re-export")
    meta_template = copy.deepcopy(secondary.meta_graph)
    meta_template.ClearField("graph_def")
    meta = copy.deepcopy(meta_template)
    meta.ClearField("collection_def")
    meta.ClearField("asset_file_def")
    meta.ClearField("signature_def")
    meta.ClearField("saver_def")
    graph = copy.deepcopy(secondary.graph_def)
    del graph.node[:]
    graph.library.Clear()
    bindings, drop_secondary, per_call, discarded = [], [], [], []
    emitted = set()
    collection_keys = {}
    for item, plan in zip(config["calls"], plans):
        scope = item["namespace"]
        names = {name: ("annc_shared_g/" if name in shared else scope + "/") + name for name in by}
        library, functions = rename_library(secondary.graph_def.library, scope)
        graph.library.MergeFrom(library)
        for name, node in by.items():
            if names[name] in emitted:
                continue
            clone = rename_node(node, names, "annc_shared_g" if name in shared else scope,
                                functions, resource_identity=True)
            graph.node.add().CopyFrom(clone)
            emitted.add(clone.name)
        call_bindings = []
        for binding in plan["bindings"]:
            converted = {}
            for key, value in binding.items():
                alias, ref = value.split("::", 1)
                converted[key] = alias + "::" + (mapped_ref(ref, names) if alias == "secondary" else ref)
            bindings.append(converted)
            call_bindings.append(converted)
        drop_secondary.extend(names[n] for n in plan["drop_nodes"]["secondary"])
        renamed = copy.deepcopy(meta_template)
        discarded.extend(rename_metadata(renamed, lambda ref: mapped_ref(ref, names), scope,
                                        discard_opaque=config["metadata_owner"] == "primary" and
                                        config["non_owner_metadata"] == "discard",
                                        recover_assets=config.get("_recover", False)))
        merge_collections(meta, renamed, collection_keys)
        meta.asset_file_def.extend(renamed.asset_file_def)
        if renamed.HasField("saver_def") and not meta.HasField("saver_def"):
            meta.saver_def.CopyFrom(renamed.saver_def)
        per_call.append({**item, "bindings": call_bindings, "drop_nodes": plan["drop_nodes"],
                         "boundary_evidence": plan["boundary_evidence"],
                         "node_mapping": names})
    if config["resources"] == "secondary":
        for key in ("saved_model_main_op", "legacy_init_op"):
            if key in meta.collection_def and len(meta.collection_def[key].node_list.value) != 1:
                fail("merge_resource_plan", key, "packaging requires one initialization entry; use share or recovery")
    meta.graph_def.CopyFrom(graph)
    saved = secondary.copy_saved_model()
    saved.meta_graphs[0].CopyFrom(meta)
    expanded = replace(secondary, graph_def=meta.graph_def, meta_graph=meta, _data=serial(saved))
    plan = {"bindings": bindings,
            "drop_nodes": {"primary": [c["primary_call"] for c in config["calls"]],
                           "secondary": sorted(set(drop_secondary))},
            "protocol": "named_fields_multi_inline", "calls": per_call}
    audit = {"mode": "multi_inline", "call_count": len(per_call), "resources": resource_audit,
             "discarded_secondary_collections": sorted(set(discarded)),
             "secondary_saver": "first_copy_only_graph_analysis" if config["variable_policy"] == "isolate" else "shared_or_single",
             "assumes_direct_tensor_call_semantics": True,
             "connection_mode": "direct", "adds_invocation_gates": False,
             "limitations": ["Direct binding does not preserve unused argument dependencies or gate input-independent computation"]}
    return {**models, "secondary": expanded}, plan, audit
