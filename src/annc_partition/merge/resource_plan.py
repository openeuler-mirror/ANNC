"""Evidence inventory for parameters, invocation-local state and external ops."""

from annc_partition.merge.contract import base, fail
from annc_partition.merge.facts import outputs
from annc_partition.merge.namespace import INIT_COLLECTIONS, VARIABLE_COLLECTIONS, VARIABLE_OPS, startup_refs


def closure(by, roots, stops=()):
    seen, pending = set(), list(roots)
    stops = set(stops)
    while pending:
        name = pending.pop()
        if name in seen or name in stops:
            continue
        if name not in by:
            fail("merge_resource_plan", name, "dependency does not exist")
        seen.add(name)
        pending.extend(base(r) for r in by[name].input)
    return seen


def plan_resources(model, config, dropped):
    from tensorflow.core.framework import variable_pb2
    from tensorflow.python.framework import op_def_registry

    by = {n.name: n for n in model.graph_def.node}
    variables = {n.name for n in by.values() if n.op in VARIABLE_OPS}
    entry = config["secondary_inputs"]
    live = closure(by, [base(config["secondary_output"])], [entry])
    recovering = config.get("_recover", False)
    lifecycle_roots = {base(r) for r in startup_refs(model.meta_graph)} if recovering else set()
    for key, collection in model.meta_graph.collection_def.items():
        if key in VARIABLE_COLLECTIONS:
            if collection.WhichOneof("kind") != "bytes_list":
                fail("merge_resource_plan", key, "variable collections must contain VariableDef messages")
            for raw in collection.bytes_list.value:
                variable = variable_pb2.VariableDef()
                try:
                    variable.ParseFromString(raw)
                except Exception as exc:
                    fail("merge_resource_plan", key, f"invalid VariableDef: {exc}")
                if variable.initializer_name:
                    lifecycle_roots.add(base(variable.initializer_name))
                if variable.snapshot_name:
                    lifecycle_roots.add(base(variable.snapshot_name))
        if not recovering and key in INIT_COLLECTIONS:
            if collection.WhichOneof("kind") == "node_list":
                if key in {"saved_model_main_op", "legacy_init_op"} and len(collection.node_list.value) != 1:
                    fail("merge_resource_plan", key, "expected one SavedModel initialization entry")
                lifecycle_roots.update(base(r) for r in collection.node_list.value)
    if model.meta_graph.HasField("saver_def"):
        saver = model.meta_graph.saver_def
        lifecycle_roots.update(base(r) for r in (saver.filename_tensor_name, saver.save_tensor_name, saver.restore_op_name) if r)
    lifecycle = closure(by, lifecycle_roots | variables)
    if lifecycle & set(dropped):
        fail("merge_resource_plan", entry, "initialization/restore depends on the removed invocation interface")
    functions = {f.signature.name for f in model.graph_def.library.function}
    external, persistent = [], []
    for name in sorted(live):
        node = by[name]
        if config.get("_recover") and node.op in {"HashTable", "HashTableV2", "LookupTableFind", "LookupTableFindV2"}:
            continue  # Explicit recovery supports standard read-only table lifecycle.
        definition = op_def_registry.get(node.op)
        if definition is None and node.op not in functions:
            external.append(name)
        elif definition is not None and node.op not in VARIABLE_OPS | {"Enter", "Exit", "Switch", "Merge", "NextIteration", "Identity", "IdentityN"} and not node.op.startswith("TensorArray"):
            if 20 in (outputs(node, {}) or []):
                persistent.append(name)
            if definition.is_stateful and node.op not in {
                    "ReadVariableOp", "VarIsInitializedOp", "Assign", "AssignVariableOp",
                    "AssignAdd", "AssignAddVariableOp", "AssignSub", "AssignSubVariableOp"}:
                external.append(name)
    external = sorted(set(external) | set(persistent))
    if external and config["external_resources"] == "reject":
        fail("merge_external_resource", external[0], "unresolved stateful/external operation; explicit preserve is only available for graph_only")
    if external and config["resources"] != "graph_only":
        fail("merge_external_resource", external[0], "unknown external resource semantics require graph_only or re-export")
    if variables and config["variable_policy"] == "auto":
        fail("merge_resource_policy", sorted(variables)[0], "parameter identity and update semantics require explicit share or isolate")
    if variables and config["variable_policy"] == "isolate" and config["resources"] != "graph_only":
        fail("merge_resource_policy", "isolate", "multiple checkpoint restore mappings require graph_only or re-export")
    shared = lifecycle if config["variable_policy"] == "share" else set()
    return shared, {
        "variable_policy": config["variable_policy"],
        "policy_source": "user_declaration" if variables else "no_parameter_variables",
        "parameter_nodes": sorted(variables),
        "shared_nodes": sorted(shared),
        "lifecycle_nodes": sorted(lifecycle),
        "temporary_resources": sorted(n.name for n in by.values() if n.name in live and n.op.startswith("TensorArray")),
        "external_operations": external,
        "other_resource_handles": persistent,
        "inference_writes": sorted(n.name for n in by.values() if n.name in live and
                                    n.op in {"Assign", "AssignVariableOp", "AssignAdd", "AssignAddVariableOp", "AssignSub", "AssignSubVariableOp"}),
        "external_policy": config["external_resources"],
        "runtime_verified": False,
    }
