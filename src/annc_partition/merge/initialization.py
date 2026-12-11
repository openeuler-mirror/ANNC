"""Evaluate declared variable initializers in an isolated standard-op graph."""

from pathlib import Path

from annc_partition.merge.contract import base
from annc_partition.merge.namespace import VARIABLE_COLLECTIONS, VARIABLE_OPS, INIT_SIGNATURE, startup_refs


def definitions(meta):
    from tensorflow.core.framework import variable_pb2
    from google.protobuf.message import DecodeError
    result = {}
    for key in sorted(VARIABLE_COLLECTIONS):
        if key not in meta.collection_def:
            continue
        for raw in meta.collection_def[key].bytes_list.value:
            try:
                variable = variable_pb2.VariableDef.FromString(raw)
            except DecodeError as exc:
                raise ValueError(f"invalid VariableDef in collection {key}") from exc
            name = base(variable.variable_name)
            if name in result and result[name] != variable:
                raise ValueError(f"conflicting VariableDef for {name} in collection {key}")
            result[name] = variable
    return result


def dependencies(by, roots, *, stop_variables=True):
    seen, pending = set(), list(roots)
    while pending:
        name = base(pending.pop())
        if name in seen:
            continue
        if name not in by:
            raise ValueError(f"missing initialization dependency {name}")
        seen.add(name)
        if not stop_variables or by[name].op not in VARIABLE_OPS:
            pending.extend(by[name].input)
    return seen


def initializer_functions(nodes, library):
    """Copy the transitive pure function closure; reject state and resource captures."""
    from tensorflow.python.framework import op_def_registry
    from tensorflow.core.framework.types_pb2 import DT_RESOURCE
    by = {f.signature.name: f for f in library.function}

    def references(node):
        names = {node.op} if node.op in by else set()
        for attr in node.attr.values():
            if attr.HasField("func"):
                names.add(attr.func.name)
            names.update(f.name for f in attr.list.func)
        return names

    needed, pending = set(), [name for node in nodes for name in references(node)]
    while pending:
        name = pending.pop()
        if name in needed:
            continue
        if name not in by:
            raise ValueError(f"missing initializer function {name}")
        function = by[name]
        if function.signature.is_stateful or any(arg.is_ref or arg.type == DT_RESOURCE for arg in function.signature.input_arg):
            raise ValueError(f"initializer function requires unsupported state {name}")
        needed.add(name)
        for node in function.node_def:
            definition = op_def_registry.get(node.op)
            if node.op not in by and (definition is None or definition.is_stateful):
                raise ValueError(f"initializer function requires unsupported state {name}::{node.name}")
            pending.extend(references(node))
    result = type(library)()
    result.function.extend(by[name] for name in sorted(needed))
    return result


def initializer_values(meta, records, plan, io, tf):
    from tensorflow.python.framework import op_def_registry
    from annc_partition.merge.parameter_recovery import checkpoint_prefix
    pending = {r["target"]: r for r in records if r["origin"] == "declared_initializer"}
    if not pending:
        return {}
    by = {n.name: n for n in meta.graph_def.node}
    defs = definitions(meta)
    closures = {name: dependencies(by, [defs[name].initializer_name]) for name in pending}
    needed = set().union(*closures.values())
    assets = {base(a.tensor_info.name) for a in meta.asset_file_def}
    if assets & needed:
        raise ValueError("asset-backed variable state requires a relocation-aware implementation")
    variables = {name for name in needed if by[name].op in VARIABLE_OPS}
    graph_def = type(meta.graph_def)()
    graph_def.versions.CopyFrom(meta.graph_def.versions)
    graph_def.library.CopyFrom(initializer_functions([by[name] for name in needed], meta.graph_def.library))
    functions = {f.signature.name for f in graph_def.library.function}
    allowed = VARIABLE_OPS | {"Assign", "AssignVariableOp", "ReadVariableOp", "VarIsInitializedOp"}
    for name in sorted(needed):
        node = by[name]
        definition = op_def_registry.get(node.op)
        if (definition is None and node.op not in functions) or node.op == "Placeholder" or (definition is not None and definition.is_stateful and node.op not in allowed):
            raise ValueError(f"initializer requires unsupported state {name} ({node.op})")
        copy = graph_def.node.add()
        copy.CopyFrom(node)
        copy.device = "/CPU:0"
        if node.op in VARIABLE_OPS:
            copy.ClearField("input")
            copy.attr.pop("_class", None)
    restored = set()
    values = {}
    with tf.Graph().as_default() as graph:
        tf.import_graph_def(graph_def, name="")
        with tf.compat.v1.Session(graph=graph, config=tf.compat.v1.ConfigProto(device_count={"GPU": 0})) as session:
            for record in records:
                name = record["target"]
                if name not in variables or record["origin"] != "checkpoint":
                    continue
                prefix = checkpoint_prefix(Path(plan["sources"][record["source"]]).parent / "variables", tf)
                value = io.read(prefix, record["key"], record["slice_spec"], record["dtype"])
                tensor = graph.get_tensor_by_name(name + ":0")
                feed = tf.compat.v1.placeholder(tf.as_dtype(record["dtype"]), value.shape)
                assign = tf.raw_ops.AssignVariableOp(resource=tensor, value=feed) if by[name].op == "VarHandleOp" else tf.compat.v1.assign(tensor, feed)
                session.run(assign, {feed: value})
                restored.add(name)
            while pending:
                ready = sorted(name for name in pending if (closures[name] & variables) - {name} <= restored)
                if not ready:
                    raise ValueError(f"unresolved variable initializer dependencies: {sorted(pending)}")
                for name in ready:
                    for dependency in closures[name]:
                        node = by[dependency]
                        if node.op in {"Assign", "AssignVariableOp"} and base(node.input[0]) != name:
                            raise ValueError(f"initializer would overwrite restored variable state: {name}")
                    session.run(defs[name].initializer_name)
                    tensor = graph.get_tensor_by_name(name + ":0")
                    read = tf.raw_ops.ReadVariableOp(resource=tensor, dtype=tf.as_dtype(pending[name]["dtype"])) if by[name].op == "VarHandleOp" else tf.identity(tensor)
                    values[name] = session.run(read)
                    restored.add(name)
                    del pending[name]
    return values


def normalize_startup(meta, tf):
    """Remove legacy variable initialization without executing table/resource startup."""
    from tensorflow.python.framework import op_def_registry
    roots = list(startup_refs(meta))
    by = {n.name: n for n in meta.graph_def.node}
    standard = INIT_SIGNATURE in meta.signature_def or "saved_model_main_op" in meta.collection_def
    if "saved_model_main_op" in meta.collection_def:
        roots = sorted(set(roots) | set(meta.collection_def["saved_model_main_op"].node_list.value))
    standard_needed = dependencies(by, roots) if standard else set()
    if "serving_init_op" in meta.collection_def:
        roots = sorted(set(roots) | set(meta.collection_def["serving_init_op"].node_list.value))
    needed = dependencies(by, roots)
    assets = {base(a.tensor_info.name) for a in meta.asset_file_def}
    if any(assets.intersection(map(base, by[name].input)) for name in by.keys() - needed):
        raise ValueError("asset used outside startup requires relocation-aware re-export")
    setup = dependencies(by, [v.initializer_name for v in definitions(meta).values() if v.initializer_name])
    tables = {"InitializeTable", "InitializeTableV2", "InitializeTableFromTextFile", "InitializeTableFromTextFileV2", "LookupTableImport", "LookupTableImportV2"}
    allowed = tables | VARIABLE_OPS | {"ReadVariableOp", "VarIsInitializedOp", "HashTable", "HashTableV2", "ReadFile"}
    relevant = needed - (setup - standard_needed)
    unknown = False
    for name in sorted(relevant):
        node = by[name]
        definition = op_def_registry.get(node.op)
        if definition is None:
            unknown = True
        elif definition.is_stateful and node.op not in allowed:
            raise ValueError(f"unsupported startup side effect {name} ({node.op})")
    targets = roots if unknown else [n for n in sorted(relevant) if by[n].op in tables]
    actual = dependencies(by, targets, stop_variables=False)
    if any(by[n].op in {"Assign", "AssignVariableOp", "AssignAdd", "AssignAddVariableOp", "AssignSub", "AssignSubVariableOp"} for n in actual):
        raise ValueError("startup may overwrite restored variable state through retained dependencies")
    if unknown:
        return roots  # Preserve custom startup; only an explicit full load can verify it.
    from tensorflow.core.framework import node_def_pb2
    name = "annc_startup"
    while name in by:
        name += "_"
    meta.graph_def.node.append(node_def_pb2.NodeDef(name=name, op="NoOp", input=["^" + n for n in targets]))
    for key in ("serving_init_op", "legacy_init_op", "saved_model_main_op", "table_initializer"):
        meta.collection_def.pop(key, None)
    meta.collection_def["saved_model_main_op"].node_list.value.append(name)
    signature = meta.signature_def[INIT_SIGNATURE]
    signature.Clear()
    signature.outputs[INIT_SIGNATURE].name = name
    return [name]
