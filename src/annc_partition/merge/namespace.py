"""Rename understood GraphDef references without interpreting opaque strings."""

import copy

from annc_partition.merge.contract import base, fail

VARIABLE_COLLECTIONS = {"variables", "trainable_variables", "local_variables", "model_variables", "moving_average_variables"}
VARIABLE_OPS = {"Variable", "VariableV2", "VarHandleOp"}
INIT_SIGNATURE = "__saved_model_init_op"
SAVED_MODEL_INIT_COLLECTIONS = ("saved_model_main_op", "legacy_init_op")
INIT_COLLECTIONS = (*SAVED_MODEL_INIT_COLLECTIONS, "serving_init_op", "table_initializer")


def startup_refs(meta):
    """Select the SavedModel loader entry, falling back to legacy ANNC roots."""
    if INIT_SIGNATURE in meta.signature_def:
        signature = meta.signature_def[INIT_SIGNATURE]
        info = signature.outputs.get(INIT_SIGNATURE)
        if signature.inputs or len(signature.outputs) != 1 or info is None or not info.name:
            fail("merge_recovery_metadata", INIT_SIGNATURE, "expected one named initialization entry and no inputs")
        return [info.name]
    for key in SAVED_MODEL_INIT_COLLECTIONS:
        if key in meta.collection_def:
            values = meta.collection_def[key].node_list.value
            if len(values) != 1:
                fail("merge_recovery_metadata", key, "expected one SavedModel initialization entry")
            return list(values)
    return [ref for key in INIT_COLLECTIONS[2:] if key in meta.collection_def
            for ref in meta.collection_def[key].node_list.value]


def normalize_startup(meta):
    roots = startup_refs(meta)
    standard = INIT_SIGNATURE in meta.signature_def or any(key in meta.collection_def for key in SAVED_MODEL_INIT_COLLECTIONS)
    for key in INIT_COLLECTIONS:
        meta.collection_def.pop(key, None)
    if roots:
        key = SAVED_MODEL_INIT_COLLECTIONS[0] if standard else "serving_init_op"
        meta.collection_def[key].node_list.value.extend(roots)


def isolate_resource_names(primary, secondary):
    """Keep source-local aliases while separating known C/G runtime resources."""
    creators = VARIABLE_OPS | {"HashTable", "HashTableV2"}
    def identity(node):
        return (node.attr["container"].s if "container" in node.attr else b"",
                node.attr["shared_name"].s if "shared_name" in node.attr and node.attr["shared_name"].s else node.name.encode())
    occupied = {identity(n) for n in primary if n.op in creators}
    groups = {}
    for node in secondary:
        implicit = node.op in {"Variable", "VariableV2"} or (
            node.op in {"HashTable", "HashTableV2"} and "use_node_name_sharing" in node.attr and node.attr["use_node_name_sharing"].b)
        if node.op in creators and (("shared_name" in node.attr and node.attr["shared_name"].s) or implicit):
            groups.setdefault(identity(node), []).append(node)
    reserved = occupied | {identity(n) for n in secondary if n.op in creators}
    changes = []
    for key, nodes in sorted(groups.items()):
        if key not in occupied:
            continue
        container, old = key
        index = 1
        while (container, old + f"__annc_{index}".encode()) in reserved:
            index += 1
        new = old + f"__annc_{index}".encode()
        reserved.add((container, new))
        for node in nodes:
            node.attr["shared_name"].s = new
        changes.append({"nodes": sorted(n.name for n in nodes), "container": container.decode("utf8", errors="backslashreplace"),
                        "old": old.decode("utf8", errors="backslashreplace"), "new": new.decode("utf8", errors="backslashreplace")})
    return changes


def rewrite_variable(variable, transform):
    """Rewrite the documented graph references in a VariableDef in place."""
    for field in ("variable_name", "initial_value_name", "initializer_name", "snapshot_name"):
        ref = getattr(variable, field)
        if ref:
            setattr(variable, field, transform(ref))


def unpack_assets(meta, code):
    """Normalize standard Any<AssetFileDef> declarations before reference edits."""
    from tensorflow.core.protobuf import meta_graph_pb2
    collection = meta.collection_def.get("saved_model_assets")
    if collection is not None and collection.WhichOneof("kind") == "any_list":
        for packed in collection.any_list.value:
            asset = meta_graph_pb2.AssetFileDef()
            if not packed.Unpack(asset):
                fail(code, "saved_model_assets", "expected AssetFileDef Any messages")
            meta.asset_file_def.add().CopyFrom(asset)
        del meta.collection_def["saved_model_assets"]


def merge_collections(target, source, seen):
    """Union known collections; variable identity is its final graph name."""
    from tensorflow.core.framework import variable_pb2
    for key, collection in source.collection_def.items():
        kind = collection.WhichOneof("kind")
        if kind:
            values = getattr(target.collection_def[key], kind).value
            identities = seen.setdefault(key, set())
            for raw in getattr(collection, kind).value:
                identity = variable_pb2.VariableDef.FromString(raw).variable_name if key in VARIABLE_COLLECTIONS and kind == "bytes_list" else raw
                if identity not in identities:
                    values.append(raw)
                    identities.add(identity)


def mapped_ref(ref, names):
    """Keep operation/tensor/control syntax, replacing only the operation part."""
    if not ref:
        return ref
    old = base(ref)
    if old not in names:
        fail("merge_namespace", ref, "reference is outside the declared graph")
    prefix = "^" if ref.startswith("^") else ""
    suffix = ref[len(prefix) + len(old):]
    return prefix + names[old] + suffix


def rename_node(node, names, scope, functions, *, resource_identity=False):
    result = copy.deepcopy(node)
    result.name = names[node.name]
    result.input[:] = [mapped_ref(r, names) for r in node.input]
    if result.op in functions:
        result.op = functions[result.op]
    for value in result.attr.values():
        if value.WhichOneof("value") == "func" and value.func.name in functions:
            value.func.name = functions[value.func.name]
        for fn in value.list.func:
            if fn.name in functions:
                fn.name = functions[fn.name]
    labels = result.attr.get("_class")
    if labels is not None:
        labels.list.s[:] = [b"loc:@" + names.get(v[5:].decode(), scope + "/" + v[5:].decode()).encode()
                           if v.startswith(b"loc:@") else v for v in labels.list.s]
    frame = result.attr.get("frame_name")
    if frame is not None and frame.s:
        frame.s = (scope + "/").encode() + frame.s
    # Renaming a node alone does not isolate a named runtime resource.
    if resource_identity:
        shared = result.attr.get("shared_name")
        if shared is not None and shared.s:
            shared.s = (scope + "/").encode() + shared.s
    return result


def rename_library(library, scope):
    """Functions keep local argument names; only global function identities move."""
    from tensorflow.python.framework import op_def_registry
    result = copy.deepcopy(library)
    functions = {fn.signature.name: "annc_" + scope.encode().hex() + "__" + fn.signature.name
                 for fn in library.function}
    for fn in result.function:
        fn.signature.name = functions[fn.signature.name]
        for node in fn.node_def:
            definition = op_def_registry.get(node.op)
            if definition is not None and definition.is_stateful:
                fail("merge_function_resource", fn.signature.name, "stateful function bodies require a lifecycle adapter or re-export")
            if node.op in functions:
                node.op = functions[node.op]
            for value in node.attr.values():
                if value.WhichOneof("value") == "func" and value.func.name in functions:
                    value.func.name = functions[value.func.name]
                for item in value.list.func:
                    if item.name in functions:
                        item.name = functions[item.name]
            if "shared_name" in node.attr and node.attr["shared_name"].s:
                fail("merge_function_resource", fn.signature.name, "named function resources need re-export or an explicit adapter")
    for gradient in result.gradient:
        gradient.function_name = functions.get(gradient.function_name, gradient.function_name)
        gradient.gradient_func = functions.get(gradient.gradient_func, gradient.gradient_func)
    if result.registered_gradients:
        fail("merge_function_resource", scope, "registered custom gradients require an explicit naming adapter")
    return result, functions


def _context(message, names, scope, transform=None):
    """Rewrite the documented Cond/WhileContext protobuf, including map keys."""
    rewrite = transform or (lambda s: mapped_ref(s, names))
    for field, value in list(message.ListFields()):
        if field.name == "external_values":
            rewritten = {rewrite(k): rewrite(v) for k, v in value.items()}
            value.clear()
            value.update(rewritten)
        elif field.type == field.TYPE_MESSAGE:
            if field.is_repeated:
                for child in value:
                    _context(child, names, scope, transform)
            else:
                _context(value, names, scope, transform)
        elif field.type == field.TYPE_STRING:
            convert = (lambda s: scope + "/" + s if scope and s else s) if field.name == "context_name" else rewrite
            if field.is_repeated:
                value[:] = [convert(s) for s in value]
            else:
                setattr(message, field.name, convert(value))


def bind_contexts(meta, transform):
    """Resolve removed boundary ports inside already-namespaced contexts."""
    from tensorflow.core.protobuf import control_flow_pb2
    for key, cls in (("cond_context", control_flow_pb2.CondContextDef), ("while_context", control_flow_pb2.WhileContextDef)):
        collection = meta.collection_def.get(key)
        if collection is None or collection.WhichOneof("kind") != "bytes_list":
            continue
        values = []
        for raw in collection.bytes_list.value:
            context = cls.FromString(raw)
            _context(context, {}, None, transform)
            values.append(context.SerializeToString(deterministic=True))
        collection.bytes_list.value[:] = values


def rename_metadata(meta, rewrite, scope, *, discard_opaque, recover_assets=False):
    """Known collections are decoded by schema; unknown collections need consent."""
    from tensorflow.core.framework import variable_pb2
    from tensorflow.core.protobuf import control_flow_pb2
    from google.protobuf.message import DecodeError

    discarded = []
    if recover_assets:
        unpack_assets(meta, "merge_metadata")
        normalize_startup(meta)
    for key, collection in list(meta.collection_def.items()):
        kind = collection.WhichOneof("kind")
        if kind == "node_list":
            collection.node_list.value[:] = list(map(rewrite, collection.node_list.value))
        elif kind == "bytes_list" and key in VARIABLE_COLLECTIONS | {"cond_context", "while_context"}:
            values = []
            for raw in collection.bytes_list.value:
                cls = variable_pb2.VariableDef if key in VARIABLE_COLLECTIONS else (
                    control_flow_pb2.CondContextDef if key == "cond_context" else control_flow_pb2.WhileContextDef)
                value = cls()
                try:
                    value.ParseFromString(raw)
                    if key in VARIABLE_COLLECTIONS:
                        rewrite_variable(value, rewrite)
                    else:
                        _context(value, {}, scope, rewrite)
                except (DecodeError, ValueError, UnicodeError) as exc:
                    fail("merge_metadata", key, f"cannot decode known metadata: {exc}")
                values.append(value.SerializeToString(deterministic=True))
            collection.bytes_list.value[:] = values
        elif discard_opaque:
            discarded.append(key)
            del meta.collection_def[key]
        else:
            fail("merge_metadata", key, "opaque secondary collection cannot be safely renamed; explicit discard required")
    if meta.HasField("saver_def"):
        for field in ("filename_tensor_name", "save_tensor_name", "restore_op_name"):
            ref = getattr(meta.saver_def, field)
            if ref:
                setattr(meta.saver_def, field, rewrite(ref))
    for asset in meta.asset_file_def:
        asset.tensor_info.name = rewrite(asset.tensor_info.name)
    meta.ClearField("signature_def")
    return discarded
