"""Plan named-field boundaries from interface evidence, not operation names."""

from annc_partition.merge.contract import base, canonical, fail
from annc_partition.merge.facts import outputs, signature


def _names(node):
    value = node.attr.get("NameList")
    try:
        names = [s.decode("utf-8") for s in value.list.s] if value is not None else []
    except UnicodeError:
        fail("merge_boundary", node.name, "NameList must be UTF-8")
    if not names or any(not n for n in names) or len(set(names)) != len(names):
        fail("merge_boundary", node.name, "NameList needs nonempty unique field names")
    return names


def _output_types(node, catalog):
    types = outputs(node, catalog)
    if types is not None:
        return [t or None for t in types], "OpDef"
    # These attributes are supported interface declarations, not guesses from
    # tensor shapes or from the spelling of a custom operation's name.
    for key in ("OutputTypes", "T"):
        attr = node.attr.get(key)
        if attr is not None and attr.WhichOneof("value") == "list" and attr.list.type:
            return [int(t) or None for t in attr.list.type], key
    fail("merge_boundary", node.name, "output arity needs an OpDef or an explicit OutputTypes/T type list")


def _field_plan(call, entry, by, catalog):
    cn, raw_gn = _names(call), _names(entry)
    if len(cn) != len(call.input):
        fail("merge_boundary", call.name, "NameList must correspond to every data input")
    call_types, call_source = _output_types(call, catalog)
    entry_types, entry_source = _output_types(entry, catalog)
    if len(call_types) != 1:
        fail("merge_boundary", call.name, "single-return interface needs evidence of exactly one output")
    if len(entry_types) != len(raw_gn):
        fail("merge_boundary", entry.name, "output type count must agree with NameList")
    declared = call.attr.get("InputTypes")
    input_types = list(declared.list.type) if declared is not None else None
    if input_types is not None and len(input_types) != len(cn):
        fail("merge_boundary", call.name, "InputTypes count must agree with NameList")
    fields = dict(zip(cn, call.input))
    gn = raw_gn
    annotated = False
    # Exact field IDs win, including literal IDs containing colons. Interpret
    # :0/:1 annotations only when exact matching fails and a typed bijection can
    # be established; never strip an arbitrary suffix unconditionally.
    if not set(gn) <= set(cn):
        split = [name.rpartition(":") for name in gn]
        if not all(sep and field and flag in {"0", "1"} for field, sep, flag in split):
            fail("merge_boundary", entry.name, "unmatched fields; no supported annotation evidence")
        gn = [field for field, _, _ in split]
        if len(set(gn)) != len(gn):
            fail("merge_boundary", entry.name, "annotation normalization produces duplicate field names")
        if not set(gn) <= set(cn):
            fail("merge_boundary", entry.name, "callee fields are missing from caller")
        annotated = True
    extras = set(cn) - set(gn)
    if extras:
        if extras != {"batch_size"} or cn[0] != "batch_size":
            fail("merge_boundary", call.name, f"unmatched caller fields: {sorted(extras)}")
        ref = canonical(fields["batch_size"])
        dtype, shape = signature(by[base(ref)], ref, catalog)
        if dtype not in {3, 9} or shape != []:
            fail("merge_boundary", call.name, "batch_size exclusion requires a known scalar int32/int64 input")
        if input_types is not None and input_types[0] not in {0, dtype}:
            fail("merge_dtype", "batch_size", "caller InputTypes disagrees with its input tensor")
    field_evidence = []
    for i, name in enumerate(gn):
        ref = canonical(fields[name])
        observed, _ = signature(by[base(ref)], ref, catalog)
        observed = observed or None
        declared_type = (input_types[cn.index(name)] or None) if input_types is not None else None
        if declared_type is not None and observed is not None and declared_type != observed:
            fail("merge_dtype", name, "caller InputTypes disagrees with its input tensor")
        caller_type = declared_type if declared_type is not None else observed
        if caller_type is not None and entry_types[i] is not None and caller_type != entry_types[i]:
            fail("merge_dtype", entry.name + f":{i}", "named field types disagree")
        if annotated and (caller_type is None or entry_types[i] is None):
            fail("merge_boundary", name, "annotation normalization requires known compatible field types, even when unknown tensor signatures are allowed")
        field_evidence.append({"field": name, "callee_field": raw_gn[i], "caller_tensor": ref,
                               "caller_dtype": caller_type, "callee_dtype": entry_types[i],
                               "caller_dtype_source": "InputTypes" if declared_type is not None else ("tensor" if observed is not None else None)})
    evidence = {"caller_output_types": call_source, "callee_output_types": entry_source,
                "field_matching": "typed_annotations" if annotated else "exact",
                "fields": field_evidence,
                "batch_size": "known_integer_scalar" if extras else None}
    return fields, gn, extras, evidence


def plan_boundary(config, models, catalog, *, by=None):
    """Return generated bindings/deletions; never mutate the source graphs."""
    if by is None:
        by = {a: {n.name: n for n in m.graph_def.node} for a, m in models.items()}
    call = by["primary"].get(config["primary_call"])
    entry = by["secondary"].get(config["secondary_inputs"])
    if call is None:
        fail("merge_boundary", config["primary_call"], "caller boundary node does not exist")
    if entry is None:
        fail("merge_boundary", config["secondary_inputs"], "callee boundary node does not exist")
    if any(r.startswith("^") for n in (call, entry) for r in n.input):
        fail("merge_control", call.name, "boundary control dependencies cannot be inferred")
    fields, gn, extras, evidence = _field_plan(call, entry, by["primary"], catalog)
    bindings = [{"replace": f"secondary::{entry.name}:{i}",
                 "with": "primary::" + canonical(fields[name])} for i, name in enumerate(gn)]
    bindings.append({"replace": f"primary::{call.name}:0",
                     "with": "secondary::" + config["secondary_output"]})
    drops = {"primary": [call.name], "secondary": [entry.name]}
    nodes = by["secondary"]
    deleted = {entry.name}
    # Delete only exclusive, stateless input preparation. Shared/stateful/unknown
    # ancestors survive; a resulting name collision must fail in the core engine.
    protected = {base(config["secondary_output"])}
    meta = models["secondary"].meta_graph
    for collection in meta.collection_def.values():
        if collection.WhichOneof("kind") == "node_list":
            protected.update(base(r) for r in collection.node_list.value)
    if meta.HasField("saver_def"):
        protected.update(base(r) for r in (meta.saver_def.filename_tensor_name,
                         meta.saver_def.save_tensor_name, meta.saver_def.restore_op_name) if r)
    protected.update(base(a.tensor_info.name) for a in meta.asset_file_def)
    candidates = {base(r) for r in entry.input}
    while candidates:
        progressed = set()
        for name in sorted(candidates):
            node = nodes[name]
            if name in protected or node.op not in {"Pack", "Placeholder", "Const", "Identity"}:
                continue
            if any(r.startswith("^") for r in node.input):
                continue
            if any(n.name not in deleted and any(base(r) == name for r in n.input) for n in nodes.values()):
                continue
            deleted.add(name)
            progressed.add(name)
        if not progressed:
            break
        candidates -= progressed
        candidates.update(base(r) for name in progressed for r in nodes[name].input if base(r) not in deleted)
    drops["secondary"] = sorted(deleted)
    return {"bindings": bindings, "drop_nodes": drops,
            "protocol": "named_fields_single_return",
            "boundary_evidence": evidence,
            "auxiliary_fields": sorted(extras)}
