"""Checkpoint migration without importing the user inference graph.

Only standard checkpoint kernels execute. Startup resources remain unverified.
"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from annc_partition.merge.contract import base
from annc_partition.merge.namespace import VARIABLE_COLLECTIONS, VARIABLE_OPS, startup_refs


def equal_values(actual, expected):
    """Compare parameter values exactly, including floating bit patterns."""
    import numpy as np
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return False
    return np.array_equal(actual, expected) if actual.dtype.hasobject else actual.tobytes() == expected.tobytes()


def slice_shape(spec, full_shape):
    """Validate a TensorFlow shape-and-slice string against checkpoint metadata."""
    if not spec:
        return list(full_shape)
    try:
        dimensions, ranges = spec.rsplit(" ", 1)
        shape = [int(v) for v in dimensions.split()]
        parts = ranges.split(":")
        if shape != list(full_shape) or len(parts) != len(shape):
            raise ValueError("full shape or slice rank differs from checkpoint")
        sizes = []
        for extent, part in zip(shape, parts):
            start, size = (0, extent) if part == "-" else tuple(int(v) for v in part.split(","))
            if start < 0 or size < 0 or start + size > extent:
                raise ValueError("slice exceeds checkpoint dimensions")
            sizes.append(size)
        return sizes
    except (ValueError, TypeError) as exc:
        raise ValueError(f"invalid checkpoint slice {spec!r}: {exc}") from exc


def checkpoint_prefix(directory, tf):
    directory = directory.resolve()
    fixed = directory / "variables"
    candidate = fixed if Path(str(fixed) + ".index").is_file() else Path(tf.train.latest_checkpoint(str(directory)) or fixed)
    if not candidate.resolve().is_relative_to(directory):
        candidate = directory / candidate.name
    if not Path(str(candidate) + ".index").is_file():
        raise ValueError(f"checkpoint not found inside {directory}")
    return str(candidate)


class TensorIO:
    """Reuse one small CPU graph per dtype, keeping one tensor in memory at a time."""

    def __init__(self, tf):
        self.tf, self.sessions = tf, {}

    def _session(self, dtype):
        tf = self.tf
        if dtype not in self.sessions:
            graph = tf.Graph()
            with graph.as_default(), tf.device("/CPU:0"):
                p = tf.compat.v1.placeholder(tf.string, [])
                k = tf.compat.v1.placeholder(tf.string, [1])
                s = tf.compat.v1.placeholder(tf.string, [1])
                value = tf.raw_ops.RestoreV2(prefix=p, tensor_names=k, shape_and_slices=s,
                                            dtypes=[tf.as_dtype(dtype)])[0]
                save = tf.raw_ops.SaveV2(prefix=p, tensor_names=k, shape_and_slices=[""], tensors=[value])
            session = tf.compat.v1.Session(graph=graph, config=tf.compat.v1.ConfigProto(device_count={"GPU": 0}))
            self.sessions[dtype] = (session, p, k, s, value, save)
        return self.sessions[dtype]

    def read(self, prefix, key, spec, dtype):
        session, p, k, s, value, _ = self._session(dtype)
        return session.run(value, {p: prefix, k: [key], s: [spec]})

    def save(self, prefix, key, value, dtype):
        # Feeding the RestoreV2 output avoids reading the source again.
        session, p, k, _, tensor, save = self._session(dtype)
        session.run(save, {p: prefix, k: [key], tensor: value})

    def close(self):
        for session, *_ in self.sessions.values():
            session.close()


def _records(plan, tf, saved_model_pb2, meta):
    from tensorflow.core.framework import variable_pb2
    from annc_partition.merge.initialization import definitions
    from annc_partition.merge.recovery_worker import checkpoint_records

    by = {n.name: n for n in meta.graph_def.node}
    variables = {name for name, n in by.items() if n.op in VARIABLE_OPS}
    defined = definitions(meta).keys()
    if variables != defined:
        raise ValueError(f"variable definitions missing or stale: {sorted(variables ^ defined)}")
    records = {}
    for alias, source in sorted(plan["sources"].items()):
        targets = plan["targets"][alias]
        if not any(targets.values()):
            continue
        original = saved_model_pb2.SavedModel.FromString(Path(source).read_bytes()).meta_graphs[0]
        has_saver = bool(original.saver_def.restore_op_name)
        mappings = checkpoint_records(original, tf) if has_saver else {}
        shapes, types = {}, {}
        if has_saver:
            prefix = checkpoint_prefix(Path(source).parent / "variables", tf)
            reader = tf.train.load_checkpoint(prefix)
            shapes, types = reader.get_variable_to_shape_map(), reader.get_variable_to_dtype_map()
        local = {base(variable_pb2.VariableDef.FromString(raw).variable_name)
                 for raw in original.collection_def["local_variables"].bytes_list.value}
        for old, destinations in sorted(targets.items()):
            if not destinations:
                continue
            if old not in mappings and has_saver and old not in local:
                raise ValueError(f"no checkpoint mapping for {alias}::{old}")
            mapping = mappings.get(old)
            shape = None
            if mapping is not None:
                key, dtype = mapping["key"], mapping["dtype"]
                if key not in shapes or types[key] != tf.as_dtype(dtype):
                    raise ValueError(f"checkpoint key/dtype differs for {alias}::{old}")
                shape = slice_shape(mapping["slice_spec"], shapes[key])
            for target in destinations:
                node = by[target]
                if mapping is None:
                    if target not in definitions(meta) or not definitions(meta)[target].initializer_name:
                        raise ValueError(f"variable initializer missing for {target}")
                    record = dict(source=alias, variable=old, target=target, key=None, slice_spec="",
                                  dtype=node.attr["dtype"].type, shape=None, origin="declared_initializer")
                else:
                    if node.attr["dtype"].type != dtype or not tf.TensorShape(node.attr["shape"].shape).is_compatible_with(shape):
                        raise ValueError(f"checkpoint dtype/shape differs for {target}")
                    record = dict(source=alias, variable=old, target=target, **mapping, shape=shape, origin="checkpoint")
                if target in records and records[target] != record:
                    raise ValueError(f"conflicting checkpoint sources for {target}")
                records[target] = record
    if records.keys() != variables:
        raise ValueError(f"checkpoint coverage differs: {sorted(records.keys() ^ variables)}")
    return [records[name] for name in sorted(records)]


def _restore_graph(meta, records, tf):
    """Create standard Saver nodes in isolation; never import the inference graph."""
    from tensorflow.core.protobuf import saver_pb2
    existing = {n.name for n in meta.graph_def.node}
    prefix = "annc_parameters"
    while any(n == prefix or n.startswith(prefix + "/") for n in existing):
        prefix += "_"
    graph = tf.Graph()
    with graph.as_default():
        filename = tf.compat.v1.placeholder(tf.string, [], name=prefix + "/filename")
        if records:
            values = tf.raw_ops.RestoreV2(prefix=filename, tensor_names=[r["target"] for r in records],
                                        shape_and_slices=[""] * len(records),
                                        dtypes=[tf.as_dtype(r["dtype"]) for r in records], name=prefix + "/restore")
    added = list(graph.as_graph_def().node)
    by = {n.name: n for n in meta.graph_def.node}
    assignments, reads = [], []
    for i, (record, value) in enumerate(zip(records, values if records else [])):
        resource = by[record["target"]].op == "VarHandleOp"
        from tensorflow.core.framework import node_def_pb2
        assign = node_def_pb2.NodeDef(name=f"{prefix}/assign_{i}", op="AssignVariableOp" if resource else "Assign",
                                     input=[record["target"], value.name])
        assign.attr["dtype" if resource else "T"].type = record["dtype"]
        if not resource:
            assign.attr["validate_shape"].b = True
            assign.attr["use_locking"].b = True
        added.append(assign)
        assignments.append("^" + assign.name)
        if resource:
            read = node_def_pb2.NodeDef(name=f"{prefix}/read_{i}", op="ReadVariableOp", input=[record["target"]])
            read.attr["dtype"].type = record["dtype"]
            added.append(read)
            reads.append(read.name)
        else:
            reads.append(record["target"])
    from tensorflow.core.framework import node_def_pb2
    root = node_def_pb2.NodeDef(name=prefix + "/restore_all", op="NoOp", input=assignments)
    added.append(root)
    if records:
        # Reuse literal names/slices generated by RestoreV2 for the new save operation.
        restore = next(n for n in added if n.op == "RestoreV2")
        save = node_def_pb2.NodeDef(name=prefix + "/save", op="SaveV2", input=list(restore.input) + reads)
        save.attr["dtypes"].list.type.extend(r["dtype"] for r in records)
        added.append(save)
        identity = node_def_pb2.NodeDef(name=prefix + "/saved", op="Identity", input=[filename.name, "^" + save.name])
        identity.attr["T"].type = tf.string.as_datatype_enum
        added.append(identity)
        meta.saver_def.CopyFrom(saver_pb2.SaverDef(filename_tensor_name=filename.name,
                               save_tensor_name=identity.name + ":0", restore_op_name=root.name, version=saver_pb2.SaverDef.V2))
    else:
        meta.ClearField("saver_def")
    meta.graph_def.node.extend(added)
    return [n.name for n in added], reads


def migrate(plan, tf, saved_model_pb2, result):
    from tensorflow.core.framework import variable_pb2
    bundle = Path(plan["bundle"])
    saved = saved_model_pb2.SavedModel.FromString((bundle / "saved_model.pb").read_bytes())
    meta = saved.meta_graphs[0]
    result["stage"] = "parameter_plan"
    records = _records(plan, tf, saved_model_pb2, meta)
    from annc_partition.merge.initialization import initializer_values, normalize_startup
    result["stage"] = "startup_plan"
    startup = normalize_startup(meta, tf)
    io = TensorIO(tf)
    try:
        result["stage"] = "initialization"
        initialized = initializer_values(meta, records, plan, io, tf)
        with TemporaryDirectory(prefix=".checkpoint-", dir=bundle) as scratch:
            prefixes = []
            result["stage"] = "parameter_migration"
            for i, record in enumerate(records):
                if record["origin"] == "checkpoint":
                    source = checkpoint_prefix(Path(plan["sources"][record["source"]]).parent / "variables", tf)
                    value = io.read(source, record["key"], record["slice_spec"], record["dtype"])
                else:
                    value = initialized.pop(record["target"])
                    node = next(n for n in meta.graph_def.node if n.name == record["target"])
                    if not tf.TensorShape(node.attr["shape"].shape).is_compatible_with(value.shape):
                        raise ValueError(f"initializer shape differs for {record['target']}")
                    record["shape"] = list(value.shape)
                if list(value.shape) != record["shape"]:
                    raise ValueError(f"restored slice shape differs for {record['target']}")
                prefix = str(Path(scratch) / f"part_{i:06d}")
                io.save(prefix, record["target"], value, record["dtype"])
                prefixes.append(prefix)
                del value
            if prefixes:
                (bundle / "variables").mkdir()
                with tf.Graph().as_default(), tf.compat.v1.Session() as session:
                    session.run(tf.raw_ops.MergeV2Checkpoints(checkpoint_prefixes=prefixes,
                                destination_prefix=str(bundle / "variables/variables"), delete_old_dirs=False))
    finally:
        io.close()
    generated, reads = _restore_graph(meta, records, tf)
    # Output checkpoint keys identify individual variables, not source slice groups.
    for key in VARIABLE_COLLECTIONS:
        if key in meta.collection_def:
            collection = meta.collection_def[key].bytes_list
            for i, raw in enumerate(collection.value):
                variable = variable_pb2.VariableDef.FromString(raw)
                variable.ClearField("save_slice_info_def")
                collection.value[i] = variable.SerializeToString(deterministic=True)
    manifest = dict(records=records, generated_nodes=generated, read_tensors=reads,
                    startup_pending=startup)
    (bundle / "parameter-plan.json").write_text(json.dumps(manifest, sort_keys=True, indent=2), encoding="utf8")
    (bundle / "saved_model.pb").write_bytes(saved.SerializeToString(deterministic=True))
    result.update(parameter_checkpoint_written=True, source_restore_verified=True, variable_sources=records,
                  startup_verified=False, startup_pending=manifest["startup_pending"])


def verify_parameters(plan, tf, saved_model_pb2, result):
    bundle = Path(plan["bundle"])
    manifest = json.loads((bundle / "parameter-plan.json").read_text(encoding="utf8"))
    meta = saved_model_pb2.SavedModel.FromString((bundle / "saved_model.pb").read_bytes()).meta_graphs[0]
    graph_def = type(meta.graph_def)()
    generated = set(manifest["generated_nodes"])
    for node in meta.graph_def.node:
        if node.name in generated or node.op in VARIABLE_OPS:
            copy = graph_def.node.add()
            copy.CopyFrom(node)
            copy.device = "/CPU:0"
            if node.op in VARIABLE_OPS:
                copy.ClearField("input")
                copy.attr.pop("_class", None)
    io = TensorIO(tf)
    result["stage"] = "parameter_verification"
    try:
        from annc_partition.merge.initialization import initializer_values
        initialized = initializer_values(meta, manifest["records"], plan, io, tf)
        with tf.Graph().as_default() as graph:
            tf.import_graph_def(graph_def, name="")
            with tf.compat.v1.Session(graph=graph, config=tf.compat.v1.ConfigProto(device_count={"GPU": 0})) as session:
                if manifest["records"]:
                    session.run(meta.saver_def.restore_op_name, {meta.saver_def.filename_tensor_name: str(bundle / "variables/variables")})
                for record, read in zip(manifest["records"], manifest["read_tensors"]):
                    if record["origin"] == "checkpoint":
                        source = checkpoint_prefix(Path(plan["sources"][record["source"]]).parent / "variables", tf)
                        expected = io.read(source, record["key"], record["slice_spec"], record["dtype"])
                    else:
                        expected = initialized.pop(record["target"])
                    actual = session.run(read + ":0")
                    if not equal_values(actual, expected):
                        raise ValueError(f"parameter value differs for {record['target']}")
    finally:
        io.close()
    result.update(parameter_values_verified=True, parameter_restore_verified=True,
                  parameter_count=len(manifest["records"]), full_graph_imported=False)
