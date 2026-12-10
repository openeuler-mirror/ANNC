"""Isolated TensorFlow state export and fresh-process bundle verification."""

import json
from pathlib import Path
import sys

from annc_partition.merge.contract import base
from annc_partition.merge.namespace import INIT_SIGNATURE, VARIABLE_COLLECTIONS, VARIABLE_OPS
from annc_partition.merge.resource_plan import closure


def _checkpoint_keys(meta, tf):
    """Read actual RestoreV2 -> assignment mappings; SaveV2 is not a restore contract."""
    by = {n.name: n for n in meta.graph_def.node}
    reachable = closure(by, [base(meta.saver_def.restore_op_name)])
    allowed = VARIABLE_OPS | {"NoOp", "Assign", "AssignVariableOp", "RestoreV2", "Identity", "Enter",
                              "Const", "Placeholder", "PlaceholderWithDefault"}
    for name in sorted(reachable):
        if by[name].op not in allowed:
            raise ValueError(f"unsupported checkpoint restore operation {name} ({by[name].op})")
    def producer(ref):
        visited = set()
        while by[base(ref)].op in {"Identity", "Enter"}:
            if base(ref) in visited:
                raise ValueError("checkpoint restore producer is cyclic")
            visited.add(base(ref))
            ref = by[base(ref)].input[0]
        return ref
    restored = {}
    for name in sorted(reachable):
        op = by[name]
        if op.op != "RestoreV2":
            continue
        constants = [by[base(producer(r))] for r in op.input[1:3]]
        if any(n.op != "Const" or n.attr["value"].tensor.dtype != tf.string.as_datatype_enum for n in constants):
            raise ValueError("RestoreV2 names/slices require literal string constants")
        keys, slices = [tf.make_ndarray(n.attr["value"].tensor).reshape(-1) for n in constants]
        if len(keys) != len(slices) or len(keys) != len(op.attr["dtypes"].list.type):
            raise ValueError("invalid RestoreV2 names/slices mapping")
        if any(slices):
            raise ValueError("partitioned tensor slice recovery requires an explicit implementation")
        restored[name] = [key.decode("utf8") for key in keys]
    if not restored:
        raise ValueError("supported recovery requires a RestoreV2 variable mapping")
    result, used = {}, set()
    for name in sorted(reachable):
        op = by[name]
        if op.op not in {"Assign", "AssignVariableOp"}:
            continue
        variable, value = [producer(r) for r in op.input[:2]]
        parts = value.rsplit(":", 1)
        port = int(parts[1]) if len(parts) == 2 else 0
        if by[base(variable)].op not in VARIABLE_OPS or base(value) not in restored or port >= len(restored[base(value)]):
            raise ValueError(f"unsupported checkpoint restore assignment {name}")
        key = restored[base(value)][port]
        variable = base(variable)
        if variable in result and result[variable] != key:
            raise ValueError(f"ambiguous checkpoint keys for {variable}")
        result[variable] = key
        used.add((base(value), port))
    if used != {(name, i) for name, keys in restored.items() for i in range(len(keys))}:
        raise ValueError("RestoreV2 outputs require explicit variable assignments")
    return result


def _startup(meta, graph, variables, by):
    variable_setup = closure(by, [v.initializer.name for v in variables.values()])
    standard = closure(by, map(base, meta.collection_def["saved_model_main_op"].node_list.value))
    startup_dependencies = standard | closure(by, map(base, meta.collection_def["serving_init_op"].node_list.value))
    assets = {base(asset.tensor_info.name) for asset in meta.asset_file_def}
    if assets & variable_setup:
        raise ValueError("asset-backed variable state requires a relocation-aware implementation")
    if any(assets.intersection(map(base, by[name].input)) for name in by.keys() - startup_dependencies):
        raise ValueError("asset used outside startup requires relocation-aware re-export")
    tables = {"InitializeTable", "InitializeTableV2", "InitializeTableFromTextFile", "InitializeTableFromTextFileV2",
              "LookupTableImport", "LookupTableImportV2"}
    allowed = tables | VARIABLE_OPS | {"ReadVariableOp", "VarIsInitializedOp", "HashTable", "HashTableV2", "ReadFile"}
    # Only the legacy collections may repeat initialization already handled by restore.
    operations = [graph.get_operation_by_name(n) for n in sorted(startup_dependencies - (variable_setup - standard))]
    for op in operations:
        if op.op_def.is_stateful and op.type not in allowed:
            raise ValueError(f"unsupported startup side effect {op.name} ({op.type})")
    return [op for op in operations if op.type in tables]


def _export(plan, tf, saved_model_pb2, result):
    from tensorflow.core.framework import variable_pb2
    bundle = Path(plan["bundle"])
    saved = saved_model_pb2.SavedModel.FromString((bundle / "saved_model.pb").read_bytes())
    meta = saved.meta_graphs[0]
    by = {n.name: n for n in meta.graph_def.node}
    scopes = {name.split("/", 1)[0] for name in by}
    prefix = "annc_bundle"
    while prefix in scopes:
        prefix += "_"
    graph = tf.Graph()
    result["stage"] = "import"
    with graph.as_default():
        tf.compat.v1.train.import_meta_graph(meta, clear_devices=False)
        variables = {v.op.name: v for key in sorted(VARIABLE_COLLECTIONS)
                     for v in graph.get_collection(key) if hasattr(v, "initializer")}
        roots = {n.name for n in meta.graph_def.node if n.op in VARIABLE_OPS}
        if roots != variables.keys():
            raise ValueError(f"variable definitions missing for {sorted(roots - variables.keys())}")
        resource_types = VARIABLE_OPS | {"HashTable", "HashTableV2", "TensorArrayV3", "TensorArray", "Identity", "IdentityN", "Enter", "Exit", "Switch", "Merge", "NextIteration"}
        for op in graph.get_operations():
            if any(t.dtype == tf.resource for t in op.outputs) and op.type not in resource_types:
                raise ValueError(f"unsupported persistent resource {op.name} ({op.type})")
        startup = _startup(meta, graph, variables, by)
        feeds = {a.tensor_info.name: str(bundle / "assets" / a.filename) for a in meta.asset_file_def}
        provenance, pending, bootstrap = [], {}, set()
        initialized = set()
        with tf.compat.v1.Session(graph=graph, config=tf.compat.v1.ConfigProto(allow_soft_placement=True)) as session:
            result["stage"] = "restore"
            for alias, path in plan["sources"].items():
                original = saved_model_pb2.SavedModel.FromString(Path(path).read_bytes()).meta_graphs[0]
                targets = plan["targets"][alias]
                if not targets:
                    continue
                local_names = {base(variable_pb2.VariableDef.FromString(raw).variable_name)
                               for raw in original.collection_def["local_variables"].bytes_list.value}
                reader, keys = None, {}
                if original.saver_def.restore_op_name:
                    directory = Path(path).resolve().parent / "variables"
                    fixed = directory / "variables"
                    checkpoint_prefix = str(fixed) if Path(str(fixed) + ".index").is_file() else (tf.train.latest_checkpoint(str(directory)) or str(fixed))
                    if not Path(checkpoint_prefix).resolve().is_relative_to(directory.resolve()):
                        relocated = directory / Path(checkpoint_prefix).name
                        if not Path(str(relocated) + ".index").is_file():
                            raise ValueError("checkpoint prefix must remain inside the source variables directory")
                        checkpoint_prefix = str(relocated)
                    reader = tf.train.load_checkpoint(checkpoint_prefix)
                    keys = _checkpoint_keys(original, tf)
                for old, destinations in targets.items():
                    key = keys.get(old)
                    if reader is not None and key is None and old not in local_names:
                        raise ValueError(f"no checkpoint mapping for {alias}::{old}")
                    if key is not None:
                        value = reader.get_tensor(key)
                    for name in destinations:
                        variable = variables[name]
                        if key is not None:
                            if reader.get_variable_to_dtype_map()[key] != variable.dtype.base_dtype:
                                raise ValueError(f"checkpoint dtype differs for {name}")
                            if not variable.shape.is_compatible_with(value.shape):
                                raise ValueError(f"checkpoint shape differs for {name}")
                            with tf.name_scope(prefix + "/bootstrap_assign"):
                                placeholder = tf.compat.v1.placeholder(variable.dtype.base_dtype, variable.shape)
                                assign = variable.assign(placeholder, read_value=False)
                            bootstrap.update((placeholder.op.name, assign.name if isinstance(assign, tf.Operation) else assign.op.name))
                            session.run(assign, {placeholder: value})
                            initialized.add(name)
                        else:
                            dependencies = closure(by, [variable.initializer.name])
                            for dependency in dependencies:
                                op = graph.get_operation_by_name(dependency)
                                if op.op_def.is_stateful and op.type not in VARIABLE_OPS | {"Assign", "AssignVariableOp", "ReadVariableOp", "VarIsInitializedOp"}:
                                    raise ValueError(f"initializer requires unsupported state {dependency}")
                            pending[name] = dependencies
                        provenance.append({"source": alias, "variable": old, "target": name,
                                           "origin": "checkpoint" if key is not None else "declared_initializer"})
            while pending:
                ready = sorted(name for name, deps in pending.items() if (deps & variables.keys()) - {name} <= initialized)
                if not ready:
                    raise ValueError(f"unresolved variable initializer dependencies: {sorted(pending)}")
                for name in ready:
                    if any(variables[n].initializer.name in pending[name] for n in initialized):
                        raise ValueError(f"initializer would overwrite restored variable state: {name}")
                    session.run(variables[name].initializer, feeds)
                    initialized.add(name)
                    del pending[name]
            result.update(source_restore_verified=True, variable_sources=provenance, stage="initialize")
            session.run(startup, feeds)
            main = tf.group(*startup, name=prefix + "/startup")
            saver = tf.compat.v1.train.Saver(var_list={n: v for n, v in sorted(variables.items())}, name=prefix + "/save") if variables else None
            result.update(startup_operation=main.name, stage="export")
            if saver:
                (bundle / "variables").mkdir(exist_ok=True)
                saver.save(session, str(bundle / "variables" / "variables"), write_meta_graph=False, write_state=False)
                meta.saver_def.CopyFrom(saver.as_saver_def())
            else:
                meta.ClearField("saver_def")
            meta.graph_def.CopyFrom(graph.as_graph_def())
            # Bootstrap assignments are used only to construct the new checkpoint.
            kept = [n for n in meta.graph_def.node if n.name not in bootstrap]
            if any(base(ref) in bootstrap for n in kept for ref in n.input):
                raise ValueError("exported graph references bootstrap assignments")
            del meta.graph_def.node[:]
            meta.graph_def.node.extend(kept)
            meta.collection_def.pop("serving_init_op", None)
            meta.collection_def["saved_model_main_op"].node_list.value[:] = [main.name]
            init = meta.signature_def[INIT_SIGNATURE]
            init.Clear()
            init.outputs[INIT_SIGNATURE].name = main.name
            (bundle / "saved_model.pb").write_bytes(saved.SerializeToString(deterministic=True))


def _validation_input(value, dtype, subject, np):
    numpy_dtype = dtype.as_numpy_dtype
    values = np.asarray(value, dtype=object).flat
    if dtype.is_integer:
        limits = np.iinfo(numpy_dtype)
        valid = all(type(v) is int and limits.min <= v <= limits.max for v in values)
    else:
        types = {"bool": (bool,), "string": (str,)}.get(dtype.name, (int, float))
        valid = all(type(v) in types for v in values)
    if not valid:
        raise ValueError(f"{subject}: JSON values must match {dtype.name} without coercion")
    try:
        with np.errstate(over="raise", invalid="raise"):
            array = np.asarray(value, dtype=numpy_dtype)
        if (dtype.is_floating or dtype.is_complex) and not np.isfinite(array).all():
            raise ValueError("nonfinite value")
        return array
    except (ValueError, TypeError, OverflowError, FloatingPointError) as exc:
        raise ValueError(f"{subject}: cannot represent inputs as {dtype.name}: {exc}") from exc


def _verify(plan, tf, saved_model_pb2, result):
    import numpy as np

    bundle = Path(plan["bundle"])
    saved = saved_model_pb2.SavedModel.FromString((bundle / "saved_model.pb").read_bytes())
    meta = saved.meta_graphs[0]
    graph = tf.Graph()
    result["stage"] = "load"
    with graph.as_default(), tf.compat.v1.Session(graph=graph, config=tf.compat.v1.ConfigProto(allow_soft_placement=True)) as session:
        tf.compat.v1.saved_model.loader.load(session, list(meta.meta_info_def.tags), str(bundle))
        uninitialized = session.run(tf.compat.v1.report_uninitialized_variables())
        if len(uninitialized):
            raise ValueError(f"uninitialized variables after load: {uninitialized.tolist()}")
        result["bundle_load_verified"] = True
        if plan["validation"] is None:
            return
        result["stage"] = "inference"
        validation = json.loads(plan["validation"])
        if not isinstance(validation, dict) or set(validation) - {"cases", "rtol", "atol"}:
            raise ValueError("validation needs cases and optional rtol/atol")
        cases = validation.get("cases")
        if not isinstance(cases, list) or not cases:
            raise ValueError("validation cases must be a nonempty list")
        rtol, atol = validation.get("rtol", 1e-5), validation.get("atol", 1e-6)
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v) or v < 0 for v in (rtol, atol)):
            raise ValueError("validation tolerances must be finite nonnegative numbers")
        signatures = {k: v for k, v in meta.signature_def.items() if not k.startswith("__")}
        if "serving_default" not in signatures and len(signatures) != 1:
            raise ValueError("inference needs serving_default or one business signature")
        signature = signatures.get("serving_default", next(iter(signatures.values())))
        compared = 0
        for index, case in enumerate(cases):
            if not isinstance(case, dict) or set(case) - {"inputs", "expected"} or not isinstance(case.get("inputs"), dict):
                raise ValueError("each case needs inputs and optional expected")
            if set(case["inputs"]) - set(signature.inputs):
                raise ValueError("unknown signature input key")
            feeds = {signature.inputs[k].name: _validation_input(
                         v, tf.as_dtype(signature.inputs[k].dtype), f"cases[{index}].inputs.{k}", np)
                     for k, v in case["inputs"].items()}
            outputs = session.run({k: v.name for k, v in signature.outputs.items()}, feeds)
            result["inference_executed"] = True
            if "expected" in case:
                expected_values = case["expected"]
                if not isinstance(expected_values, dict) or expected_values.keys() != outputs.keys():
                    raise ValueError("expected keys must match signature outputs")
                for key, expected_value in expected_values.items():
                    actual = outputs[key]
                    dtype = tf.as_dtype(signature.outputs[key].dtype)
                    expected = tf.make_ndarray(tf.make_tensor_proto(expected_value, dtype=dtype))
                    if actual.shape != expected.shape:
                        raise ValueError(f"output shape differs for {key}")
                    if dtype.is_floating or dtype.is_complex:
                        cast = complex if dtype.is_complex else float
                        np.testing.assert_allclose(actual.astype(cast), expected.astype(cast), rtol=rtol, atol=atol, equal_nan=False)
                    else:
                        np.testing.assert_array_equal(actual, expected)
                compared += 1
        result.update(inference_executed=True, numerically_validated=compared == len(cases),
                      case_count=len(cases), compared_cases=compared)


def main():
    action, answer_path = sys.argv[1:]
    result = {"ok": False, "stage": "environment"}
    try:
        import tensorflow as tf
        from tensorflow.core.protobuf import saved_model_pb2
        tf.compat.v1.disable_eager_execution()
        if not tf.__version__.startswith("2.20."):
            raise ValueError("recovery requires TensorFlow 2.20.x")
        result["tensorflow_version"] = tf.__version__
        plan = json.load(sys.stdin)
        for library in plan["op_libraries"]:
            tf.load_op_library(library)
        {"export": _export, "verify": _verify}[action](plan, tf, saved_model_pb2, result)
        result["ok"] = True
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    Path(answer_path).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
