"""Isolated TensorFlow state export and fresh-process bundle verification."""

import json
from pathlib import Path
import sys

from annc_partition.merge.contract import base
from annc_partition.merge.namespace import VARIABLE_OPS, INIT_SIGNATURE
from annc_partition.merge.resource_plan import closure


def checkpoint_records(meta, tf):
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
        restored[name] = [dict(key=key.decode("utf8"), slice_spec=spec.decode("utf8"), dtype=dtype)
                          for key, spec, dtype in zip(keys, slices, op.attr["dtypes"].list.type)]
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
        key = dict(restored[base(value)][port])
        if op.op == "Assign":
            validate_shape = op.attr.get("validate_shape")
            key["validate_shape"] = validate_shape is None or validate_shape.b
        variable = base(variable)
        if variable in result and result[variable] != key:
            raise ValueError(f"ambiguous checkpoint keys for {variable}")
        result[variable] = key
        used.add((base(value), port))
    if used != {(name, i) for name, keys in restored.items() for i in range(len(keys))}:
        raise ValueError("RestoreV2 outputs require explicit variable assignments")
    return result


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
    from annc_partition.merge.initialization import dependencies
    from annc_partition.merge.namespace import startup_refs
    pending = json.loads((bundle / "parameter-plan.json").read_text(encoding="utf8"))["startup_pending"]
    reachable = dependencies({n.name: n for n in meta.graph_def.node}, startup_refs(meta))
    if not set(pending) <= reachable:
        raise ValueError("custom startup requires an explicit SavedModel initialization entry")
    if "saved_model_main_op" not in meta.collection_def and INIT_SIGNATURE not in meta.signature_def:
        if pending:
            raise ValueError("custom startup requires an explicit SavedModel initialization entry")
    with graph.as_default(), tf.compat.v1.Session(graph=graph, config=tf.compat.v1.ConfigProto(allow_soft_placement=True)) as session:
        tf.compat.v1.saved_model.loader.load(session, list(meta.meta_info_def.tags), str(bundle))
        uninitialized = session.run(tf.compat.v1.report_uninitialized_variables())
        if len(uninitialized):
            raise ValueError(f"uninitialized variables after load: {uninitialized.tolist()}")
        from contextlib import closing
        from annc_partition.merge.parameter_recovery import TensorIO, equal_values
        manifest = json.loads((bundle / "parameter-plan.json").read_text(encoding="utf8"))
        with closing(TensorIO(tf)) as io:
            for record, read in zip(manifest["records"], manifest["read_tensors"]):
                expected = io.read(str(bundle / "variables/variables"), record["target"], "", record["dtype"])
                actual = session.run(read + ":0")
                if not equal_values(actual, expected):
                    raise ValueError(f"startup changed restored parameter {record['target']}")
        result["loaded_parameter_values_verified"] = True
        result.update(bundle_load_verified=True, startup_verified=True, startup_pending=[], full_graph_imported=True)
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
        if action in {"migrate", "verify_parameters"}:
            from annc_partition.merge.parameter_recovery import migrate, verify_parameters
            {"migrate": migrate, "verify_parameters": verify_parameters}[action](plan, tf, saved_model_pb2, result)
        else:
            {"verify": _verify}[action](plan, tf, saved_model_pb2, result)
        result["ok"] = True
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    Path(answer_path).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
