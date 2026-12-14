"""Black-box dual-state recovery, fresh loading and numerical validation."""

import hashlib
import json
import os
import shutil
from pathlib import Path
import tempfile
import unittest

from tensorflow.core.framework.types_pb2 import DT_BFLOAT16
from tensorflow.core.protobuf import saved_model_pb2

try:
    from tests.helpers import run_merge_cli, run_python, write_multi_merge_pair
except ModuleNotFoundError:
    from helpers import run_merge_cli, run_python, write_multi_merge_pair


@unittest.skipUnless(os.environ.get("ANNC_PARTITION_TEST_MERGE_NUMERIC") == "1", "opt-in recovery execution")
class RecoveryExecutionTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "TF_CPP_MIN_LOG_LEVEL": "3"}
        self.config = {"calls": [{"primary_call": f"stub{i}", "namespace": f"g{i}"} for i in range(3)],
                       "secondary_inputs": "gin", "secondary_output": "gpu/out:0", "metadata_owner": "primary",
                       "non_owner_metadata": "reject", "resources": "none", "variable_policy": "share",
                       "external_resources": "reject", "allow_unknown_signatures": True, "colocation_policy": "reject"}

    def model(self, side):
        return saved_model_pb2.SavedModel.FromString(self.pb(side).read_bytes())

    def pb(self, side):
        return self.root / side / "saved_model.pb"

    def numeric(self, inputs, outputs, **options):
        bundle, report = self.merge({"cases": [{"inputs": inputs, "expected": outputs}]}, **options)
        self.assertTrue(report["states"]["numerically_validated"])
        return bundle, report

    def evaluate(self, bundle, inputs, *, assigned=None):
        result = run_python(self, """
import json, sys, tensorflow as tf
with tf.Graph().as_default(), tf.compat.v1.Session() as session:
    meta = tf.compat.v1.saved_model.loader.load(session, ["serve"], sys.argv[1])
    if assigned := json.loads(sys.argv[3]):
        name, value = assigned
        variable = next(v for v in tf.compat.v1.global_variables() if v.op.name == name)
        session.run(variable.assign(value))
    sig = meta.signature_def["serving_default"]
    inputs = json.loads(sys.argv[2])
    outputs = session.run({k: v.name for k, v in sig.outputs.items()}, {sig.inputs[k].name: v for k, v in inputs.items()})
    print(json.dumps({k: v.tolist() for k, v in outputs.items()}))
""", bundle, json.dumps(inputs), json.dumps(assigned))
        return json.loads(result)

    def sources(self, *, checkpoint=True, assets=False, count=3, ref_variables=False, local_mode="none", collide=False, alternate=False, partitioned=False, function_initializer=False, review_case=""):
        run_python(self, '''
import sys,tensorflow as tf
from pathlib import Path
from tensorflow.core.protobuf import saved_model_pb2
tf.compat.v1.disable_eager_execution()
root=Path(sys.argv[1]);checkpoint=sys.argv[2]=="True";assets=sys.argv[3]=="True";count=int(sys.argv[4]);ref=sys.argv[5]=="True"
local_mode=sys.argv[6]; collide=sys.argv[7]=="True"; alternate=sys.argv[8]=="True"
partitioned=sys.argv[9]=="True"
function_initializer=sys.argv[10]=="True"
review_case=sys.argv[11]
for alias,value in [("primary",3.),("secondary",2.)]:
 directory=root/alias;directory.mkdir()
 graph=tf.Graph()
 with graph.as_default():
  features=[tf.compat.v1.placeholder(tf.float32,[None],name="input%d"%i) for i in range(count)] if alias=="primary" else [tf.compat.v1.placeholder(tf.float32,[None],name="gin")]
  weight=local=None
  if assets:
   (directory/"assets").mkdir();path=directory/"assets/vocab.txt"
   path.write_text("0 3\\n1 5\\n" if alias=="primary" else "3 7\\n5 11\\n")
   asset=tf.constant(str(path),name="asset_path")
   initializer=tf.lookup.TextFileInitializer(asset,tf.int64,0,tf.int64,1,delimiter=" ")
   table=tf.lookup.StaticHashTable(initializer,-1)
  else:
   @tf.function(autograph=False)
   def inner_initial():return tf.constant(99.)
   @tf.function(autograph=False)
   def initial():return inner_initial()
   weight=tf.compat.v1.get_variable("weight",initializer=tf.compat.v1.constant_initializer(99.) if partitioned else initial() if function_initializer else 99.,
      shape=[4] if partitioned else None,use_resource=not ref,
      partitioner=tf.compat.v1.fixed_size_partitioner(2) if partitioned else None)
   if local_mode!="none":
    initial=weight.read_value() if local_mode=="dependent" else 1.
    collection=tf.compat.v1.GraphKeys.GLOBAL_VARIABLES if local_mode=="global" else tf.compat.v1.GraphKeys.LOCAL_VARIABLES
    local=tf.compat.v1.get_variable("scratch",initializer=initial,collections=[collection])
  outputs=[]
  for i,x in enumerate(features):
   if assets:y=tf.cast(table.lookup(tf.cast(x,tf.int64)),tf.float32)
   else:y=x*weight if alias=="primary" else x*x*weight
   if local is not None:y=y+local
   outputs.append(tf.identity(y,name="stub%d"%i if alias=="primary" else "gpu/out"))
  init=tf.group(tf.compat.v1.global_variables_initializer(),tf.compat.v1.tables_initializer(),name="init")
  if alias=="primary" and review_case=="batch":
   for i in range(1100):tf.compat.v1.get_variable("extra_%04d"%i,initializer=float(i))
   tf.compat.v1.get_variable("text_state",initializer=tf.constant(b"payload"+bytes([0])))
   init=tf.compat.v1.global_variables_initializer()
  if alias=="primary":
   if review_case=="cpu_collision":
    tf.compat.v1.get_variable("other_weight",initializer=17.)
   if review_case=="initializer":
    anchor=tf.no_op(name="placement_anchor")
    with tf.compat.v1.colocate_with(anchor):
     start=tf.constant([1.,2.],name="dynamic_value")
    tf.compat.v1.Variable(start,name="dynamic",validate_shape=False,use_resource=False)
  if review_case in ("initializer","cpu_collision"):
   init=tf.compat.v1.global_variables_initializer()
  tf.compat.v1.add_to_collection("serving_init_op",init)
  saver=tf.compat.v1.train.Saver(var_list=[weight] if local_mode=="global" else None) if weight is not None else None
  with tf.compat.v1.Session(graph=graph) as session:
   session.run(init)
   if local is not None:session.run(local.initializer)
   if weight is not None:
    if partitioned:
     for part in weight:session.run(part.assign(tf.ones_like(part)*value))
    else:session.run(weight.assign(value))
   if checkpoint and saver:
    (directory/"variables").mkdir();saver.save(session,str(directory/"variables/variables"),write_meta_graph=False)
   meta=tf.compat.v1.train.export_meta_graph(saver_def=saver.as_saver_def() if saver else None)
   if alternate and alias=="primary":
    session.run(tf.raw_ops.SaveV2(prefix=str(directory/"variables/variables"), tensor_names=["weight","alternate"],
                                 shape_and_slices=["",""], tensors=[tf.constant(3.),tf.constant(7.)]))
    restore=next(n for n in meta.graph_def.node if n.op=="RestoreV2")
    names=next(n for n in meta.graph_def.node if n.name==restore.input[1].split(":")[0]).attr["value"].tensor
    names.CopyFrom(tf.make_tensor_proto(["alternate"]))
  if collide and alias=="primary":
   next(n for n in meta.graph_def.node if n.name=="weight").attr["shared_name"].s=b"annc_shared_g/weight"
  if assets:
   declaration=meta.asset_file_def.add(filename="vocab.txt");declaration.tensor_info.name=asset.name;declaration.tensor_info.dtype=7
  nodes={n.name:n for n in meta.graph_def.node}
  if review_case=="batch":
   nodes["main_startup"]=meta.graph_def.node.add(name="main_startup",op="NoOp")
   meta.collection_def["saved_model_main_op"].node_list.value.append("main_startup")
  if alias=="primary" and review_case=="cpu_collision":
   for i,name in enumerate(("weight","other_weight")):
    nodes[name].attr["shared_name"].s=b"same_resource"
    nodes[name].device="/CPU:%d"%i
  if alias=="primary" and review_case=="initializer":
   nodes["dynamic"].attr["shape"].shape.Clear()
  if alias=="primary":
   signature=tf.compat.v1.saved_model.predict_signature_def(
    {"x%d"%i:x for i,x in enumerate(features)}, {"y%d"%i:y for i,y in enumerate(outputs)})
   meta.signature_def["serving_default"].CopyFrom(signature)
  caller=alias=="primary"
  op,attr,field=("NamedFieldCall","OutputTypes",b"feature") if caller else ("NamedFieldInputs","T",b"feature:0")
  for name in (y.op.name for y in outputs) if caller else ("gin",):
   node=nodes[name];node.op=op;node.ClearField("attr")
   node.attr["NameList"].list.s.append(field);node.attr[attr].list.type.append(1)
  meta.meta_info_def.stripped_op_list.op.add(name=op).output_arg.add(name="values",type_list_attr=attr)
  model=saved_model_pb2.SavedModel(saved_model_schema_version=1);model.meta_graphs.add().CopyFrom(meta)
  model.meta_graphs[0].meta_info_def.tags[:]=["serve"]
  (directory/"saved_model.pb").write_bytes(model.SerializeToString(deterministic=True))
''', self.root, checkpoint, assets, count, ref_variables, local_mode, collide, alternate, partitioned, function_initializer, review_case)
        self.config["calls"] = self.config["calls"][:count]

    def merge(self, validation=None, *, failure=None, split=False, name="merged", verify_load=True):
        destination = self.root / name
        extra = ["--merge-recover"]
        if verify_load:
            extra += ["--merge-verify-load"]
        if validation is not None:
            samples = self.root / "samples.json"
            samples.write_text(json.dumps(validation))
            extra += ["--merge-validation", str(samples)]
        process = run_merge_cli(self, self.pb("primary"), self.pb("secondary"), destination, split=split, extra=extra)
        self.assertEqual(process.returncode, 0 if split and not failure else 2, process.stderr)
        report = json.loads((destination / "merge-report.json").read_text())
        if validation is not None:
            self.assertEqual(report["recovery"]["validation_sha256"], hashlib.sha256(samples.read_bytes()).hexdigest())
        self.assertEqual(report["recovery"]["ok"], failure is None, process.stderr)
        if failure:
            self.assertEqual(report["recovery"]["stage"], failure[0], process.stderr)
            self.assertIn(failure[1], report["recovery"]["error"])
        return destination, report

    def test_partitioned_parameter_migration_and_optional_loading(self):
        self.sources(count=1, partitioned=True)
        for verify_load in (False, True):
            bundle, report = self.merge(name=str(verify_load), verify_load=verify_load)
            self.assertEqual(self.evaluate(bundle, {"x0": [1., 1., 1., 1.]}), {"y0": [18.] * 4})
            if not verify_load:
                self.assertTrue(report["recovery"]["parameter_values_verified"])
                self.assertTrue(report["recovery"]["parameter_restore_verified"])
                self.assertFalse(report["states"]["bundle_load_verified"])
                self.assertFalse(report["states"]["runtime_ready"])
                run_python(self, '''
import sys, tensorflow as tf
from pathlib import Path
with tf.Graph().as_default(), tf.compat.v1.Session() as session:
 tf.compat.v1.saved_model.loader.load(session,["serve"],sys.argv[1])
 variables=tf.compat.v1.global_variables()
 assert all(v._get_save_slice_info() is None for v in variables)
 prefix=str(Path(sys.argv[1])/"resave/variables")
 Path(prefix).parent.mkdir()
 tf.compat.v1.train.Saver().save(session,prefix)
 assert set(tf.train.load_checkpoint(prefix).get_variable_to_shape_map())=={v.op.name for v in variables}
''', bundle)

    def test_two_main_ops_and_thousand_parameters_with_scalar_string(self):
        self.sources(count=1, review_case="batch")
        bundle, report = self.numeric({"x0": [1.]}, {"y0": [18.]})
        self.assertEqual(report["recovery"]["parameter_count"], 1103)
        self.assertTrue(report["recovery"]["loaded_parameter_values_verified"])
        self.assertEqual(len(list((bundle / "variables").glob("variables.data-*"))), 5)
        model = saved_model_pb2.SavedModel.FromString((bundle / "saved_model.pb").read_bytes())
        self.assertEqual(list(model.meta_graphs[0].collection_def["saved_model_main_op"].node_list.value), ["annc_startup"])
        self.assertEqual(set(model.meta_graphs[0].signature_def), {"serving_default"})
        run_python(self, """
import sys, tensorflow as tf
assert tf.train.load_checkpoint(sys.argv[1]).get_tensor("text_state") == b"payload\\x00"
""", bundle / "variables/variables")

    def test_cpu_alias_rejection_rolls_back_checkpoint_and_manifest(self):
        self.sources(count=1, review_case="cpu_collision")
        bundle, report = self.merge(verify_load=False, failure=("parameter_verification", "CPU recovery would alias variables"))
        self.assertFalse((bundle / "variables").exists())
        self.assertFalse((bundle / "parameter-plan.json").exists())
        self.assertFalse(report["recovery"]["parameter_checkpoint_written"])
        self.assertTrue(report["recovery"]["parameter_artifacts_rolled_back"])
        model = saved_model_pb2.SavedModel.FromString((bundle / "saved_model.pb").read_bytes())
        self.assertFalse(any(n.name.startswith("annc_parameters/") for n in model.meta_graphs[0].graph_def.node))

    def test_dynamic_ref_initializer_with_colocation_anchor(self):
        self.sources(count=1, checkpoint=False, review_case="initializer")
        for side in ("primary", "secondary"):
            model = self.model(side)
            model.meta_graphs[0].ClearField("saver_def")
            self.pb(side).write_bytes(model.SerializeToString())
        bundle, report = self.merge(verify_load=False)
        self.assertTrue(report["recovery"]["parameter_restore_verified"])
        record = next(r for r in report["recovery"]["variable_sources"] if r["target"] == "dynamic")
        self.assertFalse(record["validate_shape"])
        self.assertEqual(record["shape"], [2])

    def test_recovery_does_not_import_private_inference_nodes(self):
        self.sources(count=1, partitioned=True)
        model = self.model("primary")
        model.meta_graphs[0].graph_def.node.add(name="unused_private", op="UnregisteredInferenceKernel")
        self.pb("primary").write_bytes(model.SerializeToString())
        bundle, report = self.merge(verify_load=False)
        self.assertTrue(report["recovery"]["parameter_restore_verified"])
        self.assertFalse(report["recovery"]["full_graph_imported"])
        self.assertFalse(report["states"]["deployable"])
        manifest = json.loads((bundle / "parameter-plan.json").read_text())
        self.assertEqual(len(manifest["records"]), 4)
        self.assertTrue(all(r["slice_spec"] for r in manifest["records"]))
        self.merge(name="full", failure=("load", "UnregisteredInferenceKernel"))

    def test_recovery_reports_checkpoint_and_metadata_failures(self):
        self.sources(count=1)
        self.config["variable_policy"] = "isolate"
        bundle, report = self.merge(name="isolated", verify_load=False)
        self.assertEqual(self.evaluate(bundle, {"x0": [1.]}), {"y0": [18.]})
        self.assertEqual(report["recovery"]["parameter_count"], 2)
        (self.root / "primary/variables/variables.index").unlink()
        self.merge(name="missing", verify_load=False, failure=("parameter_plan", "checkpoint"))

    def test_initializer_recovery_does_not_import_private_inference_nodes(self):
        self.sources(checkpoint=False, count=1)
        for side in ("primary", "secondary"):
            model = self.model(side)
            model.meta_graphs[0].ClearField("saver_def")
            if side == "primary":
                model.meta_graphs[0].graph_def.node.add(name="private_inference", op="UnregisteredInferenceKernel")
            self.pb(side).write_bytes(model.SerializeToString())
        _, report = self.merge(verify_load=False)
        self.assertTrue(report["recovery"]["parameter_restore_verified"])
        self.assertTrue(all(v["origin"] == "declared_initializer" for v in report["recovery"]["variable_sources"]))
        self.assertFalse(report["recovery"]["full_graph_imported"])
        model = self.model("primary")
        meta = model.meta_graphs[0]
        assign = next(n for n in meta.graph_def.node if n.op == "AssignVariableOp" and n.name == "weight/Assign")
        assign.input[1] = "private_inference:0"
        self.pb("primary").write_bytes(model.SerializeToString())
        self.merge(name="unsupported-initializer", verify_load=False, failure=("initialization", "unsupported state"))

    def test_nested_function_initializers(self):
        self.sources(checkpoint=False, count=1, function_initializer=True)
        for side in ("primary", "secondary"):
            model = self.model(side)
            model.meta_graphs[0].ClearField("saver_def")
            self.pb(side).write_bytes(model.SerializeToString())
        self.numeric({"x0": [1.]}, {"y0": [970299.]})

    def test_table_startup_cannot_reinitialize_restored_weights(self):
        self.sources(count=1)
        run_python(self, '''
import sys,tensorflow as tf
from pathlib import Path
from tensorflow.core.protobuf import saved_model_pb2
p=Path(sys.argv[1]);model=saved_model_pb2.SavedModel.FromString(p.read_bytes());meta=model.meta_graphs[0]
with tf.Graph().as_default():
 weight=tf.compat.v1.get_variable("weight",initializer=99.)
 with tf.control_dependencies([weight.initializer]):
  table=tf.lookup.StaticHashTable(tf.lookup.KeyValueTensorInitializer(tf.constant(["k"]),tf.constant([1.])),0.)
 table_init=tf.compat.v1.tables_initializer(name="review_table_init")
 extra=tf.compat.v1.get_default_graph().as_graph_def()
 known={n.name for n in meta.graph_def.node}
 meta.graph_def.node.extend(n for n in extra.node if n.name not in known)
 root=meta.collection_def["serving_init_op"].node_list.value[0]
 next(n for n in meta.graph_def.node if n.name==root).input.append("^"+table_init.name)
p.write_bytes(model.SerializeToString())
''', self.pb("primary"))
        self.merge(verify_load=False, failure=("startup_plan", "overwrite restored variable state"))

    def test_full_loading_checks_parameter_values_after_custom_startup(self):
        self.sources(count=1)
        secondary = self.model("secondary")
        secondary.meta_graphs[0].collection_def.pop("serving_init_op", None)
        self.pb("secondary").write_bytes(secondary.SerializeToString())
        run_python(self, '''
import sys,tensorflow as tf
from pathlib import Path
from tensorflow.core.protobuf import saved_model_pb2
p=Path(sys.argv[1]);model=saved_model_pb2.SavedModel.FromString(p.read_bytes());meta=model.meta_graphs[0]
with tf.Graph().as_default():
 weight=tf.compat.v1.get_variable("weight",initializer=99.)
 @tf.function(autograph=False)
 def update():
  weight.assign(99.)
  return tf.constant(0.)
 result=update();extra=tf.compat.v1.get_default_graph().as_graph_def()
 known={n.name for n in meta.graph_def.node}
 for node in extra.node:
  if node.name in known:continue
  copy=meta.graph_def.node.add();copy.CopyFrom(node)
  if node.name==result.op.name:
   copy.op=node.attr["f"].func.name
   copy.ClearField("attr")
 meta.graph_def.library.MergeFrom(extra.library)
 meta.collection_def.pop("serving_init_op",None)
 meta.collection_def["saved_model_main_op"].node_list.value.append(result.op.name)
p.write_bytes(model.SerializeToString())
''', self.pb("primary"))
        self.merge(failure=("load", "startup changed restored parameter weight"))

    def test_restore_mapping_and_colliding_checkpoints_survive_partition(self):
        self.sources(collide=True, alternate=True)
        before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for side in ("primary", "secondary") for p in (self.root / side).rglob("*") if p.is_file()}
        bundle, report = self.numeric({"x0": [1., 2.], "x1": [3.], "x2": [4., 5., 6.]},
                                      {"y0": [98., 392.], "y1": [882.], "y2": [1568., 2450., 3528.]}, split=True)
        self.assertTrue(report["states"]["runtime_ready"])
        self.assertFalse(report["states"]["deployable"])
        self.assertEqual(len(report["recovery"]["variable_sources"]), 2)
        self.assertEqual(report["metadata"]["runtime_resource_renames"][0]["nodes"], ["annc_shared_g/weight"])
        self.assertEqual(before, {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in before})
        self.assertFalse(any("bootstrap_assign" in n.name for n in self.model("merged").meta_graphs[0].graph_def.node))

        bundle, report = self.merge(
            {"cases": [{"inputs": {"x0": [1.], "x1": [3.], "x2": [4.]}, "expected": {"y0": [0.], "y1": [0.], "y2": [0.]}}]},
            name="mismatch", failure=("inference", "Not equal"))
        states = report["states"]
        self.assertTrue(states["bundle_load_verified"] and states["inference_executed"])
        self.assertFalse(states["runtime_ready"] or states["numerically_validated"])
        self.assertTrue((bundle / "variables/variables.index").exists())

    def test_unsaved_local_variables_initialize_after_restored_parameters(self):
        for mode, expected in (("local", 33.), ("dependent", 74.)):
            with self.subTest(mode=mode):
                original_root = self.root
                self.root = original_root / mode
                self.root.mkdir()
                self.sources(count=1, local_mode=mode)
                _, report = self.numeric({"x0": [1.]}, {"y0": [expected]})
                self.assertEqual([v["origin"] for v in report["recovery"]["variable_sources"]].count("declared_initializer"), 2)
                self.root = original_root

    def test_unsaved_global_variable_is_not_silently_initialized(self):
        self.sources(count=1, local_mode="global")
        self.merge(failure=("parameter_plan", "no checkpoint mapping for primary::scratch"))

    def test_unsupported_startup_and_restore_are_rejected(self):
        self.sources(count=1)
        model = self.model("primary")
        meta = model.meta_graphs[0]
        meta.collection_def["saved_model_main_op"].CopyFrom(meta.collection_def["serving_init_op"])
        self.pb("primary").write_bytes(model.SerializeToString())
        self.merge(name="startup", failure=("startup_plan", "unsupported startup side effect"))
        del meta.collection_def["saved_model_main_op"]
        by = {node.name: node for node in meta.graph_def.node}
        assign = by[by[meta.saver_def.restore_op_name].input[0].lstrip("^")]
        transform = meta.graph_def.node.add(name="restore_transform", op="Neg", input=[assign.input[1]])
        transform.attr["T"].type = 1
        assign.input[1] = transform.name
        self.pb("primary").write_bytes(model.SerializeToString())
        self.merge(name="unsupported", failure=("parameter_plan", "unsupported checkpoint restore operation restore_transform"))
        meta.ClearField("collection_def")
        self.pb("primary").write_bytes(model.SerializeToString())
        self.merge(failure=("parameter_plan", "variable definitions missing"))

    def test_ref_variables_and_single_call_contract(self):
        self.sources(count=1, ref_variables=True, collide=True)
        self.config = {k: v for k, v in self.config.items() if k not in {"calls", "variable_policy", "external_resources"}}
        self.config["primary_call"] = "stub0"
        self.numeric({"x0": [2.]}, {"y0": [72.]})
        bundle, report = self.merge(name="parameters", verify_load=False)
        self.assertTrue(report["recovery"]["parameter_restore_verified"])
        self.assertEqual(self.evaluate(bundle, {"x0": [2.]}), {"y0": [72.]})

    def test_isolated_g_states_restore_independently(self):
        self.sources()
        self.config["variable_policy"] = "isolate"
        bundle, report = self.merge()
        self.assertTrue(report["states"]["bundle_load_verified"] and not report["states"]["runtime_ready"])
        inputs = {f"x{i}": [1.] for i in range(3)}
        self.assertEqual(self.evaluate(bundle, inputs, assigned=("g0/weight", 7.)), {"y0": [63.], "y1": [18.], "y2": [18.]})

    def test_pb_declared_initializers_without_checkpoint(self):
        self.sources(checkpoint=False, count=1)
        bundle, failed = self.merge(name="missing", failure=("parameter_plan", "variables"))
        self.assertEqual(failed["recovery"]["resource_directories"]["primary"]["variables"]["state"], "not_found_skipped")
        self.assertFalse(failed["states"]["runtime_ready"])
        self.assertTrue((bundle / "saved_model.pb").is_file())
        for side in ("primary", "secondary"):
            model = self.model(side)
            model.meta_graphs[0].ClearField("saver_def")
            self.pb(side).write_bytes(model.SerializeToString())
        self.numeric({"x0": [1.]}, {"y0": [970299.]})

    def test_const_only_models_skip_all_three_directories(self):
        primary, secondary, self.config = write_multi_merge_pair(self.root / "synthetic")
        for alias, source in (("primary", primary), ("secondary", secondary)):
            (self.root / alias).mkdir()
            (self.root / alias / "saved_model.pb").write_bytes(Path(source).read_bytes())
        model = self.model("primary")
        meta = model.meta_graphs[0]
        info = meta.signature_def["serving_default"].outputs["y"]
        cast = meta.graph_def.node.add(name="bf16_output", op="Cast", input=[info.name])
        cast.attr["SrcT"].type, cast.attr["DstT"].type = info.dtype, DT_BFLOAT16
        info.name, info.dtype = "bf16_output:0", DT_BFLOAT16
        self.pb("primary").write_bytes(model.SerializeToString())
        samples = {"cases": [{"inputs": {"x": [2.], "x1": [3.], "x2": [4.]},
                              "expected": {"y": [4.03125], "y1": [9.], "y2": [16.]}}], "atol": 0.04}
        _, report = self.merge(samples)
        self.assertTrue(report["states"]["runtime_ready"])
        self.assertTrue(report["states"]["numerically_validated"])
        self.assertTrue(all(d["state"] == "not_found_skipped" for side in report["recovery"]["resource_directories"].values() for d in side.values()))
        _, invalid = self.merge({"cases": []}, name="invalid", failure=("inference", "nonempty list"))
        self.assertTrue(invalid["states"]["bundle_load_verified"] and not invalid["states"]["inference_executed"])
        self.merge(dict(samples, atol=0), name="strict", failure=("inference", "Not equal"))
        (self.pb("primary").parent / "assets").touch()
        candidate, failed = self.merge(name="discovery", failure=("discovery", "expected a real resource directory"))
        self.assertTrue((candidate / "saved_model.pb").is_file())
        self.assertFalse(failed["states"]["bundle_load_verified"])

    def test_same_named_assets_from_both_sides_and_relocated_load(self):
        self.sources(assets=True)
        table_name = next(n.name for n in self.model("secondary").meta_graphs[0].graph_def.node if n.op == "HashTableV2")
        for side in ("primary", "secondary"):
            model = self.model(side)
            meta = model.meta_graphs[0]
            table = next(n for n in meta.graph_def.node if n.op == "HashTableV2")
            table.attr["shared_name"].s = ("annc_shared_g/" + table_name).encode() if side == "primary" else b""
            table.attr["use_node_name_sharing"].b = side == "secondary"
            key = "__saved_model_init_op"
            meta.signature_def[key].outputs[key].name = meta.collection_def.pop("serving_init_op").node_list.value[0]
            meta.collection_def.pop("table_initializer", None)
            if side == "secondary":
                meta.graph_def.node.add(name="unused_legacy_init", op="NoOp")
                meta.collection_def["legacy_init_op"].node_list.value.append("unused_legacy_init")
            for asset in meta.asset_file_def:
                meta.collection_def["saved_model_assets"].any_list.value.add().Pack(asset)
            meta.ClearField("asset_file_def")
            self.pb(side).write_bytes(model.SerializeToString())
        bundle, _ = self.numeric({"x0": [0., 1.], "x1": [1.], "x2": [0.]},
                                 {"y0": [7., 11.], "y1": [11.], "y2": [7.]})
        relocated = self.root / "relocated"
        shutil.copytree(bundle, relocated)
        (relocated / "assets/primary/vocab.txt").write_text("0 5\n1 5\n")
        self.assertEqual(self.evaluate(relocated, {f"x{i}": [0.] for i in range(3)}), {f"y{i}": [11.] for i in range(3)})
