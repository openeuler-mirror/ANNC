"""Black-box multi-inline CLI, shared state and conditional execution checks."""

import json
import os
from pathlib import Path
import tempfile
import unittest

from tensorflow.core.protobuf import saved_model_pb2

try:
    from tests.helpers import add_merge_parameter, run_merge_cli, run_python, write_multi_merge_pair
except ImportError:
    from helpers import add_merge_parameter, run_merge_cli, run_python, write_multi_merge_pair


@unittest.skipUnless(os.environ.get("ANNC_PARTITION_TEST_MERGE_NUMERIC") == "1", "set ANNC_PARTITION_TEST_MERGE_NUMERIC=1 for multi-inline execution")
class ExpansionExecutionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.primary, self.secondary, self.config = write_multi_merge_pair(self.root / "sources")
        self.env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "TF_CPP_MIN_LOG_LEVEL": "2"}

    def run_script(self, text, *args):
        return json.loads(run_python(self, text, *args))

    def evaluate(self, model, batches, *, initialize=False):
        return self.run_script('''
import json,sys,tensorflow as tf
from tensorflow.core.protobuf import saved_model_pb2
m=saved_model_pb2.SavedModel.FromString(open(sys.argv[1],"rb").read())
g=tf.Graph()
with g.as_default():tf.compat.v1.train.import_meta_graph(m.meta_graphs[0])
sig=m.meta_graphs[0].signature_def["serving_default"]
with tf.compat.v1.Session(graph=g) as session:
 if json.loads(sys.argv[3]):session.run(g.get_collection("serving_init_op"))
 fetches=[sig.outputs[k].name for k in sorted(sig.outputs)]
 result=[[v.tolist() for v in session.run(fetches,feed)] for feed in json.loads(sys.argv[2])]
 print(json.dumps(result))
''', model, json.dumps(batches), json.dumps(initialize))

    def merge_cli(self, *, split=False):
        result = run_merge_cli(self, self.primary, self.secondary, self.root / "merged", split=split)
        self.assertEqual(result.returncode, 0 if split else 2, result.stderr)
        self.assertTrue((self.root / "merged/saved_model.pb").exists(), result.stderr)
        return self.root / "merged/saved_model.pb"

    def test_simultaneous_distinct_inputs_and_partition(self):
        model = self.merge_cli(split=True)
        actual = self.evaluate(model, [{"input:0": [2., -3.], "input_1:0": [3., -4.], "input_2:0": [4., -5.]}])[0]
        self.assertEqual(actual, [[4., 9.], [9., 16.], [16., 25.]])
        manifest = json.loads((self.root / "split/output-manifest.json").read_text())
        self.assertFalse(manifest["deployable"])
        self.assertTrue(manifest["communication"]["validated"])

    def test_shared_parameter_initializes_once_without_request_feeds(self):
        m = saved_model_pb2.SavedModel.FromString(Path(self.secondary).read_bytes())
        add_merge_parameter(m.meta_graphs[0])
        Path(self.secondary).write_bytes(m.SerializeToString(deterministic=True))
        self.config.update(variable_policy="share", resources="secondary", metadata_owner="secondary")
        model = self.merge_cli()
        result = self.evaluate(model, [{"input:0": [1.], "input_1:0": [2.], "input_2:0": [3.]}], initialize=True)[0]
        self.assertEqual(result, [[2.], [8.], [18.]])

    def test_existing_branches_route_feature_dependent_results(self):
        self.primary, self.secondary, self.config = write_multi_merge_pair(self.root / "conditional", count=2)
        model = saved_model_pb2.SavedModel.FromString(Path(self.primary).read_bytes())
        meta = model.meta_graphs[0]
        pred = meta.graph_def.node.add(name="pred", op="Placeholder")
        pred.attr["dtype"].type = 10
        route = meta.graph_def.node.add(name="route", op="Switch", input=["input", "pred"])
        route.attr["T"].type = 1
        for node in meta.graph_def.node:
            if node.name in {"stub", "stub_1"}:
                node.input[:] = ["route:1" if node.name == "stub" else "route:0"]
        out = meta.graph_def.node.add(name="result", op="Merge", input=["stub", "stub_1"])
        out.attr["T"].type = 1
        out.attr["N"].i = 2
        sig = meta.signature_def["serving_default"]
        del sig.outputs["y1"]
        sig.outputs["y"].name = "result:0"
        sig.inputs["pred"].name = "pred:0"
        sig.inputs["pred"].dtype = 10
        Path(self.primary).write_bytes(model.SerializeToString(deterministic=True))
        path = self.merge_cli()
        result = self.evaluate(path, [{"input:0": [x], "pred:0": p} for p, x in ((True, 2.), (False, 3.), (True, 4.))])
        self.assertEqual(result, [[[4.]], [[9.]], [[16.]]])

    def test_input_independent_results_need_no_original_call_feeds(self):
        model = saved_model_pb2.SavedModel.FromString(Path(self.secondary).read_bytes())
        out = next(n for n in model.meta_graphs[0].graph_def.node if n.name == "gpu/out")
        out.op = "Const"
        out.ClearField("input")
        out.ClearField("attr")
        out.attr["dtype"].type = 1
        out.attr["value"].tensor.dtype = 1
        out.attr["value"].tensor.float_val.append(7.)
        Path(self.secondary).write_bytes(model.SerializeToString(deterministic=True))
        path = self.merge_cli()
        result = self.evaluate(path, [{}])[0]
        self.assertEqual(result, [7., 7., 7.])

    def test_tensorarray_loop_is_independent_for_each_invocation(self):
        self.config["colocation_policy"] = "drop_deleted"
        self.config["metadata_owner"] = "secondary"
        self.run_script('''
import json,sys,tensorflow as tf
from tensorflow.core.protobuf import saved_model_pb2
tf.compat.v1.disable_eager_execution()
tf.compat.v1.disable_control_flow_v2()
g=tf.Graph()
with g.as_default():
 x=tf.compat.v1.placeholder(tf.float32,[None],name="gin")
 y=tf.map_fn(lambda v:v*v,x,fn_output_signature=tf.float32,name="map")
 tf.identity(y,name="gpu/out")
 meta=tf.compat.v1.train.export_meta_graph(graph=g)
 boundary=next(n for n in meta.graph_def.node if n.name=="gin")
 boundary.op="NamedFieldInputs"
 boundary.attr.clear()
 boundary.attr["T"].list.type.append(1)
 boundary.attr["NameList"].list.s.append(b"feature:0")
 model=saved_model_pb2.SavedModel(saved_model_schema_version=1)
 model.meta_graphs.add().CopyFrom(meta)
 with open(sys.argv[1],"wb") as stream:stream.write(model.SerializeToString(deterministic=True))
 print(json.dumps(True))
''', self.secondary)
        model = self.merge_cli()
        result = self.evaluate(model, [{"input:0": [1.], "input_1:0": [2., 2.], "input_2:0": [3., 3., 3.]}])[0]
        self.assertEqual(result, [[1.], [4., 4.], [9., 9., 9.]])
