"""Black-box merge CLI checks; numeric loading is explicitly opt-in."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tensorflow.core.protobuf import saved_model_pb2


def merge_hardware_payload(cpu_only=False):
    """Rich deployment facts for a host-only or host-plus-GPU merge test."""
    return {
        "schema_version": 1,
        "host_device_id": "cpu",
        "cpu": {"devices": [{"id": "cpu", "physical_node_id": "cpu"}]},
        "xpu": {"devices": [] if cpu_only else [
            {"id": "gpu", "physical_node_id": "gpu", "kind": "gpu"}
        ]},
        "communication": {
            "physical_nodes": [{"id": "cpu"}] if cpu_only else [
                {"id": "cpu"}, {"id": "gpu"}
            ],
            "links": [] if cpu_only else [
                {"id": "cpu-gpu", "endpoint_device_ids": ["cpu", "gpu"], "directed": True}
            ],
        },
    }


try:
    from tests.helpers import add_identity_outputs, write_merge_pair
except ImportError:
    from helpers import add_identity_outputs, write_merge_pair


class MergeCliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        sources = self.root / "sources"
        sources.mkdir()
        self.primary, self.secondary, contract = write_merge_pair(sources)
        self.contract = self.root / "merge.json"
        self.contract.write_text(json.dumps(contract))
        self.hardware = self.root / "hardware.json"
        self.hardware.write_text(json.dumps(merge_hardware_payload()))
        self.cpu_hardware = self.root / "cpu-hardware.json"
        self.cpu_hardware.write_text(json.dumps(merge_hardware_payload(cpu_only=True)))
        self.env = {**os.environ, "TF_CPP_MIN_LOG_LEVEL": "3", "CUDA_VISIBLE_DEVICES": ""}

    def run_cli(self, output, *args, hardware=None):
        return subprocess.run([sys.executable, "-m", "annc_partition", self.primary,
            "--hardware", str(hardware or self.hardware), "--merge", "--merge-model",
            self.secondary, "--merge-config", str(self.contract), "--merge-output",
            str(output), "-o", str(self.root / "partitioned"), *args],
            capture_output=True, text=True, timeout=120, env=self.env)

    def run_script(self, script, *args):
        result = subprocess.run([sys.executable, "-c", script, *map(str, args)], capture_output=True, text=True, timeout=120, env=self.env)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def preview(self):
        output = self.root / "preview"
        result = self.run_cli(output, "-g", "scope", hardware=self.cpu_hardware)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("unsupported_topology: require single CPU+GPU or CPU-entry A and CPU+GPU B", result.stderr)
        self.assertTrue((output / "merge-report.json").exists())
        self.assertFalse((self.root / "partitioned").exists())
        return output / "saved_model.pb"

    def test_full_merge_partition_and_source_immutability(self):
        before = [Path(p).read_bytes() for p in (self.primary, self.secondary)]
        spec = {"schema_version": 6, "model": {}, "partition": {"targets": [
            {"id": "cpu", "machine_id": "cpu", "devices": [{"device_id": "cpu", "units": [{"kind": "scope", "id": "cpu"}, {"kind": "node", "id": "input"}]}]},
            {"id": "gpu", "machine_id": "gpu", "devices": [{"device_id": "gpu", "units": [{"kind": "scope", "id": "gpu"}]}]},
        ], "host": "cpu"}}
        config = self.root / "partition.json"
        config.write_text(json.dumps(spec))
        merged = self.root / "merged"
        result = self.run_cli(merged, "-c", str(config))
        self.assertEqual(result.returncode, 0, result.stderr)
        out = self.root / "partitioned"
        plan = json.loads((out / "communication-plan.json").read_text())
        self.assertTrue(plan["calls"])
        self.assertTrue((out / "cpu" / "saved_model.pb").is_file())
        manifest = json.loads((out / "output-manifest.json").read_text())
        self.assertFalse(manifest["deployable"])
        digest = hashlib.sha256((merged / "saved_model.pb").read_bytes()).hexdigest()
        updated = json.loads(config.read_text())
        self.assertEqual(updated["model"]["graph_sha256"], digest)
        self.assertEqual(updated["partition"], spec["partition"])
        self.assertEqual(json.loads((out / "partition-spec.json").read_text())["model"]["graph_sha256"], digest)
        self.assertEqual(before, [Path(p).read_bytes() for p in (self.primary, self.secondary)])

    def test_split_failure_keeps_updated_config_and_merged_model(self):
        spec = {"schema_version": 6, "model": {"graph_sha256": "old-hash"}, "partition": {"targets": [
            {"id": "cpu", "machine_id": "cpu", "devices": [{"device_id": "cpu", "units": [{"kind": "scope", "id": "cpu"}]}]},
            {"id": "gpu", "machine_id": "gpu", "devices": [{"device_id": "gpu", "units": [{"kind": "scope", "id": "absent"}]}]},
        ], "host": "cpu"}}
        config = self.root / "partition.json"
        config.write_text(json.dumps(spec))
        merged = self.root / "merged"
        result = self.run_cli(merged, "-c", str(config))
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("absent", result.stderr)
        self.assertEqual(json.loads(config.read_text())["model"]["graph_sha256"], hashlib.sha256((merged / "saved_model.pb").read_bytes()).hexdigest())
        self.assertFalse((self.root / "partitioned").exists())

    def test_invalid_spec_not_written_and_no_merge_keeps_hash_check(self):
        config = self.root / "partition.json"
        invalid = '{"schema_version": 5, "model": {}, "partition": {}}'
        config.write_text(invalid)
        result = self.run_cli(self.root / "merged", "-c", str(config))
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(config.read_text(), invalid)
        spec = {"schema_version": 6, "model": {"graph_sha256": "0" * 64}, "partition": {"targets": [
            {"id": "cpu", "machine_id": "cpu", "devices": [{"device_id": "cpu", "units": [{"kind": "scope", "id": "cpu"}]}]},
            {"id": "gpu", "machine_id": "gpu", "devices": [{"device_id": "gpu", "units": [{"kind": "scope", "id": "gpu"}]}]},
        ], "host": "cpu"}}
        config.write_text(json.dumps(spec))
        original = config.read_bytes()
        result = subprocess.run([sys.executable, "-m", "annc_partition", self.primary,
            "--hardware", str(self.hardware), "-c", str(config), "-o",
            str(self.root / "plain")], capture_output=True, text=True,
            timeout=120, env=self.env)
        self.assertEqual(result.returncode, 2)
        self.assertIn("does not match", result.stderr)
        self.assertEqual(config.read_bytes(), original)

    def test_malformed_signature_exits_two_without_traceback(self):
        model = saved_model_pb2.SavedModel.FromString(Path(self.primary).read_bytes())
        model.meta_graphs[0].signature_def["serving_default"].outputs["y"].name = "input:bad"
        Path(self.primary).write_bytes(model.SerializeToString(deterministic=True))
        result = self.run_cli(self.root / "bad-signature", "-g", "scope")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("merge_reference", result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        self.assertFalse((self.root / "bad-signature").exists())

    def test_collection_reference_kinds_survive_tensorflow_import(self):
        caller = saved_model_pb2.SavedModel.FromString(Path(self.primary).read_bytes())
        caller.meta_graphs[0].collection_def["results"].node_list.value.extend(["stub", "stub:0", "cpu/prep"])
        Path(self.primary).write_bytes(caller.SerializeToString(deterministic=True))
        callee = saved_model_pb2.SavedModel.FromString(Path(self.secondary).read_bytes())
        add_identity_outputs(callee.meta_graphs[0])
        Path(self.secondary).write_bytes(callee.SerializeToString(deterministic=True))
        config = json.loads(self.contract.read_text())
        config["secondary_output"] = "multi:1"
        self.contract.write_text(json.dumps(config))
        model = self.preview()
        script = '''
import json,sys,tensorflow as tf
from pathlib import Path
from tensorflow.core.protobuf import saved_model_pb2
tf.compat.v1.disable_eager_execution()
model=saved_model_pb2.SavedModel.FromString(Path(sys.argv[1]).read_bytes())
graph=tf.Graph()
with graph.as_default(): tf.compat.v1.train.import_meta_graph(model.meta_graphs[0])
print(json.dumps([[v.name,"Operation" if isinstance(v,tf.Operation) else "Tensor"]
                  for v in graph.get_collection("results")]))
'''
        self.assertEqual(json.loads(self.run_script(script, model)),
                         [["multi", "Operation"], ["multi:1", "Tensor"], ["cpu/prep", "Operation"]])

    @unittest.skipUnless(os.environ.get("ANNC_PARTITION_TEST_MERGE_NUMERIC") == "1", "set ANNC_PARTITION_TEST_MERGE_NUMERIC=1 to load a merged graph with operation signatures")
    def test_tensorflow_exported_operation_signatures_merge_and_load(self):
        export_dir = self.root / "caller"
        prepare = '''
import sys,tensorflow as tf
from pathlib import Path
from tensorflow.core.protobuf import saved_model_pb2
from tensorflow.python.saved_model.builder_impl import _SavedModelBuilder
tf.compat.v1.disable_eager_execution()
builder=_SavedModelBuilder(sys.argv[1])
graph=tf.Graph()
with graph.as_default():
 value=tf.compat.v1.placeholder(tf.float32,shape=[None],name="input")
 result=tf.identity(tf.identity(value,name="cpu/prep"),name="stub")
 initialize=tf.group(name="initialize")
 train=tf.constant(0,name="train")
 signature=tf.compat.v1.saved_model.signature_def_utils.predict_signature_def({"x":value},{"y":result})
 with tf.compat.v1.Session(graph=graph) as session:
  builder.add_meta_graph_and_variables(session,["serve"],signature_def_map={"serving_default":signature},init_op=initialize,train_op=train)
builder.save()
path=Path(sys.argv[1])/"saved_model.pb"
model=saved_model_pb2.SavedModel.FromString(path.read_bytes())
next(n for n in model.meta_graphs[0].graph_def.node if n.name=="stub").attr["NameList"].list.s.append(b"feature")
path.write_bytes(model.SerializeToString(deterministic=True))
'''
        self.run_script(prepare, export_dir)
        self.primary = str(export_dir / "saved_model.pb")
        config = json.loads(self.contract.read_text())
        config["resources"] = "primary"
        self.contract.write_text(json.dumps(config))
        model = self.preview()
        load = '''
import json,sys,tensorflow as tf
tf.compat.v1.disable_eager_execution()
graph=tf.Graph()
with graph.as_default():
 with tf.compat.v1.Session(graph=graph) as session:
  meta=tf.compat.v1.saved_model.loader.load(session,["serve"],sys.argv[1])
  refs=[meta.signature_def[k].outputs[k].name for k in ("__saved_model_init_op","__saved_model_train_op")]
  score=session.run(graph.get_tensor_by_name(meta.signature_def["serving_default"].outputs["y"].name),
                    {graph.get_tensor_by_name("input:0"):[2.,-3.]})
  print(json.dumps({"operations":refs,"score":score.tolist()}))
'''
        self.assertEqual(json.loads(self.run_script(load, model.parent)),
                         {"operations": ["initialize", "train:0"], "score": [4., 9.]})
