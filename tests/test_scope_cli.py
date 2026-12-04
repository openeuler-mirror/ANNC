"""Black-box scope export/replay; external DLRM loading is explicitly opt-in."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

try:
    from tests.helpers import write_inference_model, write_model
except ImportError:  # unittest discovery
    from helpers import write_inference_model, write_model


class ScopeCliTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)
        self.model = write_inference_model(self.path, [
            {'name': 'input', 'op': 'Placeholder', 'attrs': {'dtype': 1}},
            {'name': 'features/lookup', 'op': 'GatherV2', 'inputs': ['input'], 'attrs': {'T': 1}},
            {'name': 'layers/project', 'op': 'MatMul', 'inputs': ['features/lookup'], 'attrs': {'T': 1}}])
        self.hw = Path(__file__).resolve().parents[1] / 'config/hardware/hardware-spec.json'

    def cli(self, *args, seed='1'):
        return subprocess.run([sys.executable, '-m', 'annc_partition', self.model, *map(str, args)],
                              capture_output=True, text=True, check=False, timeout=120,
                              env={**os.environ, 'PYTHONHASHSEED': seed,
                                   'TF_CPP_MIN_LOG_LEVEL': '2', 'CUDA_VISIBLE_DEVICES': ''})

    def test_export_repeat_and_config_replay(self):
        before = Path(self.model).read_bytes()
        snapshots = []
        # LookupTableFindV2 makes a nontrivial atomic group; hash seeds must not affect the final spec.
        self.model = write_inference_model(self.path, [
            {'name': 'input', 'op': 'Placeholder', 'attrs': {'dtype': 1}},
            {'name': 'a/x', 'op': 'MatMul', 'inputs': ['input'], 'attrs': {'T': 1}},
            {'name': 'b/x', 'op': 'LookupTableFindV2', 'inputs': ['a/x'], 'attrs': {'T': 1}},
            {'name': 'c/x', 'op': 'MatMul', 'inputs': ['b/x'], 'attrs': {'T': 1}},
            {'name': 'd/x', 'op': 'GatherV2', 'inputs': ['c/x'], 'attrs': {'T': 1}}], name='atomic.pb')
        raw = Path(self.model).read_bytes()
        first = self.path / 'first'
        for name, args, seed in (
            ('first', ('-g', 'scope', '--hardware', self.hw), '1'),
            ('repeat', ('-g', 'scope', '--hardware', self.hw), '2'),
            ('replay', ('-c', first / 'partition-spec.json'), '3'),
        ):
            out = self.path / name
            result = self.cli(*args, '-o', out, seed=seed)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('deployable=false', result.stdout)
            snapshots.append({p.relative_to(out): p.read_bytes() for p in out.rglob('*') if p.is_file()})
        self.assertEqual(snapshots[0], snapshots[1])
        self.assertEqual(snapshots[0], snapshots[2])
        self.assertEqual(Path(self.model).read_bytes(), raw)
        self.assertEqual((self.path / 'model.pb').read_bytes(), before)

    def test_fetches_build_and_replay_signature_without_model_spec(self):
        nodes = [
            {'name': 'x', 'op': 'Placeholder', 'attrs': {'dtype': 1}},
            {'name': 'unused', 'op': 'Placeholder', 'attrs': {'dtype': 1}},
            {'name': 'dense/mm', 'op': 'MatMul', 'inputs': ['x', 'x'], 'attrs': {'T': 1}},
            {'name': 'dense/copy', 'op': 'Identity', 'inputs': ['dense/mm'],
             'attrs': {'T': 1}},
        ]
        self.model = write_model(self.path, nodes)
        out = self.path / 'auto'
        args = ('-g', 'scope', '--hardware', self.hw)
        run = self.cli(*args, '--fetch', 'copied=dense/copy:0', '--fetch', 'dense/mm', '-o', out)
        self.assertEqual(run.returncode, 0, run.stderr)
        spec = json.loads((out / 'partition-spec.json').read_bytes())
        interface = spec['model']['interface']
        self.assertEqual([i['name'] for i in interface['inputs']], ['x'])
        self.assertEqual({i['name']: (i['tensor'], i['dtype']) for i in interface['outputs']},
                         {'copied': ('dense/copy:0', 'float32'), 'dense/mm': ('dense/mm:0', 'float32')})
        replay = self.path / 'replay'
        result = self.cli('-c', out / 'partition-spec.json', '-o', replay)
        self.assertEqual(result.returncode, 0, result.stderr)
        for file in out.rglob('*'):
            if file.is_file():
                self.assertEqual(file.read_bytes(), (replay / file.relative_to(out)).read_bytes())
        self.model = write_inference_model(self.path, nodes)
        signed = self.cli(*args, '--fetch', 'dense/mm', '-o', self.path / 'signed')
        self.assertEqual(signed.returncode, 2)
        self.assertIn('SignatureDef', signed.stderr)

    def test_invalid_options_and_policy_leave_no_output(self):
        policy = self.path / 'bad.json'
        policy.write_text('{"cpu": ["MatMul"], "gpu": ["MatMul"]}')
        for args, message in (
            (('-g', 'scope'), 'CPU-only'),
            (('-g', 'scope', '--hardware', self.hw, '--op-affinity', policy), 'both groups'),
            (('-c', 'unused.json', '--model-spec', 'other.json'), 'unrecognized arguments'),
            (('-c', 'unused.json', '--hardware', self.hw), 'requires --heuristic scope'),
            (('-c', 'unused.json', '--op-affinity', policy), 'requires --heuristic scope'),
        ):
            with self.subTest(args=args):
                out = self.path / 'out'
                result = self.cli(*args, '-o', out)
                self.assertEqual(result.returncode, 2)
                self.assertIn(message, result.stderr)
                self.assertFalse(out.exists())

    def test_affinity_override(self):
        policy = self.path / 'ops.json'
        policy.write_text('{"cpu": ["MatMul"], "gpu": ["GatherV2"]}')
        out = self.path / 'out'
        result = self.cli('-g', 'scope', '--hardware', self.hw, '--op-affinity', policy, '-o', out)
        self.assertEqual(result.returncode, 0, result.stderr)
        spec = json.loads((out / 'partition-spec.json').read_bytes())
        devices = spec['origin']['planning']['target_devices']
        self.assertEqual({u['id']: devices[t['id']]['type'] for t in spec['partition']['targets'] for u in t['units']},
                         {'input': 'cpu', 'features': 'gpu', 'layers': 'cpu'})

    @unittest.skipUnless(os.environ.get('ANNC_PARTITION_TEST_DLRM'), 'set ANNC_PARTITION_TEST_DLRM to saved_model.pb')
    def test_dlrm_partition_and_load(self):
        import tensorflow as tf
        from tensorflow.core.protobuf import saved_model_pb2
        self.model = os.environ['ANNC_PARTITION_TEST_DLRM']
        model = Path(self.model)
        manual = json.loads((Path(__file__).resolve().parents[1] / 'config/partition/dlrm-mlp-gpu.json').read_text())
        if hashlib.sha256(model.read_bytes()).hexdigest() != manual['model']['graph_sha256']:
            self.skipTest('DLRM fingerprint differs from the reference configuration')
        before = {p.relative_to(model.parent): hashlib.sha256(p.read_bytes()).digest()
                  for p in model.parent.rglob('*') if p.is_file()}
        out = self.path / 'dlrm'
        result = self.cli('-g', 'scope', '--hardware', self.hw, '-o', out)
        self.assertEqual(result.returncode, 0, result.stderr)
        spec = json.loads((out / 'partition-spec.json').read_bytes())
        graph = json.loads((out / 'validation-report.json').read_bytes())
        self.assertFalse(graph['report']['errors'])
        self.assertFalse(spec['origin']['planning']['deployable'])
        topology = json.loads((out / 'partition-graph.json').read_bytes())
        nodes = {n['name'] for n in topology['nodes']}
        shared = set(graph['shared_infrastructure_nodes'])
        target_types = spec['origin']['planning']['target_devices']
        resolved = {n: target_types[side['id']]['type'] for side in graph['sides'] for n in side['nodes']}
        expected = {n: next((t['id'] for t in manual['partition']['targets'] for u in t['units']
                    if n == u['id'] or n.startswith(u['id'] + '/')), manual['partition']['unassigned'])
                    for n in nodes - shared}
        self.assertEqual(len(spec['partition']['targets']), 2)
        self.assertEqual(resolved, expected)
        self.assertEqual(graph['metrics']['side_node_counts'], {'part_000': 2045, 'part_001': 102})
        self.assertEqual(len(shared), 481)
        self.assertEqual(len(graph['boundary_edges']), 2)
        manifest = json.loads((out / 'output-manifest.json').read_bytes())
        self.assertEqual(manifest['pruning']['dead_node_count'], 248)
        self.assertEqual(len(nodes), 2628)
        for target in spec['partition']['targets']:
            saved = saved_model_pb2.SavedModel.FromString(
                (out / target['id'] / 'saved_model.pb').read_bytes()
            )
            if target['id'] == spec['partition']['host']:
                # Loading the caller additionally requires the compiled custom op.
                self.assertEqual(sum(n.op == 'AnncRemoteCall'
                                     for n in saved.meta_graphs[0].graph_def.node), 1)
                continue
            with tf.Graph().as_default(), tf.compat.v1.Session(config=tf.compat.v1.ConfigProto(
                    allow_soft_placement=True, device_count={'GPU': 0},
                    intra_op_parallelism_threads=1, inter_op_parallelism_threads=1)) as session:
                tf.compat.v1.saved_model.loader.load(session, spec['model']['tags'], str(out / target['id']))
        self.assertEqual(before, {p.relative_to(model.parent): hashlib.sha256(p.read_bytes()).digest()
                                  for p in model.parent.rglob('*') if p.is_file()})
