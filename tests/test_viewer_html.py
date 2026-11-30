"""Executable JavaScript contracts for the standalone SVG partition viewer."""

from __future__ import annotations

import base64
import json
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

try:
    import tensorflow  # noqa: F401

    HAS_TF = True
except ImportError:
    HAS_TF = False

ROOT = Path(__file__).resolve().parent.parent
NODE = shutil.which("node")


def node(name, side="cpu", scope="", op="Identity"):
    return {
        "name": name,
        "op": op,
        "category": "standard",
        "side": side,
        "device": None,
        "scope": scope,
    }


def edge(source, target, tensor=None, index=0, control=False):
    return {
        "tensor": tensor if tensor is not None else source + ":0",
        "source": source,
        "target": target,
        "index": index,
        "control": control,
    }


def chain(names, control=False):
    return [
        edge(names[index], names[index + 1], control=control)
        for index in range(len(names) - 1)
    ]


def graph(nodes, edges):
    return {"nodes": nodes, "edges": edges}


def scoped_component(prefix, count, side="cpu", scope=None, op="Identity"):
    names = [f"{prefix}_{index}" for index in range(count)]
    nodes = [node(name, side=side, scope=scope if scope is not None else prefix)
             for name in names]
    return names, nodes, chain(names)


@unittest.skipUnless(NODE, "Node.js is not installed")
class ViewerJavaScriptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        html = (ROOT / "tools" / "partition-viewer.html").read_text(encoding="utf-8")
        match = re.search(r"<script>([\s\S]*?)</script>", html)
        if match is None:
            raise AssertionError("partition-viewer.html has no inline script")
        cls.script = match.group(1)

    def run_js(self, body):
        result = subprocess.run(
            [NODE, "-"],
            input=self.script + "\n" + body,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_choose_artifacts_from_directory_or_parent_and_reject_ambiguity(self):
        names = [
            "partition-graph.json",
            "partition-spec.json",
            "validation-report.json",
            "output-manifest.json",
        ]
        direct = [{"name": name, "path": "out/" + name} for name in names]
        selected = self.run_js(
            "const files=" + json.dumps(direct) + ";"
            "const chosen=chooseArtifactFiles(files);"
            "process.stdout.write(JSON.stringify({dir:chosen.directory,keys:Object.keys(chosen.files).sort()}));"
        )
        self.assertEqual(selected["dir"], "out")
        self.assertEqual(
            selected["keys"],
            ["graph", "manifest", "report", "spec"],
        )

        nested = direct + [
            {"name": name, "path": "parent/nested/out/" + name}
            for name in names
        ]
        selected = self.run_js(
            "const chosen=chooseArtifactFiles(" + json.dumps(nested) + ");"
            "process.stdout.write(JSON.stringify({dir:chosen.directory}));"
        )
        self.assertEqual(selected["dir"], "out")

        ambiguous = direct + [
            {"name": name, "path": "two/" + name} for name in names
        ]
        message = self.run_js(
            "try{chooseArtifactFiles(" + json.dumps(ambiguous) + ");"
            "process.stdout.write(JSON.stringify({error:'missing'}));}"
            "catch(error){process.stdout.write(JSON.stringify({error:error.message}));}"
        )
        self.assertIn("歧义", message["error"])

    def test_missing_artifact_set_is_rejected(self):
        message = self.run_js(
            "try{chooseArtifactFiles([{name:'partition-spec.json',path:'old/partition-spec.json'}]);"
            "process.stdout.write(JSON.stringify({error:'missing'}));}"
            "catch(error){process.stdout.write(JSON.stringify({error:error.message}));}"
        )
        self.assertIn("partition-graph.json", message["error"])

    def test_artifact_identity_hashes_and_tag_sets_are_validated(self):
        payloads = {
            "graph": {"schema_version": 1, "graph_sha256": "g" * 64, "tags": ["serve", "train"], "nodes": [], "edges": []},
            "spec": {"schema_version": 2, "model": {"graph_sha256": "g" * 64, "tags": ["train", "serve"]}},
            "report": {"graph_sha256": "g" * 64, "tags": ["serve", "train"]},
            "manifest": {
                "graph_sha256": "g" * 64,
                "tags": ["train", "serve"],
                "partition_graph_sha256": "hg",
                "partition_spec_sha256": "hs",
                "validation_report_sha256": "hr",
            },
        }
        hashes = {"graph": "hg", "spec": "hs", "report": "hr"}
        valid = self.run_js(
            "const result=validateArtifacts(" + json.dumps(payloads) + "," + json.dumps(hashes) + ");"
            "process.stdout.write(JSON.stringify({graph:result.graph.graph_sha256}));"
        )
        self.assertEqual(valid["graph"], "g" * 64)

        invalid = json.loads(json.dumps(payloads))
        invalid["report"]["graph_sha256"] = "other"
        message = self.run_js(
            "try{validateArtifacts(" + json.dumps(invalid) + "," + json.dumps(hashes) + ");"
            "process.stdout.write(JSON.stringify({error:'missing'}));}"
            "catch(error){process.stdout.write(JSON.stringify({error:error.message}));}"
        )
        self.assertIn("graph_sha256", message["error"])

        bad_hash = dict(hashes, graph="wrong")
        message = self.run_js(
            "try{validateArtifacts(" + json.dumps(payloads) + "," + json.dumps(bad_hash) + ");"
            "process.stdout.write(JSON.stringify({error:'missing'}));}"
            "catch(error){process.stdout.write(JSON.stringify({error:error.message}));}"
        )
        self.assertIn("SHA256", message["error"])

    def test_artifact_validation_accepts_known_spec_versions_and_rejects_unknown(self):
        def payloads(spec_version, graph_version=2):
            return {
                "graph": {
                    "schema_version": graph_version,
                    "graph_sha256": "g" * 64,
                    "tags": ["serve"],
                    "nodes": [],
                    "edges": [],
                },
                "spec": {
                    "schema_version": spec_version,
                    "model": {"graph_sha256": "g" * 64, "tags": ["serve"]},
                },
                "report": {"graph_sha256": "g" * 64, "tags": ["serve"]},
                "manifest": {
                    "graph_sha256": "g" * 64,
                    "tags": ["serve"],
                    "partition_graph_sha256": "hg",
                    "partition_spec_sha256": "hs",
                    "validation_report_sha256": "hr",
                },
            }

        hashes = {"graph": "hg", "spec": "hs", "report": "hr"}
        for spec_version in (1, 2, 3, 4, 5):
            for graph_version in (1, 2):
                result = self.run_js(
                    "validateArtifacts(" + json.dumps(payloads(spec_version, graph_version)) + ","
                    + json.dumps(hashes) + ");"
                    "process.stdout.write(JSON.stringify({ok:true}));"
                )
                self.assertTrue(result["ok"])
        message = self.run_js(
            "try{validateArtifacts(" + json.dumps(payloads(6)) + ","
            + json.dumps(hashes) + ");"
            "process.stdout.write(JSON.stringify({error:'missing'}));}"
            "catch(error){process.stdout.write(JSON.stringify({error:error.message}));}"
        )
        self.assertIn("schema_version", message["error"])

        message = self.run_js(
            "try{validateArtifacts(" + json.dumps(payloads(3, 3)) + ","
            + json.dumps(hashes) + ");"
            "process.stdout.write(JSON.stringify({error:'missing'}));}"
            "catch(error){process.stdout.write(JSON.stringify({error:error.message}));}"
        )
        self.assertIn("schema_version", message["error"])

        reserved = payloads(3)
        reserved["graph"]["nodes"] = [
            {"name": "a", "op": "Identity", "side": "model"}
        ]
        message = self.run_js(
            "try{validateArtifacts(" + json.dumps(reserved) + ","
            + json.dumps(hashes) + ");"
            "process.stdout.write(JSON.stringify({error:'missing'}));}"
            "catch(error){process.stdout.write(JSON.stringify({error:error.message}));}"
        )
        self.assertIn("保留值 model", message["error"])

    def test_layout_handles_cycles_isolates_and_disjoint_group_bounds(self):
        graph = {
            "schema_version": 1,
            "graph_sha256": "g" * 64,
            "tags": [],
            "nodes": [
                {"name": "a", "op": "Placeholder", "category": "standard", "side": "cpu", "device": None, "scope": ""},
                {"name": "b", "op": "Identity", "category": "standard", "side": "cpu", "device": None, "scope": ""},
                {"name": "c", "op": "Identity", "category": "standard", "side": "gpu", "device": None, "scope": ""},
                {"name": "d", "op": "Identity", "category": "standard", "side": "gpu", "device": None, "scope": ""},
                {"name": "e", "op": "VariableV2", "category": "resource", "side": "shared", "device": None, "scope": ""},
            ],
            "edges": [
                {"tensor": "a", "source": "a", "target": "b", "index": 0, "control": False},
                {"tensor": "b", "source": "b", "target": "a", "index": 0, "control": True},
                {"tensor": "b", "source": "b", "target": "c", "index": 0, "control": False},
                {"tensor": "d", "source": "d", "target": "d", "index": 0, "control": False},
            ],
        }
        result = self.run_js(
            "const model=new GraphModel(" + json.dumps(graph) + ");"
            "const layout=layoutGraph(model);"
            "process.stdout.write(JSON.stringify({positions:layout.positions,groups:layout.groups,bounds:layout.bounds,components:model.components()}));"
        )
        self.assertEqual(set(result["positions"]), {"a", "b", "c", "d", "e"})
        self.assertEqual(len(result["components"]), 4)
        groups = result["groups"]
        for index, first in enumerate(groups):
            self.assertGreater(first["width"], 0)
            self.assertGreater(first["height"], 0)
            for second in groups[index + 1:]:
                overlap = not (
                    first["x"] + first["width"] <= second["x"]
                    or second["x"] + second["width"] <= first["x"]
                    or first["y"] + first["height"] <= second["y"]
                    or second["y"] + second["height"] <= first["y"]
                )
                self.assertFalse(overlap, (first["id"], second["id"]))

    def test_fit_view_contains_full_graph(self):
        result = self.run_js(
            "const view=fitView({x:10,y:20,width:1000,height:400},800,600);"
            "process.stdout.write(JSON.stringify(view));"
        )
        self.assertLessEqual(result["x"], 10)
        self.assertLessEqual(result["y"], 20)
        self.assertGreaterEqual(result["x"] + result["width"], 1010)
        self.assertGreaterEqual(result["y"] + result["height"], 420)
        self.assertGreater(result["scale"], 0)

    def test_successive_load_resets_search_and_side_filter(self):
        graph = {"nodes": [], "edges": []}
        result = self.run_js(
            "const elements={};global.document={getElementById(id){if(!elements[id])elements[id]={value:'',classList:{remove(){}}};return elements[id];}};"
            "renderGraph=()=>{};renderMetadata=()=>{};"
            "document.getElementById('node-search').value='old';document.getElementById('side-filter').value='gpu';"
            "currentFoldState={overrides:{stale:true}};currentExtraExpanded=['stale'];currentReveal={matchCount:1};"
            "activateArtifacts({graph:" + json.dumps(graph) + ",spec:{},report:{},manifest:{}});"
            "process.stdout.write(JSON.stringify({search:document.getElementById('node-search').value,"
            "side:document.getElementById('side-filter').value,"
            "overrides:currentFoldState.overrides,extra:currentExtraExpanded,reveal:currentReveal}));"
        )
        self.assertEqual(
            result,
            {"search": "", "side": "all", "overrides": {}, "extra": [], "reveal": None},
        )

    def test_side_adjustment_recomputes_components_and_cut_edges_without_mutating_source(self):
        graph = {
            "schema_version": 1,
            "graph_sha256": "g" * 64,
            "tags": [],
            "nodes": [
                {"name": "a", "op": "Identity", "category": "standard", "side": "cpu"},
                {"name": "b", "op": "Identity", "category": "standard", "side": "gpu"},
            ],
            "edges": [{"tensor": "a", "source": "a", "target": "b", "index": 0, "control": False}],
        }
        result = self.run_js(
            "const source=" + json.dumps(graph) + ";const model=new GraphModel(source);"
            "const before={components:model.components().length,boundary:model.boundaryEdges().length};"
            "model.setSide('b','cpu');"
            "const after={components:model.components().length,boundary:model.boundaryEdges().length};"
            "process.stdout.write(JSON.stringify({before,after,sourceSide:source.nodes[1].side,matches:model.matchingNodes('a','all').length,edges:model.edges.length}));"
        )
        self.assertEqual(result["before"], {"components": 2, "boundary": 1})
        self.assertEqual(result["after"], {"components": 1, "boundary": 0})
        self.assertEqual(result["sourceSide"], "gpu")
        self.assertEqual(result["matches"], 1)
        self.assertEqual(result["edges"], 1)


    def test_source_graph_validation_accepts_export_and_rejects_broken_topology(self):
        valid = {
            "kind": "source",
            "schema_version": 1,
            "nodes": [{"name": "a", "op": "Identity"}],
            "edges": [],
        }
        result = self.run_js(
            "const payload=" + json.dumps(valid) + ";"
            "validateSourceGraph(payload);"
            "process.stdout.write(JSON.stringify({kind:payload.kind}));"
        )
        self.assertEqual(result["kind"], "source")

        cases = [
            ({"kind": "partition", "nodes": [], "edges": []}, "kind"),
            (
                {
                    "kind": "source",
                    "nodes": [
                        {"name": "a", "op": "Identity"},
                        {"name": "a", "op": "Identity"},
                    ],
                    "edges": [],
                },
                "重复节点",
            ),
            (
                {
                    "kind": "source",
                    "nodes": [{"name": "a", "op": "Identity"}],
                    "edges": [{"source": "a", "target": "missing"}],
                },
                "端点不存在",
            ),
            ({"kind": "source", "nodes": {}, "edges": []}, "nodes/edges"),
        ]
        for payload, fragment in cases:
            message = self.run_js(
                "try{validateSourceGraph(" + json.dumps(payload) + ");"
                "process.stdout.write(JSON.stringify({error:'missing'}));}"
                "catch(error){process.stdout.write(JSON.stringify({error:error.message}));}"
            )
            self.assertIn(fragment, message["error"])

    def test_source_graph_defaults_to_single_model_region(self):
        data = {
            "kind": "source",
            "schema_version": 1,
            "graph_sha256": "g" * 64,
            "tags": ["serve"],
            "source": {"path": "model.pb"},
            "nodes": [
                {"name": "a", "op": "Identity", "category": "standard", "device": None, "scope": "layer"},
                {"name": "b", "op": "Identity", "category": "standard", "device": None, "scope": "layer"},
                {"name": "c", "op": "Identity", "category": "standard", "device": None, "scope": ""},
            ],
            "edges": [edge("a", "b"), edge("b", "c")],
        }
        result = self.run_js(
            "(function(){const model=new GraphModel(" + json.dumps(data) + ");"
            "const tree=buildFoldTree(model);"
            "const expansion=resolveExpansion(tree,foldAction(tree,{overrides:{}},'default'),[]);"
            "const layout=layoutFoldedGraph(model,tree,expansion);"
            "process.stdout.write(JSON.stringify({raw:model.raw,"
            "sides:model.nodes.map(item=>item.side),roots:tree.roots,"
            "regions:layout.regions.map(item=>({side:item.side,label:item.label})),"
            "positions:Object.keys(layout.positions).sort(),"
            "components:model.components().map(item=>item.id)}));})();"
        )
        self.assertTrue(result["raw"])
        self.assertEqual(set(result["sides"]), {"model"})
        self.assertEqual(result["roots"], ["region:model"])
        self.assertEqual(
            result["regions"],
            [{"side": "model", "label": "原始计算图"}],
        )
        self.assertEqual(result["positions"], ["a", "b", "c"])
        self.assertEqual(result["components"], ["model:1"])

    @unittest.skipUnless(HAS_TF, "TensorFlow is not installed")
    def test_browser_savedmodel_parser_matches_python_source_graph(self):
        from annc_partition.output import build_model_graph
        from annc_partition.reader import SavedModelReader

        try:
            from tests.helpers import write_model
        except ImportError:
            from helpers import write_model

        nodes = [
            {"name": "a", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "b", "op": "Identity", "inputs": ["a", "^a"],
             "attrs": {"T": 1}},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = write_model(directory, nodes, name="browser.pb")
            expected = build_model_graph(SavedModelReader().read(path))
            encoded = base64.b64encode(Path(path).read_bytes()).decode("ascii")
        result = self.run_js(
            "const bytes=Uint8Array.from(Buffer.from('" + encoded + "','base64'));"
            "const parsed=parseSavedModelBytes(bytes);"
            "const graph=savedModelToGraph(parsed,{metaGraphIndex:0,"
            "path:'browser.pb',sizeBytes:bytes.length,sha256:null,resources:{}});"
            "process.stdout.write(JSON.stringify({schema:parsed.schemaVersion,"
            "metaCount:parsed.metaGraphs.length,tags:graph.tags,nodes:graph.nodes,"
            "edges:graph.edges,functionCount:graph.source.function_count,"
            "signatureCount:graph.source.signature_count}));"
        )
        self.assertEqual(result["schema"], 1)
        self.assertEqual(result["metaCount"], 1)
        self.assertEqual(result["tags"], ["serve"])
        self.assertEqual(result["nodes"], expected["nodes"])
        self.assertEqual(result["edges"], expected["edges"])
        self.assertEqual(result["functionCount"], expected["source"]["function_count"])
        self.assertEqual(result["signatureCount"], expected["source"]["signature_count"])

    def test_savedmodel_selection_and_resource_inventory(self):
        descriptors = [
            {"name": "saved_model.pb", "path": "m/saved_model.pb",
             "file": {"size": 100}},
            {"name": "variables.index", "path": "m/variables/variables.index",
             "file": {"size": 20}},
            {"name": "variables.data-00000-of-00001",
             "path": "m/variables/variables.data-00000-of-00001",
             "file": {"size": 200}},
            {"name": "vocab.txt", "path": "m/assets/vocab.txt",
             "file": {"size": 10}},
            {"name": "extra.txt", "path": "m/assets.extra/extra.txt",
             "file": {"size": 5}},
            {"name": "saved_model.pb", "path": "m/1/saved_model.pb",
             "file": {"size": 100}},
        ]
        result = self.run_js(
            "const descriptors=" + json.dumps(descriptors) + ";"
            "const chosen=chooseSavedModelFile(descriptors);"
            "const resources=collectSavedModelResources(descriptors,'m');"
            "process.stdout.write(JSON.stringify({chosen:chosen.path,resources}));"
        )
        self.assertEqual(result["chosen"], "m/saved_model.pb")
        self.assertEqual(
            [item["path"] for item in result["resources"]["variables"]],
            [
                "variables/variables.data-00000-of-00001",
                "variables/variables.index",
            ],
        )
        self.assertEqual(
            [item["path"] for item in result["resources"]["assets"]],
            ["assets/vocab.txt"],
        )
        self.assertEqual(
            [item["path"] for item in result["resources"]["assets_extra"]],
            ["assets.extra/extra.txt"],
        )

        fallback = [
            {"name": "reconstructed_model.pb",
             "path": "model/reconstructed_model.pb", "file": {"size": 1}},
        ]
        result = self.run_js(
            "const chosen=chooseSavedModelFile(" + json.dumps(fallback) + ");"
            "process.stdout.write(JSON.stringify({chosen:chosen.path}));"
        )
        self.assertEqual(result["chosen"], "model/reconstructed_model.pb")

        ambiguous = [
            {"name": "saved_model.pb", "path": "a/saved_model.pb"},
            {"name": "saved_model.pb", "path": "b/saved_model.pb"},
        ]
        message = self.run_js(
            "try{chooseSavedModelFile(" + json.dumps(ambiguous) + ");"
            "process.stdout.write(JSON.stringify({error:'missing'}));}"
            "catch(error){process.stdout.write(JSON.stringify({error:error.message}));}"
        )
        self.assertIn("多个同层级", message["error"])

    def test_browser_savedmodel_parser_rejects_truncated_protobuf(self):
        message = self.run_js(
            "try{parseSavedModelBytes(Uint8Array.from([0x0a,0xff]));"
            "process.stdout.write(JSON.stringify({error:'missing'}));}"
            "catch(error){process.stdout.write(JSON.stringify({error:error.message}));}"
        )
        self.assertIn("protobuf", message["error"])

    def test_large_graph_starts_collapsed_at_component_level(self):
        names = [f"big/n{index}" for index in range(1100)]
        data = graph(
            [node(name, scope="big") for name in names],
            chain(names),
        )
        result = self.run_js(
            "(function(){const model=new GraphModel(" + json.dumps(data) + ");"
            "const tree=buildFoldTree(model);"
            "const base=resolveExpansion(tree,foldAction(tree,{overrides:{}},'default'),[]);"
            "const visible=visibleFoldGraph(model,tree,base);"
            "const layout=layoutFoldedGraph(model,tree,base);"
            "process.stdout.write(JSON.stringify({nodes:model.nodes.length,"
            "regionExpanded:base[tree.roots[0]],"
            "componentExpanded:tree.components.map(id=>base[id]),"
            "visibleNodes:visible.visibleNodeNames.length,"
            "cards:layout.cards.length,components:layout.components.length,"
            "scopes:layout.scopes.length}));})();"
        )
        self.assertEqual(result["nodes"], 1100)
        self.assertTrue(result["regionExpanded"])
        self.assertEqual(result["componentExpanded"], [False])
        self.assertEqual(result["visibleNodes"], 0)
        self.assertEqual(result["cards"], 1)
        self.assertEqual(result["components"], 1)
        self.assertEqual(result["scopes"], 0)

    def test_scope_path_labels_keep_hierarchy_and_depth(self):
        result = self.run_js(
            "process.stdout.write(JSON.stringify({"
            "deep:scopePathLabel({fullLabel:'model/main/filter_transformer/decoder/"
            "att_wrapper/attention',depth:6},48),"
            "short:scopePathLabel({fullLabel:'case/cond/cond',depth:2},48),"
            "leaf:scopePathLabel({fullLabel:'act_all_lookup_embedding_lookup_table',"
            "depth:1},30)}));"
        )
        self.assertTrue(result["deep"].startswith("L6 · model/…/"))
        self.assertTrue(result["deep"].endswith("attention"))
        self.assertEqual(result["short"], "L2 · case/cond/cond")
        self.assertTrue(result["leaf"].startswith("L1 · "))
        self.assertTrue(result["leaf"].endswith("…"))

    def test_inspector_width_is_clamped(self):
        result = self.run_js(
            "process.stdout.write(JSON.stringify([clampInspectorWidth(100),"
            "clampInspectorWidth(400),clampInspectorWidth(999)]));"
        )
        self.assertEqual(result, [220, 400, 560])

    def test_inspector_and_bottom_panel_collapse_state(self):
        result = self.run_js(
            "const store={};"
            "function el(id){if(!store[id]){const classes=new Set();store[id]={classes,attrs:{},"
            "classList:{toggle(name,value){if(value)classes.add(name);else classes.delete(name);},"
            "contains(name){return classes.has(name);}},"
            "setAttribute(name,value){this.attrs[name]=value;}};}return store[id];}"
            "global.document={getElementById:el};"
            "setInspectorCollapsed(true);"
            "const collapsed=store['workspace'].classList.contains('inspector-collapsed');"
            "const collapseExpanded=store['inspector-collapse'].attrs['aria-expanded'];"
            "setInspectorCollapsed(false);"
            "const expanded=!store['workspace'].classList.contains('inspector-collapsed');"
            "setBottomCollapsed(true);"
            "const bottomCollapsed=store['bottom-panel'].classList.contains('collapsed');"
            "const toggleText=store['bottom-toggle'].textContent;"
            "setBottomCollapsed(false);"
            "process.stdout.write(JSON.stringify({collapsed,expanded,collapseExpanded,"
            "bottomCollapsed,toggleText,bottomExpanded:!store['bottom-panel'].classList.contains('collapsed'),"
            "bottomExpandedText:store['bottom-toggle'].textContent}));"
        )
        self.assertTrue(result["collapsed"])
        self.assertTrue(result["expanded"])
        self.assertEqual(result["collapseExpanded"], "false")
        self.assertTrue(result["bottomCollapsed"])
        self.assertEqual(result["toggleText"], "展开元数据")
        self.assertTrue(result["bottomExpanded"])
        self.assertEqual(result["bottomExpandedText"], "收起元数据")

    def test_fold_tree_keeps_scope_groups_inside_same_side_components(self):
        data = graph(
            [
                node("C10/cpu", side="cpu", scope="C10"),
                node("C10/shared", side="shared", scope="C10"),
            ],
            [],
        )
        limits = {"scopeGroupingComponentMin": 1, "scopeBlockMinNodes": 1}
        result = self.run_js(
            "(function(){const model=new GraphModel(" + json.dumps(data) + ");"
            "const tree=buildFoldTree(model,Object.assign({},FOLD_LIMITS,"
            + json.dumps(limits) + "));"
            "const units=Array.from(tree.units.values()).filter(unit=>unit.kind==='scope')"
            ".map(unit=>({id:unit.id,side:unit.side,componentId:unit.componentId,"
            "path:unit.path,nodes:unit.nodeNames}));"
            "process.stdout.write(JSON.stringify({units,roots:tree.roots}));})();"
        )
        self.assertEqual(len(result["units"]), 2)
        by_side = {unit["side"]: unit for unit in result["units"]}
        self.assertEqual(result["roots"], ["region:cpu", "region:shared"])
        self.assertNotEqual(by_side["cpu"]["componentId"], by_side["shared"]["componentId"])
        self.assertEqual(by_side["cpu"]["nodes"], ["C10/cpu"])
        self.assertEqual(by_side["shared"]["nodes"], ["C10/shared"])

    def test_fold_tree_compresses_prunes_and_roots(self):
        nodes = [
            node("one", scope="a/b/one"),
            node("two0", scope="a/b/two"),
            node("two1", scope="a/b/two"),
            *[node(f"eight{index}", side="cpu", scope="a/c/eight") for index in range(8)],
            *[node(f"root{index}", side="cpu", scope="") for index in range(10)],
        ]
        names = [item["name"] for item in nodes]
        data = graph(nodes, chain(names))
        limits = {
            "scopeGroupingComponentMin": 1,
            "scopeBlockMinNodes": 8,
            "rootGroupMinNodes": 8,
        }
        result = self.run_js(
            "(function(){const model=new GraphModel(" + json.dumps(data) + ");"
            "const tree=buildFoldTree(model,Object.assign({},FOLD_LIMITS,"
            + json.dumps(limits) + "));"
            "const units=Array.from(tree.units.values()).filter(unit=>unit.kind==='scope')"
            ".map(unit=>({id:unit.id,path:unit.path,label:unit.label,"
            "nodeCount:unit.nodeCount,childIds:unit.childIds,"
            "directNodeCount:unit.directNodeCount}));"
            "const chains={};for(const name of ['one','eight0','root0'])"
            "chains[name]=tree.nodePath.get(name).chain;"
            "process.stdout.write(JSON.stringify({units,chains,roots:tree.roots}));})();"
        )
        paths = {unit["path"]: unit for unit in result["units"]}
        self.assertNotIn("a/b", paths)
        self.assertNotIn("a/b/one", paths)
        self.assertNotIn("a/b/two", paths)
        self.assertEqual(paths["a"]["nodeCount"], 11)
        self.assertEqual(paths["a"]["directNodeCount"], 3)
        self.assertEqual(paths["a/c/eight"]["nodeCount"], 8)
        self.assertEqual(paths[""]["label"], "(root)")
        self.assertEqual(paths[""]["nodeCount"], 10)
        self.assertEqual(result["chains"]["one"][-1], paths["a"]["id"])
        self.assertEqual(result["chains"]["eight0"][-1], paths["a/c/eight"]["id"])
        self.assertEqual(result["chains"]["root0"][-1], paths[""]["id"])

    def test_fold_tree_disambiguates_sibling_scope_labels(self):
        nodes = [
            *[node(f"x{index}", scope="p/x/a/b") for index in range(8)],
            *[node(f"y{index}", scope="p/y/a/b") for index in range(8)],
        ]
        names = [item["name"] for item in nodes]
        data = graph(nodes, chain(names))
        limits = {
            "scopeGroupingComponentMin": 1,
            "scopeBlockMinNodes": 8,
        }
        result = self.run_js(
            "(function(){const model=new GraphModel(" + json.dumps(data) + ");"
            "const tree=buildFoldTree(model,Object.assign({},FOLD_LIMITS,"
            + json.dumps(limits) + "));"
            "const units=Array.from(tree.units.values()).filter(unit=>unit.kind==='scope')"
            ".map(unit=>({id:unit.id,path:unit.path,label:unit.label,"
            "fullLabel:unit.fullLabel,parentId:unit.parentId}));"
            "process.stdout.write(JSON.stringify({units}));})();"
        )
        leaves = [unit for unit in result["units"] if unit["path"].endswith("/a/b")]
        self.assertEqual(len(leaves), 2)
        self.assertNotEqual(leaves[0]["label"], leaves[1]["label"])
        labels = {unit["label"] for unit in leaves}
        self.assertTrue(any("x/a/b" in label for label in labels))
        self.assertTrue(any("y/a/b" in label for label in labels))
        self.assertTrue(all(unit["fullLabel"] for unit in leaves))

    def test_fold_defaults_auto_drill_and_global_actions(self):
        a_names = [f"big/a/n{index}" for index in range(95)]
        b_names = [f"big/b/n{index}" for index in range(95)]
        nodes = [
            *[node(name, scope="big/a") for name in a_names],
            *[node(name, scope="big/b") for name in b_names],
        ]
        data = graph(nodes, chain(a_names) + chain(b_names) + [edge("big/a/n0", "big/b/n0")])
        result = self.run_js(
            "(function(){const model=new GraphModel(" + json.dumps(data) + ");"
            "const tree=buildFoldTree(model);const compId=tree.components[0];"
            "const regionId=tree.roots[0];"
            "const bigId=scopeUnitId(compId,'big');"
            "const aId=scopeUnitId(compId,'big/a');"
            "const bId=scopeUnitId(compId,'big/b');"
            "const base=foldAction(tree,{overrides:{}},'default');"
            "const baseExp=resolveExpansion(tree,base,[]);"
            "const toggled=foldAction(tree,base,'toggle',compId);"
            "const exp=resolveExpansion(tree,toggled,[]);"
            "const visible=visibleFoldGraph(model,tree,exp);"
            "const expanded=resolveExpansion(tree,foldAction(tree,base,'expand-all'),[]);"
            "const collapsed=resolveExpansion(tree,foldAction(tree,base,'collapse-all'),[]);"
            "const allVisible=visibleFoldGraph(model,tree,expanded);"
            "const noneVisible=visibleFoldGraph(model,tree,collapsed);"
            "process.stdout.write(JSON.stringify({compId,regionId,bigId,aId,bId,"
            "baseRegion:baseExp[regionId],baseComp:baseExp[compId],"
            "baseBig:baseExp[bigId],baseA:baseExp[aId],"
            "expComp:exp[compId],expBig:exp[bigId],"
            "expA:exp[aId],visibleNodes:visible.visibleNodeNames,"
            "visibleUnits:visible.visibleUnitIds,"
            "endpointA:visible.endpointUnit['big/a/n0']||null,"
            "edges:visible.edges.map(item=>({source:item.source,target:item.target,"
            "count:item.count,style:item.style})),"
            "allExpanded:expanded[regionId]&&expanded[compId]&&expanded[aId]&&expanded[bId],"
            "allCollapsed:!collapsed[regionId]&&!collapsed[compId]&&!collapsed[aId]&&!collapsed[bId],"
            "allVisibleCount:allVisible.visibleNodeNames.length,"
            "noneVisibleCount:noneVisible.visibleNodeNames.length}));})();"
        )
        self.assertTrue(result["baseRegion"])
        self.assertTrue(result["baseComp"])
        self.assertTrue(result["baseBig"])
        self.assertFalse(result["baseA"])
        self.assertFalse(result["expComp"])
        self.assertTrue(result["expBig"])
        self.assertFalse(result["expA"])
        self.assertEqual(result["visibleNodes"], [])
        self.assertIn(result["compId"], result["visibleUnits"])
        self.assertEqual(result["endpointA"], result["compId"])
        self.assertEqual(result["edges"], [])
        self.assertTrue(result["allExpanded"])
        self.assertTrue(result["allCollapsed"])
        self.assertEqual(result["allVisibleCount"], 190)
        self.assertEqual(result["noneVisibleCount"], 0)

    def test_fold_search_reveal_is_capped_and_respects_user_collapse(self):
        a_names = [f"big/a/n{index}" for index in range(95)]
        b_names = [f"big/b/n{index}" for index in range(95)]
        nodes = [
            *[node(name, scope="big/a") for name in a_names],
            *[node(name, scope="big/b") for name in b_names],
        ]
        data = graph(nodes, chain(a_names) + chain(b_names) + [edge("big/a/n0", "big/b/n0")])
        result = self.run_js(
            "(function(){const model=new GraphModel(" + json.dumps(data) + ");"
            "const tree=buildFoldTree(model);const compId=tree.components[0];"
            "const regionId=tree.roots[0];"
            "const bigId=scopeUnitId(compId,'big');"
            "const aId=scopeUnitId(compId,'big/a');"
            "const base=foldAction(tree,{overrides:{}},'default');"
            "const before=JSON.stringify(base);"
            "const reveal=searchReveal(tree,base,['big/a/n0'],FOLD_LIMITS);"
            "const revealed=resolveExpansion(tree,base,reveal.extraExpanded);"
            "const visible=visibleFoldGraph(model,tree,revealed);"
            "const userCollapsed=foldAction(tree,base,'toggle',bigId);"
            "const revealRespect=searchReveal(tree,userCollapsed,['big/a/n0'],FOLD_LIMITS);"
            "const respected=resolveExpansion(tree,userCollapsed,revealRespect.extraExpanded);"
            "const visibleRespect=visibleFoldGraph(model,tree,respected);"
            "const capped=searchReveal(tree,base," + json.dumps(a_names + b_names) + ",FOLD_LIMITS);"
            "process.stdout.write(JSON.stringify({compId,regionId,bigId,aId,"
            "extra:reveal.extraExpanded,hidden:reveal.hiddenMatchCount,"
            "limited:reveal.limited,visible:visible.visibleNodeNames,"
            "respectExtra:revealRespect.extraExpanded,"
            "respectHidden:revealRespect.hiddenMatchCount,"
            "respectVisible:visibleRespect.visibleNodeNames,"
            "cappedLimited:capped.limited,cappedExtra:capped.extraExpanded,"
            "cappedHidden:capped.hiddenMatchCount,"
            "stateUnchanged:before===JSON.stringify(base)}));})();"
        )
        self.assertFalse(result["limited"])
        self.assertEqual(result["hidden"], 1)
        self.assertIn("big/a/n0", result["visible"])
        self.assertEqual(len(result["visible"]), 95)
        self.assertNotIn(result["regionId"], result["extra"])
        self.assertNotIn(result["compId"], result["extra"])
        self.assertIn(result["aId"], result["extra"])
        self.assertTrue(result["stateUnchanged"])
        self.assertTrue(result["respectHidden"] >= 1)
        self.assertNotIn(result["bigId"], result["respectExtra"])
        self.assertNotIn(result["aId"], result["respectExtra"])
        self.assertNotIn("big/a/n0", result["respectVisible"])
        self.assertTrue(result["cappedLimited"])
        self.assertEqual(result["cappedExtra"], [])
        self.assertEqual(result["cappedHidden"], 190)

    def test_visible_graph_aggregates_group_edges_and_preserves_leaf_edges(self):
        nodes = [
            node("a1", side="cpu"),
            node("a2", side="cpu"),
            node("b1", side="gpu"),
            node("b2", side="gpu"),
            node("s1", side="shared"),
        ]
        edges = [
            edge("a1", "a2", control=True),
            edge("b1", "b2", control=True),
            edge("a1", "b1"),
            edge("a2", "b2"),
            edge("a1", "s1"),
            edge("a2", "s1", control=True),
            edge("a1", "a1", control=True),
        ]
        data = graph(nodes, edges)
        result = self.run_js(
            "(function(){const model=new GraphModel(" + json.dumps(data) + ");"
            "const tree=buildFoldTree(model);const ids={cpu:regionUnitId('cpu'),"
            "gpu:regionUnitId('gpu'),shared:regionUnitId('shared')};"
            "const folded=resolveExpansion(tree,foldAction(tree,{overrides:{}},'collapse-all'),[]);"
            "const foldedView=visibleFoldGraph(model,tree,folded);"
            "const expanded=resolveExpansion(tree,foldAction(tree,{overrides:{}},'expand-all'),[]);"
            "const expandedView=visibleFoldGraph(model,tree,expanded);"
            "function summary(item){return {source:item.source,target:item.target,"
            "count:item.count,style:item.style,cutCount:item.cutCount,"
            "sharedCrossCount:item.sharedCrossCount,controlCount:item.controlCount};}"
            "process.stdout.write(JSON.stringify({ids,"
            "foldedEdges:foldedView.edges.map(summary),"
            "expandedEdges:expandedView.edges.map(summary),"
            "expandedCount:expandedView.edges.length,"
            "foldedNodes:foldedView.visibleNodeNames,"
            "expandedNodes:expandedView.visibleNodeNames.length}));})();"
        )
        self.assertEqual(result["foldedNodes"], [])
        self.assertEqual(len(result["foldedEdges"]), 2)
        folded = {(item["source"], item["target"]): item for item in result["foldedEdges"]}
        ab = folded[(result["ids"]["cpu"], result["ids"]["gpu"])]
        ac = folded[(result["ids"]["cpu"], result["ids"]["shared"])]
        self.assertEqual(ab["count"], 2)
        self.assertEqual(ab["style"], "cut")
        self.assertEqual(ab["cutCount"], 2)
        self.assertEqual(ac["count"], 2)
        self.assertEqual(ac["style"], "shared-cross")
        self.assertEqual(ac["sharedCrossCount"], 2)
        self.assertEqual(result["expandedNodes"], 5)
        self.assertEqual(result["expandedCount"], 7)
        self.assertTrue(all(item["count"] == 1 for item in result["expandedEdges"]))
        self.assertEqual(
            sum(1 for item in result["expandedEdges"] if item["style"] == "cut"),
            2,
        )
        self.assertEqual(
            sum(1 for item in result["expandedEdges"] if item["style"] == "control"),
            3,
        )
        self.assertEqual(
            sum(1 for item in result["expandedEdges"]
                if item["source"] == item["target"]),
            1,
        )

    def test_folded_layout_contains_nested_boxes_and_is_deterministic(self):
        x_names = [f"x/n{index}" for index in range(30)]
        y_names = [f"y/n{index}" for index in range(30)]
        root_names = [f"root{index}" for index in range(4)]
        nodes = [
            *[node(name, scope="x") for name in x_names],
            *[node(name, scope="y") for name in y_names],
            *[node(name, scope="") for name in root_names],
        ]
        edges = (
            chain(x_names)
            + chain(y_names)
            + chain(root_names)
            + [edge(x_names[0], root_names[0]), edge(root_names[-1], y_names[0])]
        )
        data = graph(nodes, edges)
        result = self.run_js(
            "(function(){const model=new GraphModel(" + json.dumps(data) + ");"
            "const tree=buildFoldTree(model);const compId=tree.components[0];"
            "const xId=scopeUnitId(compId,'x');"
            "const yId=scopeUnitId(compId,'y');"
            "let state=foldAction(tree,{overrides:{}},'default');"
            "state=foldAction(tree,state,'toggle',xId);"
            "const expansion=resolveExpansion(tree,state,[]);"
            "const layout=layoutFoldedGraph(model,tree,expansion);"
            "const again=layoutFoldedGraph(model,tree,expansion);"
            "const xRect=layout.unitRects[xId],yRect=layout.unitRects[yId],"
            "compRect=layout.unitRects[compId];"
            "const inside=(rect,outer)=>rect.x>=outer.x-.01&&rect.y>=outer.y-.01&&"
            "rect.x+rect.width<=outer.x+outer.width+.01&&"
            "rect.y+rect.height<=outer.y+outer.height+.01;"
            "const overlap=(a,b)=>!(a.x+a.width<=b.x+.01||b.x+b.width<=a.x+.01||"
            "a.y+a.height<=b.y+.01||b.y+b.height<=a.y+.01);"
            "const xNodes=" + json.dumps(x_names) + ".every(name=>layout.positions[name]&&inside(layout.positions[name],xRect));"
            "const rootNodes=" + json.dumps(root_names) + ".every(name=>layout.positions[name]&&inside(layout.positions[name],compRect));"
            "const siblings=[xRect,yRect].concat(" + json.dumps(root_names) + ".map(name=>layout.positions[name]));"
            "let hasOverlap=false;for(let i=0;i<siblings.length;i++)"
            "for(let j=i+1;j<siblings.length;j++)if(overlap(siblings[i],siblings[j]))hasOverlap=true;"
            "process.stdout.write(JSON.stringify({visible:Object.keys(layout.positions).length,"
            "hasY:" + json.dumps(y_names) + ".some(name=>layout.positions[name]),"
            "xNodes,rootNodes,hasOverlap,"
            "xInsideComp:inside(xRect,compRect),yInsideComp:inside(yRect,compRect),"
            "xIsScope:layout.scopes.some(item=>item.id===xId&&!item.collapsed),"
            "yIsCard:layout.cards.some(item=>item.id===yId),"
            "deterministic:JSON.stringify(layout)===JSON.stringify(again)}));})();"
        )
        self.assertEqual(result["visible"], 34)
        self.assertFalse(result["hasY"])
        self.assertTrue(result["xNodes"])
        self.assertTrue(result["rootNodes"])
        self.assertFalse(result["hasOverlap"])
        self.assertTrue(result["xInsideComp"])
        self.assertTrue(result["yInsideComp"])
        self.assertTrue(result["xIsScope"])
        self.assertTrue(result["yIsCard"])
        self.assertTrue(result["deterministic"])

    def test_waterfall_layout_places_ranks_top_to_bottom(self):
        names = ["source", "a", "b", "c", "sink"]
        data = graph(
            [node(name) for name in names],
            [
                edge("source", "a"),
                edge("source", "b"),
                edge("source", "c"),
                edge("a", "sink"),
                edge("b", "sink"),
                edge("c", "sink"),
            ],
        )
        result = self.run_js(
            "(function(){currentLayoutMode='waterfall';"
            "const model=new GraphModel(" + json.dumps(data) + ");"
            "const tree=buildFoldTree(model);"
            "const layout=layoutFoldedGraph(model,tree,"
            "resolveExpansion(tree,foldAction(tree,{overrides:{}},'default'),[]));"
            "process.stdout.write(JSON.stringify(layout.positions));})();"
        )
        self.assertLess(result["source"]["y"] + result["source"]["height"],
                        result["a"]["y"])
        self.assertEqual(result["a"]["y"], result["b"]["y"])
        self.assertEqual(result["b"]["y"], result["c"]["y"])
        self.assertLess(result["a"]["y"] + result["a"]["height"],
                        result["sink"]["y"])

    def test_layout_wraps_wide_ranks_and_balances_tall_chains(self):
        leaf_names = [f"leaf{index}" for index in range(30)]
        nodes = [node("source"), *[node(name) for name in leaf_names]]
        edges = [edge("source", name) for name in leaf_names]
        star = graph(nodes, edges)
        chain_names = [f"c{index}" for index in range(10)]
        tall = graph(
            [node(name) for name in chain_names],
            chain(chain_names),
        )
        result = self.run_js(
            "(function(){currentLayoutMode='compact';"
            "const starModel=new GraphModel(" + json.dumps(star) + ");"
            "const starTree=buildFoldTree(starModel);"
            "const starLayout=layoutFoldedGraph(starModel,starTree,"
            "resolveExpansion(starTree,foldAction(starTree,{overrides:{}},'default'),[]));"
            "const tallModel=new GraphModel(" + json.dumps(tall) + ");"
            "const tallTree=buildFoldTree(tallModel);"
            "const tallLayout=layoutFoldedGraph(tallModel,tallTree,"
            "resolveExpansion(tallTree,foldAction(tallTree,{overrides:{}},'default'),[]));"
            "process.stdout.write(JSON.stringify({"
            "starCount:Object.keys(starLayout.positions).length,"
            "starAspect:starLayout.bounds.width/starLayout.bounds.height,"
            "tallCount:Object.keys(tallLayout.positions).length,"
            "tallAspect:tallLayout.bounds.width/tallLayout.bounds.height}));})();"
        )
        self.assertEqual(result["starCount"], 31)
        self.assertEqual(result["tallCount"], 10)
        self.assertLess(result["starAspect"], 4)
        self.assertGreater(result["tallAspect"], 0.5)

    def test_component_ids_do_not_collide_with_object_prototype_keys(self):
        data = graph(
            [node("a", side="constructor"), node("b", side="constructor")],
            [],
        )
        result = self.run_js(
            "const model=new GraphModel(" + json.dumps(data) + ");"
            "process.stdout.write(JSON.stringify({sides:model.sideOrder,"
            "ids:model.components().map(item=>item.id)}));"
        )
        self.assertEqual(result["sides"], ["constructor"])
        self.assertEqual(result["ids"], ["constructor:1", "constructor:2"])

    def test_legend_entries_keep_static_items(self):
        data = graph(
            [node("cpu_a", side="cpu"), node("npu_a", side="npu")],
            [],
        )
        result = self.run_js(
            "const model=new GraphModel(" + json.dumps(data) + ");"
            "process.stdout.write(JSON.stringify(legendEntries(model)));"
        )
        labels = [entry["label"] for entry in result]
        self.assertIn("CPU 区域", labels)
        self.assertIn("NPU 区域", labels)
        self.assertIn("常量组", labels)
        self.assertIn("跨目标切分边", labels)
        self.assertTrue(result[-1]["line"])

    def test_populate_side_filter_keeps_static_legend_items(self):
        data = graph(
            [node("cpu_a", side="cpu"), node("npu_a", side="npu")],
            [],
        )
        result = self.run_js(
            "const store={};"
            "function element(id){if(!store[id])store[id]={id,children:[],value:'',"
            "replaceChildren(){this.children=[];},append(...items){this.children.push(...items);}};"
            "return store[id];}"
            "global.document={getElementById:element,"
            "createElement(tag){return {tag,children:[],textContent:'',className:'',"
            "style:{setProperty(name,value){this[name]=value;}},"
            "append(...items){this.children.push(...items);}};},"
            "createTextNode(text){return {text};}};"
            "const model=new GraphModel(" + json.dumps(data) + ");"
            "populateSideFilter(model);"
            "const legend=store['legend'];"
            "process.stdout.write(JSON.stringify({"
            "options:store['side-filter'].children.map(item=>item.value),"
            "labels:legend.children.map(item=>item.children.map(child=>child.text||'').join('')),"
            "lastClass:legend.children[legend.children.length-1].children[0].className}));"
        )
        self.assertEqual(result["options"], ["all", "cpu", "npu"])
        self.assertEqual(
            result["labels"],
            ["CPU 区域", "NPU 区域", "常量组", "跨目标切分边"],
        )
        self.assertEqual(result["lastClass"], "legend-line")

    def test_multi_target_regions_follow_host_then_sorted_targets(self):
        nodes = [
            node("cpu_a", side="cpu"),
            node("gpu_a", side="gpu"),
            node("npu_a", side="npu"),
            node("shared_a", side="shared"),
        ]
        edges = [
            edge("cpu_a", "gpu_a"),
            edge("gpu_a", "npu_a"),
        ]
        data = dict(graph(nodes, edges), host="cpu", schema_version=2)
        result = self.run_js(
            "(function(){const model=new GraphModel(" + json.dumps(data) + ");"
            "const tree=buildFoldTree(model);"
            "const base=resolveExpansion(tree,foldAction(tree,{overrides:{}},'default'),[]);"
            "const layout=layoutFoldedGraph(model,tree,base);"
            "process.stdout.write(JSON.stringify({sides:model.sideOrder,"
            "roots:tree.roots,regions:layout.regions.map(item=>item.side),"
            "cuts:model.boundaryEdges().map(item=>item.source+'->'+item.target),"
            "labels:tree.roots.map(id=>tree.units.get(id).label)}));})();"
        )
        self.assertEqual(result["sides"], ["cpu", "gpu", "npu", "shared"])
        self.assertEqual(
            result["roots"],
            ["region:cpu", "region:gpu", "region:npu", "region:shared"],
        )
        self.assertEqual(result["regions"], ["cpu", "gpu", "npu", "shared"])
        self.assertEqual(result["cuts"], ["cpu_a->gpu_a", "gpu_a->npu_a"])
        self.assertIn("NPU 区域", result["labels"])

    def test_regions_group_components_and_preserve_cross_region_edges(self):
        nodes = [
            node("cpu_a", side="cpu"),
            node("cpu_b", side="cpu"),
            node("gpu_a", side="gpu"),
            node("gpu_b", side="gpu"),
            node("shared_a", side="shared"),
        ]
        edges = [
            edge("cpu_a", "cpu_b"),
            edge("gpu_a", "gpu_b"),
            edge("cpu_a", "gpu_a"),
            edge("cpu_b", "gpu_b"),
            edge("cpu_a", "shared_a"),
        ]
        data = graph(nodes, edges)
        result = self.run_js(
            "(function(){const model=new GraphModel(" + json.dumps(data) + ");"
            "const tree=buildFoldTree(model);"
            "const base=resolveExpansion(tree,foldAction(tree,{overrides:{}},'default'),[]);"
            "const layout=layoutFoldedGraph(model,tree,base);"
            "const collapsed=resolveExpansion(tree,foldAction(tree,{overrides:{}},'collapse-all'),[]);"
            "const folded=visibleFoldGraph(model,tree,collapsed);"
            "const rects={};for(const item of layout.regions)rects[item.side]=item;"
            "const inside=(a,b)=>a.x+a.width<=b.x+.01||b.x+b.width<=a.x+.01||"
            "a.y+a.height<=b.y+.01||b.y+b.height<=a.y+.01;"
            "process.stdout.write(JSON.stringify({roots:tree.roots,"
            "components:tree.components,"
            "componentCounts:tree.regions.map(id=>tree.units.get(id).childIds.length),"
            "regions:layout.regions.map(item=>item.side),"
            "cpuBeforeGpu:rects.cpu.x+rects.cpu.width<=rects.gpu.x,"
            "sharedBelow:rects.shared.y>=Math.max(rects.cpu.y+rects.cpu.height,"
            "rects.gpu.y+rects.gpu.height),"
            "foldedNodes:folded.visibleNodeNames.length,"
            "foldedUnits:folded.visibleUnitIds,"
            "edges:folded.edges.map(item=>({source:item.source,target:item.target,"
            "count:item.count,style:item.style}))}));})();"
        )
        self.assertEqual(
            result["roots"],
            ["region:cpu", "region:gpu", "region:shared"],
        )
        self.assertEqual(result["componentCounts"], [1, 1, 1])
        self.assertEqual(result["regions"], ["cpu", "gpu", "shared"])
        self.assertTrue(result["cpuBeforeGpu"])
        self.assertTrue(result["sharedBelow"])
        self.assertEqual(result["foldedNodes"], 0)
        self.assertEqual(
            result["foldedUnits"],
            ["region:cpu", "region:gpu", "region:shared"],
        )
        folded = {(item["source"], item["target"]): item for item in result["edges"]}
        cut = folded[("region:cpu", "region:gpu")]
        self.assertEqual(cut["count"], 2)
        self.assertEqual(cut["style"], "cut")
        shared = folded[("region:cpu", "region:shared")]
        self.assertEqual(shared["count"], 1)
        self.assertEqual(shared["style"], "shared-cross")

    def test_const_nodes_fold_into_compact_groups(self):
        identities = [f"layer/id{index}" for index in range(50)]
        constants = [f"layer/const{index}" for index in range(20)]
        nodes = [
            *[node(name, scope="layer") for name in identities],
            *[node(name, scope="layer", op="Const") for name in constants],
        ]
        edges = chain(identities) + [edge(name, identities[0]) for name in constants]
        data = graph(nodes, edges)
        result = self.run_js(
            "(function(){const model=new GraphModel(" + json.dumps(data) + ");"
            "const tree=buildFoldTree(model);const compId=tree.components[0];"
            "const regionId=tree.roots[0];"
            "const scopeId=scopeUnitId(compId,'layer');"
            "const constChain=tree.nodePath.get('layer/const0').chain;"
            "const constId=constChain[constChain.length-1];"
            "const constUnit=tree.units.get(constId),scopeUnit=tree.units.get(scopeId);"
            "const base=foldAction(tree,{overrides:{}},'default');"
            "let state=foldAction(tree,base,'toggle',scopeId);"
            "const expansion=resolveExpansion(tree,state,[]);"
            "const visible=visibleFoldGraph(model,tree,expansion);"
            "const layout=layoutFoldedGraph(model,tree,expansion);"
            "const allExpanded=resolveExpansion(tree,foldAction(tree,base,'expand-all'),[]);"
            "const allVisible=visibleFoldGraph(model,tree,allExpanded);"
            "process.stdout.write(JSON.stringify({regionId,compId,scopeId,constId,"
            "constKind:constUnit.kind,constNodes:constUnit.nodeCount,"
            "constLabel:constUnit.label,constParent:constUnit.parentId,"
            "constDefault:constUnit.defaultExpanded,"
            "scopeConstCount:scopeUnit.constCount,"
            "scopeTopOps:scopeUnit.topOps.map(item=>item.op),"
            "defaultScopeExpanded:resolveExpansion(tree,base,[])[scopeId],"
            "defaultConstExpanded:resolveExpansion(tree,base,[])[constId],"
            "visibleNodes:visible.visibleNodeNames.length,"
            "constCard:layout.constGroups.some(item=>item.id===constId&&item.collapsed),"
            "edges:visible.edges.map(item=>({source:item.source,target:item.target,"
            "count:item.count,style:item.style})),"
            "allVisibleNodes:allVisible.visibleNodeNames.length,"
            "allConstExpanded:resolveExpansion(tree,foldAction(tree,base,'expand-all'),[])[constId]}));})();"
        )
        self.assertEqual(result["constKind"], "const")
        self.assertEqual(result["constNodes"], 20)
        self.assertEqual(result["constLabel"], "常量")
        self.assertEqual(result["constParent"], result["scopeId"])
        self.assertFalse(result["constDefault"])
        self.assertEqual(result["scopeConstCount"], 20)
        self.assertNotIn("Const", result["scopeTopOps"])
        self.assertFalse(result["defaultScopeExpanded"])
        self.assertFalse(result["defaultConstExpanded"])
        self.assertEqual(result["visibleNodes"], 50)
        self.assertTrue(result["constCard"])
        self.assertEqual(len(result["edges"]), 50)
        const_edge = next(
            item for item in result["edges"] if item["source"] == result["constId"]
        )
        self.assertEqual(const_edge["target"], "node:" + identities[0])
        self.assertEqual(const_edge["count"], 20)
        self.assertEqual(
            sum(1 for item in result["edges"] if item["count"] > 1),
            1,
        )
        self.assertEqual(result["allVisibleNodes"], 70)
        self.assertTrue(result["allConstExpanded"])

    def test_large_graph_keeps_regions_expanded_and_folds_small_components(self):
        big_names = [f"big{index}" for index in range(70)]
        small_names = ["small0", "small1"]
        nodes = [node(name) for name in big_names + small_names]
        edges = chain(big_names) + chain(small_names)
        data = graph(nodes, edges)
        result = self.run_js(
            "(function(){const model=new GraphModel(" + json.dumps(data) + ");"
            "const tree=buildFoldTree(model);"
            "const expansion=resolveExpansion(tree,foldAction(tree,{overrides:{}},'default'),[]);"
            "const visible=visibleFoldGraph(model,tree,expansion);"
            "const layout=layoutFoldedGraph(model,tree,expansion);"
            "process.stdout.write(JSON.stringify({roots:tree.roots,"
            "components:tree.components,regionExpanded:expansion[tree.roots[0]],"
            "componentExpanded:tree.components.map(id=>expansion[id]),"
            "nodes:visible.visibleNodeNames.length,"
            "units:visible.visibleUnitIds.length,"
            "cards:layout.cards.length,regions:layout.regions.length}));})();"
        )
        self.assertEqual(result["roots"], ["region:cpu"])
        self.assertTrue(result["regionExpanded"])
        self.assertEqual(result["componentExpanded"], [True, False])
        self.assertEqual(result["nodes"], 0)
        self.assertEqual(result["units"], 4)
        self.assertEqual(result["cards"], 2)
        self.assertEqual(result["regions"], 1)

    def test_layout_gives_small_ranks_at_least_two_columns(self):
        names = ["source", "leaf0", "leaf1", "leaf2"]
        data = graph(
            [node(name) for name in names],
            [edge("source", name) for name in names[1:]],
        )
        result = self.run_js(
            "(function(){const model=new GraphModel(" + json.dumps(data) + ");"
            "const tree=buildFoldTree(model);"
            "const expansion=resolveExpansion(tree,foldAction(tree,{overrides:{}},'default'),[]);"
            "const layout=layoutFoldedGraph(model,tree,expansion);"
            "process.stdout.write(JSON.stringify({nodes:Object.keys(layout.positions).length,"
            "width:layout.components[0].width,height:layout.components[0].height}));})();"
        )
        self.assertEqual(result["nodes"], 4)
        self.assertGreater(result["width"], 300)
        self.assertGreater(result["width"], result["height"])

    def test_small_graph_expands_every_node_and_resolves_selection(self):
        nodes = [
            node("c1"), node("c2"), node("c3"),
            node("g1", side="gpu"), node("g2", side="gpu"),
            node("g3", side="gpu"),
        ]
        edges = [
            edge("c1", "c2"), edge("c2", "c3"),
            edge("g1", "g2"),
            edge("c3", "g1"), edge("c3", "g3"),
        ]
        data = graph(nodes, edges)
        result = self.run_js(
            "(function(){const model=new GraphModel(" + json.dumps(data) + ");"
            "const tree=buildFoldTree(model);"
            "const state=foldAction(tree,{overrides:{}},'default');"
            "const expansion=resolveExpansion(tree,state,[]);"
            "const visible=visibleFoldGraph(model,tree,expansion);"
            "const layout=layoutFoldedGraph(model,tree,expansion);"
            "process.stdout.write(JSON.stringify({"
            "collapsedComponents:Object.values(expansion).filter(value=>!value).length,"
            "visible:visible.visibleNodeNames.slice().sort(),"
            "positions:Object.keys(layout.positions).length,"
            "cards:layout.cards.length,"
            "kept:resolveSelection('c1',visible.visibleNodeNames),"
            "removed:resolveSelection('missing',visible.visibleNodeNames)}));})();"
        )
        self.assertEqual(result["collapsedComponents"], 0)
        self.assertEqual(result["visible"], ["c1", "c2", "c3", "g1", "g2", "g3"])
        self.assertEqual(result["positions"], 6)
        self.assertEqual(result["cards"], 0)
        self.assertEqual(result["kept"], "c1")
        self.assertIsNone(result["removed"])


if __name__ == "__main__":
    unittest.main()
