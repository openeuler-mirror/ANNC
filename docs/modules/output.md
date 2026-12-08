---
title: output 模块
type: module
status: active
owner: "@li-yancheng"
created: 2026-11-30
updated: 2026-12-07
tags: [module, output, artifacts]
related:
  - README.md
  - communication/README.md
  - ../guides/getting-started.md
  - ../guides/viewer.md
---

# output 模块

## 1. 职责与边界

`output/` 把通信复核通过的 `ConnectedPlan` 原子写为两份独立 SavedModel 与完整审计产物，并生成查看器所需的图拓扑 JSON。它负责目录校验、资源复制、哈希记录与发布。

- 输入：`SavedModelFile`、`ValidatedPlan`、`ConnectedPlan`、输出目录。
- 输出：`<target>/saved_model.pb`、`variables/`、`assets/`、`assets.extra/` 与五份 JSON。
- 边界：本模块写文件与计算哈希；合法性已由 validate 与 communication 判定。

## 2. 目录与关键文件

| 文件 | 角色 |
|---|---|
| `output/output.py` | `write_partitioned_model()`、`SideSummary`、`OutputError`；目录校验、资源复制、manifest。 |
| `output/viewer.py` | `build_model_graph()`、`build_partition_graph()`、`model_graph_bytes()`、`partition_graph_bytes()`。 |
| `output/__init__.py` | 导出公共函数与类型。 |

## 3. 公共接口

### 3.1 写出

```python
write_partitioned_model(model, plan, output_dir, connected=connected)
```

处理顺序：

1. 校验输出目录：与输入模型目录不同、存在时为目录、已存在时必须为空。
2. 在父目录创建 `.<name>.tmp-<pid>` 暂存目录。
3. 按 `ConnectedPlan.models` 逐个写出 `saved_model.pb`，复制 `variables/`、`assets/`、`assets.extra/` 并记录每个文件的 SHA256。
4. 写出 `partition-spec.json`、`validation-report.json`、`partition-graph.json`、`communication-plan.json`、`output-manifest.json`。
5. 通过 `os.replace()` 原子发布；任一步失败时删除暂存目录。

### 3.2 产物

```text
out-connected/
├── cpu/                       # caller：公开 serving 签名与 AnncRemoteCall
├── gpu/                       # callee：远程输入、计算区域与调用签名
├── communication-plan.json    # schema v2：区域、契约、call id 与计划身份
├── partition-spec.json        # 规范化 PartitionSpec
├── validation-report.json     # 独立切分校验与边界证据
├── partition-graph.json       # 节点、边与目标归属
└── output-manifest.json       # 哈希链、剪枝、通信摘要与 deployable=false
```

### 3.3 manifest 结构

| 键 | 内容 |
|---|---|
| `source` | 源模型路径、SHA256、字节数。 |
| `graph_sha256`、`tags`、`host` | 图身份、MetaGraph tags 与 host 目标。 |
| `interface` | 接口来源（`signature`/`explicit`）、签名名、逻辑映射哈希。 |
| `partition_spec_sha256`、`validation_report_sha256`、`partition_graph_sha256` | 审计文件哈希。 |
| `deployable` | 固定为 `false`。 |
| `sides` | 每侧 `saved_model_sha256`、计算/基础设施节点数、边界输入、删除的签名与 collection。 |
| `resources` | 每侧资源文件路径、大小与 SHA256。 |
| `communication` | 计划哈希、call 列表、callee 身份、模型哈希与四态状态。 |
| `pruning` | 删除节点数与删除名单哈希；无删除时省略。 |
| `custom_ops` | 自定义算子契约的来源路径（文件或目录）、所读取内容的 SHA256 与算子名单；默认取计划携带的契约，计划没有契约时省略。 |
| `notes` | 静态结论边界与部署提示；使用契约时追加一行说明。 |

`communication.states` 固定记录 `partition_validated=true`、`communication_validated=true`、`runtime_ready=false`、`numerically_validated=false`；后两项由真实执行报告独立更新。

### 3.4 查看器 JSON

- `build_model_graph()` / `model_graph_bytes()`：未切分原始图的完整拓扑、`kind: "source"`、图哈希与 tags。
- `build_partition_graph()` / `partition_graph_bytes()`：切分结果的节点、边、目标归属与 shared 标记，供 `partition-graph.json` 与查看器使用。

`partition-graph.json` 按键排序、确定性序列化，字节哈希写入 manifest；原始图 JSON 由查看器与 `tools/export_graph.py` 使用，输出管线不写出该文件，也不登记其哈希。

## 4. 不变量与跨模块约束

- 输出目录必须与输入模型目录不同；已存在的非空目录拒绝写入，空目录允许替换。
- 发布保持原子性：成功时目录完整，失败时不留下暂存目录或部分产物。
- 写出的模型与资源来自源文件快照；资源文件逐字节复制并记录 SHA256。
- 同一输入重复运行产生字节一致的 JSON 与各侧 `saved_model.pb`。
- `custom_ops` 只在加载了自定义算子契约时出现：`path` 是契约文件或目录，`sha256` 取所读取 `io` 内容的规范哈希；库调用方传入内存中的 `CustomOpCatalog` 时 `path` 为 `null`。
- `deployable` 固定为 `false`；通信计划保持部署无关。
- 目标 id 作为子目录名前先经过 `is_valid_target_id()` 校验。

## 5. 修改与扩展指引

- 新增产物：在暂存目录写入并登记到 manifest，更新 [getting-started](../guides/getting-started.md) 的产物说明与查看器契约。
- 调整 manifest：字段属于审计契约，同步 `tests/test_output.py` 的键集合断言与 [architecture](../architecture.md) §9。
- 调整资源目录集合：更新 `_RESOURCE_DIRS`、源模型目录约定与资源测试。
- 调整图 JSON：同步 `output/viewer.py`、`tools/partition-viewer.html` 与 `tests/test_viewer.py`。

## 6. 测试与验证

| 测试文件 | 覆盖内容 |
|---|---|
| `tests/test_output.py` | 目录校验、双侧写出、manifest、资源复制、原子发布、确定性。 |
| `tests/test_custom_ops.py` | manifest 的 `custom_ops` 键与 `notes` 说明在有无描述时的差别。 |
| `tests/test_viewer.py`、`tests/test_viewer_html.py` | 图 JSON 完整性、哈希一致性与查看器契约。 |

```bash
python -m unittest tests.test_output tests.test_viewer tests.test_viewer_html -v
```

## 7. 关联项

- 通信产物来源：[communication/README.md](communication/README.md)。
- 产物判读与上手：[getting-started](../guides/getting-started.md)。
- 查看器使用：[viewer](../guides/viewer.md)。
- 架构中的产物与状态：[架构设计](../architecture.md) §9。
