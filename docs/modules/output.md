---
title: output 模块
type: module
status: active
owner: "@li-yancheng"
created: 2026-11-30
updated: 2026-12-17
tags: [module, output, artifacts]
related:
  - README.md
  - communication/README.md
  - ../guides/getting-started.md
  - ../guides/viewer.md
---

# output 模块

## 1. 职责与边界

`output/` 原子写出经独立校验的分区模型与完整审计产物，并生成查看器所需的图拓扑 JSON。库调用方可以显式请求带本地设备绑定的静态 Placeholder 模型，也可以传入 `ConnectedPlan` 写出通信模型；CLI 始终走通信路径。

- 输入：`SavedModelFile`、`ValidatedPlan`、可选 `ConnectedPlan`、输出目录；静态路径还需 `device_bindings`。
- 输出：每个 target 的 `saved_model.pb` 和资源；静态路径另有 `device-binding.json`，通信路径有 `communication-plan.json`。
- 边界：本模块写文件与计算哈希；分区合法性由 validate 判定，通信合法性由 communication 判定。

## 2. 目录与关键文件

| 文件 | 角色 |
|---|---|
| `output/output.py` | `write_partitioned_model()`、`SideSummary`、`OutputError`；静态裁图、目录校验、资源复制、manifest。 |
| `output/deployment.py` | 静态路径的显式 Hardware/设备映射检查、NodeDef 与可达函数绑定、`device-binding.json`。 |
| `output/viewer.py` | `build_model_graph()`、`build_partition_graph()`、`model_graph_bytes()`、`partition_graph_bytes()`。 |
| `output/__init__.py` | 导出公共函数与类型。 |

## 3. 公共接口

### 3.1 写出

```python
write_partitioned_model(model, plan, output_dir, connected=connected)
```

`connected` 是仅限关键字的可选参数，默认 `None`。只有 `connected is None` 时使用静态路径；传入 `ConnectedPlan` 时原样写入其模型字节和通信审计产物，不绑定设备或生成 `device-binding.json`。默认 CLI 路径显式传入 `ConnectedPlan`，通信生成或校验失败时直接报错。

输出目录须与输入目录不同且不存在或为空。两条路径共用资源复制、哈希、manifest/staging 与原子发布流程；失败时清理暂存目录。发布后的输出目录按进程 umask 创建，权限与手工建目录一致。导出目录里可能有模型权重等敏感内容：共享主机上它默认按 umask 可读，需要保密时请收紧 umask，或在写出后调整目录权限。

写出前先核对手头的模型就是切分时所用的那个：`plan.model`，计划没有绑定模型时则是传入的 `model`。它的 SHA256 须与计划和 PartitionSpec 记录的图哈希一致，tags 一致；静态写出与只写计划的写出一向如此，传入 `ConnectedPlan` 时同样核对。

传入 `ConnectedPlan` 时，还要核对它与随行的 `ValidatedPlan` 配套，任一条不满足即报 `OutputError`，不创建输出目录：

- 两份计划记录的图哈希与 PartitionSpec 哈希一致；
- 每个 target 只出现一次，且是安全的目录名；I/O 文件名合规；
- 每侧的 `saved_model_sha256` 描述该侧实际的模型字节；
- 计划带着一份没有 error 的复核报告。

库调用方应先经 `CommunicationInserter` 或对应的通信校验器取得复核通过的 `ConnectedPlan`。

`ConnectedModel` 可以携带一个可选的 `io_file`（文件名与内容），供运行时读取该侧模型时使用。携带时，它以给定的名字写在对应 target 目录里，与 `saved_model.pb` 并列；文件名与内容都由调用方决定，本模块只落盘和计算哈希。文件名不能是该目录为模型自己保留的名字：`saved_model.pb`、`device-binding.json` 与资源目录 `variables`、`assets`、`assets.extra`。

### 3.2 显式静态导出

静态路径要求 `ValidatedPlan`，使用其绑定的模型和 `hardware`，并要求显式 `device_bindings` 覆盖目标机器与设备组。每个 target 保留自身计算节点和共享基础设施；跨 target 的普通张量输入改成 Placeholder，同机设备组间的边保持本地连接。未知 dtype 与控制边明确报错，shape 未知时不补造信息。

边界端口零沿用生产者名，非零端口使用避开源节点名的 `annc_boundary/<producer>/port_<n>` 名称，并同步改写节点输入、dense/sparse SignatureDef 和 node-list Collection 引用。静态 manifest 记录边界映射和设备绑定摘要，静态输出不生成通信计划，`deployable=false`。

### 3.3 产物

`--granularity target` 默认与 `region` 一样走 `write_partitioned_model()`：传入的是按通信算子描述文件改写出的两侧模型，清单的 `communication` 带 `kind: "target"`。加 `--plan-only` 时改走 `write_communication_plan(model, validated, output_dir, communication=plan)`，复核并只写出 [v3 计划和审计文件](communication/target-plan.md)，清单固定记录 `split_granularity="target"` 和 `states.models_generated=false`。该写出器复用切分绑定的源图自定义算子契约，也接受显式的 `custom_ops`；两者同时提供时摘要须一致，实际用于复核的契约记录在清单中。两条写出路径均使用独立创建的随机暂存目录，并在同一文件系统内原子发布。下图展示默认 `region` 路径。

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

### 3.4 manifest 结构

| 键 | 内容 |
|---|---|
| `source` | 源模型路径、SHA256、字节数。 |
| `graph_sha256`、`tags`、`host` | 图身份、MetaGraph tags 与 host 目标。 |
| `interface` | 接口来源（`signature`/`explicit`）、签名名、逻辑映射哈希。 |
| `partition_spec_sha256`、`validation_report_sha256`、`partition_graph_sha256` | 审计文件哈希。 |
| `deployable` | 固定为 `false`。 |
| `sides` | 每侧 `saved_model_sha256`、计算/基础设施节点数、边界输入、删除的签名与 collection。 |
| `resources` | 每侧资源文件路径、大小与 SHA256。 |
| `communication` | 计划哈希、call 列表、callee 身份、模型哈希与四态状态。某侧携带 `io_file` 时，`communication.models.<target>` 另记 `io_file_name` 与 `io_file_sha256`。写入的是 target 粒度的算子无关计划时另带 `kind: "target"`：`op_names` 取改写时生成的调用节点名，`callees` 列出非 host 一侧的目标与其模型哈希。 |
| `device_bindings` | 仅静态产物记录每侧机器、逻辑到本地设备映射及绑定文件哈希。 |
| `pruning` | 删除节点数与删除名单哈希；无删除时省略。 |
| `custom_ops` | 自定义算子契约的来源路径（文件或目录）、所读取内容的 SHA256 与算子名单；默认取计划携带的契约，计划没有契约时省略。 |
| `notes` | 静态结论边界与部署提示；使用契约时追加一行说明。通信产物的第一句按计划类型各不相同：区域计划提到 `AnncRemoteCall`，target 计划提到按描述文件写出的调用节点。 |

`communication.states` 固定记录 `partition_validated=true`、`communication_validated=true`、`runtime_ready=false`、`numerically_validated=false`；后两项由真实执行报告独立更新。通信路径只在所传 `ConnectedPlan` 的复核报告没有 error 时写出（§3.1），所以 `communication_validated=true` 总有一份对应的报告。

### 3.5 查看器 JSON

- `build_model_graph()` / `model_graph_bytes()`：未切分原始图的完整拓扑、`kind: "source"`、图哈希与 tags。
- `build_partition_graph()` / `partition_graph_bytes()`：切分结果的节点、边、目标归属与 shared 标记，供 `partition-graph.json` 与查看器使用。

`partition-graph.json` 按键排序、确定性序列化，字节哈希写入 manifest；原始图 JSON 由查看器与 `tools/export_graph.py` 使用，输出管线不写出该文件，也不登记其哈希。`build_partition_graph()` 要求图中每个节点属于某一侧或共享基础设施，否则抛 `PlannerError`；两条写出路径把它转成 `OutputError`。

## 4. 不变量与跨模块约束

- 输出目录必须与输入模型目录不同；已存在的非空目录拒绝写入，空目录允许替换。
- 发布保持原子性：成功时目录完整，失败时不留下暂存目录或部分产物。
- 写出的模型与资源来自源文件快照；资源文件逐字节复制并记录 SHA256。
- 同一输入重复运行产生字节一致的 JSON 与各侧 `saved_model.pb`。
- `custom_ops` 只在加载了自定义算子契约时出现：`path` 是契约文件或目录，`sha256` 取所读取 `io` 内容的规范哈希；库调用方传入内存中的 `CustomOpCatalog` 时 `path` 为 `null`。
- `deployable` 固定为 `false`；通信计划保持部署无关。
- 目标 id 作为子目录名前先经过 `is_valid_target_id()` 校验。
- `io_file` 的文件名在写出前再校验一次：只能是一个普通文件名，不带路径分隔符，并且不是该侧目录为模型自己保留的名字（`saved_model.pb`、`device-binding.json`、`variables`、`assets`、`assets.extra`）；不合规时拒绝写出，不留下输出目录。
- 手头的模型（`plan.model`，未绑定时是传入的 `model`）必须是计划与 PartitionSpec 所切的那个，三条写出路径都先核对；传入的 `ConnectedPlan` 必须与 `ValidatedPlan` 配套并带着无 error 的复核报告；清单里的 `saved_model_sha256` 在写出前对模型字节重算核对。
- 输出目录按进程 umask 创建，发布不改变其权限；资源文件就地分块计算 SHA256，不整体读入内存。

## 5. 修改与扩展指引

- 新增产物：在暂存目录写入并登记到 manifest，更新 [getting-started](../guides/getting-started.md) 的产物说明与查看器契约。
- 调整 manifest：字段属于审计契约，同步 `tests/test_output.py` 的键集合断言与 [architecture](../architecture.md) §9。
- 调整资源目录集合：更新 `_RESOURCE_DIRS`、源模型目录约定与资源测试。
- 调整图 JSON：同步 `output/viewer.py`、`tools/partition-viewer.html` 与 `tests/test_viewer.py`。

## 6. 测试与验证

| 测试文件 | 覆盖内容 |
|---|---|
| `tests/test_static_output.py` | 静态设备绑定、边界 Placeholder 与元数据映射、manifest、资源复制及失败路径。 |
| `tests/test_output.py` | ConnectedPlan 原始字节、双侧写出、通信 manifest、资源与原子发布；携带 I/O 文件的一侧与其不合规文件名；按 target 粒度的计划改写出的一对模型及其清单摘要；`ConnectedPlan` 与切分不配套、没有无 error 的复核报告、同一 target 出现两次、某侧哈希不描述其字节、切分未覆盖图中节点时拒绝写出且不留输出目录；计划未绑定模型时，传入的模型不是计划所切的那个则拒绝写出；发布目录权限跟随 umask。 |
| `tests/test_custom_ops.py` | manifest 的 `custom_ops` 键与 `notes` 说明在有无描述时的差别。 |
| `tests/test_viewer.py`、`tests/test_viewer_html.py` | 图 JSON 完整性、哈希一致性与查看器契约；节点不属于任何一侧时报 `PlannerError`。 |

```bash
python -m unittest tests.test_graph_metadata tests.test_static_output tests.test_output -v
```

## 7. 关联项

- 通信产物来源：[communication/README.md](communication/README.md)。
- 产物判读与上手：[getting-started](../guides/getting-started.md)。
- 查看器使用：[viewer](../guides/viewer.md)。
- 架构中的产物与状态：[架构设计](../architecture.md) §9。
