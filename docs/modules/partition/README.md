---
title: partition 模块
type: module
status: active
owner: "@li-yancheng"
created: 2026-11-30
updated: 2026-12-18
tags: [module, partition]
related:
  - ../README.md
  - scope.md
  - ../validate.md
  - ../spec.md
---

# partition 模块

## 1. 职责与边界

`partition/` 把 PartitionSpec 解析为完整、互斥的节点归属，生成静态边界与指标，并提供启发式入口与管线组合接口。它输出候选与计划，合法性由 `validate` 独立判定。

- 输入：`SavedModelFile`、PartitionSpec 或 `Heuristic`、`prune_dead` 开关。
- 输出：`CutCandidate`、`PartitionPlan`、`ValidatedPlan`、`HeuristicResult`。
- 边界：本模块执行归属展开、剪枝与边界重算；合法性与部署结论由下游判定。

## 2. 目录与关键文件

| 文件 | 角色 |
|---|---|
| `partition/partition.py` | 解析器、候选结构、`GraphPartitioner`、`Heuristic` 协议与 `ScopeHeuristic` 入口。 |
| `partition/placement.py` | v6 设备组展开、完整互斥归属及机器/设备引用校验。 |
| `partition/finerank.py` | `extract_finerank()` 提取精排分支的规划副本，`PlanningGraphs.resolve()` 将归属映射回活跃图。 |
| `partition/prune.py` | `prune_dead_nodes()`：按公开接口活性删除不可达节点，保留变量与元数据闭包。 |
| `partition/spec.py` | 重导出 `spec/` 的 PartitionSpec 契约。 |
| `partition/scope/` | 完整硬单元与四阶段自动规划、显式 scope selector，见 [scope.md](scope.md)。 |
| `partition/__init__.py` | 导出公共类型、`BUILTIN_HEURISTICS` 与加载函数。 |

## 3. 公共接口

### 3.1 数据结构

| 结构 | 关键字段 | 语义 |
|---|---|---|
| `SideAssignment` | `id`、`nodes` | 一个目标的计算节点集合。 |
| `BoundaryEdge` | `tensor`、`source/target`、`source_side/target_side`、`index`、`control`、`dtype`、`shape`、`evidence` | 从原图依赖重算的跨目标边。 |
| `StaticMetrics` | 边界张量/边计数、已知字节、未知 shape 数、侧节点数、共享节点数 | 确定性静态指标。 |
| `CutCandidate` | `spec`、`sides`、`boundary_edges`、`expansion_notes`、`metrics`、`shared_infrastructure_nodes` | 完整互斥归属，携带静态证据。 |
| `PartitionPlan` | `candidate`、`view`、`graph_sha256`、`tags`、`model`、`pruned_nodes`、`resolved_interface` | 未校验的解析结果。 |
| `ValidatedPlan` | `candidate`、`report`、`graph_sha256`、`tags`、`model`、`pruned_nodes`、`resolved_interface` | 仅在没有 error 时存在；由 `PartitionPlan.validated(report)` 构造，`view` 只保留在 `PartitionPlan`。 |
| `HeuristicResult` | `heuristic_id`、`spec`、`candidate`、`plan`、`report`、`error` | 单次启发式评估结果。 |

### 3.2 `GraphPartitioner`

| 方法 | 行为 |
|---|---|
| `plan(model, config_path=..., heuristic=..., prune_dead=False, custom_ops=None, fetches=(), skip_finerank_filter=False)` | 解析唯一候选来源，可选剪枝，返回待独立校验的 `PartitionPlan`。 |
| `resolve(...)` | 调用 `plan()`，不接受 `fetches`，不做独立校验。 |
| `design(...)` | `plan()` 后执行 `PartitionValidator`，存在 error 时抛 `PartitionValidationError`。 |
| `validate(model, resolved)` | 校验已有候选并返回 `ValidatedPlan`。 |
| `evaluate(model, heuristics=[...], prune_dead=False, custom_ops=None, skip_finerank_filter=False)` | 按同一路径批量评估多个启发式，失败以 `HeuristicResult.error` 返回。 |

`config_path` 与 `heuristic` 恰好提供一个。`config_path` 可为 JSON 路径或已经解析的内存 `PartitionSpec`；两者均经过同一模型身份校验。合并 CLI 使用后者，避免绑定并写回配置后再次读取文件。CLI 固定使用 `prune_dead=True`；库调用方可以解析未剪枝候选用于静态分析。`custom_ops` 是 `CustomOpCatalog`，为 TensorFlow 未注册的算子提供输出 dtype；省略时这类算子的边界 dtype 保持 unknown。`PartitionPlan` 与 `ValidatedPlan` 记录所用的 `custom_ops`，供通信与写出复用。

自动切分与配置回放遵循同一顺序。

1. 在源图上确定公开接口。启用 `prune_dead` 时按公开接口剪枝，得到活跃图，否则直接使用源图。只有这一步删除的节点计入 `pruned_nodes`。
2. 在活跃图上只查找固定出口 `model_2/main_2/finerank_out:0`，沿上游依赖提取规划副本。出口不存在或模型含对象图时直接使用活跃图。签名和输出别名不参与分支选择。
3. 在规划副本上运行启发式或展开分支 SPEC 的 scope，按节点名将归属映射回活跃图。只属于其他活跃分支的计算留在入口设备。边界重算、独立校验、通信和导出均使用活跃图，已剪掉的节点不会恢复。

Scope 和 Sketch 在 `prune_dead=True` 且未跳过精排过滤时，先在源图上查找固定分数出口。命中且无对象图时，分数出口和可用的 `model_2/main_2/finerank_cache_out:0` 共同决定全局剪枝范围，规划副本仍只从分数出口回溯。签名不参与出口选择，传入的 `fetches` 及其别名均被忽略。

零签名模型通过显式接口保留选中的输出。有签名时只在副本上重建签名，丢弃无关输入、默认值和输出。手写 SPEC 仍按原公开接口剪枝。若原签名还包含其他分支，将自动生成的节点分配作为手写 SPEC 导入时，不能依靠它重建精排签名。需保留原签名范围时，自动切分和回放均使用 `skip_finerank_filter=True`。

规划副本优先复用包含固定出口的 `serving_default`，其次复用唯一匹配的签名。无法确定唯一签名时，Scope 和 Sketch 使用从规划副本推导的临时接口。该接口不会替换活跃图的公开接口，也不会写入导出 SPEC。

默认按精排副本解析手写 SPEC。节点和 scope 必须在副本中存在，分支外的引用会报错。回放映射后的完整图 SPEC 时，使用 `-c partition-spec.json --skip-finerank-filter` 在整个活跃图上解析。该开关保留全局剪枝。

### 3.3 推理活性剪枝

`prune_dead_nodes(model, spec=None, resolved_interface=...)` 的处理顺序；省略 spec 时使用签名与默认初始化 collections：

1. 构造 `GraphView`，建立生产者索引。
2. 按显式接口或 SignatureDef 计算活性闭包；无可用签名时返回原模型。
3. 叠加共享基础设施与序列化 VariableDef 引用的元数据根，并保留其生产者闭包。
4. 删除闭包外节点，过滤空 `node_list` collection 与空 collection。
5. 从原始字节重新序列化，返回新 `SavedModelFile` 与排序后的删除名单；源模型保持不变。

对象图存在时保留完整图并记录 warning，避免破坏加载所需结构。

## 4. 不变量与跨模块约束

- v6 每个设备组显式声明 node/scope 单元；归属展开后设备组不得重叠，所有计算节点必须被覆盖。
- 控制流区域由解析器扩展为原子单元，新增节点记入 `expansion_notes`；colocation 组通常要求配置显式归入同一目标，跨目标组由独立校验器以 `colocation_cut` 拒绝。共享变量的只读查表见[按副本校验条件](../validate.md#lookup-replicas)。
- 共享基础设施从计算归属中剥离，双方保留同一闭包。
- 每个已声明目标必须非空；CLI 的通信阶段要求恰好两个目标。
- 边界边从原图依赖重算，`evidence` 取 `observed` 或 `unknown`；unknown shape 与 dtype 保持空值。
- 边界 dtype 与 shape 由 `reader/tensors.py` 的 `observed_dtype()`、`observed_shape()` 解析，与通信计划同源：`Cast`、`GatherV2`、`Equal` 等按 OpDef 取得类型，不按属性名猜测；已知 shape 计入 `known_boundary_bytes`。
- `ValidatedPlan` 的构造断言报告无 error，避免未校验计划流入通信与输出。
- 剪枝只修改独立副本，`SavedModelFile.path` 与 `sha256` 维持源身份。

## 5. 修改与扩展指引

- 新增启发式：实现 `id` 与 `propose(model)`，注册到 `BUILTIN_HEURISTICS`；CLI 选项自动生效。
- 扩展归属单元：同步 `spec/loader.py` 的单元校验、`placement.py` 中的 `expand_units()` 与 [spec.md](../spec.md)。
- 调整剪枝：保持“源不变、副本可重建、变量与 SaverDef 闭包保留”的契约，补 `tests/test_prune.py` 分支。
- 调整候选指标：`StaticMetrics` 字段同步 manifest、查看器与测试夹具，保持序列化稳定。

## 6. 测试与验证

| 测试文件 | 覆盖内容 |
|---|---|
| `tests/test_partition.py` | v6 设备组归属与重叠拒绝、原子区域、边界重算、指标、空侧、分层接口。 |
| `tests/test_branch.py` | 公开接口剪枝、分支选择、活跃图归属和回放。 |
| `tests/test_prune.py` | 签名/显式接口剪枝、元数据闭包、对象图分支。 |
| `tests/test_custom_ops.py` | 自定义算子契约进入边界边 dtype，以及 `resolve()`、`evaluate()` 对契约的透传。 |
| `tests/test_dtype_resolution.py` | 边界边的 dtype 与 shape 同通信计划、OpDef 一致：比较、`Cast`、`Shape` 与非零端口。 |
| `tests/test_scope_planner.py`、`tests/test_scope_cli.py` | 自动 scope 与配置重放，见 [scope.md](scope.md)。 |

```bash
python -m unittest tests.test_partition tests.test_prune tests.test_custom_ops tests.test_dtype_resolution -v
```

## 7. 关联项

- 配置契约：[spec.md](../spec.md)。
- 独立校验与诊断码：[validate.md](../validate.md)。
- 系统数据流：[架构设计](../../architecture.md) §2–§4。
- 自动规划细节：[scope.md](scope.md)。
