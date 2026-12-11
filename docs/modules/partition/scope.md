---
title: scope 规划模块
type: module
status: active
owner: "@li-yancheng"
created: 2026-11-30
updated: 2026-12-11
tags: [module, partition, scope]
related:
  - README.md
  - ../spec.md
  - ../hardware.md
  - ../validate.md
---

# scope 规划模块

## 1. 职责与边界

`partition/scope/` 根据 SavedModel、rich Hardware v1 和算子亲和策略生成 PartitionSpec v6 候选。它负责选择完整 scope、放置计算单元，并把设备归属写入 `machine_id + devices[].units`；图级归属由 resolver 重算，独立合法性由 validator 检查。

Scope 只做静态规划，不探测机器、不运行 kernel，也不声明设备能力或数值结果。当前算法只接受带物理机器归属的 CPU 与 GPU 设备。

## 2. 目录与关键文件

| 文件 | 角色 |
|---|---|
| `scope/affinity.py` | `OpAffinity`：读取 CPU/GPU 算子偏好。 |
| `scope/analysis.py` | `analyze_scopes()`：选择完整 scope，分析依赖、硬约束与共享基础设施。 |
| `scope/scope_tree.py`、`scope/graph_algorithms.py` | 真实直接父 scope 与确定性并查集，用于独立硬单元分析。 |
| `scope/constraints.py` | 唯一 `Constraint` 定义、硬单元约束与共享资源设备绑定。 |
| `scope/placement.py` | `place_scopes()`：按约束和硬件直连关系放置、合并规划单元。 |
| `scope/specification.py` | `generate_scope_spec()`：生成 v6 target、machine、device group 和 unit。 |
| `scope/liveness.py` | `analyze_live_nodes()`：以签名、元数据与效果根保留连通分量，返回不可变 `LiveNodes`。 |
| `scope/request.py` | `request_inputs()` 与 `entry_prefix()`：选择公开入口并追踪具体张量端口到首个实质算子。 |
| `scope/graph_facts.py`、`scope/shared_owners.py` | 原图状态边、可传输输出与资源所有权事实；后者提供 Scope 使用的状态辅助函数。 |
| `scope/coarsening.py` | `coarsen_units()`：按原始 scope 祖先提出完整硬单元软合并，返回可展开的森林与尝试记录。 |
| `scope/flow.py` | `TensorHyperedge`：按原始 tensor 端口记录超边；提供联合割使用的残余流原语。 |
| `scope/joint_cut.py` | `solve_joint_cut()`：在明确设备/机器/类型/相等约束下最小化 `(N, G)`，返回条件最优或条件不可行。 |
| `scope/route_objective.py` | `evaluate_route_objective()`：独立按原始 tensor 的有向路由并集重算跨机器与 CPU/GPU 事件。 |
| `scope/tensor_nets.py` | `build_tensor_nets()`：按原图端口构造 tensor 超边，保留共享状态归属缺失诊断。 |
| `scope/unit_placement.py`、`scope/ingress.py` | 细单元设备分配独立检查与请求入口约束。 |
| `scope/planner.py` | `plan_scope()`：既有四阶段算法的完整候选、trace 与条件证明；`generate_scope_spec()`：经当前 resolver/validator 检查的 v6 投影。 |
| `scope/planning_types.py` | 新 planner 暂用的机器级 `PlannedPartition/PlacementPlan`；默认旧放置类型仍在 `placement.py`。 |
| `scope/op-affinity.json` | 包内默认 CPU/GPU 算子偏好。 |

Hardware 的唯一公共类型来自 `annc_partition.hardware.Hardware`；scope 不保留另一份设备解析器或硬件投影结构。

## 3. 使用入口

CLI 自动规划：

```bash
annc-partition model/saved_model.pb -g scope \
  --hardware config/hardware/cpu-entry-two-machine.json -o out
```

生成的 `partition-spec.json` 可使用相同 Hardware 重放：

```bash
annc-partition model/saved_model.pb -c out/partition-spec.json \
  --hardware config/hardware/cpu-entry-two-machine.json -o replay
```

`-g scope` 可配合 `--op-affinity PATH` 覆盖算子偏好；零签名模型使用 `--fetch` 声明公开输出。库入口为 `ScopeHeuristic(hardware=..., op_affinity=...).propose(model)`。通过 `GraphPartitioner(hardware=...)` 使用启发式字符串或 `ScopeHeuristic` 实例时，统一向规划、解析与校验传递这份 Hardware。

## 4. 硬件与生成规范

- 输入必须是 rich Hardware v1，并给每个设备提供 `physical_node_id`。入口设备由 `host_device_id` 指定；缺省时 Hardware 只在恰好一个 CPU 时推导入口。
- Scope 当前要求设备集合同时包含 CPU 与 GPU。NPU、TPU 和缺少物理归属的设备不属于当前算法支持域。
- 每个跨设备依赖必须有符合方向的直接链路；Scope 不把多跳可达当作直连。设备选择无法满足拓扑时，规划明确失败。
- 每台物理机器在 PartitionSpec 中对应一个 target；同一 target 可包含该机器上的多个设备组。每个设备组用 `devices[].units` 明确列出 node 或 scope，不使用默认归属规则。
- 目标和设备组按稳定 ID 排序。公开 Placeholder 固定到 Hardware 入口设备；目标 ID 为 `part_NNN`，host 是入口机器上的目标。
- 生成后 resolver 从原图、Hardware 和 v6 设备组重算覆盖及设备归属，并要求它与规划结果一致。未覆盖、重复归属或机器/设备不匹配都会失败。

规划按完整 scope 统计算子偏好，对中性节点按数据依赖补全放置；colocation、控制流、资源和公开输入等约束先于偏好。完成放置后，仅在同一设备、直接相邻且合并不会形成环时合并分区。具体能力仍是静态假设，`kernel_support` 保持 unknown。

CLI 后续通信当前支持两个目标，因此可执行的自动切分需要恰好两台机器形成目标。其他目标数量仍可由库做静态候选分析，但不能通过 CLI 通信阶段。

新增分析 API 可独立调用，现有 `analyze_scopes()`、`place_scopes()` 和默认生成入口继续使用当前算法。`analyze_live_nodes(view, meta_graph)` 保留签名、可解析的 collection 引用、SaverDef、asset、未知或有副作用算子关联的整个无向连通分量；不透明 bytes/Any payload 只按完整节点名或张量引用 token 识别，单字符节点名需带控制前缀或输出端口。只把无引用的纯计算分量记为 `inactive`。无签名输出且没有活跃核心时保留全图。

`analyze_hard_units(model, policy, graph=None)` 构造不可变硬单元：按原图节点的真实直接父 scope 分组，根节点单独成组，再按控制、原始状态与其他 `same_partition` 事实闭合。共置只产生 `same_device` 等式。返回的 `ScopeAnalysis` 增加 `inactive_nodes` 与 `base_scope_count`；每个 `SelectedUnit` 记录 `source_scopes`、自身算子 `hint_evidence`、`hint_reason` 和可选 `explicit_preference`。中性算子不投票，混合或无提示保持 `unknown`，提示不会从邻居借用。已有字段的构造方式保留，新增字段均有默认值。

`constraints.bind_shared_devices(analysis, graph)` 独立返回增加设备等式的分析副本。它沿原始资源与共置闭包绑定共享状态消费者；普通数值读取不建立状态归属，未知归属的控制端点也不补成已知归属。传入已携带自定义算子契约的 `GraphView` 可保留相应输出事实；整个分析只读取原图及 C1 的类型快照。

`request_inputs(view, shared, meta_graph=None, interface=None)` 优先 `serving_default`，其次唯一签名；无签名时要求唯一非共享 `Placeholder`。签名输入必须是 dense、源 `Placeholder` 的 `:0` 输出。`interface` 接收已经过图绑定校验的 `ExplicitInterfaceSpec` 声明。入口选择失败抛 `PartitionSpecError`。`entry_prefix()` 按端口穿过 `Identity`、`IdentityN` 和 `StopGradient`，忽略控制消费者及共享基础设施，并返回入口闭包和首个实质计算 frontier。

`GraphNode.input_dtypes` 按注册 OpDef 展开输入列表、数量与默认值并保留 `_ref`；`colocated_with` 保存 `_class` 的只读 `loc:@` 引用。`GraphView.output_dtype(name, port)` 和 `output_dtype_facts(name)` 复用 reader 的精确输出解析，提供不可变原图快照，不把未知类型补成已知类型。`graph_facts` 的纯函数据此区分原始 resource/ref/variant 传递与普通数值读取；`resource_owners()` 从实际原始状态消费者推导唯一设备、机器或 unresolved 所有权，不修改图及归属输入。

这些 API 可从具体模块独立调用，不依赖后续 planner；默认 Scope 入口保持当前算法。软合并只作可逆建议，不改变原始单元、单元自身偏好或硬设备约束；`forest.expand()` 恢复输入单元。联合割只接受单机 CPU↔GPU，或入口 CPU↔远端 CPU↔同机 GPU 的双向树拓扑。额外直达 GPU 链路仍明确拒绝，公共 Hardware 配置与路由查询保持原样。`N/G` 只覆盖传入 tensor nets 和固定条件，不声明全局规划最优、kernel 支持或可部署性。

`build_tensor_nets(graph, analysis)` 返回 `(nets, unresolved)`，只把有原图状态消费者或共置证据的共享节点计为已知 owner；独立资源的普通数值汇合不会建立归属等式。可直接组合 `analyze_hard_units → build_tensor_nets → coarsen_units/solve_joint_cut → validate_unit_placement`，无需完整 planner。

`validate_unit_placement()` 从原图重新检查硬单元、控制/状态/未知输出边界、资源所有权、入口位置和实际有向路由。它分别报告结构、能力、容量与安全证据；未知 owner 或能力保持 unknown，静态结果保持 `deployable=false`。

新完整算法可从 `annc_partition.partition.scope.planner` 直接导入，包根与默认 Scope 入口继续使用现有算法。调用方显式提供 Hardware，可传入已由公共 reader 绑定检查的 `ExplicitInterfaceSpec` 声明和 custom-op catalog；不能把 `ResolvedInterface` 写回规格。规划按活性、完整硬单元、可逆粗化和条件联合割执行，保留原始 trace 与有限搜索证明范围，不声明全局最优或可部署性。

规格投影按机器生成 target，仅压缩完整且归属同一设备的 scope，其余节点使用精确 selector；未剪枝 inactive 节点回填入口设备。当前公共 resolver 重算 target/机器/设备归属，独立 validator 使用其真实 GraphView 校验。生成器保留公共校验拒绝；去除 origin 后可通过同一公共解析路径重放相同归属。

## 5. 测试

| 测试文件 | 覆盖内容 |
|---|---|
| `tests/test_scope_planner.py` | scope 选择、依赖补全、设备放置、方向链路、约束与合并。 |
| `tests/test_scope_cli.py` | CLI 参数、自动导出与重放、确定性、硬件错误和可选 DLRM 规划。 |
| `tests/scope/test_liveness.py`、`test_request.py`、`test_graph_facts.py` | 活性、公开入口、端口/状态事实与输入不可变。 |
| `tests/scope/test_analysis.py` | 真实 scope、硬单元闭包、共享资源约束、自身提示、确定性与输入不可变。 |
| `tests/scope/test_coarsening.py` | 跨 scope 完整硬单元合并、原始混合偏好、竞争顺序、重新访问与展开恢复。 |
| `tests/scope/test_joint_cut.py` | 小图独立枚举、端口/共享 fanout、条件不可行、软约束释放、同值 incumbent、原始路由事件及未知投影。 |

| `tests/scope/test_unit_placement.py`、`test_tensor_nets.py` | 原始资源/端口、归属缺失、独立拒绝诊断及分析到分配校验的直接组合。 |

| `tests/scope/test_planner.py` | 联合机器/设备搜索、软组释放、请求工作见证与预算、能力条件、trace、未知共享投影、inactive 回填、接口/custom-op、精确无 origin 重放及公共校验拒绝。 |


```bash
PYTHONPATH=src python -m unittest discover -s tests -q
```

## 6. 关联项

- PartitionSpec v6：[spec 模块](../spec.md)
- rich Hardware v1：[Hardware 模块](../hardware.md)
- 目标归属与独立校验：[partition 模块](README.md)、[validate 模块](../validate.md)
