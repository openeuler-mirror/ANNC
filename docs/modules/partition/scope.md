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
  - ../validate.md
---

# scope 规划模块

## 1. 职责与边界

`partition/scope/` 实现自动 scope 规划：以原始 SavedModel 和公共 rich Hardware v1 为输入，选择完整 scope、按数据拓扑补全亲和性、生成放置与合并结果，并输出 schema v5 PartitionSpec。它只生成配置，独立校验由 `validate` 与通信复核承担。

- 输入：`SavedModelFile`、`Hardware`、可选 `OpAffinity`。
- 输出：不可变 `PartitionSpec`，其 `origin.planning` 保留最终设备映射与能力状态。
- 边界：模块提供静态启发式；真实设备发现、kernel 执行能力与数值结论由部署侧独立验证。

## 2. 目录与关键文件

| 文件 | 角色 |
|---|---|
| `annc_partition.hardware` | 公共 `Hardware`：保留真实设备类型、入口设备和有向直连关系；Scope 不再维护硬件解析器。 |
| `scope/affinity.py` | `OpAffinity`：CPU/GPU op 类型偏好，加载包内 `op-affinity.json` 或外部文件。 |
| `scope/analysis.py` | `analyze_scopes()`：完整 scope 选择、类型判定、拓扑补全与共享基础设施识别。 |
| `scope/placement.py` | `place_scopes()`：硬约束、同设备偏好、跨设备直连与局部合并。 |
| `scope/specification.py` | `generate_scope_spec()`：部署目标适配、`part_NNN` 命名与 resolver 一致性核对。 |
| `scope/__init__.py` | 导出 Scope 类型与函数；Hardware 从公共模块导入。 |
| `scope/op-affinity.json` | 默认偏好：CPU 为 `GatherV2`、`ResourceGather`、`LookupTableFindV2`；GPU 为 `MatMul`、`BatchMatMulV2`、`Conv2D`。 |

## 3. 公共接口

入口为 CLI 的 `-g scope --hardware PATH`，可选 `--op-affinity PATH`：

```bash
annc-partition model/saved_model.pb -g scope \
  --hardware config/hardware/cpu-entry-two-machine.json -o out/auto
annc-partition model/saved_model.pb -c out/auto/partition-spec.json -o out/replay
```

库入口为 `ScopeHeuristic(hardware=..., op_affinity=...).propose(model)`，返回 PartitionSpec；`ScopeHeuristic("scope/name")` 保留显式 scope 模式。硬件与偏好参数只配合自动入口使用。

CLI 先在模型副本上剪枝，再对该副本自动分区；通过 `GraphPartitioner` 调用并设置 `prune_dead=True` 时也遵循此顺序，原模型文件不变。直接调用 `propose(model)` 时，由调用方提供待分区的模型。

`-g scope` 生成的 spec 不包含 `model.interface`；零签名模型需先用人工 v5 配置声明显式接口，再进入解析、校验与通信管线。

硬件统一从 `annc_partition.hardware.Hardware` 导入，可传入公共对象、rich v1 payload 或文件路径。CPU/GPU 示例见 [`cpu-entry-two-machine.json`](../../../config/hardware/cpu-entry-two-machine.json)，字段契约见 [Hardware 模块](../hardware.md)。原始 [`hardware-spec.json`](../../../config/hardware/hardware-spec.json) 包含 NPU；Hardware 保留该真实类型，当前 Scope 算法明确拒绝 NPU 和 TPU。

## 4. 不变量与跨模块约束

### 4.1 硬件与策略

- Scope 直接读取公共 `Hardware` 的真实设备类型、入口和直连查询；当前只支持 CPU 与 GPU，不能将 NPU/TPU 当作 GPU。
- 入口遵循 `host_device_id`；只有恰好一个 CPU 时允许省略。多 CPU 不按设备名排序猜测入口。
- `connected(source, target)` 按依赖方向检查直接链路；`directed=true` 不提供反向连通，也不把多跳路由当作直连。
- 硬件 SPEC 承载拓扑假设，容量、时延、带宽与 kernel 支持仍为 unknown。
- 省略硬件时构造公共 CPU-only 诊断事实，规划以 `cannot_split` 明确失败。
- 默认亲和策略中 CPU 组与 GPU 组互斥；重叠、空项与非字符串项在加载时报错。

### 4.2 scope 分析

- 按原始命名树选择完整 scope，再统计 scope 内全部节点的代表 op：仅 CPU 命中判 CPU，仅 GPU 命中判 GPU，两类都命中或都未命中判 unresolved。
- 中性算子（`Const`、`Reshape` 等）留在所属 scope，不在节点级跨 scope 寻找锚点。
- 纯包装层可以穿透：无直接计算节点、只有一个结构子 scope，且穿透前后命中证据一致。
- 节点名等于 scope 名时，按标准 selector 把该节点及其后代纳入完整 scope。
- 共享基础设施可以提供所属 scope 的 op 证据，同时保持非计算成员身份；纯共享分支不作为独立亲和锚点。
- 仅对已选 unresolved 单元在 scope 商图上补全：先查最近原始单向明确生产者；类型冲突时允许类型一致的最近消费者消歧；仍有冲突时按生产者优先与稳定 id 取舍；两侧无锚点时沿无向数据邻接回退。控制边不参与，补全结果不作为新锚点。
- 根部无 scope 的节点独立保留；每个计算节点恰好覆盖一次。

### 4.3 放置与合并

- colocation 与控制流区域、不可跨界源算子、控制边共同形成 `same_partition`；`same_device` 与 `host_required` 作为独立硬约束。
- 按稳定拓扑顺序放置，硬约束优先、同类型设备 id 优先，组冲突取稳定首成员偏好。
- 硬约束允许时执行跨类型回退，结果为静态假设，kernel 可执行性保持 unknown。
- 每条跨设备依赖要求直连，多跳假设拒绝。
- 合并限定在同具体设备、直接邻接且收缩无环的分区；迭代至稳定。
- 至少产出两个部署单元，CPU-only 与单设备场景明确失败。

### 4.4 配置适配

- 公开 `Placeholder`/`PlaceholderWithDefault` 通过 `host_required` 固定到 caller，再按具体设备合并规划分区。
- 每个最终部署目标使用稳定 `part_NNN`，记录原始哈希、tags、`unassigned=reject`。
- `origin.planning` 保留 target→设备 id/type 映射、`hardware_source=framework_hardware`、`communication=annc_remote_call` 与静态能力状态；schema v5 字段保持。
- host 从主机设备的非空合法分区取稳定首项，无兼容项时失败。
- 生成后由 `PartitionSpecResolver` 重算归属，结果必须与放置一致；随后进入独立 validator、通信计划、图重写与原子导出。

## 5. 修改与扩展指引

- 调整亲和 op：修改 `op-affinity.json` 或提供 `--op-affinity`；同步 [tests/AGENTS.md](../../../tests/AGENTS.md) 覆盖矩阵。
- 扩展拓扑字段：在公共 `Hardware.from_payload()` 中维护 rich v1 契约；Scope 只实现算法支持域，不重复硬件解析与资源校验。
- 调整补全或放置策略：保持确定性排序与稳定 id 取舍，补 `tests/test_scope_planner.py` 的变体用例。
- 调整配置适配：同步 `_deployment_partitions()`、resolver 一致性核对与 [partition/README.md](README.md)。

## 6. 测试与验证

| 测试文件 | 覆盖内容 |
|---|---|
| `tests/test_scope_planner.py` | 偏好解析、完整 scope 判型、拓扑补全、真实设备支持域、入口与有向链路、放置/合并约束、v5 往返。 |
| `tests/test_scope_cli.py` | CLI 导出、跨 hash seed 重复、配置重放、参数失败、策略覆盖、DLRM 可选加载。 |

```bash
PYTHONPATH=src python -m unittest tests.test_scope_planner tests.test_scope_cli -v
ANNC_PARTITION_TEST_DLRM=model/saved_model.pb PYTHONPATH=src \
  python -m unittest tests.test_scope_cli.ScopeCliTests.test_dlrm_partition_and_load -v
```

## 7. 已知限制与 TODO

| 项 | 当前行为 | TODO |
|---|---|---|
| 设备种类 | 当前 Scope 只支持 CPU/GPU，NPU/TPU 输入明确失败。 | 支持新设备时单独定义亲和策略与放置规则。 |
| 目标结构 | 当前仍按具体设备生成 v5 target，不按物理机器合并。 | v6 消费者迁移时统一切换机器目标与设备组。 |
| 资源与执行能力 | Hardware 保留原始资源事实，Scope 尚不消费容量、成本和 kernel 能力。 | 引入资源规划时明确 unknown 语义及实际运行证据。 |
| custom op SPEC | 只有 `io` 的输出类型由切分管线经 `--custom-ops` 读取；放置、依赖、成本与执行各块尚无消费者。 | 接入规划器前保持草案状态，不把设备支持声明视为当前能力。 |

## 8. 关联项

- 归属与候选结构：[partition/README.md](README.md)。
- 配置契约与迁移：[spec.md](../spec.md)。
- CPU/GPU 示例：[`cpu-entry-two-machine.json`](../../../config/hardware/cpu-entry-two-machine.json)。
- 独立校验：[validate.md](../validate.md)。
- 静态结论边界：[架构设计](../../architecture.md) §4.2。
