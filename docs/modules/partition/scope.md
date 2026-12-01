---
title: scope 规划模块
type: module
status: active
owner: "@li-yancheng"
created: 2026-11-30
updated: 2026-12-01
tags: [module, partition, scope]
related:
  - README.md
  - ../spec.md
  - ../validate.md
---

# scope 规划模块

## 1. 职责与边界

`partition/scope/` 实现自动 scope 规划：以原始 SavedModel 和模拟硬件为输入，选择完整 scope、按数据拓扑补全亲和性、生成放置与合并结果，并输出 schema v5 PartitionSpec。它只生成配置，独立校验由 `validate` 与通信复核承担。

- 输入：`SavedModelFile`、`Hardware`、可选 `OpAffinity`。
- 输出：不可变 `PartitionSpec`，其 `origin.planning` 保留最终设备映射与能力状态。
- 边界：模块提供静态启发式；真实设备发现、kernel 执行能力与数值结论由部署侧独立验证。

## 2. 目录与关键文件

| 文件 | 角色 |
|---|---|
| `scope/hardware.py` | `Device`、`Hardware`：唯一设备 id、`cpu`/`gpu` 类型、无向直连链路与 host。 |
| `scope/affinity.py` | `OpAffinity`：CPU/GPU op 类型偏好，加载包内 `op-affinity.json` 或外部文件。 |
| `scope/analysis.py` | `analyze_scopes()`：完整 scope 选择、类型判定、拓扑补全与共享基础设施识别。 |
| `scope/placement.py` | `place_scopes()`：硬约束、同设备偏好、跨设备直连与局部合并。 |
| `scope/specification.py` | `generate_scope_spec()`：部署目标适配、`part_NNN` 命名与 resolver 一致性核对。 |
| `scope/__init__.py` | 导出上述类型与函数。 |
| `scope/op-affinity.json` | 默认偏好：CPU 为 `GatherV2`、`ResourceGather`、`LookupTableFindV2`；GPU 为 `MatMul`、`BatchMatMulV2`、`Conv2D`。 |

## 3. 公共接口

入口为 CLI 的 `-g scope --hardware PATH`，可选 `--op-affinity PATH`：

```bash
annc-partition model/saved_model.pb -g scope \
  --hardware config/hardware/simulated-cpu-gpu.json -o out/auto
annc-partition model/saved_model.pb -c out/auto/partition-spec.json -o out/replay
```

库入口为 `ScopeHeuristic(hardware=..., op_affinity=...).propose(model)`，返回 PartitionSpec；`ScopeHeuristic("scope/name")` 保留显式 scope 模式。硬件与偏好参数只配合自动入口使用。

CLI 先在模型副本上剪枝，再对该副本自动分区；通过 `GraphPartitioner` 调用并设置 `prune_dead=True` 时也遵循此顺序，原模型文件不变。直接调用 `propose(model)` 时，由调用方提供待分区的模型。

`-g scope` 生成的 spec 不包含 `model.interface`；零签名模型需先用人工 v5 配置声明显式接口，再进入解析、校验与通信管线。

硬件 JSON 结构：

```json
{
  "devices": [{"id": "cpu0", "type": "cpu"}, {"id": "gpu0", "type": "gpu"}],
  "links": [["cpu0", "gpu0"]],
  "host": "cpu0"
}
```

## 4. 不变量与跨模块约束

### 4.1 硬件与策略

- `devices` 只含唯一 id 与 `cpu`/`gpu` 类型；`links` 是无向直连；`host` 指向 CPU 设备。
- 模拟硬件承载拓扑假设，容量、时延、带宽与 kernel 支持保持 unknown。
- 省略硬件时构造模拟 CPU-only，规划以 `cannot_split` 明确失败。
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
- `origin.planning` 保留 target→设备 id/type 映射、模拟来源、`communication=annc_remote_call` 与静态能力状态；schema v5 字段保持。
- host 从主机设备的非空合法分区取稳定首项，无兼容项时失败。
- 生成后由 `PartitionSpecResolver` 重算归属，结果必须与放置一致；随后进入独立 validator、通信计划、图重写与原子导出。

## 5. 修改与扩展指引

- 调整亲和 op：修改 `op-affinity.json` 或提供 `--op-affinity`；同步 [tests/AGENTS.md](../../../tests/AGENTS.md) 覆盖矩阵。
- 扩展硬件字段：在 `Hardware.from_payload()` 增加严格校验，保持“模拟、直连、unknown 能力”的语义。
- 调整补全或放置策略：保持确定性排序与稳定 id 取舍，补 `tests/test_scope_planner.py` 的变体用例。
- 调整配置适配：同步 `_deployment_partitions()`、resolver 一致性核对与 [partition/README.md](README.md)。

## 6. 测试与验证

| 测试文件 | 覆盖内容 |
|---|---|
| `tests/test_scope_planner.py` | 硬件与偏好解析、完整 scope 判型、拓扑补全、放置/合并约束、独立校验。 |
| `tests/test_scope_cli.py` | CLI 导出、跨 hash seed 重复、配置重放、参数失败、策略覆盖、DLRM 可选加载。 |

```bash
PYTHONPATH=src python -m unittest tests.test_scope_planner tests.test_scope_cli -v
ANNC_PARTITION_TEST_DLRM=model/saved_model.pb PYTHONPATH=src \
  python -m unittest tests.test_scope_cli.ScopeCliTests.test_dlrm_partition_and_load -v
```

## 7. 关联项

- 归属与候选结构：[partition/README.md](README.md)。
- 配置契约与迁移：[spec.md](../spec.md)。
- 模拟硬件示例：`config/hardware/simulated-cpu-gpu.json`。
- 独立校验：[validate.md](../validate.md)。
- 静态结论边界：[架构设计](../../architecture.md) §4.2。
