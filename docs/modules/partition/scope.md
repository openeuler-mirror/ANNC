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
| `scope/placement.py` | `place_scopes()`：按约束和硬件直连关系放置、合并规划单元。 |
| `scope/specification.py` | `generate_scope_spec()`：生成 v6 target、machine、device group 和 unit。 |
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

## 5. 测试

| 测试文件 | 覆盖内容 |
|---|---|
| `tests/test_scope_planner.py` | scope 选择、依赖补全、设备放置、方向链路、约束与合并。 |
| `tests/test_scope_cli.py` | CLI 参数、自动导出与重放、确定性、硬件错误和可选 DLRM 规划。 |

```bash
PYTHONPATH=src python -m unittest tests.test_scope_planner tests.test_scope_cli -q
```

## 6. 关联项

- PartitionSpec v6：[spec 模块](../spec.md)
- rich Hardware v1：[Hardware 模块](../hardware.md)
- 目标归属与独立校验：[partition 模块](README.md)、[validate 模块](../validate.md)
