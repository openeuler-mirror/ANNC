---
title: scope 规划模块
type: module
status: active
owner: "@li-yancheng"
created: 2026-11-30
updated: 2026-12-07
tags: [module, partition, scope]
related:
  - README.md
  - ../spec.md
  - ../validate.md
---

# scope 规划模块

## 1. 职责与边界

`partition/scope/` 实现自动 scope 规划：以原始 SavedModel 和硬件 SPEC 为输入，选择完整 scope、按数据拓扑补全亲和性、生成放置与合并结果，并输出 schema v5 PartitionSpec。它只生成配置，独立校验由 `validate` 与通信复核承担。

- 输入：`SavedModelFile`、`Hardware`、可选 `OpAffinity`。
- 输出：不可变 `PartitionSpec`，其 `origin.planning` 保留最终设备映射与能力状态。
- 边界：模块提供静态启发式；真实设备发现、kernel 执行能力与数值结论由部署侧独立验证。

## 2. 目录与关键文件

| 文件 | 角色 |
|---|---|
| `scope/hardware.py` | `Device`、`Hardware`：从硬件 SPEC 投影唯一设备 id、`cpu`/加速器类型、无向连通与 host。 |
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
  --hardware config/hardware/hardware-spec.json -o out/auto
annc-partition model/saved_model.pb -c out/auto/partition-spec.json -o out/replay
```

库入口为 `ScopeHeuristic(hardware=..., op_affinity=...).propose(model)`，返回 PartitionSpec；`ScopeHeuristic("scope/name")` 保留显式 scope 模式。硬件与偏好参数只配合自动入口使用。

CLI 先在模型副本上剪枝，再对该副本自动分区；通过 `GraphPartitioner` 调用并设置 `prune_dead=True` 时也遵循此顺序，原模型文件不变。直接调用 `propose(model)` 时，由调用方提供待分区的模型。

`-g scope` 生成的 spec 不包含 `model.interface`；零签名模型需先用人工 v5 配置声明显式接口，再进入解析、校验与通信管线。

scope 投影使用的硬件 SPEC 字段：

```json
{
  "schema_version": 1,
  "cpu": {"value_source": "measured", "devices": [{"id": "cpu0"}]},
  "xpu": {"value_source": "estimated", "devices": [{"id": "npu0", "kind": "npu"}]},
  "communication": {
    "value_source": "estimated",
    "links": [{"id": "l0", "endpoint_device_ids": ["cpu0", "npu0"], "directed": false}]
  }
}
```

以上仅展示拓扑投影所需字段，完整资源字段见 `config/hardware/hardware-spec.json`。`Hardware.from_payload()` 将 CPU 设备映射为 `cpu`，GPU/NPU 设备统一映射为加速器 `gpu`；host 取排序后的首个 CPU 设备；链路按无向连通处理。资源、成本、物理节点和通信域字段保留在硬件 SPEC 中，由后续规划模块消费。

`directed=true` 当前只校验类型，不参与方向判定；这是已知限制，见 §7。

## 4. 不变量与跨模块约束

### 4.1 硬件与策略

- `Hardware` 只保留投影后的唯一设备 id、`cpu`/`gpu` 类型、无向连通与 host；完整资源留在硬件 SPEC。
- GPU/NPU 统一投影为加速器 `gpu`，内部复用 CPU/GPU 亲和策略；真实 kind 不进入投影类型。
- host 取排序后的首个 CPU 设备；多 CPU 场景的 caller 归属由后续显式字段确定。
- 硬件 SPEC 承载拓扑假设，容量、时延、带宽与 kernel 支持仍为 unknown。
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
- 扩展拓扑字段：在 `Hardware.from_payload()` 同步 devices/links 的严格校验；资源、成本与通信域字段由硬件 SPEC 承载，不在 scope 投影中重复实现。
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

## 7. 已知限制与 TODO

| 项 | 当前行为 | TODO |
|---|---|---|
| 有向链路 | `directed` 只校验布尔值，端点统一排序，连通性按无向判断。 | 将 `directed` 设为必填；在支持有向拓扑前拒绝 `true`，或保留方向并在依赖检查中按方向验证；补正向、反向和缺字段测试。 |
| NPU 审计类型 | GPU/NPU 均投影为 `gpu`，`origin.planning.target_devices[].type` 无法区分真实设备类型。 | 分离内部亲和类别与审计类型，保留 `source_kind` 或真实 `kind`。 |
| 多 CPU host | host 取字典序首个 CPU，不代表实际 caller 角色。 | 增加显式 `host_device_id`，或在存在多个 CPU 时拒绝并要求声明。 |
| `schema_version` 类型 | 使用相等比较，`true` 与 `1.0` 可通过。 | 严格校验为整数并排除布尔值。 |
| 旧硬件格式 | `{devices, links, host}` 直接报 unknown fields，不提供迁移提示。 | 增加旧格式识别与迁移诊断；是否保留兼容适配层待定。 |
| 完整资源校验 | scope 只投影拓扑，不校验 compute/memory/cost/physical_nodes/domains。 | 另设硬件 SPEC 完整校验层，或在 `Hardware` 之外扩展。 |
| custom op SPEC | 只有 `io` 的输出类型（`output_dtypes`、`output_types_attr`）由切分管线经 `--custom-ops` 读取；放置、依赖、成本与执行各块尚无消费者。 | 接入规划器前保持草案状态，不把其中的设备支持与远程替换声明视为当前能力。 |
| 配置级测试 | 未锁定随附硬件 SPEC 的设备 id、真实 kind、host、有向边和版本类型。 | 增加黑盒断言，覆盖正向、反向、缺字段、布尔与浮点版本。 |

## 8. 关联项

- 归属与候选结构：[partition/README.md](README.md)。
- 配置契约与迁移：[spec.md](../spec.md)。
- 硬件 SPEC 示例：`config/hardware/hardware-spec.json`。
- 独立校验：[validate.md](../validate.md)。
- 静态结论边界：[架构设计](../../architecture.md) §4.2。
