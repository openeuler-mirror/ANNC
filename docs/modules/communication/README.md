---
title: communication 模块
type: module
status: active
owner: "@li-yancheng"
created: 2026-11-30
updated: 2026-12-15
tags: [module, communication]
related:
  - ../README.md
  - runtime.md
  - cc.md
  - protocol.md
  - target-plan.md
  - target.md
  - call-op-spec.md
  - ../validate.md
---

# communication 模块

## 1. 职责与边界

`communication/` 消费 `SavedModelFile` 和 `ValidatedPlan`。默认 `region` 路径生成 v2 契约，重写双侧模型并独立复核。`target` 路径只生成与具体通信算子无关的 [Target 通信计划](target-plan.md)，供 Binder 和 Connect 共用。

## 2. 目录与关键文件

| 文件 | 角色 |
|---|---|
| `communication/plan.py` | 不可变契约：`CommunicationPlan`、`RemoteCallSpec`、`InvocationRegion`、`CallInput`、`CallOutput`、`CalleeIdentity`。 |
| `communication/target/` | [Target 通信计划 v3](target-plan.md)、规划器和独立校验器。 |
| `communication/backend.py` | 按 `SplitGranularity` 选择规划器。 |
| `communication/contracts.py` | 解析源模型的公开接口和自定义算子契约。 |
| `communication/lower.py` | `CommunicationPlanner` 的区域发现、契约生成与能力检查。 |
| `communication/transform.py` | `CommunicationGraphTransformer`、`ConnectedModel`、`ConnectedPlan`：双侧图重写。 |
| `communication/validate.py` | `CommunicationValidator`：计划、签名与两张图的独立复核。 |
| `communication/tensors.py` | 读取阶段张量工具的重导出与 `TensorInfo` 构造。 |
| `communication/__init__.py` | 公共导出与 `CommunicationInserter` 门面。 |
| `communication/runtime/` | 运行时实现，见 [runtime.md](runtime.md)。 |
| `communication/cc/` | C++ 算子与 gRPC 传输，见 [cc.md](cc.md)。 |
| `communication/proto/` | 线协议，见 [protocol.md](protocol.md)。 |
| `communication/target/` | target 粒度的描述驱动调用导出，见 [target.md](target.md)。 |

## 3. 公共接口

### 3.1 门面

`CommunicationInserter().insert(model, validated, custom_ops=...)` 依次执行；`custom_ops` 是可选的 `CustomOpCatalog`，省略时取计划携带的契约，显式传入时须与计划的一致；它让未注册算子的输出 dtype 在区域发现与独立复核中一致，见 [spec.md](../spec.md) §3.9：

1. `CommunicationPlanner().plan()` 生成接口、区域、调用与 callee 身份。
2. `CommunicationGraphTransformer().connect()` 重写双侧独立副本。
3. `CommunicationValidator().validate()` 独立复核。
4. 存在 error 时抛 `CommunicationValidationError`；通过后返回绑定报告的 `ConnectedPlan`。

`CommunicationInserter(SplitGranularity.TARGET).insert(model, validated, options=...)` 走另一条路：读取模型旁的通信算子描述文件，生成算子无关的计划，按描述改写两侧并复核，见 [target 粒度调用导出](target.md)；`options` 为每个非 host 目标提供一个整数。

`CommunicationInserter(SplitGranularity.TARGET).plan(model, validated)` 返回 `TargetCommunicationPlan`。类图、边界推演和交互时序见 [Target 通信计划详细设计](target-plan.md)。以下章节说明默认 `region` 路径。

### 3.2 契约结构

| 结构 | 关键字段 | 语义 |
|---|---|---|
| `InvocationRegion` | `target`、`anchor`、`nodes`、`inputs`、`outputs` | 单目标上的弱连通调用区域。 |
| `RemoteCallSpec` | `id`、`caller`、`callee`、`origin.anchor`、`call_node`、`callee_signature`、`inputs`、`outputs` | 一次 `AnncRemoteCall` 及双侧契约。 |
| `CallInput` | `name`、`caller_tensor`、`callee_tensor`、`dtype`、`shape`、`evidence`、`consumers` | 有序 caller→callee 张量。 |
| `CallOutput` | 上述字段加 `callee_source_tensor`、`public_outputs` | 有序 callee→caller 张量及公开输出绑定。 |
| `CalleeIdentity` | `target`、`model_sha256` | 计划记录的源模型图哈希；运行时尚未与 callee 重写产物哈希比对。 |
| `CommunicationPlan` | `schema_version`、`graph_sha256`、`partition_spec_sha256`、`interface`、`regions`、`calls`、`callees` | schema v2 部署无关计划。 |

`CommunicationPlan.serialize()` 输出确定性字节，`sha256()` 作为计划身份；`from_bytes()` 严格校验版本与必填结构。

### 3.3 接口选择

- 存在 `serving_default` 时选择该签名；否则唯一的 SignatureDef 被选中；零签名或多个非默认签名报 `CommunicationContractError`。
- 零签名模型使用 `model.interface` 绑定的 `ResolvedInterface`，计划中 `interface.source=explicit`；有签名模型为 `source=signature`。
- 签名输入必须是 `Placeholder` 或 `PlaceholderWithDefault`；输入输出按键排序，张量引用规范化为 `node:port`。
- dtype 与 shape 由 `reader/tensors.py` 的 `observed_dtype()`、`observed_shape()`（`_output_shapes`，占位符另读其 `shape` 属性）从节点自身证据或已注册 OpDef 确定，与切分阶段同源；图确定不了 dtype 时采用签名的 dtype 与 shape。未知秩与未知维保持 `null`。

### 3.4 区域与契约

- 非 host 目标按内部数据边形成弱连通区域，每个区域生成一次调用。
- 区域输入来自 host→区域边与区域所需的公开输入；区域输出来自区域→host 边与区域产生的公开输出。
- 同一源张量只传一次；非零端口与 fan-out 通过 `consumers` 保留。
- 区域消费输入时必须产生可观测输出；空区域跳过。
- 首版传输 dtype 集合为 `float32`、`int32`、`int64`、`bool`、`string`；控制边界、resource/variant、引用类型（`<dtype>_ref`）与未知 dtype 在计划阶段拒绝。
- 计划只绑定模型与 PartitionSpec 哈希；`FORBIDDEN_PLAN_KEYS` 覆盖 endpoint、凭证、超时与传输字段，出现即报错。

### 3.5 图重写

caller：

- 保留 host 计算与共享基础设施，删除 callee 计算。
- 每个区域插入一个 stateful `AnncRemoteCall`，按契约顺序连接输入，并以算子输出端口替换跨目标消费者。
- 需要时在 host 重建公开输入 Placeholder，重建原公开签名并让公开输出指向调用端口。
- 除通信所需节点与引用外，保留原 `NodeDef.device`。

callee：

- 保留目标计算与共享基础设施。
- 为区域输入生成显式 Placeholder，按消费者下标与端口重写。
- 为输出生成稳定 Identity 别名，为每次调用重建独立签名，并移除原公开 serving 签名。
- 保留必要函数库、资源快照与初始化闭包。

### 3.6 独立复核

`CommunicationValidator` 重新检查区域覆盖、区域 DAG、边界映射、输入输出顺序、dtype/shape、调用节点属性、签名与图引用完整性。主要诊断码：

| 诊断码 | 判定内容 |
|---|---|
| `communication_contract_mismatch` | 契约字段、张量身份或端口不一致。 |
| `communication_graph_mismatch` | 计划与模型身份或图内容不一致。 |
| `communication_plan_environment` | 计划中出现部署环境字段。 |
| `communication_callee_mismatch` | callee 身份或目标集合不一致。 |
| `communication_call_id` | call id 缺失、重复或命名不合规。 |
| `communication_interface_mismatch` | 接口来源、签名或映射与模型不一致。 |
| `communication_region_coverage` | 区域未覆盖跨目标边或覆盖重复。 |
| `communication_region_cycle` | 区域依赖形成有向环。 |
| `communication_saved_model` | 重写模型无法解析或序列化不稳定。 |
| `communication_graph_reference` | 图内引用指向缺失节点。 |
| `communication_signature_mismatch` | 签名输入输出与契约不一致。 |
| `communication_call_node_mismatch` | 调用节点属性、端口或 statefulness 不一致。 |
| `communication_caller_graph` | caller 残留跨目标计算或占位符。 |
| `communication_callee_graph` | callee 缺少边界输入、别名或调用签名。 |
| `communication_dtype_unsupported` | 传输 dtype 超出首版集合。 |

## 4. 不变量与跨模块约束

- 通信只接受两个目标：一个 host caller 与一个非 host callee；更多目标在能力检查阶段明确失败。
- 计划保持部署无关：endpoint、凭证、超时、传输名称只出现在部署配置。
- 公开接口与 `CommunicationPlan.interface` 一一对应；caller 重建公开签名，callee 只保留 `annc_remote_<call-id>` 签名。
- 双侧模型从原始字节重建，输入模型保持不变；重写只作用于独立副本。
- 图重写与独立复核使用同一 `CommunicationPlan`；复核失败阻止写出。
- 计划哈希与 manifest 通信摘要构成静态审计链；callee 重写产物的字节哈希记录在 manifest 的 `communication.models`，运行时握手核对计划哈希与 call id。

## 5. 修改与扩展指引

- 新增契约字段：同步 `plan.py` 序列化/反序列化、独立复核、[protocol.md](protocol.md) 与测试。
- 扩展目标数量：需要多 callee 部署单元、调用级 endpoint 与嵌套调用设计；当前在 `_generated_plan()` 明确拒绝。
- 扩展 dtype：先扩展 `SUPPORTED_DTYPES` 与运行时 `wire.py`，再补传输与端到端测试。
- 调整图重写：保持“caller 无跨目标占位符、callee 无 host 计算”的复核断言，并更新 `tests/test_communication.py`。

## 6. 测试与验证

| 测试文件 | 覆盖内容 |
|---|---|
| `tests/test_communication.py` | 接口解析、区域划分、契约生成、图重写、独立复核、输出路径。 |
| `tests/test_communication_contracts.py` | 计划序列化、字段校验、环境字段拒绝。 |
| `tests/test_interface_communication.py` | 零签名显式接口到通信契约的贯通。 |
| `tests/test_custom_ops.py` | 契约给出的输出 dtype 进入通信计划；契约声明的类型不受传输支持时拒绝。 |
| `tests/test_communication_runtime.py` | 部署配置、运行时与线协议转换。 |

```bash
python -m unittest tests.test_communication tests.test_communication_contracts \
  tests.test_interface_communication tests.test_custom_ops -v
```

## 7. 关联项

- 切分候选与校验：[partition/README.md](../partition/README.md)、[validate.md](../validate.md)。
- 运行时与部署配置：[runtime.md](runtime.md)。
- C++ 算子构建：[cc.md](cc.md)。
- 线协议：[protocol.md](protocol.md)。
- 系统契约：[架构设计](../../architecture.md) §6–§8。
