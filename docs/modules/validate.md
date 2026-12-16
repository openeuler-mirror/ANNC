---
title: validate 模块
type: module
status: active
owner: "@li-yancheng"
created: 2026-11-30
updated: 2026-12-16
tags: [module, validate]
related:
  - README.md
  - partition/README.md
  - communication/README.md
---

# validate 模块

## 1. 职责与边界

`validate/` 对切分候选执行独立校验：从原图与配置重新推导覆盖、互斥、引用、原子区域、边界与能力约束，生成结构化报告。它把解析器的成功返回视为待验证输入。

- 输入：`CutCandidate`、`GraphView`、`GraphDef`、`MetaGraphDef`。
- 输出：`ValidationReport`，包含 error、warning 与 info 三类有序条目。
- 边界：本模块判定切分合法性；通信计划与重写图的合法性由 `communication/validate.py` 独立判定。

## 2. 目录与关键文件

| 文件 | 角色 |
|---|---|
| `validate/validator.py` | `PartitionValidator`、`ValidationReport`、`ReportEntry`。 |
| `validate/__init__.py` | 导出上述三个类型。 |

## 3. 公共接口

```python
report = PartitionValidator().validate(
    candidate, view, graph_def, meta_graph
)
if report.errors:
    raise PartitionValidationError(report)
```

`ValidationReport` 字段：

| 字段 | 类型 | 含义 |
|---|---|---|
| `errors` | `tuple[ReportEntry, ...]` | 阻断通信与写出的条目。 |
| `warnings` | `tuple[ReportEntry, ...]` | 保留为可审计诊断。 |
| `info` | `tuple[ReportEntry, ...]` | 补充信息。 |
| `build(entries)` | 类方法 | 按 `severity`、`code`、`subject`、`message` 全序排序后分组。 |
| `serialize()` | 方法 | 确定性 JSON 字节，写入 `validation-report.json`。 |

`ReportEntry` 包含 `severity`、`code`、`subject`、`message` 四个字段，诊断以机器可读 `code` 与定位 `subject` 为主，消息提供人类可读说明。`*_crossing` 的 `subject` 是生产节点，`boundary_dtype_conflict`、`boundary_dtype_unknown` 与 `boundary_signature_unknown` 的是边界张量。

<a id="lookup-replicas"></a>
### 共享变量的只读查表

两侧模型都保留共享基础设施。当跨目标同置组的锚点是独立重算的共享 `VariableV2` 时，校验器逐目标检查本地副本。每端的组内计算节点必须恰好是读取该变量的 `GatherV2` 和对应的 `Const` 轴，且全部位于本端同一设备。每个查表的参数必须来自共享 `Identity` 对锚点的直接读取。缺少这些证据时仍报 `colocation_cut`。

该规则保留原图的 `loc:@` 标签。它只验证静态归属，导出后的权重恢复与实际设备放置需另行验证。

## 4. 诊断码

### 4.1 error

| 诊断码 | 判定内容 |
|---|---|
| `unknown_side` | 归属引用了未声明的目标。 |
| `overlap` | 同一节点被多个目标声明。 |
| `coverage` | 计算节点未被覆盖或重复覆盖。 |
| `empty_side` | 声明目标没有任何计算节点。 |
| `shared_infrastructure_mismatch` | 共享基础设施闭包与重算结果不一致。 |
| `shared_infrastructure_input` | 共享基础设施节点成为跨目标输入。 |
| `unresolved_input` | 节点引用了图中不存在的生产者。 |
| `control_flow_cut` | 控制流区域被拆分到多个目标。 |
| `colocation_cut` | 同置组跨目标或跨设备。共享变量的只读查表按下文条件逐目标检查。 |
| `boundary_edge_mismatch` | 候选边界边与重算边集合不一致。 |
| `control_flow_crossing` | 控制边跨越目标边界。 |
| `resource_crossing` | 资源算子的输出默认不能跨目标。仅允许 `TensorArrayGatherV3`、`TensorArrayReadV3`、`TensorArraySizeV3`、`ReadVariableOp`、`LookupTableFindV2` 和 `VarIsInitializedOp` 的普通数据输出，且 `observed` 类型须与原图 OpDef 一致。句柄、TensorArray 的 `flow` 和资源算子的控制边仍须留在本地。 |
| `save_restore_crossing` | save/restore 结构跨越目标边界。 |
| `custom_crossing` | 自定义算子跨越目标边界且没有可用的契约证据：没有契约、跨界的是控制边、或端口超出契约声明的输出数；消息给出原因。 |
| `boundary_dtype_conflict` | 边界张量的 dtype 与消费端 OpDef 对该数据输入要求的类型不一致：生产者是有契约的自定义算子时，消息指明算子与契约类型；是其他算子时，指明生产节点与边界张量。消费端未注册、输入类型无法确定，或该槽位是控制输入时不判定。有契约的自定义算子，其边界边声明的 dtype 与契约不一致时同样报出。 |
| `boundary_dtype_unknown` | 边界张量没有可确定的输出 dtype：未注册算子的输出既没有契约声明也没有 `OutputTypes`，或已注册算子缺少 OpDef 要求的类型属性；前者补充契约，后者核对模型。有契约算子的边界边未携带契约声明的 dtype 时同样报出，越界端口只报 `custom_crossing`。 |

### 4.2 warning

| 诊断码 | 判定内容 |
|---|---|
| `boundary_signature_unknown` | 边界 shape 或端口证据不足，保留 unknown。 |

静态切分允许数据依赖从 CPU 经 GPU 返回 CPU，不要求按目标内连通分量收缩后的区域图无环。通信阶段仍独立检查调用区域是否可调度。

### 4.3 info

| 诊断码 | 判定内容 |
|---|---|
| `custom_op_described` | 有契约的自定义算子产生的数据边，端口在契约声明的输出范围内，且消费端接受其类型；契约是该算子跨边界的明确证据，每条边界边一条。 |


## 5. 不变量与跨模块约束

- 校验器重新计算共享基础设施、覆盖集合与边界事实，不使用 resolver 的中间结论。
- error 阻断通信与写出；warning 与 info 原样写入报告，供审计与查看器消费。
- 报告条目全序排序，保证同一输入跨运行字节一致。
- 诊断码是稳定契约：新增码同步本表、`tests/AGENTS.md` 矩阵与消费端测试。
- `MetaGraphDef` 参与共享基础设施判定；缺失时按空元数据计算。

## 6. 修改与扩展指引

- 新增诊断：在对应 `_check_*` 方法追加 `_entry()`，选择稳定的 `code` 与 `subject`，并补至少一例正反用例。
- 调整严重级别：同步 [tests/AGENTS.md](../../tests/AGENTS.md) 的覆盖矩阵与 [troubleshooting](../guides/troubleshooting.md) 的处理建议。
- 调整排序：`ReportEntry.sort_key()` 决定报告字节与哈希，修改时同步 `tests/test_partition.py` 的确定性断言。
- 新增跨模块约束：优先在本模块重算，消费端保持对 resolver 的独立判断。

## 7. 测试与验证

| 测试文件 | 覆盖内容 |
|---|---|
| `tests/test_partition.py` | 诊断码矩阵、静态设备重入与边界保留、报告排序与序列化、`PartitionValidationError` 摘要。 |
| `tests/test_communication.py`、`tests/test_communication_contracts.py` | 通信阶段对 `ValidationReport` 的复用与错误传递。 |
| `tests/test_custom_ops.py` | `custom_crossing` 的提示语、控制边与越界端口、`boundary_dtype_conflict`、`custom_op_described` 证据与 `boundary_signature_unknown`；独立校验入口拒绝未携带或违背契约 dtype 的候选边。 |
| `tests/test_dtype_resolution.py` | 已注册算子的 `boundary_dtype_conflict`：控制输入不占数据输入位置，控制槽位被声称为数据边时不算冲突；消费端无法判定时不误报。 |

```bash
python -m unittest tests.test_partition tests.test_custom_ops tests.test_dtype_resolution -v
```

## 8. 关联项

- 候选与边界结构：[partition/README.md](partition/README.md)。
- 通信阶段独立复核：[communication/README.md](communication/README.md)。
- 报告在产物中的位置：[output.md](output.md)。
- 失败处理路径：[troubleshooting](../guides/troubleshooting.md)。
