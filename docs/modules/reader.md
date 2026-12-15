---
title: reader 模块
type: module
status: active
owner: "@li-yancheng"
created: 2026-11-30
updated: 2026-12-10
tags: [module, reader]
related:
  - README.md
  - spec.md
  - ../guides/troubleshooting.md
---

# reader 模块

## 1. 职责与边界

`reader/` 把一份 SavedModel protobuf 转换为只读的静态事实：文件身份、选中的 MetaGraph、节点与边、scope、colocation、控制流区域、共享基础设施闭包、函数目录、公开接口与 inspect 报告。

- 输入：`saved_model.pb` 字节、可选 tags、零签名模型的显式接口声明。
- 输出：`SavedModelFile`、`GraphView`、`ResolvedInterface` 与 inspect 报告。
- 边界：本模块只解析 protobuf 与已注册 OpDef，加载与执行计算图的行为由运行时承担；节点归属与合法性判定由 partition、validate 承担。

## 2. 目录与关键文件

| 文件 | 角色 |
|---|---|
| `reader/reader.py` | `SavedModelReader`、`SavedModelFile`、`ModelReadError`；MetaGraph 选择与字节身份。 |
| `reader/graph.py` | `GraphView`、`GraphNode`、`GraphEdge`、`OpClassifier`、`FunctionCatalog`；scope、colocation、控制流、活性与共享基础设施。 |
| `reader/tensors.py` | 张量引用解析、dtype/shape 观测、wire 句柄过滤。 |
| `reader/interface.py` | `InterfaceTensor`、`ModelInterfaceSpec`、`ResolvedInterface`；显式接口图绑定与映射哈希。 |
| `reader/inspect.py` | `inspect_path()`、`format_text()`、`InspectError`；静态检视报告。 |
| `reader/__init__.py` | 导出上述公共类型与函数。 |

## 3. 公共接口

### 3.1 模型读取

`SavedModelReader().read(path, tags=None)` 返回不可变 `SavedModelFile`：

| 字段 | 含义 |
|---|---|
| `path`、`sha256`、`size_bytes` | 原始文件身份。 |
| `tensorflow_version`、`schema_version` | 读取环境与 SavedModel schema 版本。 |
| `meta_graph_count`、`meta_graph_index`、`tags` | MetaGraph 数量、选中下标与 tags。 |
| `signature_count`、`function_count` | SignatureDef 与 FunctionDef 计数。 |
| `graph_def`、`meta_graph` | 选中的图与元图。 |
| `copy_saved_model()`、`copy_meta_graph()` | 从原始字节重建独立副本。 |

MetaGraph 选择规则：单 MetaGraph 直接选中；多 MetaGraph 必须提供 tags，tags 按集合精确匹配，歧义或无匹配直接报错；`GraphDef` 单独输入与空图拒绝。

### 3.2 图事实

- `GraphView.from_graph_def()` 建立节点索引、数据边、控制边、设备、scope 与函数目录；函数体保持 opaque。
- `scope_index()` 返回 scope 路径（含祖先前缀）到成员节点名的映射。
- `colocation_groups()` 解析 `_class: loc:@...` 约束。
- `control_flow_regions()` 按任意边合并控制流节点，形成原子区域。
- `shared_infrastructure_nodes()` 返回变量、变量读取、初始化与 save/restore 闭包。
- `signature_live_nodes()` 与 `tensor_live_nodes()` 分别从签名与显式张量回溯活性闭包。
- `OpClassifier` 把算子分为计算、控制流、资源、save/restore、自定义与基础设施类别。
- `GraphView.from_graph_def(graph_def, custom_ops=...)`：算子类别为 `custom` 且在 `CustomOpCatalog` 中时，契约里的输出 dtype 写入 `GraphNode.output_dtypes`，`GraphNode.described` 置为真。节点自带 `OutputTypes`（类型列表或单个类型）时以节点为准，矛盾时抛 `PartitionSpecError`；契约不提供 shape。契约写 `io.output_types_attr` 时从节点该属性读取：单个类型对应唯一的输出，类型列表按端口一一对应。
- 输出 dtype 由 `observed_dtype(node, node_def, port)` 统一解析：节点自带 `OutputTypes` 或自定义算子契约 → 已注册算子按 OpDef 的 `output_arg`（固定类型、类型属性及其默认值、`number_attr`/`type_list_attr`，按端口）→ unknown，引用型输出记为 TensorFlow 的 `<dtype>_ref`。不按属性名猜测，`T`、`dtype` 等属性类型操作数与类型结果一样常见。定宽属性优先读节点，缺失时取 OpDef 默认值，`output_arity()` 用同一条规则给出端口数；两者都没有时宽度未知，末位输出参数的类型仍按规则解析。类型属性缺失，或算子未注册且没有证据时保持 unknown。
- 输出 shape 取节点的 `_output_shapes`；缺失时只有占位符（`Placeholder`、`PlaceholderWithDefault`）的 0 号输出读其 `shape` 属性，其他算子的 `shape` 属性描述输入或变量，不作输出形状。

### 3.3 显式接口

`resolve_explicit_interface(model, declaration)` 把声明绑定到原图，返回 `ResolvedInterface`。输入生产节点要求 `Placeholder` 或 `PlaceholderWithDefault`；输出 dtype 必须可确定：按 OpDef 解析的结果、节点 `OutputTypes` 或自定义算子契约；声明 shape 与已知 rank/维冲突时报错。`interface_mapping_sha256()` 给出不含来源与证据的逻辑映射哈希。

### 3.4 静态检视

`inspect_path(path, tags=None)` 返回可 JSON 序列化的报告；`format_text(report)` 渲染文本摘要；`InspectError` 包装 `ModelReadError`。检视只解析 protobuf，输出设备、算子分布、签名、函数与告警。

## 4. 不变量与跨模块约束

- 原始字节是唯一事实源：读取后不修改输入文件，副本通过 `copy_*` 从字节重建。
- 未知 shape 与 dtype 保持 unknown；`normalise_shape()` 把未知维映射为 `None`，序列化为 `null`。
- 切分与通信通过同一个 `observed_dtype()` 取得输出 dtype：已注册算子只认 OpDef，未注册算子只认节点或契约的证据。
- 显式接口只在所选 MetaGraph 的 `signature_def` 为空时合法；已有签名时由工具自动选择接口。
- 函数体保持 opaque；统计与图结构只覆盖顶层 GraphDef 与函数调用点。
- 共享基础设施只提供证据，不进入计算归属；其闭包规则由 `GraphView` 统一计算。
- reader 提供控制流区域和 colocation 组，供 partition 与 validate 使用。共享变量的只读查表见[按副本校验条件](validate.md#lookup-replicas)。
- 自定义算子契约只补节点缺少的输出 dtype，不改写图；`io.output_types_attr` 只指明属性名，类型取自节点；切分、校验与通信都通过 `output_dtypes` 取得同一结论。

## 5. 修改与扩展指引

- 新增图事实：在 `graph.py` 增加纯函数并从 `__init__.py` 导出；同步 [partition/README.md](partition/README.md) 与 [validate.md](validate.md) 的使用点。
- 扩展算子分类：更新 `OpClassifier` 类别集合，补充 `tests/test_reader.py` 的分类用例。
- 调整接口绑定：同步 `spec/interface.py` 的规范化规则、[spec.md](spec.md) 字段说明与通信接口复核。
- 调整 inspect 输出：保持 JSON 键稳定，更新 `tests/test_inspect.py` 与 [getting-started](../guides/getting-started.md) 的检视说明。
- 调整自定义算子契约的生效方式：同步 `GraphView.from_graph_def()` 的调用点、[spec.md](spec.md) §3.9 与 [validate.md](validate.md) 的跨边界规则。
- 调整 dtype 解析：同步 [partition/README.md](partition/README.md) 的边界边、[validate.md](validate.md) 的消费端核对与 `tests/test_dtype_resolution.py`。

## 6. 测试与验证

| 测试文件 | 覆盖内容 |
|---|---|
| `tests/test_reader.py` | MetaGraph 选择、tags、空图、损坏输入、字节身份、副本隔离。 |
| `tests/test_inspect.py` | 报告字段、算子分类、告警、文本渲染。 |
| `tests/test_interface.py` | 显式接口解析、dtype/shape 冲突、映射哈希。 |
| `tests/test_interface_e2e.py` | 零签名模型的端到端接口绑定。 |
| `tests/test_custom_ops.py` | 契约填充 `output_dtypes`、`io.output_types_attr` 逐节点取类型及其报错、节点属性优先与矛盾报错、显式接口绑定有契约的输出。 |
| `tests/test_partition.py`、`tests/test_prune.py` | GraphView、活性闭包与共享基础设施的消费行为。 |
| `tests/test_dtype_resolution.py` | 输出 dtype 的解析顺序：OpDef 的固定类型、类型属性与默认值、`number_attr`/`type_list_attr` 与非零端口；判不出保持 unknown；引用型输出、按 OpDef 默认宽度判定端口是否存在、非占位符的 `shape` 属性不作输出形状。 |

```bash
python -m unittest tests.test_reader tests.test_inspect tests.test_interface tests.test_interface_e2e tests.test_custom_ops tests.test_dtype_resolution -v
```

## 7. 关联项

- 图结构与数据流：[架构设计](../architecture.md) §2–§4。
- 配置中的 `model.tags` 与 `model.interface`：[spec.md](spec.md)。
- 接口到通信契约的传递：[communication/README.md](communication/README.md)。
- 读取失败诊断：[troubleshooting](../guides/troubleshooting.md)。
