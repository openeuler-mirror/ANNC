---
title: target 粒度调用导出
type: module
status: active
owner: "@li-yancheng"
created: 2026-12-15
updated: 2026-12-18
tags: [module, communication, target, operator-description]
related:
  - README.md
  - call-op-spec.md
  - ../validate.md
  - ../output.md
---

# target 粒度调用导出

## 1. 职责与边界

`communication/target/` 承接 target 粒度的下半段。上半段由 planner 完成：把非 host 目标整体收缩为一次调用，产出一份算子无关的计划，说明按序传哪些张量、取回哪些结果、保留哪些控制边。本包读入计划与一份**通信算子描述文件**，据此把调用节点写进 caller、把入口链写进 callee，独立复核后交给 `output/` 落盘。

调用节点叫什么、是什么算子、带哪些属性，callee 一侧如何把请求解包成输入，这些是算子知识而不是切分知识，全部存放在描述文件里。包内的 Python 代码不拼写其中任何一项，换一套通信算子只需换一份描述。

- 输入：planner 产出的算子无关的计划、通信算子描述文件。
- 输出：改写后的 caller/callee 模型、每个模型旁的 I/O 文件与复核报告。
- 边界：本包只做静态改写与复核，不加载、不执行图；描述文件不描述 TensorFlow 算子 ABI，也不表示这些算子已注册。

本页描述的链路已完整落地：描述文件的读取（§3.6–§3.9）、两侧的改写（§3.10）、两侧的复核（§3.11）与命令行接线（§3.12）。

## 2. 目录与关键文件

| 文件 | 角色 |
|---|---|
| `target/op_spec.py` | 通信算子描述的唯一读者。当前提供描述文件的词表、描述模型、属性取值、严格加载与 I/O 文件渲染。 |
| `target/binding.py` | 按原张量引用绑定计算输入，生成调用侧前置节点，分别计算调用输入和入口输出的顺序与属性。 |
| `target/transform.py` | `TargetCallTransformer`：按描述把算子无关的计划物化成改写后的模型副本。 |
| `target/validate_connected.py` | `TargetCallConnectedValidator`：先跑计划校验器，再按同一份描述独立复核改写后的模型。 |

## 3. 公共接口

### 3.1 AttrValue 编解码

描述里的每个属性都声明自己占用哪一种 AttrValue 字段（`proto`）。`set_attr(attr_value, proto, value)` 按声明写入，`read_attr(attr_value, proto, label=...)` 读回并核对字段。

| `proto` | AttrValue 字段 | 写入的值 | 读回的值 |
|---|---|---|---|
| `type` | `type` | TensorFlow dtype 名 | 规范化的 dtype 名 |
| `int` | `i` | 64 位整数 | 整数 |
| `bool` | `b` | 布尔 | 布尔 |
| `string` | `s` | 字符串 | 字符串 |
| `list(type)` | `list.type` | dtype 名的可迭代对象 | dtype 名元组 |
| `list(string)` | `list.s` | 字符串的可迭代对象 | 字符串元组 |
| `list(shape)` | `list.shape` | shape 的可迭代对象；`None` 表示未知秩，维度 `None` 表示未知维度 | 同形的元组 |
| `tensor` | `tensor` | `TensorLiteral`，存储 int32 或 int64 的形状和扁平值 | 同形的 `TensorLiteral` |

- 空列表也写入 `list` 字段，属性在序列化后保持存在；有无由键是否存在决定，不由内容决定。
- 读回时字段与声明不符即抛 `CommunicationContractError`，消息以 `label` 指明是哪个属性；属性没有任何值时报告 `None`。
- `float`、`list(int)`、`func` 等其余 AttrValue 种类不支持，写入时抛 `CommunicationContractError`。

### 3.2 名字与模板

- `is_node_name(value)`：按 TensorFlow 自身的节点名规则 `^[A-Za-z0-9.][A-Za-z0-9_.\\/>-]*$` 判定，首字符不能是 `_` 或 `-`。
- `call_node_name(prefix, call_id)`：调用节点名 = `node_name_prefix + call.id`，中间不加分隔符。
- `render_template(template, caller=..., callee=...)`：把 `{caller}`、`{callee}` 原样替换为本次调用的两个 target，没有转义写法，其余字符不特殊。
- `append_suffix(tensor, suffix)`：在完整的 `node:port` 之后原样追加后缀，`a:1` 因此与 `a` 的端口保持区分。

### 3.3 描述模型

`CommunicationOpSpec` 是一份读入内存的描述，由以下不可变结构组成：

| 结构 | 字段 | 含义 |
|---|---|---|
| `CommunicationOpSpec` | `kind`、`call_op`、`entry`、`io_file`、`input_aliases`、`input_order`、`path`、`sha256` | 一份描述。`sha256` 是 `to_json_dict()` 规范字节的哈希，与文件路径无关。 |
| `CallOpSpec` | `op_type`、`node_name_prefix`、`attributes`、`nodes`、`extra_inputs` | caller 侧的调用算子与生成节点名的约定。 |
| `CallerNodeSpec` | `name`、`op`、`device`、`inputs`、`attributes` | 调用前置节点。输入为 `BindingRef` 或更早节点的输出引用。 |
| `ExtraInput` | `position`、`tensor`、`name` | 调用侧额外数据输入。 |
| `InputAlias` | `tensor`、`call_name`、`entry_name` | 按原张量引用指定两侧字段名。 |
| `SuffixOverride` | `tensor`、`suffix`、`optional` | 按张量引用覆盖后缀。仅标记为可选时允许该张量缺席，缺席时跳过该条规则。 |
| `AttributeSpec` | `name`、`proto`、`const`、`source`、`template`、`suffix`、`suffix_overrides` | 一个属性：占哪种 AttrValue 字段，以及唯一的取值方式（§3.4）。 |
| `EntrySpec` | `nodes` | callee 侧入口链。`head` 是无输入的链头，`fanout` 是逐输入扇出的节点。 |
| `EntryNodeSpec` | `name`、`op`、`device`、`inputs`、`outputs_per_input`、`attributes` | 入口链上的一个节点。 |
| `IoFileSpec` | `filename`、`document` | 导出模型旁的 JSON 文件：文件名与作为规范文本保存的内容模板。 |

- `AttributeSpec.is_literal` 为真表示字面量（`const`）；否则 `source` 与 `template` 二选一。
- `to_json_dict()` 回到描述的 JSON 形状：属性以名为键，元组写成数组，shape 的未知秩与未知维度写成 `null`，可选字段缺省时不出现。

### 3.4 属性取值

`bind_inputs(call, op_spec)` 按描述生成 `InputLayout`，其 `value` 方法计算两侧的输入属性，其余属性委托给 `attribute_value(call, spec, option_value)`。表中计算输入按 `input_order` 或默认计划顺序取值。`call` 只需提供 `caller`、`callee`、`inputs` 与 `outputs`，其元素带 `dtype`、`tensor`、`shape`。

| 写法 | 取值 |
|---|---|
| `const` | 字面量原样。 |
| `source = input_dtypes` / `output_dtypes` | `call.inputs` / `call.outputs` 各张量的 dtype 名。 |
| `source = input_tensors` | `call.inputs` 各张量的规范化 `node:port`；带 `suffix` 时逐个追加。 |
| `source = input_shapes` | `call.inputs` 各张量的 shape，未知秩为 `None`。 |
| `source = call_input_tensors` / `call_input_names` / `call_input_dtypes` | 仅调用侧，所有数据输入的引用、字段名、类型，包含额外输入。 |
| `source = entry_output_names` / `entry_output_dtypes` / `entry_output_shapes` | 仅入口链，计算输入的字段名、类型、形状。字段名默认将端口改写为 `_序号`，再追加可选后缀。 |
| `template` | `{caller}`、`{callee}` 换成本次调用的两个 target。 |
| `source = option` | 调用方为该 callee 提供的一个 64 位整数（§3.5）；没有默认值。 |

`boundary_value(call, source)` 与 `derived_value(call, source, suffix)` 是其中边界来源的部分。

### 3.5 选项

`option` 来源的属性没有默认值。调用方通过 `options` 提供恰好是描述所声明的那些整数，形如 `{"<callee>": {"<属性名>": <整数>}}`。

- `resolve_options(op_spec, call, options)`：返回这次调用声明的选项。缺失、布尔、超出 64 位、多出的属性名或 target 都抛 `CommunicationContractError`，不回退到任何猜测值。
- `option_values_from(op_spec, calls, values)`：只掌握“每个 target 一个整数”的调用方用它换算出每次调用的 `options`；描述没有 `option` 属性时得到空对象。

### 3.6 严格 JSON

`decode_standard_json(raw, label)` 解码 UTF-8 JSON 字节，拒绝同一对象内重复的键，拒绝 `NaN`、`Infinity` 与 `-Infinity`，嵌套深度超出解释器递归上限的文档同样拒绝；任何不合法之处都抛 `CommunicationContractError`，消息以 `label` 开头。

### 3.7 读取调用节点

`CallOpSpec.from_payload(payload, where)` 读入描述里的 `call_op` 一节；`where` 是它在描述中的路径，诊断消息都以它开头。

| 位置 | 规则 |
|---|---|
| `call_op` | 必填 `op_type`、`node_name_prefix`、`attributes`，可选 `nodes` 和 `extra_inputs`。`op_type` 非空；`node_name_prefix` 须是合法的 TensorFlow 节点名；`attributes` 是以属性名为键的对象，可为空。 |
| 属性 | 恰含 `proto`，再加上 `const`、`source`、`template` 三者之一，以及适用于该来源的可选后缀字段。 |
| `const` | 按 `proto` 定型：`type` 是非引用型的 dtype 名；`int` 是 64 位整数，`true`、`1.0`、`"1"` 都不算；`bool` 是布尔；`string` 是字符串；三种列表的元素逐个同型。空字符串、空列表都是合法值。 |
| `source` | 取自 §3.4 的来源，`proto` 必须是该来源的固定字段；同一来源可以供给多个属性。 |
| `template` | 非空字符串，至少引用 `{caller}` 或 `{callee}` 之一，固定值写 `const`；除这两个占位符外不得出现任何大括号。 |
| `suffix` | 非空字符串，用于 `input_tensors` 或 `entry_output_names`。仅后者允许 `suffix_overrides`，可逐项标记 `optional`。 |

- 入口链节点上的属性写法相同，不得使用 `option` 或 `call_input_*`（`AttributeSpec.from_payload(..., call_node=False)`）。
- 不满足任一规则即抛 `CommunicationContractError`，消息带 JSON 路径，例如 `call_op.attributes.<name>.template`。

### 3.8 读取入口链、I/O 节与整份描述

| 接口 | 作用 |
|---|---|
| `EntrySpec.from_payload(payload, where)` | 读入 `entry` 一节。 |
| `IoFileSpec.from_payload(payload, where)` | 读入 `io_file` 一节。 |
| `CommunicationOpSpec.from_payload(payload, path=None, source="")` | 读入整份描述；`source` 是加在每条诊断前面的来源前缀。 |
| `CommunicationOpSpec.load(path)` | 从文件读取，诊断消息以文件路径开头。 |
| `CommunicationOpSpec.expected_path(model_path)` | 约定位置 `<模型目录>/callcontract/target.json`。 |
| `CommunicationOpSpec.discover(model_path, override=None)` | 生效的描述；没有时返回 `None`。 |
| `CommunicationOpSpec.require(model, override=None)` | 同上，缺失即报错并给出期望路径。 |

| 位置 | 规则 |
|---|---|
| 根 | 必填 `schema_version`、`kind`、`call_op`、`entry`、`io_file`，可选 `input_order`、`input_aliases`。`schema_version` 必须是整数且等于 `5`；`kind` 固定为 `"target_call"`。 |
| `entry.nodes` | 非空列表。每个节点恰含 `name`、`op`，可选 `device`、`inputs`、`outputs`、`attributes`。节点名须合法且链内不重复；`inputs` 只能引用更早的入口节点，可带非负整数端口；`outputs` 只能是 `{"per": "input"}`。链头与扇出节点各恰一个，扇出节点必须读取另一个入口节点。 |
| `entry.nodes[].attributes` | 写法与调用节点相同，不得使用 `option` 或 `call_input_*`。 |
| `io_file` | 恰含 `filename`、`document`。`filename` 是一个普通文件名：只含字母、数字、`.`、`_`、`-`，以字母或数字开头。`document` 是对象，其中只能出现标准 JSON 值。 |
| `document` 里的槽位 | 以 `$` 为唯一键的对象。`{"$": "tags"}` 不得带别的键；`{"$": "inputs"}` 与 `{"$": "outputs"}` 可带 `each`，其模板必须且只能用 `{"$": "tensor"}`。`inputs` 与 `outputs` 至少各描述一次。 |

- 文件须是标准 JSON（§3.6），读不到文件也是 `CommunicationContractError`。
- 发现顺序：已加载的 `CommunicationOpSpec` 或显式路径优先；否则读模型旁的约定文件，不存在时返回 `None`。
- `require` 用于必须知道算子名字的入口：描述缺失时拒绝工作，不退回任何内置名字。

### 3.9 I/O 文件渲染

`io_file_document(spec, tags=..., inputs=..., outputs=...)` 按 `IoFileSpec.document` 模板渲染出一份模型旁 I/O 文件的内容；`io_file_bytes` 是同一份内容的规范 JSON 字节（键排序、两个空格缩进、末尾换行）。

| 模板里 | 渲染为 |
|---|---|
| `{"$": "tags"}` | `tags` |
| `{"$": "inputs"}`、`{"$": "outputs"}` | 张量名列表，顺序保持 |
| `{"$": "inputs", "each": <模板>}`（`outputs` 同） | 对每个张量各渲染一次 `<模板>`，组成的列表 |
| `{"$": "tensor"}` | `each` 模板里的当前张量 |
| 其它 | 原样 |

- 三组事实由调用方给出：caller 侧是模型的公开输入与公开输出（由 callee 计算的已换成调用节点的输出端口），callee 侧是入口链头的 `:0` 与该调用的全部输出。
- 落盘由 `output/` 完成：渲染结果以 `(文件名, 内容)` 放进 `ConnectedModel.io_file`，随该侧模型一起写出并记入 manifest，见 [output 模块](../output.md) §3。
- 文件名与文件格式都由上游在描述里定义，见 [call-op-spec.md](call-op-spec.md) §3.6；文件名不能与导出目录里模型自己的文件重名，`output/` 写出前会再校验一次。

### 3.10 改写 caller 与 callee

`TargetCallTransformer().connect(model, validated, plan, op_spec=None, options=None)` 读入 planner 交来的算子无关的计划，返回两侧改写后的模型副本（`ConnectedPlan`）。`op_spec` 省略时读模型旁的约定描述文件；`options` 提供 `option` 来源的整数（§3.5）。

caller 侧的规则：

- 保留 host 的计算节点与共享基础设施，调用涉及的节点全部移除。
- 按声明顺序生成前置节点，将其输出按 `extra_inputs[].position` 插入计算输入。检查输入和输出端口类型，复核时逐一比对前置节点。完整配置见 [算子描述 §4.1](call-op-spec.md#41-调用侧前置节点和额外输入)。
- 每个调用生成一个调用节点。名字是 `node_name_prefix + call.id`，算子是描述里的 `op_type`，输入是排列后的全部数据张量，后接排序去重的控制源；属性逐个按描述取值（§3.4）。
- 原先消费调用输出的 host 节点改读 `<调用节点>:<序号>`；`control_outputs` 记录的控制边在原输入位置改成 `^<调用节点>`，同一节点上重复的控制输入合并为一条。
- 公开输入的生产者属于 callee 时，在 host 上重建同名的 Placeholder。
- 清空全部 `SignatureDef`，并按 `io_file` 模板渲染 I/O 文件（§3.9）：`inputs` 是公开输入张量，`outputs` 是公开输出，其中由 callee 计算的已换成调用节点的输出端口。
- `ConnectedModel` 记下生成的调用节点名（`call_nodes`）、被清空的签名与 I/O 文件。

callee 侧的规则：

- 保留该目标的计算节点与共享基础设施。调用没有数据输入时不插入入口链。
- 有数据输入时，按描述的 `entry.nodes` 顺序插入入口链，每个节点的输入、设备与属性都来自描述；callee 中原本消费排列后第 i 个计算输入的节点改读扇出节点的第 i 个输出端口。
- 来自其它目标的控制边在数据改接之后去掉；输出张量保持原名，不加别名节点。
- 清空全部 `SignatureDef`，并渲染 I/O 文件：`inputs` 是入口链头的 `:0`（没有数据输入时为空），`outputs` 是该调用的全部输出张量。

以下情况拒绝改写，抛 `CommunicationTransformError`：调用不是来自 host；调用要替换的节点仍留在 host 上，或包含不属于 callee 的节点；生成的节点名不合法，或与原图节点、保留节点重名；入口链节点与 callee 已有节点重名；控制边记录的位置与原图不符，或入向控制边的目标不在 callee 保留的节点里；公开输出在 caller 上、或调用的输出在 callee 上没有对应张量；图里有引用指向不存在的节点。

### 3.11 复核 caller 与 callee

`TargetCallConnectedValidator().validate(model, validated, connected, op_spec=None, options=None)` 返回一份 `ValidationReport`。它先运行 planner 的 `TargetCommunicationPlanValidator`（计划的身份、边界重算与调用环），再独立解码改写后的模型，按同一份描述逐项重算比对。

| 诊断码 | 判定内容 |
|---|---|
| `communication_contract_mismatch` | 计划校验失败，或描述与调用输入边界不匹配。 |
| `communication_plan_environment` | 计划里出现 endpoint、凭证、超时或传输名。 |
| `communication_callee_mismatch` | 改写出的目标集合与计划不一致。 |
| `communication_saved_model` | 某一侧的模型字节解码不出来。 |
| `communication_graph_reference` | 图里有引用指向不存在的节点。 |
| `communication_call_node_mismatch` | 调用节点缺失；算子与描述不符；输入与按描述推导的顺序不符；属性集合与描述不符，或某个属性的值、字段与按计划重算的结果不符；调用方没有提供描述要求的选项，或提供的不是 64 位整数，同样记在这里。 |
| `communication_caller_graph` | 前置节点缺失或内容不符；caller 残留调用涉及的节点；消费者没有改读调用节点的输出；控制边的目标缺失、仍指向原节点，或对调用节点的控制依赖不是恰好一条。 |
| `communication_callee_graph` | callee 缺少调用涉及的节点或某个输出的生产者；残留 host 的计算节点；入口链节点缺失，或算子、设备、输入、属性集合与取值与描述不符；消费调用输入的节点缺失、输入位置不存在或没有改读扇出节点；仍带着来自外部的控制输入。 |
| `communication_signature_mismatch` | caller 或 callee 仍带 `SignatureDef`；I/O 文件缺失、改名、不是标准 JSON、不是规范形式，或内容与按描述重新渲染的结果不符，消息给出第一处不一致的 JSON 路径。 |

- 复核不改图、不加载图，只读取改写结果；每条诊断同时带 `code`、`subject` 与说明。

### 3.12 命令行接线

`CommunicationInserter(granularity).insert(model, validated, custom_ops=..., options=...)` 是两种粒度共用的入口，命令行在两种粒度下都调用它：

- `region`：按区域调用改写并复核，行为与以前一致；传入描述或选项是契约错误。
- `target`：先读模型旁的描述文件（缺失即报错，不退回任何内置名字），生成算子无关的计划并复核，再按 §3.10 改写两侧、按 §3.11 复核，返回绑定报告的 `ConnectedPlan`，由 `output/` 写出两侧模型。`options` 为每个非 host 目标提供一个整数：描述需要而未提供，或提供了没有调用的目标，都是契约错误。

```bash
# 模型旁需要有 callcontract/target.json；描述含 option 来源的属性时必须给 --call-option
annc-partition SAVED_MODEL -g scope --hardware hardware.json --granularity target \
  --call-option gpu=8 -o out
# 只导出算子无关的计划与审计文件：不读描述文件，也不生成模型
annc-partition SAVED_MODEL -g scope --hardware hardware.json --granularity target \
  --plan-only -o out
```

`--call-option TARGET=INT` 可重复，每个目标至多一次，仅配合 `--granularity target`，且不能与 `--plan-only` 同用。选项的完整说明见 [cli.md](../cli.md)。

## 4. 不变量与跨模块约束

- 描述文件是算子名、属性名、节点名与设备信息的唯一来源；本包的 Python 代码不拼写其中任何一项。
- 描述是不可变值；它的身份是内容的哈希，与读取它的路径无关。
- 写入与读回保持同形：列表读回为元组，未知的秩与维度读回为 `None`，不补造维度。
- `option` 来源的属性没有默认值，缺失即为契约错误。
- 加载是严格的：每个对象恰好包含声明的键，缺键与多键都拒绝；`option` 只能用于调用节点。
- 描述缺失时，需要它的入口拒绝工作并给出期望路径，不猜测任何算子名字。
- I/O 文件的名字与内容只来自描述；本包不内置任何文件名或文件格式。
- 节点名规则与 dtype 名称都取自 TensorFlow，本包不另存一份。
- 测试与示例只使用合成的算子、属性与节点名。
- 改写只作用于模型的独立副本，输入模型不变；同一份计划与描述的改写结果是确定的。
- 生成的节点名必须是合法的 TensorFlow 节点名，且不与原图节点、保留节点重名。
- 复核不复用改写产出的中间结果：期望值由计划与描述重新计算，命名与取值的规则函数两边共用。
- 改写与复核复用区域粒度模块的私有助手：`communication/transform.py` 的 `_placeholder`、`_rewrite_inputs`、`_replace_nodes`、`_reject_dangling`、`_original_signatures`，以及 `communication/validate.py` 的 `_error`、`_parse_connected`。它们没有公开归属，区域模块改名或改动签名时必须同步本包；集合过滤直接使用 `common/graph_metadata.filter_collections`。

## 5. 修改与扩展指引

- 新增一种 `proto`：同步 `PROTOS`、`_PROTO_FIELDS`、`set_attr` 与 `read_attr`，并在 `tests/test_op_spec.py` 的往返用例里加上它。
- 新增一种取值来源：同步 `SOURCES`、`SOURCE_PROTOS`、`boundary_value` 与本页 §3.4。
- 新增一条读取规则：在 `tests/test_op_spec.py` 里补上它的拒绝用例，并更新本页对应的表。
- 新增一种 I/O 文件槽位：同步 `MODEL_SLOTS`、`_slot`、`_render`、测试与 [call-op-spec.md](call-op-spec.md) §3.6。
- 节点名规则随 TensorFlow 版本变化时，更新 `NODE_NAME_PATTERN` 与它的正反例。
- 调整改写规则：同步 `tests/test_target_transform.py` 与本页 §3.10。
- 新增或调整一条复核：在 `tests/test_target_connected.py` 里补上它的诊断用例，同时断言 `code`、`subject` 与消息，并更新本页 §3.11 的表。

## 6. 测试与验证

| 测试文件 | 覆盖内容 |
|---|---|
| `tests/target_fixtures.py` | 合成模型、planner 产出的计划与从描述里读出来的名字，改写与复核的测试共用；不是测试模块。 |
| `tests/test_target_connected.py` | caller 复核：改写结果零错误；计划被校验器拒绝、调用 id 无法命名节点、换了别的描述、选项整数不同、选项缺失或不是整数时报出诊断而不抛异常、计划携带 endpoint；目标集合不符与模型解码失败；调用节点的算子、输入、属性集合与取值；残留节点、消费者改接与悬空引用；控制边；`SignatureDef` 与 I/O 文件的名字、形式与逐值内容。callee 复核：换了别的描述；缺少调用节点与输出生产者、残留 host 节点、消费者没有改读扇出节点、入口链每个节点的算子/设备/输入/属性、外部控制输入；`SignatureDef` 与 I/O 文件。 |
| `tests/test_target_communication.py`、`tests/test_cli.py` | 门面 `insert()` 在 target 粒度下规划、改写、复核与检查选项；命令行端到端：按描述导出两侧模型与 I/O 文件且可复现，`--plan-only` 只导出计划，缺描述或缺选项时退出码 `2` 且不留输出目录。 |
| `tests/test_target_transform.py` | caller 改写：调用节点的输入与属性、消费者改接、控制边合并、公开输入重建、I/O 文件内容、与区域粒度 caller 的对照、确定性与输入不变、显式描述优先、缺描述与缺选项时拒绝、无法物化的计划被拒绝。callee 改写：入口链的节点与属性、输入改接到扇出端口、I/O 文件内容、多端口张量的后缀标注、无数据输入时省略入口链，以及不属于该目标的节点、错位或指向未保留节点的控制边、不在 callee 上的输出与入口节点重名被拒绝。 |
| `tests/test_target_binding.py` | 两侧数据顺序、可选别名、前置节点、额外输入及复核失败场景。 |
| `tests/test_op_spec.py` | 八种 `proto` 的往返、空列表、字段不符与缺值、节点名正反例、调用节点命名、模板占位符、后缀、严格 JSON 的接受与拒绝（含过深嵌套）；描述模型的 JSON 形状、可选字段与内容哈希；每种取值方式与选项的严格解析、按 target 换算；调用节点的字段集合、属性三选一、字面量定型、来源与固定字段、模板与后缀的接受与拒绝；根、入口链与 I/O 节的字段与槽位规则，整份描述从内存与文件加载，路径诊断，模型旁描述的发现与显式覆盖；I/O 文件按描述的模板渲染（列表槽位、`each`、重复槽位、字面量原样、规范字节）。 |

```bash
python -m unittest tests.test_op_spec tests.test_target_transform tests.test_target_connected -v
```

夹具 `tests/fixtures/callcontract/synthetic-target.json` 是一份全合成的描述：算子名、节点名前缀和属性名都是它自己的，并且用上了属性的每一种取值方式。

## 7. 关联项

- 给上游的描述文件规范：[call-op-spec.md](call-op-spec.md)。
- 所在模块与区域粒度的默认通信：[communication 模块](README.md)。
- 落盘：[output 模块](../output.md)。
- 切分结果的独立校验：[validate 模块](../validate.md)。
