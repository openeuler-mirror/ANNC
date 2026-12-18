---
title: 通信算子描述文件（target 粒度的上游接口）
type: module
status: implemented
owner: "@li-yancheng"
created: 2026-12-15
updated: 2026-12-18
tags: [module, communication, operator-description, contract]
related:
  - README.md
  - target.md
---

# 通信算子描述文件（target 粒度的上游接口）

## 1. 用途与边界

`target` 粒度把非 host 目标整体收缩成一次调用。调用节点叫什么、是什么算子、带哪些属性，callee 一侧如何把请求解包成输入，这些是算子知识而不是切分知识。通信算子描述文件是这些知识**唯一的存放处**：上游（planner 环节）写它，本工具只读它，仓库内的 Python 代码不拼写其中任何一项。

导出模型旁边那份告诉运行时“喂哪些张量、取哪些张量”的 JSON 文件也一样：它叫什么名字、内容怎么排，由这里的 `io_file` 一节描述（§3.6）。

- 约定路径：`<SAVED_MODEL 目录>/callcontract/target.json`，与 `customop/` 并列。库调用方可显式传入文件路径或已加载的 `CommunicationOpSpec`，优先于约定路径。
- 一份模型对应一份描述，其中的调用算子用于该模型的全部调用；当前只支持一个 host 加一个非 host 目标。
- 描述只说“怎么写”，不含具体取值：属性值由本工具按计划里的调用边界逐个派生，所以描述与模型内容无关，换模型不必换描述。
- 描述文件的 schema 不描述 TensorFlow 算子 ABI，也不表示这些算子已注册；它只是本工具物化与复核调用节点所依据的约定。
- 唯一读者是 `communication/target/op_spec.py`，它是本定义的执行者；上游产出后可直接用它自检（§7）。

## 2. 结构总览

当前版本 `schema_version = 4`。下面是完整骨架，`<...>` 为占位符：

```json
{
  "schema_version": 4,
  "kind": "target_call",
  "call_op": {
    "op_type": "<call-op-type>",
    "node_name_prefix": "<generated-node-prefix/>",
    "attributes": {
      "<in-types-attr>":  {"proto": "list(type)",   "source": "input_dtypes"},
      "<out-types-attr>": {"proto": "list(type)",   "source": "output_dtypes"},
      "<name-list-attr>": {"proto": "list(string)", "source": "input_tensors",
                           "suffix": "<suffix>"},
      "<route-key-attr>": {"proto": "string",       "template": "{callee}<suffix>"},
      "<option-attr>":    {"proto": "int",          "source": "option"},
      "<literal-attr>":   {"proto": "string",       "const": "<value>"}
    }
  },
  "entry": {
    "nodes": [
      {"name": "<head>", "op": "Placeholder",
       "attributes": {"dtype": {"proto": "type", "const": "int64"},
                      "_output_shapes": {"proto": "list(shape)", "const": [null]}}},
      {"name": "<pack>", "op": "Pack", "device": "<device>", "inputs": ["<head>"],
       "attributes": {"N": {"proto": "int", "const": 1}, "T": {"proto": "type", "const": "int64"},
                      "_output_shapes": {"proto": "list(shape)", "const": [null]}}},
      {"name": "<fanout>", "op": "<merge-op-type>", "device": "<device>",
       "inputs": ["<pack>"], "outputs": {"per": "input"},
       "attributes": {"<name-list-attr>": {"proto": "list(string)", "source": "input_tensors",
                                          "suffix": "<suffix>"},
                      "<types-attr>": {"proto": "list(type)", "source": "input_dtypes"},
                      "<shapes-attr>": {"proto": "list(shape)", "source": "input_shapes"}}}
    ]
  },
  "io_file": {
    "filename": "<file-name>",
    "document": {
      "<tags-key>": {"$": "tags"},
      "<inputs-key>": {"$": "inputs"},
      "<outputs-key>": {"$": "outputs"}
    }
  }
}
```

示例里的属性组合与三节点入口链只是一种常见形状，不是要求；加载器只执行 §3–§5 的规则。`io_file.document` 的槽位和精排输出规则见 §3.6。

## 3. 字段定义

| 位置 | 字段 | 必填 | 含义 |
|---|---|---|---|
| 根 | `schema_version` | 是 | 整数，必须等于 `4`。 |
| 根 | `kind` | 是 | 固定 `"target_call"`。 |
| `call_op` | `op_type` | 是 | 非空字符串，写入调用节点的 `op`。 |
| `call_op` | `node_name_prefix` | 是 | 调用节点名 = `node_name_prefix + call.id`；它本身须是合法的 TensorFlow 节点名。 |
| `call_op` | `attributes` | 是 | 对象，可为空；键是调用节点的属性名，值是 §3.1 的属性描述。 |
| `entry` | `nodes` | 是 | 非空列表，callee 入口链，按声明顺序物化。 |
| `entry.nodes[]` | `name`、`op` | 是 | 节点名与算子名；节点名须是合法的 TensorFlow 节点名，链内不得重复。 |
| `entry.nodes[]` | `device`、`inputs`、`outputs`、`attributes` | 否 | 设备；对更早入口节点的引用（可带 `:port`）；扇出标记 `{"per": "input"}`；属性对象，写法与调用节点完全相同。 |
| `io_file` | `filename` | 是 | 导出模型旁边那个 JSON 文件的名字，§3.6。 |
| `io_file` | `document` | 是 | 该文件内容的模板，必须是对象，§3.6。 |

**属性在两处写法相同**：对象以属性名为键，每个值说明这个属性占哪种 TensorFlow 字段、值从哪里来。

### 3.1 属性描述

每个属性对象恰含 `proto`，再加上 `const`、`source`、`template` 三者之一，以及可选的 `suffix`。

| 字段 | 含义 |
|---|---|
| `proto` | 必填。该属性占用的 AttrValue 字段（§3.2）。带 `source` 时必须等于该来源的固定字段；带 `template` 时必须是 `string`。 |
| `const` | 字面量，按 `proto` 定型（§3.3）。 |
| `source` | 从本次调用的边界或运行时选项取值（§3.4）。 |
| `template` | 一个字符串，其中 `{caller}`、`{callee}` 被替换成本次调用的两个 target（§3.5）。 |
| `suffix` | 可选，只能配 `source = "input_tensors"`：追加在每个张量名之后的非空字符串（§3.5）。 |

### 3.2 `proto`

| `proto` | AttrValue 字段 | JSON 写法 |
|---|---|---|
| `type` | `type` | TensorFlow dtype 名，如 `"int64"` |
| `int` | `i` | 64 位整数 |
| `bool` | `b` | 布尔 |
| `string` | `s` | 字符串 |
| `list(type)` | `list.type` | dtype 名的数组 |
| `list(string)` | `list.s` | 字符串数组 |
| `list(shape)` | `list.shape` | shape 的数组；`null` 表示未知秩，维度 `null` 表示未知维度 |

`float`、`list(int)`、`tensor`、`func` 等其余 AttrValue 种类不支持（§7）。

### 3.3 `const`

属性有无由键是否存在决定，所以空值也是合法值：空字符串、空列表都可以写。

| `proto` | 合法性 |
|---|---|
| `type` | 非引用型的 TensorFlow dtype 名；`"<dtype>_ref"` 被拒。 |
| `int` | JSON 整数，范围 −2⁶³ … 2⁶³−1；`true`、`1.0`、`"1"` 都不算整数。 |
| `bool` | JSON 布尔；`0`、`1` 不算。 |
| `string` | 字符串。 |
| `list(type)`、`list(string)` | 数组，元素须为 dtype 名、字符串。 |
| `list(shape)` | 数组，元素为 `null` 或由非负整数与 `null` 组成的数组；`-1` 不合法，未知维度写 `null`。 |

### 3.4 `source`

| `source` | 固定 `proto` | 取值 | 可用于 |
|---|---|---|---|
| `input_dtypes` | `list(type)` | `call.inputs` 各张量的 dtype 名 | 两处 |
| `output_dtypes` | `list(type)` | `call.outputs` 各张量的 dtype 名 | 两处 |
| `input_tensors` | `list(string)` | `call.inputs` 各张量的规范化 `node:port` | 两处 |
| `input_shapes` | `list(shape)` | `call.inputs` 各张量的 shape | 两处 |
| `option` | `int` | 跑工具的人为该 callee 提供的一个整数（§6） | 仅调用节点 |

同一个来源可以供给多个属性。`option` 只出现在调用节点上，因为选项是按调用提供的。

### 3.5 `template` 与 `suffix`

这两个字段都是“原样替换”，没有转义写法：

- `template`：非空字符串，必须含 `{caller}` 或 `{callee}` 至少一个，固定值请写 `const`。除这两个占位符外不得出现任何大括号。本工具把 `{caller}` 换成 `call.caller`、`{callee}` 换成 `call.callee`，其余字符原样保留。
- `suffix`：非空字符串。本工具在每个 `node:port` 之后原样追加它，所以 `a:1` 变成 `a:1<suffix>`，不会与 `a` 的端口混淆。

### 3.6 `io_file`：导出模型旁的 JSON 文件

导出的每个模型（caller 与 callee 各一份）旁边会写一个 JSON 文件，告诉运行时要喂哪些张量、要取哪些张量。它的文件名和内容都由这一节决定。

- `filename`：一个普通文件名，只含字母、数字、`.`、`_`、`-`，以字母或数字开头，不能有路径分隔符；也不能是 `saved_model.pb`、`device-binding.json`、`variables`、`assets`、`assets.extra`，这些名字留给导出目录里模型自己的文件，重名时写出被拒绝。
- `document`：一个 JSON 对象，是文件内容的**模板**。模板里除了下表的“槽位”以外全部原样导出，所以常量、层级、键名都由上游自己定。

| 槽位 | 导出为 |
|---|---|
| `{"$": "tags"}` | 模型的 tags，字符串数组 |
| `{"$": "inputs"}` | 要喂的张量名数组，如 `["input:0"]` |
| `{"$": "outputs"}` | 要取的张量名数组 |
| `{"$": "inputs", "each": <模板>}` | 对每个输入张量各渲染一次 `<模板>`，组成的数组 |
| `{"$": "outputs", "each": <模板>}` | 对每个输出张量各渲染一次 `<模板>`，组成的数组 |
| `{"$": "tensor"}` | 当前张量名；只能出现在 `each` 的模板里 |

规则：

- 模板里至少要有一个 `inputs` 槽位和一个 `outputs` 槽位，否则这个文件没有说明喂什么、取什么；`tags` 可选。
- `each` 的模板必须用到 `{"$": "tensor"}`，且除它之外不能再放别的槽位。
- 槽位对象里不能有别的键；`$` 是保留键，模板不能把它当作普通字段名。
- caller 侧：`inputs` 是模型的公开输入张量；`outputs` 是公开输出，其中由 callee 计算的已换成调用节点的输出端口。
- callee 侧：`inputs` 是入口链头的 `:0`（调用没有数据输入时为空）；`outputs` 是该调用的全部输出张量。
- 导出的文件是规范 JSON：键排序、两个空格缩进、末尾换行。

当文件名为 `tensor_stream.conf` 时，ANNC 按映射前的公开输出张量识别精排用途，在 caller 的 `tensor_stream[].outputs[]` 中补充以下字段。`name` 始终使用实际导出张量名，包括远程调用的返回端口。

| 原始张量 | 补充字段 |
|---|---|
| `model_2/main_2/finerank_out:0` | `"rank_stage": 4` |
| `model_2/main_2/finerank_cache_out:0` | `"rank_stage": 4`、`"write_cache": true` |

仅含 `name` 的输出对象即可使用此规则。其他输出、callee 和其他文件名仍按模板渲染。独立校验会复核字段，manifest 的哈希覆盖最终文件。只接受 `name` 字段的下游读取器需要兼容这些扩展字段。

两种写法导出不同的文件。第一种把每个张量包成对象、外面再套一层列表：

```json
{"filename": "<file-name>",
 "document": {"<tags-key>": {"$": "tags"},
              "<streams-key>": [{"<inputs-key>": {"$": "inputs", "each": {"name": {"$": "tensor"}}},
                                 "<outputs-key>": {"$": "outputs", "each": {"name": {"$": "tensor"}}}}]}}
```

导出为 `{"<tags-key>": ["serve"], "<streams-key>": [{"<inputs-key>": [{"name": "input:0"}], "<outputs-key>": [{"name": "cpu/only:0"}, {"name": "<call_node>:1"}]}]}`。第二种直接列名字，并带一个常量：

```json
{"filename": "io.json",
 "document": {"format": 1, "model_tags": {"$": "tags"},
              "feed": {"$": "inputs"}, "fetch": {"$": "outputs"}}}
```

导出为 `{"format": 1, "model_tags": ["serve"], "feed": ["input:0"], "fetch": ["cpu/only:0", "<call_node>:1"]}`。

## 4. 取值规则（本工具如何使用描述）

属性取值、I/O 文件、调用节点与入口链的物化以及物化后的联合复核均已实现；命令行加 `--granularity target` 即走完这条链路，见 [target.md](target.md)。

- **属性值**：`const` 原样取用；`source`、`template` 按 §3.4、§3.5 派生；`option` 取自调用方提供的 `options`（§6）。缺失或越界的选项是契约错误，没有默认值。
- **I/O 文件**：每个导出模型按 `io_file` 的模板渲染一份（§3.6），以 `io_file.filename` 为名写在该侧模型旁边，manifest 记下它的文件名与内容哈希。喂给模板的张量按上面 caller、callee 两侧的约定。
- **调用节点**：每个 call 在 caller 侧对应一个节点，名字 = `node_name_prefix + call.id`，`op` = `op_type`，输入是计划的有序输入张量，后接排序去重的控制源。
- **入口链**：仅当调用有数据输入时插入，按 `nodes` 的声明顺序逐个物化；恰有一个无输入的链头，它的 `:0` 是 callee 的流输入；恰有一个 `outputs.per = "input"` 的扇出节点，其第 i 个输出端口对应 `call.inputs[i]`。

## 5. 加载规则

加载是严格的：不满足任一条即抛 `CommunicationContractError`，消息带 JSON 路径（如 `call_op.attributes.<name>.template`）。

1. 每个对象恰好包含 §3 声明的键：缺键、多键都拒绝，没有可以自由添加的字段。
2. 文件须是标准 JSON：UTF-8、无 BOM；同一对象内不得重复键；不得出现 `NaN`、`Infinity`、`-Infinity`；嵌套深度不得超过解释器的递归上限。
3. `schema_version` 必须是整数且等于 `4`；`kind` 必须是 `"target_call"`。
4. 名字合法：`node_name_prefix` 与入口链每个节点的 `name` 必须符合 TensorFlow 的节点名规则 `^[A-Za-z0-9.][A-Za-z0-9_.\\/>-]*$`（首字符不能是 `_` 或 `-`）。生成出的调用节点名按同一规则复核。
5. 每个属性恰含 `const`、`source`、`template` 三者之一；`suffix` 只属于 `source = "input_tensors"`；`option` 只能用于调用节点。
6. 入口链：`inputs` 只能引用更早的入口节点，可带非负整数端口；链头与扇出节点各恰一个，扇出节点必须读取另一个入口节点。
7. `io_file`：`filename` 须是普通文件名；`document` 须是对象，其槽位只能出现在 §3.6 允许的位置，且必须描述 `inputs` 与 `outputs`。

文件缺失时，`CommunicationOpSpec.discover()` 返回 `None`，`require()` 报错并给出期望路径；两者都不会退回任何内置名字。

## 6. 运行时需要提供的整数

`source` 为 `option` 的属性没有默认值。跑工具的人通过 `options` 为每个 call 提供恰好是描述所声明的那些整数，形如 `{"<callee>": {"<option-attr>": <int>}}`。缺失、超出 64 位、多出的属性名或 target 都拒绝，不会回退到任何猜测值。只掌握“每个 target 一个整数”的调用方由 `option_values_from()` 按描述换算；命令行用 `--call-option <target>=<整数>` 提供，每个非 host 目标至多给一次。

## 7. 版本与扩展

- `schema_version` 必须与本工具支持的版本**完全相等**，不做向前兼容：字段的增删或语义变化都升版本，两端同步发布。只收紧校验、合法文档的集合不变时，不升版本。
- 新增 `source`、`proto` 或 I/O 文件的槽位属于升版本的变化，步骤固定：在 `op_spec.py` 登记 → 补 `tests/test_op_spec.py` 的结构用例 → 更新本页与合成夹具。
- 当前限制：一份描述只有一个调用算子；`float`、`list(int)` 等 AttrValue 种类、入口链节点的控制输入、输出张量名与输出 shape 的派生来源均未支持；I/O 文件模板只能读取 tags、输入与输出张量名。
- 对齐方法：参照 `tests/fixtures/callcontract/synthetic-target.json` 核对理解，再用 `CommunicationOpSpec.load()` 或 `from_payload()` 自检产出。测试与夹具的说明见 [target 粒度调用导出](target.md) §6。
