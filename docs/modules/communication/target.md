---
title: target 粒度调用导出
type: module
status: active
owner: "@li-yancheng"
created: 2026-12-15
updated: 2026-12-15
tags: [module, communication, target, operator-description]
related:
  - README.md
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

本页随实现分步落地。当前已实现描述文件的词表（§3）；描述模型、加载、I/O 文件渲染、图重写与复核随后续变更补齐，届时同步本页。

## 2. 目录与关键文件

| 文件 | 角色 |
|---|---|
| `target/op_spec.py` | 通信算子描述的唯一读者。当前提供描述文件的词表：AttrValue 编解码、节点名规则、模板占位符与严格 JSON 解码。 |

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

- 空列表也写入 `list` 字段，属性在序列化后保持存在；有无由键是否存在决定，不由内容决定。
- 读回时字段与声明不符即抛 `CommunicationContractError`，消息以 `label` 指明是哪个属性；属性没有任何值时报告 `None`。
- `float`、`list(int)`、`tensor`、`func` 等其余 AttrValue 种类不支持，写入时抛 `CommunicationContractError`。

### 3.2 名字与模板

- `is_node_name(value)`：按 TensorFlow 自身的节点名规则 `^[A-Za-z0-9.][A-Za-z0-9_.\\/>-]*$` 判定，首字符不能是 `_` 或 `-`。
- `call_node_name(prefix, call_id)`：调用节点名 = `node_name_prefix + call.id`，中间不加分隔符。
- `render_template(template, caller=..., callee=...)`：把 `{caller}`、`{callee}` 原样替换为本次调用的两个 target，没有转义写法，其余字符不特殊。
- `append_suffix(tensor, suffix)`：在完整的 `node:port` 之后原样追加后缀，`a:1` 因此与 `a` 的端口保持区分。

### 3.3 严格 JSON

`decode_standard_json(raw, label)` 解码 UTF-8 JSON 字节，拒绝同一对象内重复的键，拒绝 `NaN`、`Infinity` 与 `-Infinity`；任何不合法之处都抛 `CommunicationContractError`，消息以 `label` 开头。

## 4. 不变量与跨模块约束

- 描述文件是算子名、属性名、节点名与设备信息的唯一来源；本包的 Python 代码不拼写其中任何一项。
- 写入与读回保持同形：列表读回为元组，未知的秩与维度读回为 `None`，不补造维度。
- 节点名规则与 dtype 名称都取自 TensorFlow，本包不另存一份。
- 测试与示例只使用合成的算子、属性与节点名。

## 5. 修改与扩展指引

- 新增一种 `proto`：同步 `PROTOS`、`_PROTO_FIELDS`、`set_attr` 与 `read_attr`，并在 `tests/test_op_spec.py` 的往返用例里加上它。
- 节点名规则随 TensorFlow 版本变化时，更新 `NODE_NAME_PATTERN` 与它的正反例。

## 6. 测试与验证

| 测试文件 | 覆盖内容 |
|---|---|
| `tests/test_op_spec.py` | 七种 `proto` 的往返、空列表、字段不符与缺值、节点名正反例、调用节点命名、模板占位符、后缀、严格 JSON 的接受与拒绝。 |

```bash
python -m unittest tests.test_op_spec -v
```

## 7. 关联项

- 所在模块与区域粒度的默认通信：[communication 模块](README.md)。
- 落盘：[output 模块](../output.md)。
- 切分结果的独立校验：[validate 模块](../validate.md)。
