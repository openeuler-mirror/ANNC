---
title: spec 模块
type: module
status: active
owner: "@li-yancheng"
created: 2026-11-30
updated: 2026-11-30
tags: [module, spec, configuration]
related:
  - README.md
  - reader.md
  - communication/runtime.md
  - ../guides/getting-started.md
---

# spec 模块

## 1. 职责与边界

`spec/` 定义 PartitionSpec v5 契约：模型身份、目标归属、host、未分配策略、共享初始化覆盖与零签名模型的显式接口。它负责严格解析、规范化、不可变构造与哈希；节点归属语义由 partition 执行，部署地址由运行时配置承担。

- 输入：PartitionSpec JSON 文件或已解码 payload。
- 输出：不可变 `PartitionSpec`、规范化 JSON 字节与 `spec_sha256`。
- 边界：本模块校验字段形状与跨字段一致性；图级引用、目标覆盖与切分合法性由 partition 与 validate 判定。

## 2. 目录与关键文件

| 文件 | 角色 |
|---|---|
| `spec/partition.py` | `PartitionSpec`、`TargetSpec`、`PartitionUnitSpec`、`SCHEMA_VERSION`、目标 id 规则、`spec_sha256()`。 |
| `spec/loader.py` | `load_partition_spec()`、`spec_from_payload()`；未知字段、版本、tags、单元与 collection 校验。 |
| `spec/interface.py` | `ExplicitInterfaceSpec`、`ExplicitTensorSpec` 与 dtype/shape/张量引用规范化。 |
| `spec/__init__.py` | 导出公共类型与加载函数。 |

## 3. 公共接口

### 3.1 顶层结构

```json
{
  "schema_version": 5,
  "model": {
    "graph_sha256": "<saved_model.pb 的 SHA256>",
    "tags": ["serve"]
  },
  "partition": {
    "targets": [
      {"id": "cpu", "units": [{"kind": "scope", "id": "input_layer"}]},
      {"id": "gpu", "units": [{"kind": "scope", "id": "mlp_bot_layer"}]}
    ],
    "host": "cpu",
    "unassigned": "cpu"
  }
}
```

| 字段 | 必填 | 类型 | 说明 |
|---|---|---|---|
| `schema_version` | 是 | 整数 | 固定为 `5`。 |
| `model` | 是 | 对象 | 模型身份、MetaGraph 选择与显式接口。 |
| `partition` | 是 | 对象 | 目标、host 与未分配策略。 |
| `infrastructure` | 否 | 对象 | 共享初始化 collection 覆盖项。 |
| `origin` | 否 | 对象 | 出处与备注，不参与归属解析。 |

所有层级拒绝未知字段，已移除的 `partition.remote` 会以未知字段报错。

### 3.2 `model`

- `graph_sha256`：输入 `saved_model.pb` 文件字节的 64 位小写 SHA256，用于绑定唯一模型。
- `tags`：可选字符串数组，非空且不重复；提供时与选中 MetaGraph 的 tags 按集合精确比较，顺序无关。多 MetaGraph 输入必须显式提供。
- `interface`：可选对象，仅在选中 MetaGraph 的 `signature_def` 为空时合法；已有签名时禁止覆盖。

### 3.3 零签名显式接口

```json
{
  "model": {
    "graph_sha256": "<SHA256>",
    "tags": ["serve"],
    "interface": {
      "inputs": [
        {"name": "model_input", "tensor": "model_input:0", "dtype": "string", "shape": null}
      ],
      "outputs": [
        {"name": "score", "tensor": "score:0", "dtype": "float32", "shape": null}
      ]
    }
  }
}
```

| 字段 | 规则 |
|---|---|
| `inputs` / `outputs` | 非空数组；按 `name` 排序后进入规范字节；同方向名称唯一。 |
| `name` | 非空逻辑键；输入与输出可使用同名键。 |
| `tensor` | `node` 或 `node:port`，省略端口规范化为 `:0`；控制引用与非法端口拒绝。 |
| `dtype` | TensorFlow dtype 名称；`resource`、`variant` 与 ref dtype 拒绝。 |
| `shape` | 必填；`null` 为 unknown rank，数组为已知 rank，`null` 维为未知维，`[]` 为标量。 |

输入生产节点必须是 `Placeholder` 或 `PlaceholderWithDefault`；输出 dtype 必须可从图属性观测并与声明一致；已知 rank 或维度与声明冲突时报错。输出张量来自原服务契约，工具不从终态节点或命名推断。

### 3.4 `partition.targets`

至少声明一个目标，实际切分要求至少两个非空目标。每项包含：

- `id`：匹配 `^[a-z][a-z0-9_-]{0,31}$`，保留值 `shared`、`remote`、`model` 不可用。
- `units`：可为空数组，元素只支持 `{"kind": "node", "id": "..."}` 与 `{"kind": "scope", "id": "..."}`。

归属展开规则：

1. `node` 优先于 `scope`；
2. 深 scope 优先于浅 scope；
3. 同一特异性被多个目标声明时直接报错；
4. 控制流区域由解析器扩展为原子单元；colocation 组需在配置中显式归入同一目标，跨目标组由独立校验器以 `colocation_cut` 拒绝；
5. 变量、初始化与 save/restore 闭包属于共享基础设施，不计入计算归属。

当前通信接受两个目标：一个 host caller 与一个非 host callee。三目标及更多目标的解析与独立校验能力保留，通信阶段明确报错。

### 3.5 `partition.host` 与 `partition.unassigned`

- `host`：host 目标 id，缺省为 `cpu`，必须出现在 `targets` 中。caller 保留公开签名并承载 `AnncRemoteCall`。
- `unassigned`：未覆盖计算节点的去向，取已声明目标 id 或 `reject`（缺省）。存在未覆盖节点且值为 `reject` 时终止。

### 3.6 `infrastructure` 与 `origin`

- `infrastructure.init_collections`：覆盖默认初始化 collection 名单；缺省值来自 `common/infrastructure.json`（`legacy_init_op`、`saved_model_main_op`、`serving_init_op`、`table_initializer`）。
- `origin`：自由格式对象，原样写入规范化配置，供审计追溯。

### 3.7 加载与哈希

- `load_partition_spec(path)` 读取文件并调用 `spec_from_payload()`；文件缺失、读取失败与 JSON 解析失败均抛 `PartitionSpecError`。
- 构造后的 `PartitionSpec` 为 frozen dataclass，`serialize()` 输出确定性字节，`spec_sha256()` 绑定该字节。
- 版本提示：v1–v4 payload 报错时给出升级到 v5 的迁移说明。

### 3.8 版本迁移

- v4 与 v3 → v5：把 `schema_version` 改为 `5`，`model`、`partition`、`infrastructure`、`origin` 保持不变。
- v2 → v5：把 `partition.cpu.units` 与 `partition.gpu.units` 改写为 `partition.targets` 数组；补充 `partition.host`；把 `unassigned` 改为目标 id 或 `reject`；删除 `partition.remote`。
- 零签名模型在迁移后补充 `model.interface`；已有签名模型保持签名路径。

## 4. 不变量与跨模块约束

- 目标 id 必须同时满足正则与保留值限制，保证其可直接作为输出目录名。
- `host`、`unassigned` 与 `targets` 的跨字段一致性在构造时校验，覆盖直接构造与文件加载两条入口。
- `model.interface` 与 SignatureDef 互斥；接口声明与图观测必须一致。
- 规范化 JSON 的键排序、缩进与数组顺序由 `stable_json_bytes` 统一，参与 `partition_spec_sha256` 与产物审计。
- schema 版本升级必须同步 loader、viewer 兼容范围、通信计划中的 `partition_spec_sha256` 与本文件。

## 5. 修改与扩展指引

- 新增字段：在 loader 的允许键集合、dataclass、`to_json_dict()` 三处同步，补未知字段与往返测试。
- 新增单元类型：扩展 `_validate_unit()`、resolver 展开逻辑与归属冲突测试；当前只支持 `node` 与 `scope`。
- 调整接口规则：同步 [reader.md](reader.md) 的绑定语义与 [communication/README.md](communication/README.md) 的复核项。
- 调整默认 collection：修改 `common/infrastructure.json`，更新本节缺省值说明与 `tests/test_spec.py`。

## 6. 测试与验证

| 测试文件 | 覆盖内容 |
|---|---|
| `tests/test_spec.py` | 全部字段分支、未知字段、版本迁移提示、目标 id、host、unassigned、collection、稳定往返。 |
| `tests/test_interface.py` | 显式接口规范化、继承字段与冲突分支。 |
| `tests/test_scope_cli.py` | 自动规划配置的重放与哈希一致性。 |

```bash
python -m unittest tests.test_spec tests.test_interface tests.test_scope_cli -v
```

## 7. 关联项

- 配置示例：`config/partition/dlrm-mlp-gpu.json`、`config/partition/dlrm-three-target.json`。
- 归属语义与候选结构：[partition/README.md](partition/README.md)。
- 部署配置（endpoint、超时、凭证）：[communication/runtime.md](communication/runtime.md)。
- 版本迁移与常见配置错误：[troubleshooting](../guides/troubleshooting.md)。
- 显式接口设计依据：[ADR 契约与绑定](../design/2026-11-27-explicit-model-interface.md)。
- 上手步骤：[getting-started](../guides/getting-started.md)。
