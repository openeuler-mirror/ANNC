---
title: spec 模块
type: module
status: active
owner: "@li-yancheng"
created: 2026-11-30
updated: 2026-12-11
tags: [module, spec, configuration]
related:
  - README.md
  - reader.md
  - communication/runtime.md
  - ../guides/getting-started.md
---

# spec 模块

## 1. 职责与边界

`spec/` 定义 PartitionSpec v6 契约：模型身份、目标归属、机器及设备放置、host、共享初始化覆盖与零签名模型的显式接口；并读取 TensorFlow 未注册的自定义算子契约。它负责严格解析、规范化、不可变构造与哈希；节点归属语义由 partition 执行，物理拓扑由共享 Hardware 承载，部署地址由运行时配置承担。

- 输入：PartitionSpec JSON 文件或已解码 payload；自定义算子契约（`customop/*.json`）单独加载。
- 输出：不可变 `PartitionSpec`、规范化 JSON 字节与 `spec_sha256`。
- 边界：本模块校验字段形状与跨字段一致性；图级引用、目标覆盖与切分合法性由 partition 与 validate 判定。

## 2. 目录与关键文件

| 文件 | 角色 |
|---|---|
| `spec/partition.py` | `PartitionSpec`、`TargetSpec`、`DeviceGroupSpec`、`PartitionUnitSpec`、`SCHEMA_VERSION`、目标 id 规则、`spec_sha256()`。 |
| `spec/loader.py` | `load_partition_spec()`、`spec_from_payload()`；未知字段、版本、tags、单元与 collection 校验。 |
| `spec/interface.py` | `ExplicitInterfaceSpec`、`ExplicitTensorSpec` 与 dtype/shape/张量引用规范化。 |
| `spec/custom_ops.py` | `CustomOpCatalog`：自定义算子契约的严格解析、查找与审计记录。 |
| `spec/__init__.py` | 导出公共类型与加载函数。 |

## 3. 公共接口

### 3.1 顶层结构

```json
{
  "schema_version": 6,
  "model": {
    "graph_sha256": "<saved_model.pb 的 SHA256>",
    "tags": ["serve"]
  },
  "partition": {
    "targets": [
      {"id": "entry", "machine_id": "machine-a", "devices": [
        {"device_id": "cpu-a", "units": [{"kind": "node", "id": "input"}]}]},
      {"id": "worker", "machine_id": "machine-b", "devices": [
        {"device_id": "gpu-b", "units": [{"kind": "scope", "id": "dense"}]}]}
    ],
    "host": "entry"
  }
}
```

| 字段 | 必填 | 类型 | 说明 |
|---|---|---|---|
| `schema_version` | 是 | 整数 | 固定为 `6`。 |
| `model` | 是 | 对象 | 模型身份、MetaGraph 选择与显式接口。 |
| `partition` | 是 | 对象 | 目标与 host。 |
| `infrastructure` | 否 | 对象 | 共享初始化 collection 覆盖项。 |
| `origin` | 否 | 对象 | 出处与备注，不参与归属解析。 |

所有层级按照当前字段集合解析，并检查未知字段。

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

输入生产节点必须是 `Placeholder` 或 `PlaceholderWithDefault`；输出 dtype 必须可由节点属性、已注册的 OpDef 或独立 customop 契约确定并与声明一致；已知 rank 或维度与声明冲突时报错。输出张量来自原服务契约，工具不从终态节点或命名推断。

### 3.4 `partition.targets`

至少声明一个 target；每台参与机器对应一个 target，单机多设备也只产生一个 target。

| 字段 | 规则 |
|---|---|
| `id` | 必填，匹配 `^[a-z][a-z0-9_-]{0,31}$`；`shared`、`remote`、`model` 保留。 |
| `machine_id` | 必填，引用公共 Hardware 的机器 ID。 |
| `devices` | 必填非空数组；每项包含 `device_id` 和 `units`。 |

每个设备组的 `units` 使用 `{"kind":"node","id":"..."}` 或 `{"kind":"scope","id":"..."}`。组内选中节点取并集，控制流区域按原子单元扩展；不同组或 targets 的归属不能重叠。每个计算节点必须唯一归属一个 `(target, device_id)`，每个 target 的有效计算节点集合非空。

`machine_id` 对应 Hardware 设备的 `physical_node_id`，设备必须存在且属于所声明机器。同一 target 内 device ID 唯一。`GraphPartitioner(hardware=hardware)` 的 resolver 根据当前 spec、原图与 Hardware 解析机器和设备引用，展开节点与 scope 单元，扣除共享基础设施，并检查计算节点的完整覆盖、归属不重叠和控制流区域的原子性。独立 placement validator 重建 target→machine、node→target、node→device 三层关系，与候选记录逐项核对；colocation 组通常须位于同一 target 和同一设备，否则报告 `colocation_cut`。共享变量的只读查表满足[校验条件](validate.md#lookup-replicas)时按目标副本检查。

CLI 使用 `-c partition-spec.json --hardware hardware.json` 重放。当前通信流程接受两个目标：一个 host caller 与一个非 host callee；其他目标数量可解析并独立校验，通信阶段明确报错。产物导出依赖通信连接后的计划，见 [output](output.md)。

### 3.5 `partition.host`

`host` 为入口 target 的 ID，缺省为 `cpu`，须在 `targets` 中声明，并位于 Hardware 入口设备所在机器。通信 caller 承载公开签名及 `AnncRemoteCall`。

### 3.6 `infrastructure` 与 `origin`

- `infrastructure.init_collections`：覆盖默认初始化 collection 名单；缺省值来自 `common/infrastructure.json`（`legacy_init_op`、`saved_model_main_op`、`serving_init_op`、`table_initializer`）。
- `origin`：自由格式对象，原样写入规范化配置，供审计追溯。

### 3.7 加载与哈希

- `load_partition_spec(path)` 读取文件并调用 `spec_from_payload()`；文件缺失、读取失败与 JSON 解析失败均抛 `PartitionSpecError`。
- 构造后的 `PartitionSpec` 为 frozen dataclass，`serialize()` 输出确定性字节，`spec_sha256()` 绑定该字节。
- `schema_version` 固定为 `6`，加载器直接按当前字段集合解析。

### 3.8 版本支持

当前仅支持 PartitionSpec v6；加载器不提供版本迁移 API。配置须按本页现行字段填写。

### 3.9 自定义算子契约 `customop/*.json`

TensorFlow 未注册的算子在图里没有可观测的输出 dtype。模型提供方按[契约模板](../../config/customop/customop-spec.json)为每个算子写一份契约，一个算子一个文件，放在模型同目录的 `customop/` 下。切分管线只读取其中的 `io`：固定类型的算子用 `output_dtypes` 按端口列出 dtype，类型因节点而异的算子用 `output_types_attr` 指向节点上存放类型的属性，做法与 OpDef 的 `type_attr` 相同。放置、依赖、成本、执行与证据各块原样保留，尚无消费者。方案取舍见 [架构设计](../architecture.md) §10。

```json
{
  "schema_version": 1,
  "spec_kind": "custom_op",
  "op_type": "ToyDecodeSparse",
  "io": {"output_types_attr": null, "output_dtypes": ["float32", "int32"]}
}
```

| 字段 | 必填 | 规则 |
|---|---|---|
| `schema_version` | 是 | 固定为 `1`。 |
| `spec_kind` | 是 | 固定为 `custom_op`。 |
| `op_type` | 是 | 与图中 `NodeDef.op` 完全一致的算子名。 |
| `io` | 是 | JSON 对象；其中只有下列两项参与读取。 |
| `io.output_dtypes` | 二选一 | 按输出端口顺序排列的 dtype 名称列表，规范化为标准写法（如 `float` → `float32`）。 |
| `io.output_types_attr` | 二选一 | 节点上存放输出类型的属性名，逐节点读取：单个类型对应唯一的输出，类型列表按端口一一对应。 |

其余键（`category`、`role`、`value_source`、`placement`、`dependencies`、`cost`、`execution`、`evidence`，以及 `io` 里未被读取的键）原样保留，不校验、不参与切分；模板增加字段时加载器无需改动。

生效规则：

- 来源：`--custom-ops PATH` 优先，`PATH` 可以是一个契约文件或一个目录；未给出时读取模型同目录的 `customop/*.json`；都没有时所有行为与此前一致。
- 图优先：契约只对类别为 `custom` 的算子生效，且只在节点不带 `OutputTypes`（类型列表或单个类型）时提供输出 dtype；两者矛盾时抛 `PartitionSpecError`。
- 逐节点：`output_types_attr` 的属性名由契约给出，程序不枚举属性名。节点不带该属性或属性不存类型时抛 `PartitionSpecError`。
- 证据：有契约的算子，只有数据边且端口在契约声明的输出范围内才可以跨目标边界，并且类型须与消费端 OpDef 对该输入要求的类型一致；满足时 `validation-report.json` 记录 info 条目 `custom_op_described`，类型不一致时报 `boundary_dtype_conflict`。dtype 仍须在通信支持的范围内。
- 审计：`output-manifest.json` 的 `custom_ops` 键记录契约来源路径、所读取内容的 SHA256 与算子名单。
- 非法 dtype、`output_dtypes` 与 `output_types_attr` 并存或都缺省、同一算子出现多份、空目录与无法读取的文件都抛 `PartitionSpecError`，消息以出错的文件名开头。

## 4. 不变量与跨模块约束

- 目标 id 必须同时满足正则与保留值限制，保证其可直接作为输出目录名。
- `host` 与 `targets` 的跨字段一致性在构造时校验，覆盖直接构造与文件加载两条入口。
- `model.interface` 与 SignatureDef 互斥；接口声明与图观测必须一致。
- 规范化 JSON 的键排序、缩进与数组顺序由 `stable_json_bytes` 统一，参与 `partition_spec_sha256` 与产物审计。
- schema 版本升级必须同步 loader、viewer 支持的 schema、通信计划中的 `partition_spec_sha256` 与本文件；须同时核验 target→machine、node→target、node→device 三层关系。
- 自定义算子契约是补充证据，不是事实源：节点自带 `OutputTypes` 时以节点为准，契约不改写输入模型，也不为 TensorFlow 已注册的算子补充 dtype；`output_types_attr` 的类型取自节点自身，契约只指明属性名。

## 5. 修改与扩展指引

- 新增字段：在 loader 的允许键集合、dataclass、`to_json_dict()` 三处同步，补未知字段与往返测试。
- 新增单元类型：扩展 `_validate_unit()`、resolver 展开逻辑与归属冲突测试；当前只支持 `node` 与 `scope`。
- 调整接口规则：同步 [reader.md](reader.md) 的绑定语义与 [communication/README.md](communication/README.md) 的复核项。
- 调整默认 collection：修改 `common/infrastructure.json`，更新本节缺省值说明与 `tests/test_spec.py`。
- 扩展自定义算子契约读取的字段：同步 `spec/custom_ops.py` 的 `CustomOpSpec.from_payload()`、`to_json_dict()` 与 `reader/graph.py` 的 `_contract_dtypes()`，补用例并更新 §3.9。

## 6. 测试与验证

| 测试文件 | 覆盖内容 |
|---|---|
| `tests/test_spec.py` | schema v6 设备组、machine/device 往返、未知字段、目标 id、host、collection 和稳定往返。 |
| `tests/test_hardware.py` | Hardware v1 结构、拓扑查询与稳定往返。 |
| `tests/test_interface.py` | 显式接口规范化、继承字段与冲突分支。 |
| `tests/test_scope_cli.py` | 自动规划配置的重放与哈希一致性。 |
| `tests/test_custom_ops.py` | 自定义算子契约的解析、结构错误、`output_types_attr` 逐节点读取、单文件与目录加载与查找顺序。 |

```bash
python -m unittest tests.test_spec tests.test_hardware tests.test_interface tests.test_scope_cli tests.test_custom_ops -v
```

## 7. 关联项

- Hardware 配置示例：[hardware-spec.json](../../config/hardware/hardware-spec.json)。
- 自定义算子契约模板：[customop-spec.json](../../config/customop/customop-spec.json)；契约单独读取，不属于 PartitionSpec，字段与生效规则见 §3.9。
- 归属语义与候选结构：[partition/README.md](partition/README.md)。
- 部署配置（endpoint、超时、凭证）：[communication/runtime.md](communication/runtime.md)。
- 常见配置错误：[troubleshooting](../guides/troubleshooting.md)。
- 上手步骤：[getting-started](../guides/getting-started.md)。
