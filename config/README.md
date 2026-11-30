# PartitionSpec 配置说明（schema v5）

本目录配置直接传给 `annc-partition --config`。切分配置描述模型身份、目标归属、共享基础设施和零签名模型的显式公开接口；有签名模型继续从 SavedModel SignatureDef 自动解析接口，部署地址在运行时单独配置。

## DLRM 两目标示例

`dlrm-mlp-gpu.json` 将输入处理和 Embedding 留在 CPU，将底部 MLP、特征拼接、顶部 MLP 和输出层分配给 GPU callee：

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
      {"id": "gpu", "units": [
        {"kind": "scope", "id": "mlp_bot_layer"},
        {"kind": "scope", "id": "concat"},
        {"kind": "scope", "id": "mlp_top_layer"},
        {"kind": "scope", "id": "logits"}
      ]}
    ],
    "host": "cpu",
    "unassigned": "cpu"
  }
}
```

执行时无需通信或接口文件：

```bash
annc-partition /path/to/dlrm/saved_model.pb \
  --config config/partition/dlrm-mlp-gpu.json \
  --output out-connected
```

`dlrm-three-target.json` 保留 CPU/GPU/NPU 三目标声明，供后续多 callee 扩展使用。当前通信阶段只支持两个目标，因此该配置会明确失败，不生成 Placeholder-only 模型。

## 顶层字段

| 字段 | 必填 | 类型 | 说明 |
|---|---|---|---|
| `schema_version` | 是 | 整数 | 固定为 `5`。 |
| `model` | 是 | 对象 | 模型身份与 MetaGraph 选择。 |
| `partition` | 是 | 对象 | 目标、host 和未分配策略。 |
| `infrastructure` | 否 | 对象 | 共享初始化 collection 覆盖项。 |
| `origin` | 否 | 对象 | 自由格式的出处与备注，不参与归属解析。 |

未知字段在任何层级都直接报错，包括已移除的 `partition.remote`。不支持 legacy 远程调用桩、外置 callee 或人工远程绑定。

## `model`

- `graph_sha256`：必填，输入 `saved_model.pb` 文件字节的 64 位小写 SHA256，用于绑定唯一模型。
- `tags`：可选字符串数组，不能为空或重复；提供时与所选 MetaGraph tags 精确比较，顺序无关。多 MetaGraph 输入必须显式提供。
- `interface`：可选对象，只在选中 MetaGraph 的 `signature_def` 为空时合法；声明公开输入输出，已有签名时禁止覆盖。

## 零签名显式接口

当模型没有 SignatureDef 时，用 `model.interface` 声明公开接口：

```json
{
  "schema_version": 5,
  "model": {
    "graph_sha256": "<saved_model.pb 的 SHA256>",
    "tags": ["serve"],
    "interface": {
      "inputs": [
        {
          "name": "model_input",
          "tensor": "model_input:0",
          "dtype": "string",
          "shape": null
        }
      ],
      "outputs": [
        {
          "name": "score",
          "tensor": "<原服务确认的输出节点>:0",
          "dtype": "float32",
          "shape": null
        }
      ]
    }
  },
  "partition": {
    "targets": [
      {"id": "cpu", "units": [{"kind": "scope", "id": "serve_prep"}]},
      {"id": "gpu", "units": [{"kind": "scope", "id": "model"}]}
    ],
    "host": "cpu",
    "unassigned": "reject"
  }
}
```

字段规则：

| 字段 | 规则 |
|---|---|
| `inputs` / `outputs` | 非空数组，按 `name` 排序后进入规范字节；同一方向内名称唯一。 |
| `name` | 非空逻辑键；输入与输出可使用同名键。 |
| `tensor` | `node` 或 `node:port`，省略端口规范化为 `:0`；禁止控制引用 `^node` 和非法端口。 |
| `dtype` | TensorFlow dtype 名称，如 `string`、`float32`；拒绝 `resource`、`variant` 和 ref dtype。 |
| `shape` | 必填；`null` 表示 unknown rank，数组表示已知 rank，`null` 维表示未知维，`[]` 表示标量。 |

输入生产节点必须是 `Placeholder` 或 `PlaceholderWithDefault`；输出 dtype 必须可从图属性观测且与声明一致；声明 shape 不得与图中已知 rank/维冲突。输出张量必须来自原服务契约，工具不会从终态节点或命名推断。

## `partition.targets`

至少声明一个目标；实际切分至少需要两个非空目标。每项只接受：

- `id`：目标名称，匹配 `^[a-z][a-z0-9_-]{0,31}$`，且不能是 `shared`、`remote` 或 `model`。
- `units`：可为空数组，元素只支持 `{"kind": "node", "id": "..."}` 和 `{"kind": "scope", "id": "..."}`。

归属展开规则：

1. `node` 优先于 `scope`；
2. 深 scope 优先于浅 scope；
3. 同特异性被多个目标声明时直接报错；
4. 控制流区域与 colocation 组保持原子性；
5. 变量、初始化与 save/restore 闭包属于共享基础设施，不计入计算节点归属。

当前通信只接受两个目标：一个 host caller 和一个非 host callee。三目标及更多目标的 spec、解析和独立校验能力保留，但通信生成明确报“尚未支持”。

## `partition.host`

host 目标 id，缺省为 `cpu`，必须出现在 `targets` 中。caller 保留原公开签名并承载 `AnncRemoteCall`；非 host 目标生成 callee 调用签名。

## `partition.unassigned`

未覆盖计算节点的去向：

- 某个已声明目标 id；
- `reject`：存在未覆盖节点时终止，缺省值。

公开接口不属于该字段：有签名时工具自动优先选择 `serving_default`，没有该名称时接受唯一 SignatureDef；零签名模型必须在 `model.interface` 中声明。多个非默认签名会报错，不提供独立接口映射文件。

## `infrastructure`

可覆盖默认初始化 collection：

```json
{
  "infrastructure": {
    "init_collections": ["saved_model_main_op"]
  }
}
```

`legacy_init_op` 是 TensorFlow 标准 collection 名称，与被移除的 legacy 远程场景无关。

## 运行时部署配置

部署配置与静态计划分离，endpoint、超时和凭证不得写入 PartitionSpec、SavedModel 或 `communication-plan.json`。caller 示例：

```json
{
  "schema_version": 1,
  "target": "cpu",
  "communication_plan": "communication-plan.json",
  "transport": "grpc",
  "calls": {
    "call_<id>": {
      "endpoint": "dns:///gpu:50051",
      "timeout_ms": 5000,
      "max_message_bytes": 67108864,
      "security": {"mode": "insecure"}
    }
  },
  "max_inflight_requests": 32
}
```

callee 使用 `callee.listen_address`，并可配置 `max_workers`、`max_message_bytes`。`saved_model` 可省略，缺省为通信计划同目录下的 `<target>/`。`security.mode=insecure` 仅用于受控测试网络。字段解析见 `communication/runtime/config.py`。

## 从示例配置起步

复制 `partition/dlrm-mlp-gpu.json` 后修改 `targets` 和模型哈希即可。成功产物的 `partition-spec.json` 是规范化配置，可作为下一次 `--config` 输入。

自动 scope 规划使用 `-g scope --hardware config/hardware/simulated-cpu-gpu.json`，可选 `--op-affinity PATH` 覆盖包内策略。公开输入 Placeholder 固定到 host，同一物理设备上的规划分区合并为一个 caller 或 callee 目标；自动配置与人工配置使用同一通信管线。省略硬件时使用模拟 CPU-only，无法切分时明确失败。

从 schema v4 或 v3 迁移到 v5 时只需更新 `schema_version`，其余字段不变；零签名模型再补充 `model.interface`。从 schema v2 迁移时：

- `partition.cpu.units`、`partition.gpu.units` 改为 `targets` 数组；
- 补充 `partition.host`；
- `unassigned` 改为目标 id 或 `reject`；
- 删除 `partition.remote`，旧远程场景不再支持。

## 常见错误

| 诊断片段 | 处理方式 |
|---|---|
| `model.graph_sha256 does not match` | 重新计算输入模型哈希，或选用匹配配置。 |
| `model.tags must be given` | 多 MetaGraph 时显式提供 tags。 |
| `unknown partition fields ['remote']` | 删除 legacy `partition.remote`。 |
| `node ... references unknown` | 修正节点或 scope 名称。 |
| `claimed by equally specific targets` | 用 `node` 或更深 scope 区分归属。 |
| `compute node(s) are not covered` | 补充单元或设置 `unassigned`。 |
| `supports exactly two targets` | 当前只生成两目标通信；多 callee 留待后续扩展。 |
| `requires serving_default or exactly one SignatureDef` | 模型需提供默认签名或唯一签名；零签名模型改用 `model.interface`。 |
| `model.interface is only valid when ... no SignatureDef` | 已有签名时删除 `model.interface`。 |
| `public inputs must be placeholders` | 修正接口输入张量。 |
| `declares ... but the graph observes` | 修正声明的 dtype 或 shape。 |

新增配置时同步更新本文件和 `src/annc_partition/spec/`；行为变更必须有测试覆盖。
