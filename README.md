# annc_partition

**面向 TensorFlow SavedModel 的多目标切分、独立校验与远程通信工具**

将单个 TensorFlow 计算图拆分为 caller 和 callee 两份可独立加载的 SavedModel，并在 caller 中插入 `AnncRemoteCall`，输出完整的切分与通信审计证据。典型场景是 DLRM：输入处理与 Embedding 留在 host 内存，稠密 MLP 放到独立加速器运行时。

## 当前边界

- 输入为 TensorFlow 2.20 的单个 `saved_model.pb`，模型旁的 `variables/`、`assets/` 等目录按原样复制。
- 每次 CLI 运行都按公开接口执行推理活性剪枝、独立切分校验、通信计划、caller/callee 图重写和通信复核；**没有 Placeholder-only 纯静态产物路径**。
- 当前可执行通信支持两个目标：一个 caller 与一个 callee。三目标 PartitionSpec、解析和校验能力保留用于后续扩展，但当前 CLI 会在通信阶段明确报错，不回退为静态模型。
- 公开接口自动选择 `serving_default`；没有该名称时接受唯一 SignatureDef。零签名模型可在 PartitionSpec v5 的 `model.interface` 中内联声明输入输出；未声明时通信阶段明确报错。

## 特性

- **确定性切分**：`node` 优先于 `scope`，深 scope 优先于浅 scope；同特异性冲突直接报错。
- **推理活性剪枝**：删除签名不可达的训练更新与失效初始化，保留变量读取、SaverDef、必要初始化及元数据生产者闭包；源模型与资源不变。
- **独立校验**：重算覆盖、互斥、悬挂引用、控制流、colocation、调用区域 DAG、边界 dtype 与通信能力约束。
- **图内远程调用**：按非 host 连通区域生成有序多输入、多输出契约，插入 stateful `AnncRemoteCall`，为 callee 重建调用签名。
- **独立通信复核**：重新检查区域覆盖、边界映射、端口、签名、计划身份和变换后图引用。
- **可复现产物**：确定性 protobuf 与 JSON 序列化，manifest 记录源模型、剪枝、计划、各目标模型和资源哈希。
- **跨进程运行时**：callee gRPC 服务、caller 算子加载、能力握手和请求/响应协议；endpoint 与凭证不写入模型或计划。

## 环境要求与安装

- Python 3.11+
- TensorFlow 2.20.x
- 远程运行时需要 gRPC Python 与 C++ 开发包

```bash
git clone git@gitcode.com:li-yancheng/annc_planner.git
cd annc_planner
python -m venv .venv
source .venv/bin/activate
pip install -e ".[tf]"
annc-partition --help
```

远程运行依赖可安装为：

```bash
pip install -e ".[tf,remote]"
```

## DLRM 快速开始

`config/partition/dlrm-mlp-gpu.json` 将 `input_layer` 与未分配计算留在 CPU，将 `mlp_bot_layer`、`concat`、`mlp_top_layer` 和 `logits` 分配给 GPU callee。配置的 `model.graph_sha256` 必须与输入文件一致：

```bash
sha256sum /path/to/dlrm/saved_model.pb

annc-partition /path/to/dlrm/saved_model.pb \
  --config config/partition/dlrm-mlp-gpu.json \
  --output out-connected \
  --verbose
```

不需要 `--communication` 或额外接口 JSON。真实 DLRM 剪除 248 个推理不可达节点后，切分结果为 CPU 2,045 个计算节点、GPU 102 个计算节点、双方各 481 个共享基础设施节点；生成一次远程调用，包含两个 CPU→GPU 输入和一个 GPU→CPU 公开输出。

三目标示例 `config/partition/dlrm-three-target.json` 仍保留作为后续多 callee 扩展输入。当前执行它会得到“通信仅支持两个目标”的领域错误，并且不会创建输出目录。

## 自动 scope 规划

`-g scope --hardware PATH` 可按模拟 CPU/GPU 硬件和命名 scope 自动生成同一 schema v5 配置，`--op-affinity PATH` 可替换内置算子偏好。省略硬件时使用模拟 CPU-only，并因无法形成两目标切分而明确失败：

```bash
annc-partition /path/to/dlrm/saved_model.pb \
  -g scope \
  --hardware config/hardware/simulated-cpu-gpu.json \
  --output out-auto
```

公开输入 Placeholder 固定归属 caller；同一物理设备上的规划分区在配置适配层合并为一个部署目标。若仍存在多个非 host 设备目标，当前两目标通信阶段会明确拒绝。自动配置与人工配置走相同的剪枝、独立校验、通信和输出管线。

## 处理管线

```text
saved_model.pb + PartitionSpec v5
        │
        ▼
reader：静态读取、选择 MetaGraph、构建 GraphView
        │
        ▼
partition：签名活性剪枝、目标展开、特异性消解、共享基础设施闭包
        │
        ▼
validate：独立重算切分与调用区域约束
        │
        ▼
communication：自动接口解析、区域与契约生成、caller/callee 重写、独立复核
        │
        ▼
output：原子写出两份 SavedModel 与完整审计产物
```

切分与通信阶段只处理 protobuf，不初始化或执行模型。运行时加载与数值比较由后续 TensorFlow 环境承担。

## 配置

```json
{
  "schema_version": 5,
  "model": {
    "graph_sha256": "模型的图哈希",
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

| 字段 | 说明 |
|---|---|
| `schema_version` | 固定为 `5`；v3/v4 配置只改版本号即可迁移。 |
| `model.graph_sha256` | 输入 `saved_model.pb` 文件字节的 SHA256。 |
| `model.tags` | 目标 MetaGraph 的 tag 集合，多 MetaGraph 时必须显式提供。 |
| `model.interface` | 可选；零签名模型内联声明输入输出，已有签名时禁止覆盖。 |
| `partition.targets` | 目标 id 与 `node`/`scope` 单元列表。 |
| `partition.host` | caller 所在目标，缺省为 `cpu`。 |
| `partition.unassigned` | 未覆盖计算节点的去向：目标 id 或 `reject`。 |

变量、初始化与 save/restore 闭包属于共享基础设施，不参与目标归属。`partition.remote` 已被移除，旧配置会按未知字段拒绝。零签名模型通过 `model.interface` 声明公开输入输出，格式与校验规则见 `config/README.md`。

## 产物

```text
out-connected/
├── cpu/                       # caller：公开 serving 签名与 AnncRemoteCall
├── gpu/                       # callee：远程输入、计算区域与调用签名
├── communication-plan.json    # schema v2：区域、契约、call id 与计划身份
├── partition-spec.json        # 实际生效的规范化 PartitionSpec
├── validation-report.json     # 独立切分校验与边界证据
├── partition-graph.json       # 节点、边与目标归属
└── output-manifest.json       # 哈希链、剪枝、通信摘要与 deployable=false
```

caller 保留原公开签名；callee 只保留计划中的 `annc_remote_<call-id>` 签名。通信计划不包含 endpoint、超时或凭证，部署配置在运行时单独提供。计划 schema v2 不再包含 legacy `origin.kind`、`origin.node` 或 external callee 字段。

## 跨进程运行时

- callee：`python -m annc_partition.communication.runtime --config deployment.json` 加载 callee、恢复变量、登记 call id 并监听。
- caller：`load_caller_runtime` 加载匹配 ABI 的 `libannc_remote_call.so`，注册 endpoint、超时和消息上限，完成 `GetCapabilities` 握手后再导入 caller。
- 请求：C++ kernel 按调用契约发送有序 TensorProto；callee 校验后执行自己的 `Session.run`，返回有序输出；失败不在 caller 本地回退。

算子构建见 `src/annc_partition/communication/cc/README.md`，协议见 `communication/proto/annc_remote.proto`。运行时握手或单次请求成功不等于数值验收或生产部署通过。

## 查看与测试

浏览器打开 `tools/partition-viewer.html` 可离线查看切分目录、SavedModel 或原始图 JSON。查看器只展示静态证据，不证明通信已执行。

```bash
python -m unittest discover -s tests -v
python tests/tools/coverage_report.py
```

真实 DLRM 与 gRPC loopback 用例通过对应环境变量显式开启；默认测试不启动外部服务。

## 许可证

[Apache License 2.0](LICENSE)

<details>
<summary>大版本变更</summary>

| 版本 | 周期 | 变更总结 |
|---|---|---|
| `0.1.0.dev0` | 2026-11 | 建立 TensorFlow SavedModel 多目标切分、默认 `AnncRemoteCall` 通信、独立校验、gRPC 运行时与可复现审计产物；适配 schema v5 与自动 scope，新增零签名显式接口，移除 legacy 与 Placeholder-only 路径。 |

</details>
