---
title: 快速上手
type: guide
status: active
owner: "@li-yancheng"
created: 2026-11-30
updated: 2026-12-14
tags: [guide, install, quickstart]
related:
  - ../README.md
  - deployment.md
  - ../modules/spec.md
  - ../architecture.md
---

# 快速上手

本指南覆盖安装、最小可运行示例与产物判读。部署进程间运行见 [部署指南](deployment.md)，配置字段见 [spec 模块](../modules/spec.md)。

## 1. 环境要求

- Python 3.11+
- TensorFlow 2.20.x
- 远程运行时需要 gRPC Python 与 C++ 开发包

## 2. 安装

```bash
git clone git@gitcode.com:openeuler/ANNC.git
cd ANNC
python -m venv .venv
source .venv/bin/activate
pip install -e ".[tf]"
annc-partition --help
```

远程运行依赖：

```bash
pip install -e ".[tf,remote]"
```

## 3. 最小示例：两机器自动规划

使用 rich Hardware v1 声明入口 CPU-A、远端 CPU-B/GPU-B：CPU-A 与 CPU-B 双向连接，CPU-B 再与同机 GPU-B 双向连接，保存为 `hardware-tree.json`：

```bash
annc-partition /path/to/model/saved_model.pb \
  -g scope --hardware hardware-tree.json \
  --output out-connected --verbose
```

Scope 自动入口使用四阶段 planner。联合割支持双向 CPU 树拓扑；随仓库示例的额外 CPU-A↔GPU-B 直达连接不属于联合割支持域，使用该文件运行自动 Scope 会明确报告 `unsupported_route_topology`；该文件保持原样，可用于手动 PartitionSpec 重放。规划结果按机器生成 PartitionSpec v6 target，并在每个 target 中列出 `devices[].units`。CLI 会继续执行独立校验和通信阶段，整个过程只解析 protobuf，不加载或执行模型。零签名模型需用 `--fetch` 声明公开输出。

### 用 Sketch 成本模型筛选种子

[安装仓库随附的 Sketch wheel](../../README.md#可选安装-sketch) 后，可按成本筛选以下三类算子。

```bash
annc-partition /path/to/model/saved_model.pb \
  -g sketch --hardware config/hardware/cpu-entry-two-machine.json \
  --ops MatMul,BatchMatMulV2,Softmax --threshold 20000 \
  -o out-sketch
```

示例只选择 CPU 与 GPU 估算耗时之差大于 20,000 纳秒的节点。改用 `-g sketch-v2` 时可沿用同一组参数。不同版本的默认行为见 [Sketch 参数说明](../modules/cli.md#可选-sketch-二进制)。

### 模型含 TensorFlow 未注册的算子

自定义算子在图里没有可观测的输出 dtype，默认既不能成为边界张量（`custom_crossing`），也无法确定 dtype（`boundary_dtype_unknown`）。由模型提供方按[契约模板](../../config/customop/customop-spec.json)为每个算子写一份契约，一个算子一个文件；固定类型的算子按输出端口列出 dtype：

```json
{
  "schema_version": 1,
  "spec_kind": "custom_op",
  "op_type": "ToyDecodeSparse",
  "io": {"output_types_attr": null, "output_dtypes": ["float32", "int32"]}
}
```

类型因节点而异的算子改为指向节点上存放类型的属性：`"output_types_attr": "OUT_TYPE", "output_dtypes": null`。

把契约放进 `saved_model.pb` 同目录的 `customop/` 即可自动生效，也可以用 `--custom-ops PATH` 显式指定一个文件或目录。契约只补节点缺少的信息：节点自带 `OutputTypes` 时以节点为准，两者矛盾时报错；类型取自节点属性，属性名由契约给出。有契约算子的输出可以跨目标边界：`validation-report.json` 以 info 条目 `custom_op_described` 记录这一证据，`output-manifest.json` 的 `custom_ops` 记录契约来源及其 SHA256。完整字段见 [spec 模块](../modules/spec.md) §3.9。

## 4. 手动 PartitionSpec

需要固定节点归属时，按 [PartitionSpec v6 字段说明](../modules/spec.md) 为每台机器声明一个 target，并通过 `devices[].units` 明确覆盖计算节点。手动配置必须与 `saved_model.pb` 的 SHA256 和 tags 对应；运行时传入相同的 rich Hardware 文件：

```bash
annc-partition /path/to/model/saved_model.pb \
  --config partition-spec.json \
  --hardware config/hardware/cpu-entry-two-machine.json \
  --output out-manual
```

自动规划的策略与硬件支持范围见 [scope 模块](../modules/partition/scope.md)。

## 5. 产物判读

```text
out-connected/
├── cpu/                       # caller
├── gpu/                       # callee
├── communication-plan.json    # schema v2：区域、契约、call id
├── partition-spec.json        # 实际生效的规范化配置
├── validation-report.json     # 独立校验与边界证据
├── partition-graph.json       # 拓扑与目标归属
└── output-manifest.json       # 哈希链、剪枝与通信摘要
```

| 产物 | 判读要点 |
|---|---|
| `cpu/`、`gpu/` | 各自包含 `saved_model.pb` 与同名资源目录，可独立加载。 |
| `communication-plan.json` | 记录 `caller`/`callee`、`call_node`、有序输入输出与计划哈希；endpoint 不出现在此文件。 |
| `validation-report.json` | `errors` 为空表示切分通过独立校验；`warnings` 保留 unknown shape 等证据。 |
| `partition-graph.json` | 节点 `side` 为目标 id 或 `shared`，用于离线查看。 |
| `output-manifest.json` | `deployable=false`；`sides` 与 `resources` 给出每侧模型与资源哈希。 |

产物中的 `deployable=false` 表示静态证据边界：加载成功与数值一致性需要双容器执行报告，见 [部署指南](deployment.md)。

## 6. 离线查看

浏览器打开 `tools/partition-viewer.html`，选择切分输出目录即可查看区域、scope 折叠与跨目标边；也可以直接选择 `saved_model.pb` 或原始图 JSON。完整操作见 [查看器指南](viewer.md)。

## 7. 测试

```bash
python -m unittest discover -s tests -v
python tests/tools/coverage_report.py
```

真实 DLRM 与 gRPC loopback 用例通过环境变量显式开启；默认测试离线、确定性且不启动外部服务。规则见 [tests/AGENTS.md](../../tests/AGENTS.md)。

## 8. 下一步

- 配置字段与错误处理：[spec 模块](../modules/spec.md)、[排障指南](troubleshooting.md)。
- 双容器部署与版本兼容：[部署指南](deployment.md)。
- 模块开发与不变量：[模块地图](../modules/README.md)。
