# annc_partition

**面向 TensorFlow SavedModel 的多目标切分、独立校验与远程通信工具**

将单个 TensorFlow 计算图拆分为 caller 与 callee 两份可独立加载的 SavedModel，在 caller 中插入 `AnncRemoteCall`，并输出完整的切分与通信审计证据。典型场景是 DLRM：输入处理与 Embedding 留在 host 内存，稠密 MLP 放到独立加速器运行时。

## 当前边界

- 输入为 TensorFlow 2.20 的单个 `saved_model.pb`，模型旁的 `variables/`、`assets/` 按原样复制。
- 每次 CLI 运行执行推理活性剪枝、独立切分校验、通信计划、caller/callee 图重写与通信复核；产物固定 `deployable=false`。
- 可执行通信支持两个目标：一个 caller 与一个 callee。三目标配置保留解析与校验能力，通信阶段明确报错。
- 公开接口自动选择 `serving_default` 或唯一 SignatureDef；零签名模型通过 PartitionSpec v5 的 `model.interface` 内联声明。

## 安装

```bash
git clone git@gitcode.com:openeuler/ANNC.git
cd ANNC
python -m venv .venv
source .venv/bin/activate
pip install -e ".[tf]"
annc-partition --help
```

远程运行依赖安装为 `pip install -e ".[tf,remote]"`。环境要求 Python 3.11+ 与 TensorFlow 2.20.x。

## 最短示例

```bash
sha256sum /path/to/dlrm/saved_model.pb
annc-partition /path/to/dlrm/saved_model.pb \
  --config config/partition/dlrm-mlp-gpu.json \
  --output out-connected \
  --verbose
```

把模型哈希写入配置的 `model.graph_sha256` 后执行。完整步骤、自动 scope 规划与产物判读见 [快速上手](docs/guides/getting-started.md)。

## 产物速览

```text
out-connected/
├── cpu/                       # caller：公开 serving 签名与 AnncRemoteCall
├── gpu/                       # callee：远程输入、计算区域与调用签名
├── communication-plan.json    # schema v2：区域、契约与 call id
├── partition-spec.json        # 实际生效的规范化 PartitionSpec
├── validation-report.json     # 独立切分校验与边界证据
├── partition-graph.json       # 节点、边与目标归属
└── output-manifest.json       # 哈希链、剪枝、通信摘要与 deployable=false
```

产物结构与状态语义见 [output 模块](docs/modules/output.md) 与 [架构设计](docs/architecture.md) §9。

## 文档地图

| 入口 | 内容 |
|---|---|
| [文档门户](docs/README.md) | 两条阅读路径、全量索引与写作规范。 |
| [快速上手](docs/guides/getting-started.md) | 安装、DLRM 示例、产物判读。 |
| [部署指南](docs/guides/deployment.md) | 双容器部署、gRPC 与版本兼容。 |
| [图查看器](docs/guides/viewer.md) | 离线查看切分结果与原始拓扑。 |
| [排障指南](docs/guides/troubleshooting.md) | 按阶段的常见诊断。 |
| [模块地图](docs/modules/README.md) | 源码目录到模块文档的映射。 |
| [架构设计](docs/architecture.md) | 数据流、核心结构与跨模块契约。 |
| [设计记录](docs/design/README.md) | 跨模块决策与取舍依据。 |
| [AGENTS.md](AGENTS.md) | 全局开发约束。 |
| [tests/AGENTS.md](tests/AGENTS.md) | 测试规则与覆盖率门禁。 |

## 验证

```bash
python -m unittest discover -s tests -v
python tests/tools/coverage_report.py
```

## 许可证

[Apache License 2.0](LICENSE)

<details>
<summary>大版本变更</summary>

| 版本 | 周期 | 变更总结 |
|---|---|---|
| `0.1.0.dev0` | 2026-11 | 建立 TensorFlow SavedModel 多目标切分、默认 `AnncRemoteCall` 通信、独立校验、gRPC 运行时与可复现审计产物；适配 schema v5 与自动 scope，新增零签名显式接口，移除 legacy 与 Placeholder-only 路径。 |

</details>
