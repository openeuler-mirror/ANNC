# annc_partition

**面向 TensorFlow SavedModel 的多目标切分、独立校验与远程通信工具**

将单个 TensorFlow 计算图拆分为 caller 与 callee 两份可独立加载的 SavedModel，在 caller 中插入 `AnncRemoteCall`，并输出完整的切分与通信审计证据。典型场景是 DLRM：输入处理与 Embedding 留在 host 内存，稠密 MLP 放到独立加速器运行时。

## 当前边界

- 输入为 TensorFlow 2.20 的单个 `saved_model.pb`，模型旁的 `variables/`、`assets/` 按原样复制。
- CLI 默认按区域生成并复核 caller/callee 模型。使用 `--granularity target` 时，每个非 host 目标整体作为一次调用，调用算子由模型旁的[通信算子描述文件](docs/modules/communication/call-op-spec.md)决定，两侧模型照样导出；加 `--plan-only` 可只导出[算子无关的通信计划](docs/modules/communication/target-plan.md)和审计文件。各条路径均保持 `deployable=false`。
- 可执行通信支持两个目标：一个 caller 与一个 callee。三目标配置保留解析与校验能力，通信阶段明确报错。
- 公开接口自动选择 `serving_default` 或唯一 SignatureDef；零签名模型通过 PartitionSpec v6 的 `model.interface` 内联声明。
- TensorFlow 未注册的算子由 customop 契约描述（模型同目录的 `customop/`，或 `--custom-ops PATH`），一个算子一份；契约 `io` 里的输出 dtype 是该算子跨目标边界的证据。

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

### 可选安装 Sketch

使用 `-g sketch` 或 `-g sketch-v2` 时，在已安装 ANNC 的 Linux CPython 3.11 环境中运行 `uname -m` 查看架构，然后在仓库根目录执行对应的安装命令。

| 架构 | 安装命令 |
|---|---|
| `aarch64` | `python -m pip install artifacts/sketch/annc_sketch-1.0.0-cp311-cp311-linux_aarch64.whl` |
| `x86_64` | `python -m pip install artifacts/sketch/annc_sketch-1.0.0-cp311-cp311-linux_x86_64.whl` |

ANNC 在选择 Sketch 策略时按需加载扩展。运行参数见 [CLI 文档](docs/modules/cli.md#可选-sketch-二进制)。

`artifacts/sketch/` 只保留当前版本。升级 Sketch 时，从同一源码版本构建两种架构的 wheel，在同一提交中替换旧包并更新上表。

## 最短示例

准备一个支持自动 Scope 的 CPU-A↔CPU-B↔GPU-B 双向树形 Hardware 文件（见[快速上手](docs/guides/getting-started.md)）：

```bash
annc-partition /path/to/dlrm/saved_model.pb \
  -g scope --hardware /path/to/hardware-tree.json \
  --output out-connected \
  --verbose
```

Hardware 使用 rich v1 描述两台机器上的 CPU、GPU 与有向链路。仓库中的 `config/hardware/cpu-entry-two-machine.json` 含额外 CPU-A↔GPU-B 直达链路，不能作为自动 Scope 的拓扑输入，但可用于手动规范重放。完整步骤、PartitionSpec v6 字段、自动 scope 规划与产物判读见 [快速上手](docs/guides/getting-started.md)。

可选先合并两个手工拆分的图式 SavedModel，再执行同一切分流程：

```bash
annc-partition inputs/a.pb --merge --merge-model inputs/b.pb \
  --merge-config merge.json --merge-output merged \
  --config partition.json --output partitioned
```

合并使用显式逐端口映射，不猜测特征或权重关系。一条命令完成合并与切分：合并后自动
绑定真实 PB 哈希，并原子更新传入 `partition.json` 的 `model.graph_sha256`；该字段可预先省略。
其他配置字段值保持，配置文件及其目录需可写。普通切分模式不改写配置。
合并产物与审计报告写在独立目录。完整语义及使用约束见 [模型合并](docs/modules/merge.md)。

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
