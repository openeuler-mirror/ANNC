---
title: 快速上手
type: guide
status: active
owner: "@li-yancheng"
created: 2026-11-30
updated: 2026-12-02
tags: [guide, install, quickstart]
related:
  - ../README.md
  - deployment.md
  - ../modules/spec.md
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

## 3. 最小示例：DLRM 两目标切分

`config/partition/dlrm-mlp-gpu.json` 把输入处理与 Embedding 留在 CPU，把 `mlp_bot_layer`、`concat`、`mlp_top_layer`、`logits` 分配给 GPU callee。配置中的 `model.graph_sha256` 必须与输入文件一致：

```bash
sha256sum /path/to/dlrm/saved_model.pb
```

把该哈希写入配置的 `model.graph_sha256`，然后执行：

```bash
annc-partition /path/to/dlrm/saved_model.pb \
  --config config/partition/dlrm-mlp-gpu.json \
  --output out-connected \
  --verbose
```

命令同时完成推理活性剪枝、切分、独立校验、通信计划、caller/callee 重写与通信复核。执行过程只解析 protobuf，不加载或执行模型。

真实 DLRM 剪除 248 个推理不可达节点后，切分结果由 CPU 2,045 个计算节点、GPU 102 个计算节点与双方各 481 个共享基础设施节点组成，生成一次远程调用，包含两个 CPU→GPU 输入与一个 GPU→CPU 公开输出。

三目标示例 `config/partition/dlrm-three-target.json` 作为后续多 callee 扩展输入保留；当前执行会返回“通信仅支持两个目标”的领域错误，并保持输出目录不变。

## 4. 自动 scope 规划

以硬件 SPEC 描述的 CPU/XPU 拓扑自动生成同一 schema v5 配置：

```bash
annc-partition /path/to/dlrm/saved_model.pb \
  -g scope \
  --hardware config/hardware/hardware-spec.json \
  --output out-auto
```

公开输入 Placeholder 固定归属 caller；同一物理设备上的规划分区合并为一个部署目标。自动配置与人工配置走相同的剪枝、校验、通信与输出管线。省略硬件时使用模拟 CPU-only，并因无法形成两目标切分而明确失败。规划细节见 [scope 模块](../modules/partition/scope.md)。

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
