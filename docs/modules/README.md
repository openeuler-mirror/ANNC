---
title: 模块地图
type: module
status: active
owner: "@li-yancheng"
created: 2026-11-30
updated: 2026-12-15
tags: [module, index]
related:
  - ../README.md
  - ../architecture.md
---

# 模块地图

`modules/` 与 `src/annc_partition` 的目录一一对应，同时承担参考与开发职责。每篇模块文档包含职责边界、目录与关键文件、公共接口、不变量、修改指引、测试入口和关联项。

## 模块索引

| 源码 | 文档 | 职责 |
|---|---|---|
| `main.py`、`cli/` | [cli.md](cli.md) | 命令行解析、阶段编排、退出码与输出契约 |
| `common/` | [common.md](common.md) | 领域错误、日志通道、包内默认配置 |
| `reader/` | [reader.md](reader.md) | SavedModel 静态读取、GraphView、接口解析、inspect |
| `merge/` | [merge.md](merge.md) | 单调用内联、多调用展开、显式映射、资源恢复与审计 |
| `spec/` | [spec.md](spec.md) | PartitionSpec v6 契约、严格加载、规范化与哈希、自定义算子契约 |
| `hardware.py` | [hardware.md](hardware.md) | Hardware v1 rich 机器、设备与通信事实 |
| `partition/` | [partition/README.md](partition/README.md) | 目标展开、剪枝、候选、边界与启发式入口 |
| `partition/scope/` | [partition/scope.md](partition/scope.md) | rich Hardware v1、scope 分析、放置与自动配置 |
| `validate/` | [validate.md](validate.md) | 独立重算切分合法性并生成结构化报告 |
| `communication/` | [communication/README.md](communication/README.md) | 接口解析、调用区域、契约、图重写与独立复核 |
| `communication/target/` | [target-plan.md](communication/target-plan.md) | 目标级通信计划的类图、边界分析、独立校验与下游交互 |
| `communication/runtime/` | [communication/runtime.md](communication/runtime.md) | 部署配置、callee 服务、caller 算子加载与线协议转换 |
| `communication/cc/` | [communication/cc.md](communication/cc.md) | `AnncRemoteCall` C++ 算子与 gRPC 传输构建 |
| `communication/proto/` | [communication/protocol.md](communication/protocol.md) | 版本化线协议消息与服务 |
| `communication/target/` | [communication/target.md](communication/target.md) | target 粒度的描述驱动调用导出：通信算子描述的词表、模型与加载 |
| `communication/target/op_spec.py` | [communication/call-op-spec.md](communication/call-op-spec.md) | 通信算子描述文件（schema v5）：target 粒度调用节点的上游接口定义 |
| `output/` | [output.md](output.md) | 原子写出双目标模型、审计产物与查看器 JSON |

## 依赖方向

```text
cli/main
   │
   ▼
reader ──► partition ──► validate ──► communication ──► output
              │                            │
              └── spec/、common/（共享基础）┘
```

- `reader` 只产生静态事实，供后续阶段消费。
- 启用 `--merge` 时先生成独立合并模型及报告，再交给 reader；未启用时不经过合并。
- `partition` 只生成候选与计划，合法性由 `validate` 独立判定。
- `communication` 消费 `ValidatedPlan`，按粒度输出 `ConnectedPlan` 或 `TargetCommunicationPlan`。
- `output` 只写出已通过切分校验与通信复核的产物。
- `spec/` 与 `common/` 被多个阶段共享，保持无上层依赖。

## 阅读顺序

1. 先读 [系统架构](../architecture.md)，理解数据流与跨模块契约。
2. 修改目标模块前，读对应模块文档的“职责与边界”“不变量”。
3. 涉及测试与覆盖率时，读 [tests/AGENTS.md](../../tests/AGENTS.md)。
4. 涉及全局约束时，读 [AGENTS.md](../../AGENTS.md)。

## 测试入口

```bash
python -m unittest discover -s tests -v
python tests/tools/coverage_report.py
```

各模块相关测试文件列在对应模块文档的“测试与验证”一节；测试分层、覆盖率门禁与环境变量规则以 [tests/AGENTS.md](../../tests/AGENTS.md) 为唯一来源。

## 维护规则

- 新增 `src/annc_partition` 子目录时，同步新增对应模块文档并登记到本页。
- 模块文档采用统一七段结构：职责与边界、目录与关键文件、公共接口、不变量与跨模块约束、修改与扩展指引、测试与验证、关联项。
- 单篇超过约 300 行时按子主题拆分，并保留在本模块目录下。
