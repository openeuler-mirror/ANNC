---
title: 文档门户
type: guide
status: active
owner: "@li-yancheng"
created: 2026-11-02
updated: 2026-11-30
tags: [docs, index]
related:
  - architecture.md
  - ../README.md
  - ../AGENTS.md
---

# 文档门户

`annc_partition` 面向 TensorFlow SavedModel，提供多目标切分、独立校验、默认 `AnncRemoteCall` 通信与可审计产物。本页是文档的唯一入口：提供两条阅读路径、全量索引与写作规范。

## 1. 阅读路径

### 1.1 使用与交付

1. 根 [README](../README.md)：项目概览、安装与最短示例。
2. [快速上手](guides/getting-started.md)：安装、DLRM 示例、产物判读。
3. [部署指南](guides/deployment.md)：caller/callee 双容器、gRPC、版本兼容。
4. [图查看器](guides/viewer.md)：离线查看切分结果与原始拓扑。
5. [排障指南](guides/troubleshooting.md)：按阶段的诊断与处理。

### 1.2 开发与维护

1. [AGENTS.md](../AGENTS.md)：全局开发约束与不变量。
2. [模块地图](modules/README.md)：源码目录到模块文档的映射与依赖方向。
3. [架构设计](architecture.md)：数据流、核心结构与跨模块契约。
4. 目标模块文档：字段级参考、错误语义、修改指引与测试入口。
5. [设计记录](design/README.md)：跨模块决策与取舍依据。
6. [tests/AGENTS.md](../tests/AGENTS.md)：测试分层、覆盖率门禁与环境变量。

## 2. 全量索引

### 2.1 架构

| 文档 | 内容 |
|---|---|
| [系统架构](architecture.md) | 目标与边界、处理管线、核心数据结构、切分与通信设计、运行时、产物与扩展。 |

### 2.2 指南

| 文档 | 内容 |
|---|---|
| [快速上手](guides/getting-started.md) | 环境、安装、DLRM 示例、自动 scope、产物判读、测试。 |
| [部署指南](guides/deployment.md) | 双容器部署、部署配置、版本矩阵、运行验证与失败处理。 |
| [图查看器](guides/viewer.md) | 切分目录、SavedModel、原始图 JSON 的离线查看与交互。 |
| [排障指南](guides/troubleshooting.md) | 输入、配置、校验、通信、运行时与测试的常见诊断。 |

### 2.3 模块

| 文档 | 源码 |
|---|---|
| [模块地图](modules/README.md) | 全部模块的索引、依赖方向与测试入口。 |
| [cli](modules/cli.md) | `main.py`、`cli/` |
| [common](modules/common.md) | `common/` |
| [reader](modules/reader.md) | `reader/` |
| [spec](modules/spec.md) | `spec/` |
| [partition](modules/partition/README.md) | `partition/` |
| [scope](modules/partition/scope.md) | `partition/scope/` |
| [validate](modules/validate.md) | `validate/` |
| [communication](modules/communication/README.md) | `communication/` |
| [runtime](modules/communication/runtime.md) | `communication/runtime/` |
| [cc](modules/communication/cc.md) | `communication/cc/` |
| [protocol](modules/communication/protocol.md) | `communication/proto/` |
| [output](modules/output.md) | `output/` |

### 2.4 设计记录

| 文档 | 状态 | 内容 |
|---|---|---|
| [设计记录索引](design/README.md) | active | 何时写、命名、状态与维护规则。 |
| [设计记录模板](design/TEMPLATE.md) | active | 新建设计记录的章节骨架。 |
| [显式接口：契约与绑定](design/2026-11-27-explicit-model-interface.md) | implemented | `model.interface` 配置契约、已解析接口对象与前置图绑定。 |
| [显式接口：管线集成与验证](design/2026-11-27-explicit-model-interface-validation.md) | implemented | 活性剪枝、通信重写、独立校验、审计与验收。 |
| [文档体系设计](design/2026-11-30-documentation-system-design.md) | implemented | 单一门户、模块文档与源码目录对应、迁移与验收。 |

### 2.5 代码旁入口

| 文件 | 角色 |
|---|---|
| [README.md](../README.md) | 落地页：概览、安装、最短示例、产物速览与文档地图。 |
| [AGENTS.md](../AGENTS.md) | agent 与人共用的全局约束源。 |
| [tests/AGENTS.md](../tests/AGENTS.md) | 测试规则、覆盖率门禁与基线。 |
| [config/README.md](../config/README.md) | 指向本页与配置相关模块文档的指针。 |
| [tools/README.md](../tools/README.md) | 指向图查看器指南的指针。 |
| [cc/README.md](../src/annc_partition/communication/cc/README.md) | 指向算子模块文档与部署指南的指针。 |

## 3. 写作规范

### 3.1 frontmatter

`docs/**/*.md` 必须包含：

```yaml
---
title: 文档标题
type: guide
status: active
owner: "@li-yancheng"
created: 2026-11-30
updated: 2026-11-30
related:
  - 相对路径.md
---
```

- `type`：`architecture`、`guide`、`module`、`design`。
- `status`：`active`（长期文档）、`draft`、`proposed`、`implemented`、`superseded`、`archived`。
- 模板占位符保留英文 `<...>` 形式。

### 3.2 命名与语言

- 文件名使用英文 kebab-case；目录名使用小写英文。
- 正文使用中文；命令、代码符号、路径、字段名保持英文。
- 标题层级从 `##` 开始，单篇使用顺序编号章节。

### 3.3 单一事实源

- 约束写在 [AGENTS.md](../AGENTS.md)，测试规则写在 [tests/AGENTS.md](../tests/AGENTS.md)，模块文档只引用，不复制正文。
- 指南写使用流程，模块文档写字段级参考与修改指引，架构文档写系统叙事与跨模块契约。
- 代码旁 README 只保留指针与最短定位信息。

### 3.4 索引与链接

- 新增、移动或删除文档时同步本页与 [modules/README.md](modules/README.md)。
- 链接使用相对路径；移动文档后检查所有引用。
- 每篇文档必须能通过本页或模块地图到达。

### 3.5 篇幅与变更

- 单篇建议不超过 300 行；超出时按子主题拆分并登记。
- 架构与设计文档保留文末变更记录；其他文档通过 `updated` 与 Git 历史表达。
- 行为变更同步相关模块文档、指南与测试。

## 4. 工作目录约定

`.superpowers/` 与 `docs/superpowers/` 属于本地 agent 工作目录，保持忽略、不进入版本库。需要长期保留的 brainstorm 或设计产物，提升为 [设计记录](design/README.md)。
