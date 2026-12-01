---
title: 文档体系设计
type: design
status: implemented
owner: "@li-yancheng"
created: 2026-11-30
updated: 2026-11-30
tags: [docs, documentation]
related:
  - ../README.md
  - ../architecture.md
---

# 文档体系设计

## 1. 背景

annc_partition 已具备完整的 SavedModel 切分、独立校验、通信图重写与跨进程运行时。文档目前分散在：

- 根 `README.md`：安装、DLRM 快速开始、特性、产物、运行时、查看器、测试与版本变更；
- 根 `AGENTS.md` 与 `tests/AGENTS.md`：开发约束与测试规则；
- `docs/`：文档索引、架构设计、自动 scope 规划；
- `config/README.md`、`tools/README.md`、`src/annc_partition/communication/cc/README.md`：配置、查看器与 C++ 算子构建；
- `docs/superpowers/specs/`：4 份设计 spec，部分通过 `.gitignore` 例外被跟踪。

问题：

1. 没有单一入口：`docs/README.md` 只索引 4 篇，未覆盖 config/tools/tests/cc。
2. 参考与开发内容混在 README 和模块 README 中，随代码演进容易漂移。
3. 文档约定（frontmatter、状态、变更记录）只覆盖部分文件。
4. superpowers 工作目录未从根上忽略，设计记录依赖 `docs/superpowers/`。

## 2. 目标

建立一套覆盖**开发**与**交付**、可长期维护的文档体系：

1. 单一门户 `docs/README.md`，提供“用工具 / 改模块”两条阅读路径和全量索引。
2. 所有人工维护文档收敛到 `docs/`；代码旁 README 只保留指针。
3. 模块文档按 `src/annc_partition` 目录一一对应，参考与开发内容合一。
4. 使用与交付通过 `guides/` 覆盖：上手、部署、查看器、排障。
5. 设计记录落在 `docs/design/`，不依赖 superpowers 目录。
6. `.superpowers/` 与 `docs/superpowers/` 全部忽略，不进入版本库。
7. 统一文档规范：frontmatter、命名、语言、索引、状态、变更记录。

## 3. 非目标

- 不建文档站（MkDocs/Sphinx）、不引入 CI 链接检查或版本化站点；作为后续演进。
- 不设 `release/` 区；版本变更表暂留根 README，兼容矩阵并入部署与算子文档。
- 不自动生成 Python API 参考。
- 不做中英双语或翻译。
- 不修改任何代码行为、测试或产物格式。

## 4. 反对目标（视为失败）

- `AGENTS.md`、`tests/AGENTS.md` 与 `docs/` 之间出现重复维护的规则。
- 有文档未登记进索引或模块地图（孤儿文档）。
- 移动后没有指针，导致从 `config/`、`tools/`、`cc/` 找不到文档。
- superpowers 产物重新进入版本库。

## 5. 约束

- 仓库为 Git 仓库，文档使用相对链接，GitCode 渲染 Markdown。
- 文档语言为中文；命令、代码符号、路径保持英文。
- 不新增运行时依赖；文档不依赖构建步骤。
- `AGENTS.md` 是 agent/人共用的约束源；`tests/AGENTS.md` 是测试规则源，二者不被复制。
- 遵循根 `AGENTS.md` 的“文档分层与规模”与 changelog 周期（1–3 个月或更长）。
- 用户决定：暂不设 release 区；reference 与 development 合并；模块文档按源码目录划分。

## 6. 方案

考虑过三种落地方式：

- **A 就地索引**：不移动文档，只补 `docs/README.md` 索引。改动最小，但文档仍散在四处，不构成体系，放弃。
- **B 收敛到 docs/，模块文档按目录**：所有人工文档进入 `docs/`，reference 与 development 合并为 `modules/`，代码旁留指针。单一入口、单一事实源，交付时整目录可带走。**采用。**
- **C 在 B 上增加文档站**：适合对外产品手册，但当前无 CI/站点需求，推迟。

## 7. 目标结构

```text
docs/
├── README.md                  # 唯一门户：两条阅读路径 + 全量索引 + 写作规范
├── architecture.md            # 系统架构、数据流、核心结构（保留原位）
├── guides/                    # 使用与交付
│   ├── getting-started.md     # 安装、最小示例、产物判读
│   ├── deployment.md          # caller/callee 部署、gRPC、版本兼容
│   ├── viewer.md              # 图查看器与原始图导出
│   └── troubleshooting.md     # 常见错误、诊断路径
├── modules/                   # 参考 + 开发合一，按源码目录组织
│   ├── README.md              # 模块地图、依赖方向、阅读顺序、测试入口
│   ├── cli.md                 # cli/ + main.py
│   ├── common.md              # common/
│   ├── reader.md              # reader/
│   ├── spec.md                # spec/（PartitionSpec v5 契约）
│   ├── partition/
│   │   ├── README.md          # partition/ 顶层
│   │   └── scope.md           # partition/scope/（自动规划）
│   ├── validate.md            # validate/
│   ├── communication/
│   │   ├── README.md          # plan/transform/validate/lower
│   │   ├── runtime.md         # runtime/ 与部署配置
│   │   ├── cc.md              # cc/ C++ 算子构建与 ABI
│   │   └── protocol.md        # proto/ 线协议
│   └── output.md              # output/ 与产物
└── design/                    # 设计记录（ADR）
    ├── README.md              # 何时写、命名、状态
    ├── TEMPLATE.md
    └── YYYY-MM-DD-<topic>.md
```

### 7.1 文档职责

| 路径 | 职责 |
|---|---|
| `docs/README.md` | 唯一门户：两条阅读路径、全量索引、写作规范 |
| `docs/architecture.md` | 系统架构、数据流、核心结构、端到端约束（解释层） |
| `docs/guides/getting-started.md` | 安装、最小示例、产物判读 |
| `docs/guides/deployment.md` | caller/callee 部署、gRPC、版本兼容、交付运行步骤 |
| `docs/guides/viewer.md` | 图查看器与原始图导出 |
| `docs/guides/troubleshooting.md` | 常见错误、诊断路径、FAQ |
| `docs/modules/README.md` | 模块地图、依赖方向、阅读顺序、测试入口 |
| `docs/modules/*/` | 各源码目录的参考 + 开发说明 |
| `docs/design/` | 设计记录（ADR）与模板 |

### 7.2 模块映射

| 源码 | 文档 |
|---|---|
| `src/annc_partition/cli/`、`main.py` | `modules/cli.md` |
| `src/annc_partition/common/` | `modules/common.md` |
| `src/annc_partition/reader/` | `modules/reader.md` |
| `src/annc_partition/spec/` | `modules/spec.md` |
| `src/annc_partition/partition/` | `modules/partition/README.md` |
| `src/annc_partition/partition/scope/` | `modules/partition/scope.md` |
| `src/annc_partition/validate/` | `modules/validate.md` |
| `src/annc_partition/communication/` | `modules/communication/README.md` |
| `src/annc_partition/communication/runtime/` | `modules/communication/runtime.md` |
| `src/annc_partition/communication/cc/` | `modules/communication/cc.md` |
| `src/annc_partition/communication/proto/` | `modules/communication/protocol.md` |
| `src/annc_partition/output/` | `modules/output.md` |
| `tools/` | `guides/viewer.md` |
| `config/` | `modules/spec.md`（规范）、`modules/communication/runtime.md`（部署配置） |
| `tests/` | `tests/AGENTS.md`，由 `modules/README.md` 链接 |

依赖方向以 `architecture.md` 为准：`cli/main → reader → partition → validate → communication → output`；`spec/` 与 `common/` 为共享基础。

### 7.3 阅读路径

- 使用者/交付：根 `README` → `guides/getting-started` → `guides/deployment` → `guides/troubleshooting`。
- 开发者：`AGENTS.md` → `modules/README` → `architecture.md` → 目标模块 → `design/`。
- 按目录跳转：`modules/README.md` 的模块地图。

## 8. 模块文档模板

每篇模块文档同时承担参考与开发职责，固定结构：

1. 职责与边界（做什么、不做什么、依赖谁）
2. 目录与关键文件（文件 → 角色）
3. 公共接口 / 数据结构 / 配置（对外契约，参考）
4. 不变量与跨模块约束（修改时必须保持）
5. 修改与扩展指引（扩展点、需同步的测试与文档）
6. 测试与验证（测试文件、环境变量、命令）
7. 关联配置 / 产物 / 文档（链接）

要求：

- 公共接口、数据结构与配置必须给出稳定名称、字段与错误语义。
- 不变量只写本模块特有项；全局不变量（输入/资源不可变、输出确定性、unknown shape/dtype 不伪造、静态 `deployable=false`、跨目标边界约束）以根 `AGENTS.md` 为准，用一行链接指向，不复制正文。
- 测试章节只列本模块相关测试文件与命令，规则与矩阵以 `tests/AGENTS.md` 为准；引用当前实际的扁平 `tests/test_*.py` 布局，不把其计划中的 `unit/`、`e2e/` 结构写成现状。
- 超过约 300 行时按子主题拆分，仍登记在同一模块下。

### 8.1 内容归属边界（构建者决定）

- **全局约束**：根 `AGENTS.md` 是唯一正文；模块文档只引用。
- **测试规则**：`tests/AGENTS.md` 是唯一规则源；模块文档只列相关测试入口与命令。`tests/AGENTS.md` 中尚未落地的 `unit/`、`e2e/` 目标结构视为计划，模块文档引用当前扁平布局。
- **架构与模块**：`architecture.md` 保留系统叙事与跨模块契约，本次只补 frontmatter 与模块文档链接，不重写正文；模块文档负责字段级参考、错误语义与修改指引，不重复架构中的设计理由，需要时链接到对应章节。若后续出现明显重复，再单独抽取。

## 9. 现有文档迁移

| 现状 | 去向 | 动作 |
|---|---|---|
| 根 `README.md` | 原位 | 瘦身为落地页：概览、安装、最短示例、产物速览、文档地图、许可证、版本表；详细章节分发到 docs |
| 根 `AGENTS.md` | 原位 | 更新文档链接；补 superpowers 规则；文档分层指向门户 |
| `tests/AGENTS.md` | 原位 | 保持不变，作为测试规则源；由 `modules/README.md` 链接 |
| `docs/README.md` | 重写 | 门户 + 索引 + 规范；移除 `status: spike` |
| `docs/architecture.md` | 原位 | 补 frontmatter；保留文末变更记录；正文不在本次重写（见 §8.1） |
| `docs/scope-planner.md` | `modules/partition/scope.md` | 移动并套用模块模板 |
| `config/README.md` | `modules/spec.md` + `modules/communication/runtime.md` | 规范与部署配置分流；原处留 3–5 行指针 |
| `tools/README.md` | `guides/viewer.md` | 迁移；原处留指针 |
| `communication/cc/README.md` | `modules/communication/cc.md` + `guides/deployment.md` | 构建/ABI 与运行步骤分流；原处留指针 |
| README 折叠版本表 | 根 README | 保留（暂不设 release 区） |
| `docs/superpowers/specs/2026-11-27-explicit-model-interface-design.md` | `docs/design/2026-11-27-explicit-model-interface*.md` | 拆分为契约与绑定、管线集成与验证两篇设计记录 |
| 其余 3 份 `docs/superpowers/specs/*` | 不迁移 | 停止跟踪，保留本地归档 |
| — | 新增 | `guides/{getting-started,troubleshooting}`、`modules/*`、`design/{README,TEMPLATE}` |

迁移原则：先完整搬运内容，再改写为指针；不丢失原有约束、命令与错误说明。

## 10. superpowers 处理

1. 根 `.gitignore` 增加 `.superpowers/`；将 `docs/superpowers/*` 及 4 条 `!` 例外替换为 `docs/superpowers/`。
2. `git rm --cached` 4 份已跟踪 spec；本地文件保留，历史可从旧提交找回。
3. `AGENTS.md` 增加：`.superpowers/` 与 `docs/superpowers/` 属于本地 agent 工作目录，全部忽略、不得提交；设计记录写入 `docs/design/`。
4. 后续 brainstorm/设计产物：需要长期保留时提升为 `docs/design/` 设计记录；否则留在本地工作区。

## 11. 文档规范

- frontmatter：`title`、`type`、`status`、`owner`、`created`、`updated`、`related`；`docs/**/*.md` 必填（模板文件用占位符）。
- `type`：`architecture` / `guide` / `module` / `design`。
- `status`：`active`（长期文档）、`draft`、`proposed`、`implemented`、`superseded`、`archived`。
- 命名：英文 kebab-case 文件名；中文正文；命令、代码符号、路径保持英文。
- 单一事实源：`AGENTS.md` 放约束，`docs/` 放指南与参考，代码旁 README 只留指针；同一规则只在一处维护。
- 索引：`docs/README.md` 列出全部文档；`modules/README.md` 列出模块地图；新增文档必须登记。
- 变更记录：架构与设计文档保留文末变更记录；产品级变更在根 README 版本表（暂定）；其他文档用 `updated` 与 git。
- 链接：相对路径；迁移后必须检查全部链接。
- 同步：行为变更必须同步相关模块文档/指南与测试（沿用 `AGENTS.md`）。
- 篇幅：单篇建议 ≤300 行，超出拆分。

## 12. 实施顺序

1. 基建与迁移：创建 `docs/design/` 并落本文档；重写门户；迁移 scope/config/tools/cc；留指针；更新 README 与 AGENTS.md 链接；处理 `.gitignore` 与停止跟踪。
2. 模块文档：按 `modules/README.md` 地图补齐模块文档（优先 `spec`、`communication`、`output`、`reader`）。
3. 指南：`getting-started`、`deployment`、`viewer`、`troubleshooting`；README 瘦身定稿。
4. 校验：链接检查、索引完整性、无重复规则、`git ls-files | grep -i superpower` 为空、测试不受影响。

## 13. 验收标准

- `docs/README.md` 覆盖全部文档，无孤儿；相对链接全部可达。
- `docs/` 下文档 frontmatter 完整；模块文档与源码目录一一对应并套用模板。
- `config/`、`tools/`、`cc/` 的 README 为指针，无重复正文。
- 根 README 为落地页，详细内容位于 `docs/`，文档地图完整。
- `.gitignore` 忽略 `.superpowers/` 与 `docs/superpowers/`；`git ls-files | grep -i superpower` 无输出。
- `AGENTS.md` 包含 superpowers 规则且文档链接有效。
- 文档迁移不改变代码与测试行为；现有测试照常通过。

## 14. 风险与缓解

| 风险 | 缓解 |
|---|---|
| 移动导致链接失效 | 迁移后全量链接检查；代码/文档中 grep 旧路径 |
| 搬运丢失内容 | 先抄后改指针；对照原文件逐节核对 |
| 与 AGENTS/tests 规则重复 | 明确单一事实源；文档只解释与链接 |
| 索引漂移 | 门户与模块地图强制登记；验收检查孤儿 |
| README 瘦身影响落地页 | 保留安装、最短示例、产物速览与文档地图 |
| 停止跟踪 spec 引发误解 | 文档说明本地保留、历史可找回；设计记录转 `design/` |

## 15. 构建者已定的取舍与待定项

已定（可复核）：

- 单一事实源边界见 §8.1；模块文档不复制全局不变量与测试矩阵。
- `architecture.md` 本次只加 frontmatter 与链接，不重写正文。

留待构建者决定：

- 各文档具体措辞与章节顺序。
- `config/README` 部署配置内容采用摘要 + 链接（已执行）。
- 是否增加轻量文档检查脚本（仅用标准库）作为后续增强。
- 模块文档超出篇幅时的拆分粒度。

已确认（2026-11-30，仓库维护者）：

- 4 份 superpowers spec 的内容处置：`2026-11-27-explicit-model-interface-design.md` 拆分为 [契约与绑定](2026-11-27-explicit-model-interface.md) 与 [管线集成与验证](2026-11-27-explicit-model-interface-validation.md) 两篇设计记录；其余 3 份由架构与模块文档覆盖，保留本地归档，不迁移。

## 附：术语

- caller/callee、区域（region）、契约（contract）、共享基础设施、`deployable=false` 等术语以 `architecture.md` 为准。

## 16. 实施结果（2026-11-30）

- 门户重写为 `docs/README.md`，包含两条阅读路径、全量索引、frontmatter/命名/单一事实源/链接/篇幅规范。
- `docs/design/` 建立索引、模板与本记录；`docs/modules/` 建立模块地图及 13 篇模块文档，与 `src/annc_partition` 目录一一对应。
- `docs/guides/` 建立上手、部署、查看器、排障四篇指南；根 README 收敛为落地页，`config/`、`tools/`、`cc/` README 改为指针。
- `.gitignore` 统一忽略 `.superpowers/` 与 `docs/superpowers/`；4 份已跟踪 spec 停止跟踪并保留本地副本，`git ls-files | grep -i superpower` 无输出。
- 全部相对链接检查通过；门户覆盖 `docs/` 下全部文档，无孤儿；现有测试照常通过。
- 4 份 superpowers spec 中，显式接口设计已提升为两篇 `docs/design/` 记录，其余 3 份保持本地归档，历史可从旧提交找回。

