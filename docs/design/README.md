---
title: 设计记录索引
type: design
status: active
owner: "@li-yancheng"
created: 2026-11-30
updated: 2026-11-30
tags: [design, adr]
related:
  - ../README.md
  - TEMPLATE.md
---

# 设计记录

本目录保存跨模块、可审计、长期有效的设计决策记录。每条记录回答三个问题：当时面对什么约束、比较了哪些方案、最终采用什么以及如何验收。

## 何时写入

- 跨模块契约、目录结构、公开接口或产物格式的变更。
- 存在多个可行方案，需要留下取舍依据的决策。
- 已被否决、但后续仍需避免重复讨论的方案。
- 影响交付流程、运行时部署或文档体系的约定。

局部缺陷修复、格式调整和单文件重构直接通过 Git 历史表达，不单独建立设计记录。

## 命名与状态

- 文件名：`YYYY-MM-DD-<topic>.md`，英文 kebab-case，`topic` 概括决策主题。
- `type` 固定为 `design`。
- `status` 取值：`draft`（草稿）、`proposed`（待评审）、`implemented`（已落地）、`superseded`（被后续记录取代）、`archived`（不再适用）。
- 一条记录只承载一个决策主题；主题扩展时新增记录，并在旧记录 `related` 中互相链接。

## 维护规则

- 决策落地后把 `status` 改为 `implemented`，并在正文补齐实际实施结果与验收证据。
- 记录发布后保持结论稳定；修订限定在澄清表述、补充证据和更新链接，`updated` 同步更新。
- 决策被取代时，在原记录 frontmatter 标注 `superseded`，并链接新记录；新记录承担现行结论。
- 每条记录必须登记在 [文档门户](../README.md) 的索引中。

## 模板

新建记录时复制 [TEMPLATE.md](TEMPLATE.md)，保留章节顺序，按主题删减空章节。

## 索引

| 记录 | 状态 | 主题 |
|---|---|---|
| [显式接口：契约与绑定](2026-11-27-explicit-model-interface.md) | implemented | `model.interface` 配置契约、已解析接口对象与前置图绑定。 |
| [显式接口：管线集成与验证](2026-11-27-explicit-model-interface-validation.md) | implemented | 活性剪枝、通信重写、独立校验、审计与验收。 |
| [文档体系设计](2026-11-30-documentation-system-design.md) | implemented | 单一门户、模块文档与源码目录对应、superpowers 工作目录清理 |
