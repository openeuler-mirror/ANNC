---
title: annc_partition 文档索引
status: spike
owner: "@li-yancheng"
created: 2026-11-02
tags: [annc, spike]
related:
  - architecture.md
  - ../README.md
---

# 文档索引

核心设计页与通信算子构建说明。

| 文档 | 用途 |
|---|---|
| [架构设计](architecture.md) | 目标、样本事实、人工切分边界、算子支持口径、inspect、切分与通信模块设计及演进路线 |
| [自动 scope 规划](scope-planner.md) | 模拟硬件、scope 分析、设备放置、caller/callee 配置适配与重放 |
| [通信算子构建](../src/annc_partition/communication/cc/README.md) | `AnncRemoteCall` 的 CMake 构建、caller 启动与线协议兼容约束 |
| [README](../README.md) | 安装、命令和当前能力 |

## Changelog

| 变更总结 | 时间 | 修改人 |
|---|---|---|
| 初始化文档 | 2026-11-02 | @li-yancheng |
| 收敛为单一穿刺设计页 | 2026-11-11 | @codex |
| 补充启发式切分模块预留入口 | 2026-11-12 | @codex |
| 设计页更名为架构设计（architecture.md），同步索引 | 2026-11-18 | @li-yancheng |
| 项目更名为 annc_partition，文档标题与包路径引用同步 | 2026-11-19 | @li-yancheng |
| 增加通信算子构建文档索引，同步通信模块与运行时说明 | 2026-11-21 | @li-yancheng |
| 增加自动 cost 规划页，记录 seed、割边生长与边界修复规则 | 2026-11-28 | @li-yancheng |
