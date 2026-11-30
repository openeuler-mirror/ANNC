---
title: 将默认通信模块适配到最新 main
status: implemented
created: 2026-11-26
tags: [annc, communication, integration, grpc, tensorflow]
related:
  - 2026-11-21-communication-module-design.md
  - ../../architecture.md
---

# 将默认通信模块适配到最新 main

## 意图

把 `feat/communication-module`（`com`）已经实现的默认通信方案完整移植到最新 `main`，替代 `main` 上基于外部声明、能力匹配和 host 调用插入的旧设计。最终实现、接口语义和验收层级以 `com` 为准，同时保留上游新增的 scope 自动规划与配置契约演进。

## 目标

- 主流程变为 `reader → partition → validate → communication → output`，每次有效两目标切分都生成并独立复核 caller/callee 通信模型。
- 引入 `AnncRemoteCall`、gRPC 协议、caller/callee 图变换、独立运行时、推理活性剪枝和通信计划 schema v2。
- 删除旧 `declared` 通信目录、外置 callee/legacy remote 路径和 Placeholder-only 成功产物，不保留双套通信语义。
- 保留 `main` 的 PartitionSpec schema v4、`spec/` 配置契约包、`-g scope --hardware` 自动规划、统一日志和 stdout 结果契约。
- 静态证据继续固定 `deployable=false`；运行时、真实通信和数值结论只能来自对应真实验证。

## 非目标与反目标

- 不启用 `feat/native-send-recv` 的原生 Send/Recv 方案。
- 不实现三目标及以上通信执行；有效三目标声明仍可解析和结构校验，但通信阶段明确失败。
- 不引入运行时 profiling、服务发现、自动重试、训练或可变状态同步。
- 不以单进程内存传输冒充跨进程验收，不把静态校验描述为可部署或数值一致。
- 不因移植通信而回退 scope 规划、schema v4 或既有日志规范。

## 方案比较与选择

1. **合并 `com` 后解决集成冲突（选定）**：保留通信模块完整历史和文件集合，在冲突处适配最新配置、scope 与日志契约。能完整覆盖旧设计，且可审计来源。
2. **逐文件复制通信目录**：操作较短，但会遗漏 `com` 对 reader、partition、validator、output、测试和文档的联动修改，容易形成两套语义并存。
3. **将 `main` 变基到 `com`**：会重写已同步的上游历史并扩大冲突面，不符合先采用上游再适配的要求。

## 集成设计

- `com` 的通信设计文档是语义权威；本文件只规定与最新 `main` 的集成方式。
- 通信目录、C++ 算子、protobuf、Python 运行时、计划/变换/独立校验和对应测试完整采用 `com`。
- `GraphPartitioner` 保留当前 `resolve/validate` 与 scope 入口，并接入 `com` 的推理活性剪枝和通信所需候选模型；不让 scope 启发式替代独立校验。
- scope 公开 Placeholder 通过 `host_required` 固定到 caller；配置适配层按物理设备合并规划分区，使 host→device→host 合法链仍只产生两个部署目标，底层放置 API 保持不变。
- `spec/` 继续负责 schema v4 和配置读取，但移除旧 `communication` 声明块及其有效 SPEC 内嵌语义；通信公开接口从 SavedModel 自动选择。
- `main.py` 在独立切分校验后始终执行通信插入，再写出连接后的模型；沿用 `main` 的模块日志、`emit_result()` 和错误输出方式。
- `output` 只写经过切分与通信独立校验的 caller/callee 产物及计划；manifest 区分结构、通信、运行时和数值状态。
- 依赖与包数据合并：保留 scope affinity 数据，同时加入 `remote = [grpcio]` 与通信 proto 包数据。
- 测试采用 `com` 的通信、契约、运行时和剪枝测试，并保留/适配上游 scope、schema v4、日志测试。旧声明通信专项测试随旧设计删除。

## 验证

- 完整运行 `python -m unittest discover -s tests -v`。
- 运行 `python tests/tools/coverage_report.py`，检查整体覆盖率和新增模块缺口。
- 通过 CLI 对合成 SavedModel 分别验证两目标成功、三目标通信明确失败、scope 入口仍可用、输出确定性与输入不可变。
- 若本机依赖允许，执行通信运行时真实跨进程测试；不能把未运行的容器、GPU、数值或部署验收标记为通过。
- 最终检查通信相关文件与 `com` 的差异只剩明确的 main 集成改动，并确认旧 `declared` 代码、配置和文档引用已清除。
