---
title: 部署指南
type: guide
status: active
owner: "@li-yancheng"
created: 2026-11-30
updated: 2026-11-30
tags: [guide, deployment, grpc]
related:
  - ../README.md
  - getting-started.md
  - troubleshooting.md
  - ../modules/communication/runtime.md
---

# 部署指南

本指南覆盖 caller 与 callee 两个容器的部署、gRPC 通道、版本兼容与交付检查。配置字段的权威定义见 [runtime 模块](../modules/communication/runtime.md)，算子构建见 [cc 模块](../modules/communication/cc.md)。

## 1. 交付物

一次成功运行产出：

```text
out-connected/
├── cpu/                       # caller SavedModel
├── gpu/                       # callee SavedModel
├── communication-plan.json
├── partition-spec.json
├── validation-report.json
├── partition-graph.json
└── output-manifest.json
```

部署需要把 `out-connected/cpu/` 分发到 caller 容器、`out-connected/gpu/` 分发到 callee 容器，并让两侧共享同一份 `communication-plan.json`。计划身份取计划序列化字节的 SHA256（`CommunicationPlan.sha256()`），并记录在 `output-manifest.json` 的 `communication.plan_sha256`；`communication-plan.json` 本身不含该字段。

## 2. 拓扑与职责

```text
caller 容器                          callee 容器
─────────────                        ─────────────
caller SavedModel                    callee SavedModel
libannc_remote_call.so               python -m annc_partition.communication.runtime
deployment.json（calls）              deployment.json（callee）
        │                                     ▲
        └──────── gRPC over TCP ─────────────┘
```

- caller 负责公开签名、图内 `AnncRemoteCall` 与出站调用。
- callee 负责调用签名、变量恢复与 `Session.run` 执行。
- endpoint、超时与凭证只存在于两侧各自的部署 JSON。

## 3. callee 部署

1. 复制 `gpu/` 目录与 `communication-plan.json` 到 callee 容器。
2. 编写部署配置：

```json
{
  "schema_version": 1,
  "target": "gpu",
  "communication_plan": "communication-plan.json",
  "transport": "grpc",
  "callee": {
    "listen_address": "0.0.0.0:50051",
    "max_workers": 32,
    "max_message_bytes": 67108864
  }
}
```

3. 启动服务：

```bash
python -m annc_partition.communication.runtime --config callee.json
```

启动阶段依次校验：本目标出现在计划的 `calls[].callee`；`saved_model.pb` 可解析；调用签名存在且与契约一致；加载模型并恢复变量；建立 call id 到 feed/fetch 的映射并核对张量存在；gRPC 服务绑定 `listen_address`。`saved_model` 省略时使用计划同目录下的 `<target>/`。

## 4. caller 部署

1. 复制 `cpu/`、`communication-plan.json` 与已构建的 `libannc_remote_call.so` 到 caller 容器。
2. 编写部署配置：

```json
{
  "schema_version": 1,
  "target": "cpu",
  "communication_plan": "communication-plan.json",
  "transport": "grpc",
  "calls": {
    "call_9f3c2a71b8d4e650": {
      "endpoint": "dns:///gpu:50051",
      "timeout_ms": 5000,
      "max_message_bytes": 67108864,
      "security": {"mode": "insecure"}
    }
  },
  "max_inflight_requests": 32
}
```

call id 由计划生成，格式为 `call_<锚点 SHA256 前 16 位十六进制>`。部署配置的 `calls` 键从 `communication-plan.json` 的 `calls[].id` 原样复制，集合与计划中的 caller call 完全一致。

3. 在导入 caller SavedModel 之前完成算子加载与注册：

```python
from annc_partition.communication.plan import CommunicationPlan
from annc_partition.communication.runtime.config import load_deployment_config
from annc_partition.communication.runtime.operator import load_caller_runtime

config = load_deployment_config("deployment.json")
plan = CommunicationPlan.from_bytes(config.plan_path().read_bytes())
runtime = load_caller_runtime("libannc_remote_call.so", plan, config)
# 注册与握手完成后导入 caller SavedModel
```

`load_caller_runtime()` 校验配置 call 集合与计划完全一致，逐个注册 endpoint、超时与消息上限，并执行 `GetCapabilities` 核对 callee 暴露的 call id。`security.mode=insecure` 用于受控测试网络；生产环境通过外层网络策略与传输设施加固。

## 5. 版本兼容矩阵

| 组件 | 要求 |
|---|---|
| Python | 3.11+ |
| TensorFlow | 2.20.x，caller 算子与 callee 模型使用同一版本线。 |
| 算子 ABI | 算子、TensorFlow、Protobuf、TensorFlow Serving 使用同一 ABI；`libtensorflow_framework.so.2` 来自同一 wheel。 |
| `protoc` | 与 TensorFlow wheel 附带的 Protobuf 头一致；多版本环境用 `-DANNC_PROTOC_EXECUTABLE` 指定。 |
| 计划 schema | caller 与 callee 使用同一份 `communication-plan.json`，schema 版本为 2。 |
| 协议版本 | `protocol_version=1`；两侧在 `GetCapabilities` 与 `Invoke` 中核对。 |
| 配准字段 | `communication_plan_sha256`、`call_id`、`request_id`、输入输出数量与 dtype 双向核对。 |

升级流程：先发布兼容的算子库与 callee，再更新 caller 计划与模型；两侧计划哈希不一致时握手失败，部署回滚到上一组一致产物。

## 6. 运行验证

1. callee 启动日志显示监听地址与 call id 列表。
2. caller `load_caller_runtime()` 返回的 `call_ids` 与计划一致。
3. 一次推理请求成功返回，输出数量、dtype 与已知 shape 符合契约。
4. 记录模型、计划、输入摘要与比较规则，形成绑定同一产物哈希的执行报告。

握手成功与单次请求成功证明通道可用；数值一致性、性能与生产可部署性由独立执行报告判定。

## 7. 失败处理

| 现象 | 处理 |
|---|---|
| `AnncRemoteCall library not found` | 核对算子库路径与容器挂载。 |
| `deployment calls must cover caller calls exactly` | 补齐或删除 `calls` 条目，使集合与计划一致。 |
| `callee does not expose calls` | 核对 callee 计划与模型版本，重启 callee。 |
| `communication plan schema_version must be 2` | 两侧统一到同一次切分产物。 |
| `FAILED_PRECONDITION` | 按消息区分：无 gRPC 构建在注册期报 `built without the gRPC transport`；callee 在协议版本、计划哈希、call id 或模型加载状态不匹配时返回对应原因。 |
| `dtype ... differs from contract` | 核对入口数据与模型签名 dtype。 |
| `message exceeds` 类错误 | 提高 `max_message_bytes` 或缩小批次。 |

更多诊断路径见 [排障指南](troubleshooting.md)。

## 8. 关联项

- 部署配置字段：[runtime 模块](../modules/communication/runtime.md)。
- 算子构建与 ABI：[cc 模块](../modules/communication/cc.md)。
- 协议消息：[protocol 模块](../modules/communication/protocol.md)。
- 静态结论边界：[架构设计](../architecture.md) §9。
