---
title: communication 运行时
type: module
status: active
owner: "@li-yancheng"
created: 2026-11-30
updated: 2026-11-30
tags: [module, runtime, deployment]
related:
  - README.md
  - cc.md
  - protocol.md
  - ../../guides/deployment.md
---

# communication 运行时

## 1. 职责与边界

`communication/runtime/` 承载部署配置解析、callee gRPC 服务、caller 算子库加载、请求/响应转换与跨进程客户端。它消费静态计划，提供进程内执行通道。

- 输入：部署 JSON、`communication-plan.json`、callee SavedModel、`libannc_remote_call.so`。
- 输出：gRPC 服务、已注册的 caller 运行时、`CallerRuntime` 与 `RemoteExecutionService`。
- 边界：本模块执行已部署模型；数值一致性与生产验收由独立执行报告承担。

## 2. 目录与关键文件

| 文件 | 角色 |
|---|---|
| `runtime/config.py` | `DeploymentConfig`、`load_deployment_config()`；严格解析部署 JSON。 |
| `runtime/operator.py` | `load_caller_runtime()`、`CallerRuntime`、`OperatorLibraryError`；加载 C++ 库并注册调用。 |
| `runtime/callee.py` | `RemoteExecutionService`、`CalleeRuntimeError`；加载 callee、恢复变量、映射 call id 并监听。 |
| `runtime/client.py` | `RemoteExecutionClient`、`RemoteCallFailed`；同步 gRPC 客户端。 |
| `runtime/wire.py` | `to_proto()`、`from_proto()`、`check_proto()`、`WireError`、`WireMessageTooLarge`。 |
| `runtime/grpc_stub.py` | 最小 gRPC 绑定与服务注册。 |
| `runtime/__main__.py` | `python -m annc_partition.communication.runtime --config PATH`。 |

## 3. 公共接口

### 3.1 部署配置

caller 示例：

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

call id 由计划生成，格式为 `call_<锚点 SHA256 前 16 位十六进制>`；部署配置的 `calls` 键从 `communication-plan.json` 的 `calls[].id` 原样复制。

callee 示例：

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

字段规则：

| 字段 | 必填 | 说明 |
|---|---|---|
| `schema_version` | 是 | 固定为 `1`。 |
| `target` | 是 | 本容器在计划中的目标 id。 |
| `communication_plan` | 是 | 计划路径；相对路径以配置文件目录为基准。 |
| `transport` | 否 | 首版只接受 `grpc`。 |
| `calls` | caller 需要 | call id → `endpoint`、`timeout_ms`、`max_message_bytes`、`security`。 |
| `callee` | callee 需要 | `listen_address`、`max_workers`、`max_message_bytes`。 |
| `saved_model` | 否 | 模型路径；省略时使用计划同目录下的 `<target>/`。 |
| `max_inflight_requests` | 否 | 正整数，缺省 `32`。 |

所有数值字段要求正整数；`security.mode` 首版只接受 `insecure`，用于受控测试网络。

### 3.2 callee

```bash
python -m annc_partition.communication.runtime --config callee.json
```

`RemoteExecutionService` 执行顺序：解析计划并校验本目标出现在 `calls[].callee`；读取 `saved_model.pb`、选择 MetaGraph，核对调用签名存在且与契约一致；加载模型并恢复变量；建立 call id → feed/fetch 不可变映射，并核对张量存在于已加载图；启动 gRPC 服务。

`GetCapabilities` 返回协议版本、计划哈希、模型哈希、call id 列表、支持 dtype、unknown shape 能力、消息上限与 `real_remote=true`。`Invoke` 校验计划哈希、call id、请求身份、输入数量、dtype 与已知 shape，执行 `Session.run`，再校验输出数量与契约。

### 3.3 caller

```python
from annc_partition.communication.plan import CommunicationPlan
from annc_partition.communication.runtime.config import load_deployment_config
from annc_partition.communication.runtime.operator import load_caller_runtime

config = load_deployment_config("deployment.json")
plan = CommunicationPlan.from_bytes(config.plan_path().read_bytes())
runtime = load_caller_runtime("libannc_remote_call.so", plan, config)
# 每个远程调用注册完成后导入 caller SavedModel
```

`load_caller_runtime()` 的检查顺序：库文件存在；本目标在计划中作为 caller；配置 call 集合与计划 call 集合完全一致；`tf.load_op_library()` 成功；逐个通过 `AnncRemoteConfigureCall` 注册计划哈希、目标、call id、endpoint、超时与消息上限；默认执行 `GetCapabilities` 握手并核对每个 callee 暴露的 call id。

`CallerRuntime` 记录 `library_path`、`library`、`plan_sha256` 与 `call_ids`；进程级运行时与 TF kernel 共享。

### 3.4 线值转换

- `to_proto(value)` / `from_proto(proto)` 基于 TensorFlow 张量转换，失败抛 `WireError`。
- `check_proto(proto, dtype, shape, where)` 校验 dtype、wire 矩阵与已知 rank/维；unknown rank 契约接受任意运行时 rank。
- `proto_size(proto)` 与 `max_message_bytes` 配合，超限抛 `WireMessageTooLarge`。

## 4. 不变量与跨模块约束

- endpoint、凭证、超时与消息上限只存在于部署配置；计划、SavedModel 与产物保持部署无关。
- 配置的 call 集合必须与计划中本目标的 caller call 集合精确一致；缺失与多余都拒绝。
- 计划哈希在握手中核对；callee 只服务计划登记的 call id。
- 失败不本地回退、不返回部分输出；错误以 gRPC 状态返回。
- callee 使用 TF1 `Session` 语义加载与执行，变量在加载期恢复；请求间不共享可变训练状态。
- 数值结论由真实双容器执行报告承担，握手成功与单次请求成功只证明通道可用。

## 5. 修改与扩展指引

- 新增部署字段：同步 `config.py` 的允许键集合、`to_json_dict()`、本文件与 [deployment](../../guides/deployment.md)。
- 扩展传输：在 `transport` 校验、C++ 传输工厂与 `client.py` 中同步实现，保持计划无环境字段。
- 扩展 wire dtype：先更新 `plan.SUPPORTED_DTYPES`，再同步 `wire.py`、callee 输入输出校验与通信复核。
- 调整握手：保持计划哈希与 call 集合核对，补 `tests/test_communication_runtime.py`。

## 6. 测试与验证

| 测试文件 | 覆盖内容 |
|---|---|
| `tests/test_communication_runtime.py` | 部署配置全部分支、运行时加载、线协议转换、错误映射；默认执行，无环境变量门控。 |
| `tests/test_communication.py` | 计划、调用契约与运行时输入的一致性；gRPC loopback 在 `RemoteLoopbackTests` 中由 `ANNC_PARTITION_TEST_REMOTE=1` 开启。 |

```bash
python -m unittest tests.test_communication_runtime -v
ANNC_PARTITION_TEST_REMOTE=1 \
  python -m unittest tests.test_communication.RemoteLoopbackTests -v
```

`ANNC_PARTITION_TEST_REMOTE=1` 开启 gRPC loopback；算子库加载由 `tests/test_communication.py` 的 DLRM 用例在 `ANNC_PARTITION_OP_LIBRARY` 指定时覆盖。环境变量与跳过规则见 [tests/AGENTS.md](../../../tests/AGENTS.md)。

## 7. 关联项

- 通信契约：[communication/README.md](README.md)。
- 算子构建与 ABI：[cc.md](cc.md)。
- 协议消息：[protocol.md](protocol.md)。
- 部署步骤与版本兼容：[deployment](../../guides/deployment.md)。
