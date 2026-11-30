---
title: 远程调用线协议
type: module
status: active
owner: "@li-yancheng"
created: 2026-11-30
updated: 2026-11-30
tags: [module, protocol, grpc]
related:
  - README.md
  - runtime.md
  - cc.md
---

# 远程调用线协议

## 1. 职责与边界

`communication/proto/` 定义 caller 与 callee 之间的版本化 gRPC 协议：能力查询与单次调用。协议承载计划身份、call id、请求身份与有序张量，端点与凭证留在部署配置。

- 输入：服务实现与客户端调用参数。
- 输出：生成 Python/C++ protobuf 与 gRPC 绑定；运行时消息类型。
- 边界：本目录定义消息与服务；传输实现、配置解析与执行语义由 [runtime.md](runtime.md) 与 [cc.md](cc.md) 承担。

## 2. 目录与关键文件

| 文件 | 角色 |
|---|---|
| `proto/annc_remote.proto` | 协议源文件，包名 `annc.remote.v1`。 |
| `proto/annc_remote_pb2.py` | Python protobuf 绑定。 |
| `proto/vendor/` | 构建所需的 `tensorflow/core/framework/tensor.proto` 副本。 |
| `runtime/grpc_stub.py` | 最小 gRPC 绑定与服务注册，支撑无生成桩的调用路径。 |

## 3. 公共接口

### 3.1 消息

| 消息 | 字段 | 语义 |
|---|---|---|
| `InputTensor` | `name`、`tensor` | 一次输入张量；名称用于诊断并与计划核对。 |
| `OutputTensor` | `name`、`tensor` | 一次输出张量；名称用于诊断并与计划核对。 |
| `GetCapabilitiesRequest` | `protocol_version`、`communication_plan_sha256` | 能力查询。 |
| `GetCapabilitiesResponse` | `protocol_version`、`communication_plan_sha256`、`model_sha256`、`call_ids`、`dtypes`、`supports_unknown_shape`、`supports_cancel`、`max_message_bytes`、`real_remote` | 服务能力与产物身份。 |
| `InvokeRequest` | `protocol_version`、`communication_plan_sha256`、`call_id`、`request_id`、`deadline_unix_nanos`、`inputs` | 单次调用。 |
| `InvokeResponse` | `protocol_version`、`communication_plan_sha256`、`call_id`、`request_id`、`outputs` | 单次响应。 |

### 3.2 服务

```proto
service RemoteExecution {
  rpc GetCapabilities(GetCapabilitiesRequest)
      returns (GetCapabilitiesResponse);
  rpc Invoke(InvokeRequest) returns (InvokeResponse);
}
```

## 4. 不变量与跨模块约束

- 列表位置是参数顺序的唯一权威；`name` 用于诊断与计划核对。
- 每个请求与响应携带 `communication_plan_sha256`；caller 与 callee 在服务端与客户端双向核对。
- `request_id` 由 `new_request_id()` 生成，响应原样回传，用于匹配与诊断。
- `TensorProto` 保留运行时 dtype 与 shape；静态计划 shape 不因运行时值改写。
- `deadline_unix_nanos` 为调用截止时间；传输超时与消息上限来自部署配置。
- `supports_unknown_shape` 声明 unknown rank 的传输能力；契约 shape 为 `null` 时接受任意运行时 rank。
- 协议版本与计划版本独立演进：`protocol_version` 管消息兼容，计划 `schema_version` 管契约结构。

## 5. 修改与扩展指引

- 新增字段：在 `.proto` 分配新字段号，同步 `annc_remote_pb2.py` 生成、`wire.py` 转换与两侧校验。
- 新增 RPC：扩展 service 与 `grpc_stub.py`，同步 [cc.md](cc.md) 的传输实现。
- 版本升级：保留旧字段号，新增版本分支，并在 [runtime.md](runtime.md) 的握手检查中显式核对。
- 调整 vendor proto：与 TensorFlow wheel 的 Protobuf 版本保持一致，重建 C++ 生成物。

## 6. 测试与验证

| 测试文件 | 覆盖内容 |
|---|---|
| `tests/test_communication_runtime.py` | 消息往返、wire 转换、dtype/shape 校验、错误映射。 |
| `tests/test_communication.py` | 计划与协议字段的一致性、gRPC loopback（默认跳过）。 |

```bash
python -m unittest tests.test_communication_runtime -v
ANNC_PARTITION_TEST_REMOTE=1 python -m unittest tests.test_communication -v
```

## 7. 关联项

- 运行时握手与请求校验：[runtime.md](runtime.md)。
- C++ gRPC 传输：[cc.md](cc.md)。
- 计划字段与哈希：[communication/README.md](README.md)。
- 双容器部署：[deployment](../../guides/deployment.md)。
