---
title: AnncRemoteCall C++ 算子
type: module
status: active
owner: "@li-yancheng"
created: 2026-11-30
updated: 2026-11-30
tags: [module, cpp, operator]
related:
  - README.md
  - runtime.md
  - protocol.md
  - ../../guides/deployment.md
---

# AnncRemoteCall C++ 算子

## 1. 职责与边界

`communication/cc/` 提供图内远程调用算子：一个 stateful TF op、一个传输 SPI 与 gRPC 传输实现。算子承载调用契约与传输路由，端点与凭证由调用方进程通过 C API 注册。

- 输入：TF 图执行时的输入张量、注册的 endpoint、计划哈希。
- 输出：与契约顺序一致的有序输出张量。
- 边界：本目录提供二进制算子；部署配置解析、caller 加载与 callee 服务由 [runtime.md](runtime.md) 承担。

## 2. 目录与关键文件

| 文件 | 角色 |
|---|---|
| `cc/remote_call_op.cc` | `AnncRemoteCall` stateful op 注册、属性校验与 kernel 实现。 |
| `cc/communication_runtime.cc/.h` | 进程级注册表：call id、endpoint、超时、消息上限与计划哈希。 |
| `cc/runtime_c_api.cc` | 导出 `AnncRemoteConfigureCall()` 与 `AnncRemoteReset()`。 |
| `cc/remote_call_transport.h` | 传输 SPI。 |
| `cc/grpc_transport.cc` | gRPC 传输与 `GetCapabilities` 握手。 |
| `cc/grpc_transport_stub.cc` | 无 gRPC 构建时的占位传输，注册调用返回 `FAILED_PRECONDITION`。 |
| `cc/serving_preload_compat.cc`、`cc/serving_preload_startup.cc` | TF Serving 预加载兼容层。 |
| `cc/transport_factory.h` | 传输工厂声明。 |
| `cc/CMakeLists.txt` | 构建定义与 TF/gRPC/Protobuf 依赖探测。 |

## 3. 公共接口

### 3.1 C API

```c
int AnncRemoteConfigureCall(const char* plan_sha256, const char* target,
                            const char* call_id, const char* endpoint,
                            int timeout_ms, unsigned long long max_message_bytes,
                            char** error);
void AnncRemoteReset(void);
```

- `AnncRemoteConfigureCall` 注册一次调用的计划哈希、目标、call id、endpoint、超时与消息上限；成功返回 `0`，失败返回非零并通过 `error` 输出诊断。
- `AnncRemoteReset` 清空进程级注册表，用于测试与重启场景。

Python 侧封装为 `load_caller_runtime()`，见 [runtime.md](runtime.md)。

### 3.2 构建

前置条件：Python 3.11 与 TensorFlow 2.20（头文件与 `libtensorflow_framework.so.2` 来自 wheel）、CMake 3.20+、C++17 编译器、`protoc`；默认构建还需要 gRPC C++ 与 Protobuf 开发包。

```bash
cmake -S src/annc_partition/communication/cc -B build/annc-remote-call \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build/annc-remote-call -j
```

产物为 `build/annc-remote-call/libannc_remote_call.so`。

无 gRPC 开发包时可关闭传输并验证 TF 侧编译：

```bash
cmake -S src/annc_partition/communication/cc -B build/annc-remote-call-nogrpc \
  -DANNC_ENABLE_GRPC=OFF
cmake --build build/annc-remote-call-nogrpc -j
```

该构建注册的调用返回 `FAILED_PRECONDITION`。

### 3.3 版本匹配

- 算子、TensorFlow、Protobuf 与 TensorFlow Serving 的 ABI 必须一致。
- 仅链接 wheel 内 `libtensorflow_framework.so.2` 的构建对应轻量 caller 容器，其兼容性以实际加载验证为准。
- `protoc` 必须匹配 TensorFlow wheel 附带的 Protobuf 头；系统 `protoc` 更新时通过 `-DANNC_PROTOC_EXECUTABLE=/path/to/protoc` 显式指定。
- 构建默认启用 `_GLIBCXX_USE_CXX11_ABI=1`，与 TF 官方 wheel 的 ABI 对齐。

## 4. 不变量与跨模块约束

- endpoint 与凭证只存在于部署配置，算子二进制、模型与计划保持部署无关。
- 每次调用必须绑定计划哈希；注册表按 call id 索引，重复注册按配置语义处理。
- 输出数量、顺序、dtype 与已知 shape 由 kernel 在写出前校验；失败以 TF 错误返回，调用方不本地回退。
- 无 gRPC 构建保持可加载，`AnncRemoteConfigureCall` 在注册阶段返回 `FAILED_PRECONDITION` 并携带 `AnncRemoteCall was built without the gRPC transport` 诊断。
- 算子库路径与 ABI 匹配由部署方保证；本地仓库门禁只覆盖 Python 契约与默认跳过的 loopback。

## 5. 修改与扩展指引

- 新增 C API：在 `runtime_c_api.cc` 导出并使用 `extern "C"`，同步 `operator.py` 的 `argtypes` 与本文件。
- 扩展传输：实现 `RemoteCallTransport` 并在 `transport_factory.h` 选择，保持计划无环境字段。
- 调整协议：先改 [protocol.md](protocol.md) 对应的 `.proto`，再同步 `grpc_transport.cc`、Python `grpc_stub.py` 与 wire 转换。
- 调整构建选项：更新 `CMakeLists.txt` 与本文件“构建”“版本匹配”两节，并同步 [deployment](../../guides/deployment.md)。

## 6. 测试与验证

| 测试文件 | 覆盖内容 |
|---|---|
| `tests/test_communication.py` | gRPC loopback（`ANNC_PARTITION_TEST_REMOTE=1` 开启）；DLRM 用例在 `ANNC_PARTITION_OP_LIBRARY` 指定算子库时调用 `tf.load_op_library` 并加载 caller。 |
| `tests/test_communication_runtime.py` | 部署配置、运行时契约、wire 转换。 |

```bash
python -m unittest tests.test_communication tests.test_communication_runtime -v
ANNC_PARTITION_TEST_REMOTE=1 \
  python -m unittest tests.test_communication.RemoteLoopbackTests -v
ANNC_PARTITION_TEST_DLRM=/path/to/saved_model.pb \
  ANNC_PARTITION_OP_LIBRARY=/path/libannc_remote_call.so \
  python -m unittest tests.test_communication.DlrmCommunicationTests -v
```

算子库在用户提供的服务器上构建与验证；本地默认门禁覆盖 Python 契约、图变换与默认跳过的 loopback，算子库加载由 DLRM 用例在 `ANNC_PARTITION_OP_LIBRARY` 指定时覆盖。规则见 [tests/AGENTS.md](../../../tests/AGENTS.md)。

## 7. 关联项

- caller 加载与握手：[runtime.md](runtime.md)。
- 线协议：[protocol.md](protocol.md)。
- 双容器部署：[deployment](../../guides/deployment.md)。
- 系统运行时分层：[架构设计](../../architecture.md) §8。
