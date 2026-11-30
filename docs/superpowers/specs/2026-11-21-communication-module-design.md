---
title: 默认通信模块与跨进程执行设计
status: implemented
created: 2026-11-21
tags: [annc, communication, remote-call, grpc, tensorflow, saved-model]
related:
  - ../../architecture.md
  - 2026-11-19-multi-target-partition-spec-design.md
  - ../../../AGENTS.md
---

# 默认通信模块与跨进程执行设计

## 1. 目标

通信模块把两目标 `ValidatedPlan` 转换为 caller/callee 模型对。caller 是原模型唯一公开入口，图内一次 `AnncRemoteCall` 对应一次完整远程区域执行。CLI 每次运行都执行该转换，不再提供 Placeholder-only 产物。

首版证明两个独立进程或容器之间的真实张量通信、目标模型执行与结果返回，不以单进程内存传递代替验收。静态转换本身不证明部署或数值一致。

## 2. 范围

支持：

- 一个 host caller 与一个非 host callee；
- 一个或多个无环调用区域；
- 区域级有序多输入、多输出、非零端口和 fan-out；
- 从整图 SavedModel 自动生成两份模型；
- C++ `AnncRemoteCall`、gRPC 请求/响应和独立 callee Session；
- 同源只读变量快照恢复。

不支持：

- legacy 远程调用桩、`partition.remote`、外置 callee 和人工跨图绑定；
- 独立通信请求或接口映射文件；
- Placeholder-only 静态产物；
- 三目标及更多 callee 的执行编排；
- 训练、跨容器可变状态同步、自动 batching、重试、服务发现和生产级高可用。

三目标的声明、解析与独立校验保留，后续扩展多 callee 时复用。

## 3. 三层边界

1. **调用契约**：`CommunicationPlan` 描述区域、输入输出、消费者、dtype/shape 和稳定身份，不含部署地址。
2. **图内算子**：`AnncRemoteCall` 把一次有序调用接入 TensorFlow 生命周期，不暴露 gRPC 类型。
3. **传输实现**：`RemoteCallTransport` 首版使用 gRPC，后续可增加共享内存或其他 RPC，不改变计划与算子语义。

```text
client
  │ original public signature
  ▼
caller Session
  │ host compute → AnncRemoteCall
  ▼
RemoteCallTransport.Invoke
  │ versioned gRPC request
  ▼
callee RemoteExecutionService
  │ contract validation → Session.run(feeds, fetches)
  ▼
ordered outputs → caller → public outputs
```

## 4. 自动公开接口

公开接口来自模型，而不是额外配置：

- 优先选择 `serving_default`；
- 没有该名称时接受唯一 SignatureDef；
- 零签名或多个非默认签名报错；
- 输入必须是 Placeholder 或 PlaceholderWithDefault；
- 引用必须规范化为显式端口；
- dtype/shape 可来自图节点或签名，未知秩和未知维度保持 unknown。

CLI 在分区前始终按公开签名做推理活性剪枝，防止死训练更新污染共享基础设施。源模型、变量和原始字节不变。

## 5. 计划与图重写

非 host 区域按内部数据边形成弱连通分量。每个区域产生一个稳定 call id 和一组有序输入输出。列表位置是线协议和算子端口的权威顺序，逻辑名用于诊断与复核。

caller 删除 callee 计算，以 stateful `AnncRemoteCall` 接回消费者并重建公开签名。callee 为输入生成 Placeholder，为输出生成 Identity 别名，并重建 `annc_remote_<call-id>` 签名。原 NodeDef.device 除通信必需修改外保持不变。

通信计划 schema v2 包含：

- 原图与 PartitionSpec 哈希；
- 自动选择的公开接口；
- 调用区域及稳定 anchor；
- caller/callee、call id、节点名与签名名；
- 有序张量契约、dtype/shape、证据和消费者；
- generated callee 身份。

schema v2 不包含 legacy `origin.kind`、`origin.node`、external callee、endpoint、凭证、超时或传输名称。

独立复核重新计算区域覆盖、区域 DAG、边界映射、端口、dtype/shape、调用属性、签名和引用完整性，不信任转换器的成功标记。

## 6. 算子与线协议

`AnncRemoteCall` 接受变长输入列表并产生变长输出列表，属性包括 call id、计划哈希、输入输出类型和输出 shape。算子标记为 stateful，首版提供同步 CPU kernel。

kernel 从进程级 `CommunicationRuntime` 获取传输实例，生成 request id，按序调用 `Invoke`，校验响应身份、输出数量、dtype 和已知 shape 后写回 TensorFlow 输出。任何失败都会使整个算子失败，不发布部分结果。

gRPC v1 提供 `GetCapabilities` 与 `Invoke`。TensorProto 保留实际 dtype 和运行时 shape。首版支持 dense float32、int32、int64、bool 和 string；resource、variant 与未列入矩阵的 dtype 明确拒绝。默认不重试、不启用透明压缩，消息上限必须显式配置。

## 7. 生命周期与错误语义

callee 启动时核对计划、加载模型、恢复变量并建立固定 call id 到 feed/fetch 的映射，初始化后才监听。caller 先加载 ABI 匹配的算子库并注册全部调用，完成能力握手后再导入 caller。

endpoint、超时和消息上限只来自部署配置。计划或 call id 不匹配、输入不符合契约、连接失败、超时和 TensorFlow 执行错误均显式传播；caller 不在本地执行 callee 子图。

同源变量快照只支持只读推理，不表示跨请求可变状态一致。每个 callee Session 可处理有界并发只读请求，超过并发上限返回 `RESOURCE_EXHAUSTED`。

## 8. 产物与验收

静态输出包含 caller/callee SavedModel、通信计划、切分配置、校验报告、图拓扑和 manifest。manifest 固定 `deployable=false`，区分：

- `partition_validated`；
- `communication_validated`；
- `runtime_ready`；
- `numerically_validated`。

验收按层级执行：

1. 离线单元与 CLI 测试；
2. 两进程真实 gRPC 数值比较；
3. 两容器隔离网络、停止 callee 无回退与恢复；
4. 物理 GPU callee 的设备 trace 与同输入数值比较；
5. 如需 TF Serving，单独验证自定义算子 ABI 与部署行为。

执行报告必须绑定模型、计划、算子库和输入哈希，记录实际设备、request id、比较规则及结果。进程启动、握手或一次请求成功均不能单独冒充数值验收或生产部署。

## 9. 多 callee 演进

三目标及更多目标复用现有 PartitionSpec、调用区域和计划身份。扩展时需要增加多 callee 部署单元、调用级 endpoint、嵌套区域 DAG、错误恢复和逐调用数值证据。该能力未完成前，CLI 对三目标明确报错，不生成静态替代模型。
