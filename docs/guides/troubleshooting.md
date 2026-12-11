---
title: 排障指南
type: guide
status: active
owner: "@li-yancheng"
created: 2026-11-30
updated: 2026-12-10
tags: [guide, troubleshooting]
related:
  - getting-started.md
  - deployment.md
  - ../modules/cli.md
  - ../modules/validate.md
---

# 排障指南

本指南按阶段汇总常见失败、诊断入口与处理方式。退出码 `2` 表示参数或阶段失败，诊断全部写 stderr；`-v` 附带完整校验报告，`-vv` 追加模块调试日志。

## 1. 诊断入口

```bash
annc-partition model/saved_model.pb -c spec.json -o out -v
```

- 默认级别输出各模块 warning 与错误。
- `-v` 输出阶段摘要，失败时附带 `validation-report.json` 的完整内容。
- `-vv` 输出候选、区域、计划与写出细节。
- 所有日志行以 `[annc]` 开头；stdout 只承载成功 NOTICE。

## 2. 输入与模型

| 诊断 | 原因 | 处理 |
|---|---|---|
| `file not found` | 模型路径不存在。 | 核对路径与挂载。 |
| `not a SavedModel protobuf` | 文件不是 SavedModel。 | 使用导出的 `saved_model.pb`。 |
| `no MetaGraphDef` | 输入为 GraphDef-only。 | 从完整 SavedModel 目录导出。 |
| `multiple MetaGraphDefs; select one with tags` | 多 MetaGraph 且未声明 tags。 | 在 `model.tags` 显式给出 tags。 |
| `no MetaGraphDef matches tags` | tags 与模型不一致。 | 用 `inspect` 或导出脚本确认 tags。 |
| `TensorFlow 2.20 is required` | 环境缺少 TF。 | `pip install -e ".[tf]"`。 |

### 2.1 硬件 SPEC（scope）

| 诊断片段 | 原因 | 处理 |
|---|---|---|
| `hardware requires schema_version 1 and cpu/xpu/communication` | Hardware 结构或版本不符合 rich v1。 | 参考 [Hardware 模块](../modules/hardware.md) 与 `config/hardware/` 中的示例。 |
| `hardware requires at least one CPU device` | 未声明 CPU 设备。 | 至少声明一个 CPU，并用 `host_device_id` 指定入口（多 CPU 时必填）。 |
| `unsupported_topology: Scope requires physical_node_id for every device` | 有设备没有机器归属。 | 为每个 CPU/GPU 设备提供 `physical_node_id`。 |
| `unsupported_topology` / `unsupported_joint_topology` | 设备布局或联合割树链路不受支持。 | 使用单机 CPU/GPU 或入口 CPU-A↔CPU-B↔GPU-B 双向树；额外直达连接的具体候选结果需结合 trace 记录。 |
| `no_compatible_candidate` | 有限模式或远端工作见证未找到结构合法候选，也可能包含不支持的联合割回合。 | 核对请求 frontier、硬约束与实际路由；库调用保留 `ScopePlanningError.trace`，不能据此断言全局不可行。 |

## 3. 配置（PartitionSpec）

| 诊断片段 | 处理 |
|---|---|
| `model.graph_sha256 does not match` | 用 `sha256sum saved_model.pb` 重算并更新配置。 |
| `model.tags must be given` | 多 MetaGraph 模型需在 `model.tags` 显式给出去重后的 tag 集合。 |
| `unknown partition fields ['remote']` | 删除已移除的 `partition.remote`。 |
| `node ... references unknown` | 修正节点或 scope 名称。 |
| `overlapping device groups` | 同一计算节点出现在多个设备组或 target 中。 | 调整 `devices[].units`，确保节点只归属一个设备组。 |
| `compute node(s) are not covered` | 有计算节点未由任何设备组显式声明。 | 在对应 target 的 `devices[].units` 中补充 node 或 scope 单元。 |
| `target must match` / `is reserved` | 目标 id 使用小写字母开头，避开 `shared`、`remote`、`model`。 |
| `partition.host ... must name a declared target` | `host` 取 `targets` 中的 id。 |
| `supports exactly two targets` | 当前通信生成两个目标；多 callee 留待扩展。 |
| `requires serving_default or exactly one SignatureDef` | 提供默认签名或唯一签名；零签名模型改用 `model.interface`。 |
| `model.interface is only valid when ...` | 已有签名时删除 `model.interface`。 |
| `public inputs must be placeholders` | 接口输入指向 Placeholder 或 PlaceholderWithDefault。 |
| `declares ... but the graph observes` | 修正声明的 dtype 或 shape。 |
| `<契约文件>: ...` / `io takes either output_dtypes or output_types_attr` / `are not TensorFlow dtype names` / `contract describes ... more than once` | 按 [spec 模块](../modules/spec.md) §3.9 修正 customop 契约；消息以出错的契约文件名开头。 |
| `OutputTypes [...] differ from the contract [...]` | 节点自带的 dtype 与契约矛盾；以图为准修正或删除该算子的契约。 |
| `io.output_types_attr ... names an attribute the node does not carry` | 契约写错了属性名，或该节点没有这个属性：改成节点上实际存放输出类型的属性名，或改用 `io.output_dtypes` 写固定类型。 |
| `io.output_types_attr ... does not carry a dtype` | 所指属性不是类型；按节点实际属性修正契约。 |

字段定义与当前解析规则见 [spec 模块](../modules/spec.md)。加载器只接受 PartitionSpec v6。

## 4. 切分与独立校验

`validation-report.json` 的 `errors` 按 `code` 排序。常见诊断码与处理：

| 诊断码 | 处理 |
|---|---|
| `coverage` / `overlap` | 调整单元集合，让每个计算节点恰好归属一个目标。 |
| `empty_side` | 为目标补充单元，或移除该目标。 |
| `unresolved_input` | 核对节点名与端口引用。 |
| `control_flow_cut` / `colocation_cut` | 把整个原子区域归入同一目标。 |
| `quotient_cycle` | 调整归属，消除目标间真实有向环；host 前后处理链合法。 |
| `boundary_edge_mismatch` | 重新生成候选；配置与模型版本需一致。 |
| `resource_crossing` / `save_restore_crossing` | 把 resource 与 save/restore 结构保留在同一目标。 |
| `custom_crossing` | 该算子没有契约：在模型同目录的 `customop/`（或 `--custom-ops PATH`）下为它添加一份契约并给出输出 dtype，或把自定义算子区域归入同一目标。有契约但跨界的是控制边、或端口超出契约声明的输出数时，把依赖它的节点归入同一目标，或补充契约的输出。 |
| `boundary_dtype_conflict` | 边界张量的类型与消费端要求的输入类型不一致。生产者是有契约的自定义算子时，按消费端 OpDef 修正契约；生产者是其他算子时，模型在该输入处类型矛盾，或节点缺少 OpDef 要求的类型属性，核对模型导出。消息指明边界边声明的类型与契约不一致时，是传入独立校验的候选或契约有误。 |
| `boundary_dtype_unknown` | 生产者没有可确定的输出 dtype：未注册算子在 `customop/`（或 `--custom-ops PATH`）下补充契约；已注册算子的节点缺少 OpDef 要求的类型属性（如 `GatherV2` 的 `Tparams`）时核对模型；或调整边界位置。 |
| `boundary_signature_unknown` | warning；确认未知 shape 是否影响部署契约。 |
| `custom_op_described` | info；自定义算子的输出按契约跨边界，`-v` 可见。 |

## 5. 通信与产物

| 诊断 | 处理 |
|---|---|
| `target ... has no invocation region with both boundary inputs and observable outputs` | 检查非 host 区域是否同时产生可观测输出。 |
| `consumes inputs but exposes no observable output` | 调整切分，使区域输出被 host 消费或成为公开输出。 |
| `transfers dtype ... schema v1 supports` | 仅在边界传输受支持 dtype，或调整切分；契约里声明的 dtype 不受支持时同样拒绝。队列、Reader 等算子的句柄是引用类型（`<dtype>_ref`），不能跨边界，把句柄及其消费者归入同一目标。 |
| `control edge ... crosses the communication boundary` | 把控制边两端归入同一目标。 |
| `communication requires serving_default or exactly one SignatureDef` | 与配置阶段的接口规则一致，补签名或显式接口。 |
| `refuses to write into an existing non-empty directory` | 换用空目录或先清理目标目录。 |
| `output directory must differ from the input model directory` | 输出目录指向独立路径。 |
| `target id ... is not a safe output directory name` | 修正目标 id。 |

通信诊断码的完整列表见 [communication 模块](../modules/communication/README.md) §3.6。

## 6. 运行时

| 诊断 | 处理 |
|---|---|
| `deployment config not found` | 核对 `--config` 路径与挂载。 |
| `unknown deployment fields` / `has unknown fields` | 删除拼写错误或旧版本字段。 |
| `schema_version must be 1` | 部署配置使用 schema v1。 |
| `target must be a safe target id` | 目标 id 与切分产物一致。 |
| `AnncRemoteCall library not found` | 构建算子库并挂载到 caller 容器。 |
| `target ... is not a caller in the plan` | 部署配置的 `target` 改为 host caller。 |
| `deployment calls must cover caller calls exactly` | 让 `calls` 集合与计划中的 caller call 集合一致。 |
| `callee does not expose calls` | 重启 callee 到匹配计划与模型的版本。 |
| `cannot load native symbols` | 检查 ABI、`LD_LIBRARY_PATH` 与 TensorFlow wheel 版本。 |
| `FAILED_PRECONDITION` | 按消息区分：无 gRPC 构建在注册期返回 `built without the gRPC transport`；callee 在协议版本、计划哈希或 call id 不匹配、模型未加载时返回对应原因。 |
| `dtype ... differs from contract` / `rank ... differs` | 核对输入数据与契约 dtype/shape。 |
| `message ... exceeds` | 提高 `max_message_bytes` 或拆分请求。 |
| gRPC `UNAVAILABLE` / `DEADLINE_EXCEEDED` | 核对 endpoint、网络策略与 `timeout_ms`。 |

部署步骤与版本矩阵见 [部署指南](deployment.md)。

## 7. 测试与覆盖率

| 现象 | 处理 |
|---|---|
| 默认用例跳过 gRPC/DLRM | 按需设置 `ANNC_PARTITION_TEST_REMOTE=1`、`ANNC_PARTITION_TEST_DLRM`、`ANNC_PARTITION_OP_LIBRARY`。 |
| `GLIBCXX` 版本缺失 | 清理 instrumentation 注入的 `LD_LIBRARY_PATH`，或先用 `coverage_report.py --no-subprocess` 定位。 |
| 覆盖率低于阈值 | 查看 `tests/tools/coverage_report.py` 的逐模块表，优先补 callee、operator、transform。 |

测试规则与基线见 [tests/AGENTS.md](../../tests/AGENTS.md)。

## 8. 关联项

- 命令行与日志契约：[cli 模块](../modules/cli.md)。
- 校验诊断码：[validate 模块](../modules/validate.md)。
- 通信能力限制：[communication 模块](../modules/communication/README.md)。
- 部署配置字段：[runtime 模块](../modules/communication/runtime.md)。
