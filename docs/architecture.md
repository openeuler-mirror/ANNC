---
title: 系统架构
type: architecture
status: active
owner: "@li-yancheng"
created: 2026-10-16
updated: 2026-12-15
tags: [architecture]
related:
  - README.md
  - modules/README.md
---

# annc_partition 架构设计

本页描述系统叙事与跨模块契约；字段级参考、错误语义与修改指引见 [模块地图](modules/README.md)。

## 1. 目标与边界

annc_partition 将一份 TensorFlow 2.20 SavedModel 转换为可独立加载的 caller/callee 模型对。caller 保留原公开推理接口，callee 承载远程计算区域，双方通过图内 `AnncRemoteCall` 与可替换传输协作。DLRM 是首个真实样本：CPU 执行输入处理与 Embedding，GPU callee 执行稠密 MLP 和输出层。

当前约束：

- 默认输入单个 `saved_model.pb`；可通过 `--merge` 和显式契约先组合两个图式 SavedModel。源文件与资源不可变，见 [合并模块](modules/merge.md)。
- 合并模式会校验并原子更新用户切分配置中的 `model.graph_sha256`，将内存中已绑定的 PartitionSpec 交给切分；普通模式保持只读配置及严格身份检查。
- CLI 默认按区域生成通信模型对。选择 `--granularity target` 时，每个非 host 目标整体作为一次调用，按模型旁的通信算子描述文件改写两侧；加 `--plan-only` 则只导出通信计划和审计文件。
- 通信支持两个目标。三目标的 PartitionSpec、解析和独立校验保留用于后续多 callee 扩展，当前不写三目标模型。
- 公开接口自动选择 `serving_default` 或唯一 SignatureDef；没有独立接口配置，也不猜测公开输入输出。
- TensorFlow 未注册的算子可以由 customop 契约描述；切分只读取契约 `io` 里的输出 dtype，它是这类算子跨目标边界的证据。
- 切分通信不支持 legacy 远程调用桩、`partition.remote` 或外置 callee；前置合并可显式恢复两个源模型的张量连接。
- 静态证据固定 `deployable=false`，部署与数值结论必须来自绑定同一产物哈希的真实执行报告。

## 2. 处理管线

下图展示默认的 `region` 路径。`--granularity target` 在独立切分校验后生成并复核 [Target 通信计划](modules/communication/target-plan.md)，再按[通信算子描述文件](modules/communication/call-op-spec.md)改写两侧模型并复核，见 [target 粒度调用导出](modules/communication/target.md)；`--plan-only` 止于计划和切分证据。

```text
SavedModelFile + PartitionSpec
        │
        ▼
reader：字节身份、MetaGraph、GraphView
        │
        ▼
partition：签名活性剪枝、目标解析、共享基础设施、静态边界
        │
        ▼
validate：独立重算覆盖、归属、约束与边界
        │
        ▼
communication：自动接口、区域契约、图重写、独立通信复核
        │
        ▼
output：原子写出 caller/callee 与审计文件
        │
        ▼
runtime：分别恢复变量、握手、gRPC 请求/响应、数值验收
```

`main.py` 只负责编排与错误映射。人工配置和自动切分都进入同一管线，`GraphPartitioner` 同时保留 `resolve()/validate()` 分层接口与 `plan()/design()` 组合接口。模型同目录的 `customop/` 或 `--custom-ops PATH` 在读取模型后加载，并沿切分、校验与通信透传。任何切分或通信错误都在写出前终止，输出目录通过临时目录原子发布；成功结果由 `emit_result()` 写 stdout NOTICE，进度、警告和错误由统一日志写 stderr。

选择 `-g sketch` 或 `-g sketch-v2` 时，ANNC 按需加载预编译的 Sketch 扩展，对剪枝后的模型生成候选 SPEC。候选仍需通过 ANNC 的独立切分校验和通信校验，然后才能导出模型。

## 3. 核心数据结构

| 结构 | 位置 | 职责 |
|---|---|---|
| `SavedModelFile` | `reader/reader.py` | 原始文件身份、选中 MetaGraph、GraphDef 与原始字节。 |
| `GraphView` | `reader/graph.py` | 节点、数据/控制边、scope、设备、函数与共享基础设施事实；有契约的自定义算子带契约声明的输出 dtype。 |
| `CutCandidate` | `partition/partition.py` | 完整互斥的目标节点集合、跨目标边和静态指标。 |
| `ValidatedPlan` | `partition/partition.py` | 零 error 的候选、图身份及剪枝后模型绑定。 |
| `CommunicationPlan` | `communication/plan.py` | schema v2 的公开接口、区域、调用契约和 callee 身份。 |
| `TargetCommunicationPlan` | `communication/target/plan.py` | v3 的目标级数据边界、控制依赖和公开接口。 |
| `ConnectedPlan` | `communication/transform.py` | 通信计划、独立 caller/callee 字节与复核报告。 |

各结构使用不可变 dataclass。通信和输出优先消费 `ValidatedPlan.model`，确保剪枝、分区、图重写与写出使用同一模型副本。

## 4. 切分与共享基础设施

PartitionSpec v6 通过 `targets[].machine_id` 与 `devices[].units` 声明机器、设备和 node/scope 归属，由 `spec/` 契约包解析、规范化和哈希。每个计算节点必须且只能出现在一个设备组中；没有默认归属字段。零签名模型可在 `model.interface` 中内联声明公开输入输出；已有签名时该字段非法，工具继续自动选择 `serving_default` 或唯一签名。

共享基础设施包括变量、必要变量读取、初始化与 save/restore 闭包。它们从计算归属中剥离并在双方保留，资源目录按同源快照复制。该机制只支持只读推理恢复，不表示训练状态或可变状态会在请求间同步。

### 4.1 推理活性剪枝

CLI 在分区前始终执行推理活性剪枝：

- 有签名时对所有签名的输入和输出求活性闭包。零签名时只按 `model.interface` 或 `--fetch` 指定的公开接口剪枝。两者均未提供时保留完整输入图。
- 显式接口在剪枝前完成图绑定，未知张量、非法端口、非 Placeholder 输入、dtype 冲突和已知 shape 冲突提前报错；
- 删除不可达训练更新、失效初始化与空 collection；
- 保留变量读取、SaverDef、初始化根和序列化 VariableDef 的生产者闭包；
- 保留上述节点引用的共置目标及其数据、控制依赖，递归处理共置引用；collection 按所属节点过滤，保留有效张量引用的原始名称；
- 只修改独立副本，保留源文件身份和资源不变；
- 在 manifest 的 `pruning` 中记录删除数量与哈希。

DLRM 的 BatchNorm 训练更新若不剪除，会把在线激活链错误拉入共享基础设施，因此该步骤是默认通信管线的必要部分。显式接口不注入合成 SignatureDef；caller 仍由通信转换器根据 `CommunicationPlan.interface` 重建 `serving_default`，callee 只保留调用签名。库 API 仍可生成未剪枝候选，供静态分析和后续扩展使用。

### 4.2 自动 scope 规划

scope 入口由 `affinity`、`analysis`、`placement` 和 `specification` 组成：读取 rich Hardware v1 与算子偏好，选择完整 scope，按数据拓扑补全亲和性，再执行约束闭包、稳定放置与合法合并。它生成 PartitionSpec v6，由 resolver 与 validator 独立核对归属和合法性。

公开 Placeholder 及其首个处理 frontier 固定在入口设备；配置适配层按物理机器生成 target，并将该机器上的设备分组写入 `devices[].units`。Scope 当前支持有物理归属的 CPU/GPU 和双向 CPU-A↔CPU-B↔GPU-B 树链路；包含额外直达链路的 rich Hardware 仍可用于手动规范重放，但不属于自动联合割支持域。CLI 通信阶段支持两个目标；目标数不符合要求时明确失败，不生成静态替代模型。

### 4.3 切分前模型合并

`--merge` 在 reader 主流程前组合两个图式 SavedModel。`merge_models()` 根据八项契约及
模型内的命名字段、端口数量和类型证据生成连接与保守删除计划，在独立副本中改写并输出
合并 PB 和审计报告；不按算子名称白名单推断接口，不恢复权重或执行图。
元信息底板与公开接口来源分开：其他元信息选择显式 owner，签名始终保留 primary，
未知类型和形状保持 unknown，缺失绑定、元信息冲突、未处理控制依赖或新增环均拒绝。
集合改写保留 Operation/Tensor 引用类别，操作引用的多目标映射拒绝猜测；初始化、训练操作签名
与推理 Tensor 签名分别处理。类型观测保留 Ref 信息，禁止将引用类型边界当作普通值类型放行。

合并完成后，主流程重新读取产物，以实际字节哈希通过 `bind_partition_config()` 校验、
原子绑定用户的手工切分配置，并把同一内存 PartitionSpec 交给切分。后续的循环上下文保留、
边界类型解析、切分及通信独立校验均使用公共管线，合并不绕过这些约束。
切分失败时已经完成的合并产物和配置绑定保留；静态证据不宣称运行等价或可部署。
字段参考、资源策略及扩展信息需求见 [合并模块](modules/merge.md)。
`calls` 契约将每个调用展开为独立 secondary 计算副本，复用接口绑定和最终独立校验。
参数共享来自明确声明，临时资源按调用隔离；未知外部行为不自动推断。
名称改写及运行限制见 [多调用直接连接](modules/merge.md#多调用直接连接)。

## 5. 独立切分校验

校验器不信任 resolver 的成功返回，独立重算：

- 目标覆盖、互斥、空目标与共享闭包；
- 悬挂引用、控制流和 colocation 原子性；
- 跨目标数据边、控制边、resource/variant 与自定义算子约束；有契约的自定义算子以契约声明的输出 dtype 作为跨边界证据，并记录 info 条目；
- 边界 dtype、shape 和端口证据；dtype 由 `reader/tensors.py::observed_dtype()` 统一解析（节点证据 → 已注册 OpDef），切分与通信同源，校验器再按消费端 OpDef 核对；

静态切分允许数据依赖跨设备后返回原设备。通信阶段按所选粒度检查调用是否可调度。

任何 error 都阻止通信和写出，warning 保留为可审计诊断。

## 6. 通信计划（schema v2）

### 6.1 自动公开接口

接口选择规则固定：

1. 存在 `serving_default` 时选择它；
2. 否则只有一个 SignatureDef 时选择该签名；
3. 零签名或多个非默认签名直接报错。

签名输入必须指向 Placeholder 或 PlaceholderWithDefault。输入输出按键排序形成稳定契约，张量引用规范化为显式 `:port`。节点属性缺少 dtype/shape 时可以使用签名中的证据；未知秩和未知维度保持 `null`，不得伪造为 0 或空列表。

### 6.2 调用区域与契约

非 host 目标按内部数据边形成弱连通调用区域。每个区域生成一次 `RemoteCallSpec`：

- 稳定 call id、caller、callee、来源 anchor；
- caller 算子节点名和 callee 签名名；
- 有序输入、输出及消费者映射；
- caller/callee 张量身份、dtype、shape 与证据来源。

区域输入来自 host→区域边和区域需要的公开输入；区域输出来自区域→host 边和区域产生的公开输出。相同源张量只传一次，非零端口和 fan-out 保留映射。控制边界、resource/variant 句柄和未知 dtype 在首版拒绝；自定义算子的输出只有在契约声明了受支持的 dtype 时才可成为区域输入。

计划只绑定模型与 PartitionSpec 哈希，不包含 endpoint、凭证、超时或传输名称。schema v2 删除 legacy `origin.kind`、`origin.node` 和 external callee 字段。

## 7. 图重写与独立复核

### 7.1 caller

- 保留 host 计算与共享基础设施，删除 callee 计算；
- 每个区域插入一个 stateful `AnncRemoteCall`；
- 按契约顺序连接输入，以算子输出端口替换原跨目标消费者；
- 需要时在 host 重建公开输入 Placeholder；
- 重建原公开签名，远程公开输出直接指向调用端口。

除通信所需的新节点与引用外，保留原 NodeDef.device，不批量绑定 GPU。

### 7.2 callee

- 保留目标计算与共享基础设施；
- 为区域输入生成显式 Placeholder，并按消费者下标和端口重写；
- 为输出生成稳定 Identity 别名；
- 为每次调用重建独立签名，移除原公开 serving 签名；
- 保留必要函数库、资源快照和初始化闭包。

### 7.3 通信复核

独立复核重新检查区域覆盖、区域 DAG、每条边界映射、输入输出顺序、dtype/shape、调用节点属性、签名与图引用完整性。callee 不得包含 host 计算，caller 不得保留跨目标占位符，计划哈希与模型身份必须一致。

## 8. 运行时

运行时分为三层：

1. `CommunicationPlan` 提供部署无关契约；
2. `AnncRemoteCall` C++ kernel 提供同步、stateful 的图内调用；
3. `RemoteCallTransport` 提供可替换传输，首版为 gRPC。

callee 启动时加载模型、恢复变量、建立 call id 到 feed/fetch 的不可变映射，然后监听。caller 先加载 ABI 匹配的算子库，注册 endpoint、超时与消息上限，完成 `GetCapabilities` 后再导入 caller。

每次请求携带计划哈希、call id、request id 和有序 TensorProto。callee 校验输入后执行自己的 `Session.run` 并校验输出；caller 再校验响应身份、数量、dtype 和已知 shape。失败不本地回退、不返回部分输出。endpoint 与凭证只存在于部署配置。

## 9. 产物与后续扩展

```text
output/
├── cpu/saved_model.pb
├── gpu/saved_model.pb
├── communication-plan.json
├── partition-spec.json
├── validation-report.json
├── partition-graph.json
└── output-manifest.json
```

manifest 的顶层 `interface` 记录接口来源、签名名和规范化映射哈希；有签名模型为 `source=signature`，零签名模型为 `source=explicit`。`communication.states` 区分 `partition_validated`、`communication_validated`、`runtime_ready` 与 `numerically_validated`。静态阶段后两者固定为 false，因此 `deployable=false`。真实执行报告必须绑定同一模型、计划、输入摘要和比较规则。

三目标及更多目标沿用现有 PartitionSpec 与区域 DAG 数据基础，后续扩展需要增加多 callee 部署单元、调用级 endpoint、嵌套调用和对应数值验收。未完成这些能力前，CLI 明确拒绝，不生成静态替代品。

## 10. 关键设计决策

`docs/design/` 目录已移除；长期保留的决策依据由本节和模块文档承接。

- 显式接口不注入合成 SignatureDef：caller 由通信转换器按 `CommunicationPlan.interface` 重建 `serving_default`，callee 只保留调用签名，避免签名与真实图接口不一致。
- resolver 只提出候选：`validate` 从原图和配置独立重算覆盖、互斥、原子性与边界；任何 error 阻止通信与写出。
- 审计身份固定：manifest 绑定模型哈希、计划哈希和接口映射哈希；静态阶段 `runtime_ready` 与 `numerically_validated` 固定为 false，`deployable=false`。
- Hardware 是公共 rich v1 事实源：保留实际设备类型、资源字段、物理机器和有向链路；Scope 只接受 CPU/GPU 子集，并在 `machine_id + devices[].units` 中记录归属。能力未知时不做设备替换或兼容推断，支持范围见 [scope 模块](modules/partition/scope.md)。
- 自定义算子用契约文件而不是加载算子库或改写模型：`tf.load_op_library()` 要求与规划进程 ABI 匹配的 `.so` 并在规划期执行客户代码，给节点补 `OutputTypes` 会修改输入模型，把有契约的算子改归类为 `standard` 会丢失外部声明的审计信息。契约只在节点缺少 `OutputTypes` 时生效，矛盾即报错，已注册算子不受影响；来源与所读内容的 SHA256 记入 manifest。独立校验按消费端 OpDef 核对契约类型，数据边、端口范围、类型一致三者同时成立才记为跨边界证据；计划记录所用契约，供通信与写出复用。
- 契约复用规划器的 customop 模板而不另建格式：切分只读其中 `io` 的类型信息，为此在模板里加一个字段 `output_dtypes`（按端口列出固定类型）；类型因节点而异的算子用模板已有的 `output_types_attr` 指向节点属性，做法与 OpDef 的 `type_attr` 相同——属性名由模型提供方按算子给出，程序不枚举，同一个属性名可以是一个算子的输出类型、另一个算子的输入类型。所指属性缺失或不存类型时报错。

## Changelog

| 变更总结 | 时间 | 修改人 |
|---|---|---|
| 建立多目标切分、默认通信、gRPC 运行时与可复现审计架构；移除 legacy、手工接口与 Placeholder-only 路径；默认通信适配 schema v4 与自动 scope | 2026-11 | @li-yancheng |
| 新增 schema v5 零签名显式接口：前置图绑定、显式活性剪枝、通信独立复核与 manifest 接口审计 | 2026-11-27 | @li-yancheng |
| 补充文档 frontmatter、模块地图入口与门户链接 | 2026-11-30 | @li-yancheng |
| 将显式接口、独立校验与审计决策并入架构；记录硬件 SPEC 投影限制 | 2026-12-02 | @li-yancheng |
| 新增自定义算子契约读取：复用 `config/customop` 模板并在其 `io` 增加 `output_dtypes`，为 TensorFlow 未注册的算子提供输出 dtype，作为跨边界证据并记入 manifest | 2026-12-07 | @zcode |
| `--granularity target` 接入模型导出：读取模型旁的通信算子描述文件，按描述改写 caller/callee 两侧并独立复核后写出；`--plan-only` 保留只导出计划与审计文件的路径，`--call-option` 为描述里的选项属性提供整数 | 2026-12-15 | @zcode |
