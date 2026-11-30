---
title: 零签名 SavedModel 显式接口前置解析设计
status: proposed
created: 2026-11-27
tags: [annc, saved-model, signature-def, explicit-interface, pruning, communication]
related:
  - ../../architecture.md
  - 2026-11-26-communication-main-integration-design.md
---

# 零签名 SavedModel 显式接口前置解析设计

## 1. 意图与决定

为没有 `SignatureDef` 的 TensorFlow SavedModel 增加一种显式、可校验、可审计的公开接口输入，使零签名模型可以进入现有推理活性剪枝、独立切分校验、`AnncRemoteCall` 通信重写和原子输出管线。

采用**方案 B 的修订版：显式接口前置解析**：

- 在 PartitionSpec v5 的 `model.interface` 内联声明输入和输出，不增加独立接口映射文件或 CLI 选项。
- 在读取有效 spec 后、活性剪枝前，结合原始图解析并校验一次，生成不可变的已解析接口对象。
- `prune` 与 `CommunicationPlanner` 消费同一个对象；不向工作 MetaGraph 注入合成 `SignatureDef`。
- caller 仍由现有转换器根据 `CommunicationPlan.interface` 重建 `serving_default`，callee 仍只保留调用签名。
- 原始文件、原始字节哈希和资源目录保持不变；显式声明是外部契约证据，不是从图结构猜测出的结论。

首版只覆盖“选中 MetaGraph 的 `signature_def` 为空”这一场景。已有签名继续走现有自动选择路径，`model.interface` 不得覆盖、补充或消歧已有签名。

## 2. 现状证据与原方案问题

本设计只依据零签名模型的静态事实，不把候选终态节点视为已经确认的公开输出。

当前代码有三个关键事实：

1. `partition/prune.py` 只调用 `signature_live_nodes()`；零签名返回 `None` 后跳过剪枝。
2. `communication/lower.py::resolve_interface()` 只接受 `serving_default` 或唯一签名。
3. `communication/transform.py::_rebuild_caller_signature()` 已经根据 `plan.interface` 全量重建 caller 签名，`communication/validate.py` 也根据 `plan.interface` 复核 caller/callee。

因此原问题说明中“在 lower 注入合成 SignatureDef”不是复用图转换的必要条件。若按原描述实现，会产生以下问题：

- `prune` 使用显式张量根，`lower` 使用合成签名，接口来源和错误语义被拆成两条路径。
- 合成签名容易被误认为源模型已有签名，需要额外传递真实来源。
- 接口张量拼写、dtype 冲突等错误可能直到剪枝或切分之后才暴露，诊断被派生错误遮蔽。
- 独立通信校验若只信任 `plan.interface`，不能证明计划与 `model.interface` 完全一致。

本设计删除合成签名步骤，并把接口图绑定提前到剪枝之前。

## 3. 目标、非目标与反目标

### 3.1 目标

1. 用同一份内联配置驱动活性剪枝、公开输入输出识别、caller 签名重建和审计。
2. 在剪枝前发现未知张量、非法端口、非 Placeholder 输入、dtype 冲突和 shape 冲突。
3. 保留现有签名模型的自动选择、剪枝、图转换和运行时行为。
4. 保留 `GraphPartitioner.design(..., prune_dead=False)` 的纯静态分析能力；无签名且无显式接口时仍可生成未校验为可部署的候选。
5. 独立通信校验能从图和有效 spec 重算显式接口，而不是只信任 planner 的结果。
6. PartitionSpec、CommunicationPlan、manifest 和生成 SavedModel 保持确定性与完整哈希绑定。
7. 零签名模型在取得原服务 feed/fetch 契约后，可以用同一 CLI 管线生成 caller/callee；批量处理其他模型只是重复使用该能力，不引入另一套产物路径。

### 3.2 非目标

- 从终态节点、节点命名、输出个数或图拓扑自动推断公开输出。
- 恢复或兼容 legacy 外置 callee、人工远程绑定、Placeholder-only 输出。
- 首版为 `-g scope` 增加独立接口文件、接口 CLI 参数或“配置 + 启发式”混合入口。
- 首版用显式接口覆盖已有签名、选择多个非默认签名中的一个，或修改签名方法名。
- 批量编排 14 个模型、自动获取原服务配置、性能分析、真实部署或数值验收。
- 修改 `AnncRemoteCall` ABI、gRPC 协议、运行时部署配置或 CommunicationPlan schema v2。

### 3.3 反目标

- 把 `<确认后的输出节点>`、`case/cond/Merge` 或某个 `Sigmoid` 候选直接写成已验证配置。
- 用 `DT_INVALID`、`0`、空列表或空字符串伪造 dtype、shape、张量名。
- 为复用代码而修改源模型字节，或把工作副本中的合成签名记录成源模型事实。
- 因显式接口存在而放宽共享基础设施、控制流、resource/variant、自定义算子或两目标通信约束。
- 静态校验成功后声称模型已经加载、执行、数值一致或可部署。

## 4. 方案比较与选择

### 4.1 显式接口前置解析（选定）

在 spec 加载后生成不可变接口对象，剪枝和通信计划共同消费。优点是事实源唯一、错误前置、无需伪造源签名，独立校验边界清楚。代价是需要在 partition 数据中传递接口对象，并把通用接口解析从通信 lowering 中分离出来。

### 4.2 提前注入合成 SignatureDef

在剪枝前修改独立 MetaGraph 副本，可复用现有 `signature_live_nodes()` 和签名解析。改动略小，但必须额外记录显式来源，并处理“源签名”和“工作签名”的审计差异。caller 转换并不需要该签名，因此不采用。

### 4.3 独立批量补签名预处理

生成带派生哈希的新模型，不改核心管线。适合一次性转换，但批量使用时要维护源模型、接口映射、派生模型三套身份；也不能直接服务当前单文件输入的版本化 spec 重放，因此不作为本次核心实现。

## 5. 外部配置契约：PartitionSpec v5

### 5.1 示例

以下只展示格式。输出张量必须替换为原服务已经确认的名称，示例本身不是目标模型的接口结论。

```json
{
  "schema_version": 5,
  "model": {
    "graph_sha256": "<saved_model.pb 的小写 SHA256>",
    "tags": ["serve"],
    "interface": {
      "inputs": [
        {
          "name": "model_input",
          "tensor": "model_input:0",
          "dtype": "string",
          "shape": null
        }
      ],
      "outputs": [
        {
          "name": "score",
          "tensor": "<confirmed-output-node>:0",
          "dtype": "float32",
          "shape": null
        }
      ]
    }
  },
  "partition": {
    "targets": [
      {"id": "cpu", "units": [{"kind": "scope", "id": "serve_prep"}]},
      {"id": "gpu", "units": [{"kind": "scope", "id": "model"}]}
    ],
    "host": "cpu",
    "unassigned": "reject"
  }
}
```

上面的 `partition.targets` 也只说明字段位置，不构成真实模型的切分建议。

### 5.2 字段与严格解析

`model` 在 `graph_sha256`、`tags` 之外新增可选 `interface`。`interface` 只接受 `inputs`、`outputs`，两者都是非空数组。每项只接受：

| 字段 | 规则 |
|---|---|
| `name` | 非空逻辑键；在 inputs 内唯一、在 outputs 内唯一；输入和输出可使用同名键。 |
| `tensor` | 非空数据张量引用；省略端口时规范化为 `:0`；禁止控制引用 `^node`、非法端口和非字符串值。 |
| `dtype` | 必填 TensorFlow dtype 名称，例如 `string`、`float32`；用 `dtypes.as_dtype()` 解析并规范化为 `.name`；拒绝 `resource`、`variant` 和 ref dtype。 |
| `shape` | 必填；`null` 表示 unknown rank，数组表示已知 rank；维元只能是非负整数或 `null`，`null` 表示未知维；`[]` 明确表示标量。 |

不接受 `DT_*` 数字、`"??"`、`"unknown"` 字符串维元、负数维元、缺省 shape 或额外字段。内部已有 helper 对旧计划 JSON 的兼容解析不因此外部规则而放宽配置入口。

同一方向的逻辑名重复必须报错；重复声明完全相同的条目也不得静默去重。多个逻辑键引用同一底层张量可以保留，现有 `public_outputs` 能表达输出别名。

### 5.3 规范化与哈希

新增不可变 `ExplicitTensorSpec` 和 `ExplicitInterfaceSpec`，由 `spec/interface.py` 承载：

```text
ExplicitInterfaceSpec
├── inputs: tuple[ExplicitTensorSpec, ...]
└── outputs: tuple[ExplicitTensorSpec, ...]
```

每个 `ExplicitTensorSpec` 包含 `name`、规范化 `tensor`、规范化 `dtype` 和规范化 `shape`。inputs、outputs 分别按 `name` 排序，配置顺序不影响规范字节或下游调用顺序。`PartitionSpec.interface` 默认 `None`，直接构造和 JSON 加载使用同一数据类。

`PartitionSpec.to_json_dict()` 只在显式接口存在时写入 `model.interface`。因此：

- 显式接口进入 `PartitionSpec.serialize()` 和 `spec_sha256()`；
- 有效 spec 重放不会丢失接口；
- 修改任一逻辑名、张量、dtype 或 shape 都会改变 spec 和通信计划哈希；
- 无接口的 v5 配置除版本号外与 v4 规范结构一致。

### 5.4 适用条件与迁移

- `model.interface` 仅在选中 MetaGraph 的 `signature_def` 为空时合法。
- 已有一个或多个签名且同时声明 `model.interface` 时，以图绑定错误拒绝；不比较二者是否“看起来相同”，也不允许覆盖。
- 零签名但未声明 `model.interface` 时，现有行为不变：直接 `prune_dead_nodes()` 仍跳过剪枝，通信阶段仍报缺少可用签名。
- 显式接口固定生成逻辑签名名 `serving_default`，方法名固定 `tensorflow/serving/predict`；首版不开放配置。
- v4 无接口配置升级到 v5 只需修改 `schema_version`。v3 的结构与 v4 相同，升级时同样只改版本号；v1/v2 保留现有 targets/host/unassigned 迁移提示并把目标版本改为 5。
- 查看器接受 v1–v5，但只把 v5 当作当前写出格式，不自动改写旧配置。

## 6. 已解析接口对象与模块依赖

### 6.1 对象职责

`reader/interface.py` 新增图绑定的不可变对象：

```text
ResolvedInterface
├── signature_name = "serving_default"
├── source = "explicit"
├── inputs: tuple[InterfaceTensor, ...]
└── outputs: tuple[InterfaceTensor, ...]
```

这里的 `InterfaceTensor` 是公开接口领域对象，字段与当前通信计划中的 `name`、`tensor`、`dtype`、`shape`、`evidence` 一致。显式路径的 `evidence` 固定为 `declared`，表示最终公开 shape/dtype 契约来自用户提供的原服务证据；图重算负责证明二者不矛盾。

为避免依赖倒置，按以下方式整理现有类型，而不是让 `reader` 或 `partition` 导入 `communication.lower`：

- `reader/interface.py` 承载 `InterfaceTensor`、`ResolvedInterface`、显式接口图绑定和稳定映射哈希。
- `communication/plan.py` 从 reader 导入并继续重导出 `InterfaceTensor`；`ModelInterfaceSpec` 可由 `ResolvedInterface` 别名或子类型替换，保持既有构造参数、`input()`、`output()`、`to_json_dict()` 和 `from_json_dict()` 公共行为。
- 通用张量引用、dtype/shape 观测 helper 下沉到 `reader/tensors.py`；`communication/tensors.py` 保留原名称的重导出及 protobuf 构造 helper，避免现有调用方大面积改名。
- `reader` 不导入 `communication`，`spec` 不导入 `reader`，`communication.lower` 可以继续依赖 `partition` 和 `reader`，不形成循环。

若实现时证明“别名”会破坏 dataclass 相等或 JSON 往返，应保留 `ModelInterfaceSpec` 作为 reader 中的正式类名，并在通信计划中直接使用；不得再复制一套同字段但不相等的接口类型。

### 6.2 图绑定算法

`resolve_explicit_interface(model, declaration) -> ResolvedInterface` 只解析 protobuf，不加载或执行图。输入是原始 `SavedModelFile`，不是剪枝后的模型。

对 inputs 和 outputs 的每个条目依次执行：

1. 规范化张量引用并确认生产节点存在。
2. 确认输出端口存在；OpDef 可证明端口数量时严格检查，不能证明时至少要求 dtype 可从该端口观测，不能用端口 0 的属性冒充非零端口。
3. 输入生产节点必须是 `Placeholder` 或 `PlaceholderWithDefault`；输出可以是合法数据张量，但不能指向控制引用。
4. 从 `GraphNode.output_dtypes`、现有 NodeDef 输出属性规则或已注册 OpDef 的 `ArgDef`（固定 type、`type_attr`、`type_list_attr`、`number_attr` 及属性默认值）取得观测 dtype。观测值必须存在并与声明完全一致；首版不允许用声明填补不可观测 dtype。
5. 取得观测 shape 并与声明做兼容性检查。声明值作为公开接口 shape 保留，观测值只用于排除矛盾。
6. 返回按逻辑名排序的 `InterfaceTensor`，`evidence="declared"`。

shape 兼容规则：

| 图中证据 | 显式声明 | 结果 |
|---|---|---|
| unknown rank | 任意已校验 shape | 不矛盾，保留声明；不得据此声称图已静态证明该 rank。 |
| 已知 rank | `null` | 接受较宽的公开契约，保留 `null`。 |
| 已知 rank | 不同已知 rank | 拒绝。 |
| 已知维 | 相同已知维或 `null` | 接受。 |
| 已知维 | 不同已知维 | 拒绝。 |
| 未知维 | 非负已知维 | 接受外部声明的细化，evidence 仍为 `declared`。 |

该规则允许原服务契约提供比 GraphDef 更具体的 shape，但不允许覆盖图中已知事实。目标模型的 `model_input` 声明为 `null` 时仍保持 unknown rank，不因配置数组或运行样例而补成固定 shape。

所有图绑定失败在剪枝前抛出带完整字段路径的 `PartitionResolveError`，例如 `model.interface.outputs[0].tensor`。结构非法仍在 JSON 加载阶段抛出 `PartitionSpecError`。

## 7. 主流程与数据传递

### 7.1 管线

```text
SavedModelFile + PartitionSpec v5
        │
        ▼
reader/interface：零签名检查 + 图绑定 → ResolvedInterface?
        │
        ▼
prune：显式接口根，或原有全部签名根
        │
        ▼
partition resolver → 独立 PartitionValidator
        │
        ▼
ValidatedPlan（携带同一 ResolvedInterface?）
        │
        ▼
CommunicationPlanner：直接消费显式接口，或沿用原签名解析
        │
        ▼
transform → CommunicationValidator（重算并比较显式接口）
        │
        ▼
output：v5 spec + schema-v2 plan + interface 审计 + 双模型
```

### 7.2 `GraphPartitioner.plan()/evaluate()`

在 spec 来源确定后、调用 `prune_dead_nodes()` 前执行：

- `spec.interface is not None`：调用 `resolve_explicit_interface()`，得到非空对象。
- `spec.interface is None`：`resolved_interface=None`，现有签名路径不变。

`PartitionPlan` 和 `ValidatedPlan` 新增只绑定、不重复序列化的字段：

```python
resolved_interface: ResolvedInterface | None = field(
    default=None, compare=False, repr=False
)
```

`PartitionPlan.validated()` 必须原样传递；`GraphPartitioner.validate()` 和 `evaluate()` 的成功分支也必须传递，不能只修 CLI 主路径而遗漏库 API。

自动或自定义 heuristic 若返回带显式接口的 spec，也执行同样图绑定。内置 `-g scope` 没有声明接口的输入方式，因此对零签名模型仍会在通信阶段明确失败；本版不改变 CLI 互斥参数。

### 7.3 保持静态分析兼容

只有显式接口路径被前置解析。无显式接口时：

- `prune_dead=False` 不强制选择签名，静态候选 API 不因零签名或多个非默认签名提前失败。
- `prune_dead=True` 仍按原逻辑处理签名；零签名跳过剪枝，之后通信阶段给出既有错误。
- 直接调用 `prune_dead_nodes(model, spec)` 的无接口行为不变。

这样不会把通信接口要求偷偷扩散成所有 partition 库 API 的前置条件。

## 8. 活性剪枝

### 8.1 统一闭包算法

在 `reader/graph.py` 提取通用反向生产者闭包：

```python
def tensor_live_nodes(view: GraphView, roots: Iterable[str]) -> frozenset[str]:
    ...
```

输入是规范化数据张量引用；函数解析生产节点并沿数据/控制生产者边反向遍历。根节点不存在不能在通用函数中静默变成空根，但显式路径已在图绑定阶段验证，现有签名路径继续维持“忽略已失效签名根”的兼容行为，由包装层决定是否过滤。

- `signature_live_nodes()` 保留原公开签名和“全部签名、至少一个输出”的语义，内部复用通用闭包，避免改变已有模型剪枝结果。
- `prune_dead_nodes()` 在显式路径以 `resolved_interface.inputs + outputs` 的全部张量为根，不再调用 `signature_live_nodes()`。
- 无显式接口时完全沿用当前签名分支。

### 8.2 保留规则

显式闭包计算后，以下现有规则全部复用：

- 变量、必要变量读取、SaverDef、初始化 collection 根及其生产者闭包；
- 序列化 VariableDef 引用的元数据根及生产者闭包；
- collection 过滤、GraphDef library/versions 保留；
- 独立副本序列化，源路径、源 SHA256 和源大小不变；
- `object_graph_def` 存在时继续跳过物理剪枝并记录 warning，不因显式接口而修改 ObjectGraphDef。

`prune_dead_nodes()` 对显式 spec 必须要求调用方提供对应的 `resolved_interface`。缺失时抛出绑定错误，不退回“无签名不剪枝”，防止配置被静默忽略。

日志和 manifest note 将“unreachable from SignatureDef outputs”改为中性的“unreachable from the resolved public interface”；无签名跳过 warning 仍只在确实无可用接口时输出。

## 9. 通信计划与图转换

### 9.1 Planner

`CommunicationPlanner.plan()` 的接口来源改为：

1. `validated.resolved_interface` 非空：确认 `candidate.spec.interface` 也非空，直接构造 `ModelInterfaceSpec(source="explicit")`，不读取签名、不重新解析图。
2. 两者均为空：调用现有 `resolve_interface()`，返回 `source="signature"`。
3. spec 有显式接口但绑定对象缺失，或绑定对象存在但 spec 无声明：报内部契约不一致，不能静默选择另一来源。

现有 `_check_interface_placeholders()` 和 `_check_shared_interface_inputs()` 对两种来源都执行。显式输入仍不得落入共享基础设施；region、call id、anchor、输入输出排序和消费者映射算法不变。

### 9.2 Transform

`CommunicationGraphTransformer` 不需要知道显式接口声明格式：

- caller 清空所选 MetaGraph 的签名，并按 `plan.interface` 重建 `serving_default`。
- 远程公开输出继续映射到对应 `AnncRemoteCall` 输出端口。
- callee 清空原签名并只写入 `annc_remote_<call-id>`。
- 源模型没有签名时，`signatures_removed` 自然为空，不伪造“删除了合成签名”的记录。

因此不需要在 `lower` 或 `transform` 中新增“先注入再删除合成签名”的步骤。

### 9.3 CommunicationPlan 兼容

CommunicationPlan 继续使用 schema v2：

- 顶层结构、regions、calls、callees 和运行时部署契约不变。
- `interface.source` 增加正式取值 `explicit`，原 `signature` 不变；反序列化缺省仍为 `signature`，保证已有计划 JSON 可读。
- `InterfaceTensor.evidence=declared` 已属于现有允许集合。
- 计划仍不包含 endpoint、凭证、超时或 transport 名称。

不需要仅为新来源提升 CommunicationPlan schema；真正变化的是 v2 已预留字段的取值和独立校验强度。

## 10. 独立校验

### 10.1 通信校验重算接口

`CommunicationValidator` 新增 `_check_resolved_interface()`，在 `_check_generated_regions()` 之前执行：

1. 当 `candidate.spec.interface` 存在时，从当前绑定模型、该声明和 `GraphView` 独立调用图绑定算法，得到期望接口。
2. 分别比较 `validated.resolved_interface` 与 `plan.interface` 的 `signature_name`、`source`、inputs/outputs 顺序，以及每项 `name/tensor/dtype/shape/evidence`，确保 spec、剪枝所用的绑定接口和通信计划三方一致。
3. 任一差异生成 `communication_interface_mismatch`，subject 使用具体逻辑键或张量。
4. 图绑定重算自身失败或三方比较不一致时，将错误转换成同码报告项，并跳过依赖不可信接口的 region/call/caller 签名重算；可独立执行的 identity、environment 与 callee 检查继续执行。
5. spec 与 `resolved_interface` 的存在性不一致也生成该错误码。

通信 validator 的“独立”指不信任 plan 中的接口结论，而不是另写一套张量规则。它必须复用同一个纯解析/图绑定实现，并分别用篡改测试证明能发现计划偏离。

现有 region 重算继续使用已经核对过的 `plan.interface`。若接口核对失败，后续 region/call 差异可以保留为补充诊断，但任一 error 都阻止输出。

### 10.2 既有校验不放宽

独立 PartitionValidator 和 CommunicationValidator 继续检查：

- 目标覆盖、互斥、空目标、共享基础设施及悬挂引用；
- 控制流、colocation、resource/variant、自定义算子和调用区域 DAG；
- 公开输入不属于共享基础设施；
- 区域输入输出、fan-out、非零端口、消费者映射和 dtype/shape；
- caller/callee 签名、AnncRemoteCall 属性、计划哈希和模型身份。

显式公开 shape 可以比图观测更具体，但区域通信契约仍从图中可观测边界生成；不允许用公开接口声明为普通内部边界补造未知 dtype。若未来需要该能力，应另行设计通用 declared boundary evidence，而不是在本功能中隐式扩展。

## 11. 输出与审计

### 11.1 `partition-spec.json`

写出完整规范 v5，包括 `model.interface`。其 SHA256 继续进入通信计划和 manifest，绑定外部契约。

### 11.2 `communication-plan.json`

显式路径至少可观察到：

```json
{
  "schema_version": 2,
  "interface": {
    "signature_name": "serving_default",
    "source": "explicit",
    "inputs": [
      {
        "name": "model_input",
        "tensor": "model_input:0",
        "dtype": "string",
        "shape": null,
        "evidence": "declared"
      }
    ],
    "outputs": []
  }
}
```

实际成功计划必须有非空 outputs；这里省略具体输出只是为了不猜测目标模型接口，不是允许空输出。

### 11.3 `output-manifest.json`

新增顶层 `interface`：

```json
{
  "interface": {
    "source": "explicit",
    "signature_name": "serving_default",
    "mapping_sha256": "<canonical interface mapping sha256>"
  }
}
```

已有签名模型也写出该段，`source=signature`。`mapping_sha256` 的输入严格定义为：

```json
{
  "inputs": [{"name": "...", "tensor": "...", "dtype": "...", "shape": null}],
  "outputs": [{"name": "...", "tensor": "...", "dtype": "...", "shape": null}]
}
```

entries 已按 name 排序，JSON 使用 `stable_json_bytes()`。该映射哈希不包含 `source`、`signature_name` 和 `evidence`；这些字段及 regions/calls 由现有 `communication.plan_sha256` 绑定，规范声明另由 `partition_spec_sha256` 绑定。不得用源 SavedModel SHA256 代替接口映射哈希。

manifest 继续记录源模型 SHA256、剪枝节点集合哈希、规范 spec 哈希、计划哈希和各目标实际 SavedModel SHA256。没有中间合成模型产物，也不新增“源派生模型哈希”。

`deployable=false`、`runtime_ready=false`、`numerically_validated=false` 保持不变。显式接口只是声明已经过静态一致性校验，不证明原服务契约本身正确，也不证明图可执行。

## 12. 错误语义与诊断

| 场景 | 阶段与类型 | 必需定位信息 |
|---|---|---|
| interface 字段、条目类型、逻辑名、dtype 或 shape 非法 | spec 加载，`PartitionSpecError` | `model.interface...` 完整字段路径 |
| 有签名仍提供 interface | 图绑定，`PartitionResolveError` | 选中 MetaGraph 的可用签名名 |
| 张量不存在、非法端口、输入非 Placeholder | 图绑定，`PartitionResolveError` | 方向、逻辑名、张量、实际 op/端口 |
| 图 dtype 不可观测或与声明冲突 | 图绑定，`PartitionResolveError` | declared 与 observed dtype |
| 已知 rank/维冲突 | 图绑定，`PartitionResolveError` | declared 与 observed shape |
| 显式接口未随 plan 传递 | partition/communication 绑定错误 | `model.interface` 与内部绑定状态 |
| 公开输入进入共享基础设施 | 现有通信能力错误 | 逻辑名、生产节点 |
| plan.interface 被篡改 | 独立通信报告，`communication_interface_mismatch` | 差异字段与逻辑名 |
| 零签名、无 interface 进入通信 | 现有 `CommunicationContractError` | `available=[]`，并提示 v5 `model.interface` |
| 运行时或数值未验证 | 成功 NOTICE、warning 与 manifest | 继续明确 `deployable=false` |

错误信息不能建议某个候选输出节点。所有阶段失败仍发生在原子发布之前，输出目录保持不存在或为空。

## 13. 测试设计

实现与测试同步落地，沿用 `unittest`、合成 protobuf 夹具和现有覆盖率门禁。

### 13.1 spec 单元测试

在 `tests/test_spec.py` 覆盖：

- v5 无接口配置、显式接口规范化和稳定往返；v4/v3/v2/v1 迁移提示。
- inputs/outputs 空数组、非数组、未知字段、重复 name、空 name、非法 tensor、控制引用、非法/缺失 dtype、缺失 shape。
- unknown rank、标量、已知/未知维、负维和字符串维的接受/拒绝边界。
- 同名输入与输出允许、输出别名保留、声明顺序不影响规范字节。
- 修改任一字段改变 `spec_sha256()`；直接构造与 JSON 解析结果一致。

### 13.2 reader/interface 与 prune 单元测试

新增 `tests/test_interface.py`，并扩展 `tests/test_prune.py`：

- 零签名显式接口成功解析，source/evidence、显式 `:0`、排序和 shape 正确。
- 有默认签名、唯一签名、多签名时提供 interface 均拒绝。
- 缺失节点、非零合法/非法端口、输入非 Placeholder、dtype 不可观测/冲突、shape rank/维冲突。
- 图 unknown、声明已知和图已知、声明 unknown 的兼容矩阵；不把 unknown 写成 0 或空列表。
- 显式输出只激活其生产者闭包，死训练分支被删除，公开输入即使没有有效下游也被保留。
- 变量、SaverDef、初始化、VariableDef 元数据生产者闭包和 collection 行为与签名路径一致。
- 无接口零签名仍不剪枝；有 interface 但缺 resolved 对象不允许静默跳过。
- 源字节和源 SHA256 不变，跨 hash seed 结果确定。

### 13.3 通信与独立校验

扩展 `tests/test_communication.py`、`tests/test_communication_contracts.py`：

- 无签名 + 显式接口生成 `source=explicit` 的 schema-v2 计划，host 输出和 callee 公开输出都正确。
- 多输入、多输出、输出别名、fan-out、非零端口、unknown rank/动态维保持现有语义。
- caller 得到 `serving_default`，callee 只有调用签名，没有合成源签名残留。
- 显式输入位于共享基础设施时拒绝；其他通信能力限制不放宽。
- 分别篡改 name、tensor、dtype、shape、evidence、source、signature_name 和条目顺序，独立 validator 必须报 `communication_interface_mismatch`。
- `validated.resolved_interface` 丢失或 spec/对象来源不一致时失败，不回退签名。
- 无接口签名模型的现有默认/唯一签名测试和静态候选测试保持通过。
- CommunicationPlan v2 旧 JSON 缺省 source 仍按 `signature` 读取。

### 13.4 CLI、输出与查看器 E2E

扩展 `tests/test_cli.py`、`tests/test_output.py`、`tests/test_viewer.py` 和必要 HTML 契约测试：

- 使用零签名合成 SavedModel 和 v5 配置完成 CLI 全链路；存在双模型、schema-v2 计划、`AnncRemoteCall` 和完整审计文件。
- `partition-spec.json` 可直接重放；重复运行所有 JSON 和 SavedModel 字节一致。
- manifest 的 interface source/mapping hash 可独立重算；源文件与资源树前后哈希不变。
- 错误张量、dtype 冲突、已有签名覆盖、缺输出等场景退出码 2，定位消息正确，无部分输出。
- 查看器接受 v1–v5、拒绝未知版本，v5 interface 不影响图节点和边展示。
- 既有签名模型 DLRM 回归、scope 自动规划、日志和 NOTICE 契约不变。

### 13.5 真实模型验收

默认测试不提交真实模型，也不把真实输出契约写死在公开 UT 中。真实模型验收必须在原服务提供输出张量、dtype 和 shape 后执行：

1. 核对输入文件 SHA256 与 `model.graph_sha256`，确认输入仍是零签名。
2. 用确认的 `model_input:0` 和真实 fetch 列表生成临时 v5 配置，不修改源 `.pb`。
3. 执行现有 CLI，确认显式接口剪枝数量、切分归属、区域/call 数量有实际报告支撑，不预先编造固定值。
4. 检查 caller 签名与确认契约完全一致，callee 只有调用签名，所有静态报告零 error。
5. 重复运行验证确定性，并确认源文件未变。
6. 若环境具备 TF 2.20 和匹配运行时，再分别做加载、双容器执行和数值比较；报告绑定源模型、计划及双模型哈希。未执行的项目保持未验证，不能将静态成功写成运行成功。

其他模型只有在各自原服务契约明确后按同样方式处理；不能复用已确认模型的输出名称。

标准回归命令：

```bash
python -m unittest discover -s tests -v
python tests/tools/coverage_report.py
```

新增可执行行覆盖率仍不得低于 80%，诊断测试同时检查错误类型、subject/字段路径和关键消息。

## 14. 文档与配置同步

实现时同步更新：

- 根 `AGENTS.md`：公开接口规则改为“自动选择签名；零签名可用 v5 内联显式接口”，仍禁止独立接口映射文件。
- `README.md`、`docs/architecture.md`、`config/README.md`：schema v5、配置示例、管线、产物和错误说明。
- `docs/scope-planner.md`：说明内置零签名自动入口尚未提供接口声明入口，不暗示已经支持。
- `tests/AGENTS.md`：更新 spec/reader/communication/output/E2E 矩阵和真实模型验收边界，并维护其 Changelog。
- `config/partition/*.json`：现有无接口样例升级 v5；不新增包含猜测输出的模型配置。
- `tools/partition-viewer.html` 与对应说明：接受 spec v5。

历史设计文档保留原状态，不回写成已经采用本方案；本文件是显式接口路径的设计权威。

## 15. 实施切分与完成标准

### 阶段 1：配置与公共领域对象

落地 v5、`ExplicitInterfaceSpec`、严格规范化、公共接口类型/张量 helper 整理和兼容重导出。先完成 spec 与 JSON 往返测试，不碰图转换。

### 阶段 2：前置图绑定与剪枝

实现 `ResolvedInterface`、图绑定、PartitionPlan/ValidatedPlan 传递和显式活性根。覆盖所有失败分支、静态 API 兼容和输入不可变。

### 阶段 3：通信与独立复核

让 planner 消费绑定对象，增加独立接口重算，完成 caller/callee 和篡改测试。此阶段不注入合成 SignatureDef，不升 CommunicationPlan schema。

### 阶段 4：审计、查看器与文档

增加 manifest interface 段、v5 查看器支持、配置和文档迁移，运行全量测试和覆盖率门禁。

### 阶段 5：真实模型门禁

取得原服务契约后完成真实模型静态端到端验收；具备运行环境时再完成加载、通信和数值验收。若契约未确认，功能可以以合成 E2E 证据完成开发，但不得宣布该场景已经验收。

全部完成的标准是：v5 显式接口可重放地驱动零签名模型双目标通信输出，已有签名和静态 API 回归通过，独立校验能发现接口篡改，审计哈希完整，真实模型的验证状态与实际执行证据一致。

## 16. 留给实现者的决定

以下事项不改变外部契约，可由实现者按现有代码风格决定：

- 通用张量 helper 的具体函数拆分和兼容重导出方式，但不能产生循环依赖或两套 dtype/shape 规则。
- `ResolvedInterface` 与 `ModelInterfaceSpec` 采用同一名称还是别名，前提是构造、相等、序列化和公开导入兼容。
- 报告内部辅助函数、比较函数和测试夹具的组织方式。
- 在不改变字段语义的前提下补充更精确的端口/shape 诊断文本。

以下不属于可局部放宽项：零签名专用、已有签名不可覆盖、前置图绑定、无合成签名、单接口对象传递、独立重算、源模型不可变、确定性哈希、unknown 保留、无独立接口文件和静态 `deployable=false`。
