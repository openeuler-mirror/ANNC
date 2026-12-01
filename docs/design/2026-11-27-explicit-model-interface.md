---
title: 零签名 SavedModel 显式接口：契约与绑定
type: design
status: implemented
owner: "@li-yancheng"
created: 2026-11-27
updated: 2026-11-30
tags: [design, saved-model, signature-def, explicit-interface]
related:
  - README.md
  - ../architecture.md
  - 2026-11-27-explicit-model-interface-validation.md
  - ../modules/spec.md
---

# 零签名 SavedModel 显式接口：契约与绑定

本文记录 `model.interface` 的配置契约、已解析接口对象与前置图绑定决策。剪枝、通信、独立校验、审计与验收见 [管线集成与验证](2026-11-27-explicit-model-interface-validation.md)。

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
