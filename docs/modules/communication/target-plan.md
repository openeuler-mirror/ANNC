---
title: Target 通信计划详细设计
type: module
status: active
owner: "@peterpanwr"
created: 2026-12-14
updated: 2026-12-15
tags: [module, communication]
related:
  - README.md
  - ../validate.md
  - ../output.md
---

# Target 通信计划详细设计

## 1. 设计概述

切分结果给出了节点归属和跨目标边。下游还需要知道一次调用应传递多少个张量、每个结果对应原图的哪些输入槽位，以及哪些控制依赖必须保留。同一个张量可能被读多次，某个结果也可能只通过公开接口返回。直接逐边生成调用参数会重复传输前者，遗漏后者。

`TargetCommunicationPlan` 将每个非 host 目标的计算节点组织成一次逻辑调用。规划器按原图张量聚合数据边，逐条保留控制边，并补齐公开接口映射。Binder 和 Connect 可以据此并行开发。更换通信算子时，只要模型、分区与边界契约不变，就可以复用同一份计划。

- 当前支持一个 host 和一个非 host 目标。host 发起调用，非 host 目标整体对应一次逻辑调用，目标内部允许存在多个不连通区域。
- 静态规划只读取模型和已校验的切分结果，不执行图、不改写节点。计划不包含具体通信算子、属性、生成节点名、部署地址或运行时参数。
- `target` 使用独立的 v3 契约。默认 `region` 路径继续使用 [v2 区域计划](README.md)，两者共享源模型接口解析，各自定义调用结构和校验规则。

## 2. 总体设计

### 2.1 模块边界

实线表示当前实现的数据流，虚线表示后续模块的协作关系。当前 `target` CLI 带 `--plan-only` 时交付通过复核的计划文件和审计文件；不带时接着按下文的描述文件改写两侧模型（Connect 已实现，见 [target.md](target.md)）。

```mermaid
flowchart TB
    M["SavedModelFile"] --> P["TargetCommunicationPlanner"]
    V["ValidatedPlan"] --> P
    P --> C["TargetCommunicationPlan"]
    C --> A["TargetCommunicationPlanValidator"]
    M --> A
    V --> A
    C --> W["write_communication_plan"]
    A -->|复核通过| W
    W --> F["communication-plan.json"]
    F -.-> B["Binder"]
    E["外部插件与配置"] -.-> B
    B -.-> S["算子静态描述"]
    S -.-> X["Connect"]
    F -.-> X
    G["源模型与切分结果"] -.-> X
```

| 模块 | 职责 | 对外结果 |
|---|---|---|
| [切分校验](../validate.md) | 检查节点归属和跨目标边界，允许数据依赖跨设备后返回原设备 | 无错误的校验报告，上游据此构造 `ValidatedPlan` |
| [Planner](../../../src/annc_partition/communication/target/planner.py) | 从候选边界和公开接口归纳一次调用 | 经独立复核的 `TargetCommunicationPlan` |
| [Validator](../../../src/annc_partition/communication/target/validate.py) | 从源图和节点归属重算边界，验证计划与原始依赖一致 | 成功返回 `None`，失败抛出异常 |
| [Output](../output.md) | 校验模型身份和标签，再次复核待写计划，原子发布 | 计划、分区、拓扑、校验报告及清单 |
| Binder（未实现） | 在模型旁产出通信算子描述文件，格式见 [call-op-spec.md](call-op-spec.md)；目前由使用者按所用的通信算子提供 | 算子描述文件 |
| Connect（[target.md](target.md) §3.10） | 结合源模型、切分结果、计划和描述文件生成节点并重连边 | 改写后的两侧模型 |

### 2.2 关键设计决策

1. **分开记录逻辑调用与算子绑定。** 规划阶段能确定数据和控制依赖，具体节点数量、命名和端口布局取决于绑定结果。将这些选择留到下游，规划校验就能独立于具体实现。
2. **按张量去重，按槽位保留用途。** 每个方向的一个 `node:port` 只占一个逻辑位置。消费者数组保留全部原始输入槽位，避免同一节点多次使用同一张量时丢边。
3. **区分模型接口与调用边界。** host 上的公开输入可能先经过预处理，callee 的公开输出可能没有 host 消费者。完整接口用于恢复对外映射，调用边界只描述该调用承接的部分。

## 3. 详细设计

### 3.1 UML 类图

[计划数据类](../../../src/annc_partition/communication/target/plan.py) 使用冻结的 dataclass，序列字段用元组表示。关联线上的基数分别适用于所列的每个字段。`ModelInterfaceSpec` 与 `InterfaceTensor` 复用 [reader 的接口类型](../../../src/annc_partition/reader/interface.py)。

```mermaid
classDiagram
    direction TB
    class TargetCommunicationPlan {
        +int schema_version
        +str graph_sha256
        +tuple tags
        +str partition_spec_sha256
        +str host
        +serialize() bytes
        +sha256() str
        +from_bytes(data) TargetCommunicationPlan
    }
    class TargetCall {
        +str id
        +str caller
        +str callee
        +tuple nodes
    }
    class ModelInterfaceSpec {
        +str signature_name
        +str source
    }
    class InterfaceTensor {
        +str name
        +str tensor
        +str dtype
        +tuple shape
        +str evidence
    }
    class BoundaryTensor {
        +str name
        +str tensor
        +str dtype
        +tuple shape
        +str evidence
        +tuple public_names
    }
    TensorConsumerRef : +str node
    TensorConsumerRef : +int index
    ControlEdgeRef : +str source
    ControlEdgeRef : +str target
    ControlEdgeRef : +int index
    TargetCommunicationPlan "1" --> "1" ModelInterfaceSpec : interface
    TargetCommunicationPlan "1" *-- "1..*" TargetCall : calls
    ModelInterfaceSpec "1" *-- "1..*" InterfaceTensor : inputs / outputs
    TargetCall "1" *-- "0..*" BoundaryTensor : inputs / outputs
    TargetCall "1" *-- "0..*" ControlEdgeRef : control_inputs / control_outputs
    BoundaryTensor "1" *-- "0..*" TensorConsumerRef : consumers
```

类图中的 `shape` 允许为 `None`。`calls` 的基数表示数据结构的容量，当前规划器每份计划只生成一个调用。

### 3.2 序列化契约

JSON 对象的所有字段均必填，解析器拒绝未知字段。空集合写成 `[]`。`granularity` 和 `deployable` 由序列化方法固定写入。

| 顶层字段 | JSON 类型 | 约束与含义 |
|---|---|---|
| `schema_version`、`granularity`、`deployable` | 整数、字符串、布尔值 | 分别固定为 `3`、`"target"`、`false` |
| `graph_sha256` | 字符串 | 原始 SavedModel 文件字节的 SHA256，剪枝后保留该身份 |
| `tags` | 字符串数组 | 所选 MetaGraph 的标签，排序且无重复 |
| `partition_spec_sha256` | 字符串 | `PartitionSpec.serialize()` 的 SHA256，两种摘要均为 64 个小写十六进制字符 |
| `host` | 字符串 | 发起调用并持有公开接口的目标 ID |
| `interface` | 对象 | `signature_name`、`source`、`inputs`、`outputs`。来源为 `signature` 或 `explicit`，输入、输出各至少一项，分别按逻辑名排序且不重名 |
| `calls` | 数组 | 按 `callee` 升序，每个非 host 目标对应一次调用，调用 ID 在计划内唯一 |

| `TargetCall` 字段 | JSON 类型 | 约束与含义 |
|---|---|---|
| `id`、`caller`、`callee` | 字符串 | 调用标识、发起目标、接收目标。`caller` 等于 `host`，`callee` 与其不同 |
| `nodes` | 字符串数组 | 目标的原图计算节点名，非空、去重、按字典序排列。共享基础设施由切分结果记录 |
| `inputs`、`outputs` | 边界张量数组 | 分别按完整 `tensor` 字符串升序去重。下标表示逻辑参数或结果序号 |
| `control_inputs`、`control_outputs` | 控制边数组 | 每项为 `{source, target, index}`，按这三个字段依次排序。端点是原图节点名，不带 `^` 或端口 |

`InterfaceTensor` 使用下表前五个字段，`BoundaryTensor` 使用全部七个字段。

| 字段 | JSON 类型 | 含义 |
|---|---|---|
| `name` | 字符串 | 接口张量使用逻辑名，边界张量使用原图生产节点名 |
| `tensor` | 字符串 | 完整原图引用 `node:port`，零端口显式写作 `:0` |
| `dtype` | 字符串 | TensorFlow 类型名，如 `float32`。调用边界拒绝资源、变体和引用类型 |
| `shape` | 数组或 null | `null` 为秩未知，`[]` 为标量，`[null, 4]` 为首维未知。已知维度为非负整数 |
| `evidence` | 字符串 | `observed` 表示从模型或已解析的类型信息取得，`declared` 表示来自声明 |
| `consumers` | 对象数组 | `{node, index}` 按节点名和槽位排序去重，`index` 是原图 `NodeDef.input` 的零基下标 |
| `public_names` | 字符串数组 | 该调用承接的公开输入或输出名，按字典序去重。每个名字都要在同方向的公开接口中映射到同一张量 |

### 3.3 公共接口

下列规划和校验接口从 `annc_partition.communication` 导入。直接调用规划器时，使用切分时绑定的模型，确保剪枝后的节点集合一致。

```python
from annc_partition.communication import (
    TargetCommunicationPlan,
    TargetCommunicationPlanner,
    TargetCommunicationPlanValidator,
)

source = validated.model if validated.model is not None else model
plan = TargetCommunicationPlanner().plan(source, validated)
raw = plan.serialize()

received = TargetCommunicationPlan.from_bytes(raw)
TargetCommunicationPlanValidator().validate(source, validated, received)
```

- 统一入口 `CommunicationInserter(SplitGranularity.TARGET).plan(model, validated)` 自动选择绑定模型，通过 [backend.py](../../../src/annc_partition/communication/backend.py) 分发。`plan_communication(..., granularity=...)` 和 `CommunicationInserter(...)` 均接受 `SplitGranularity` 或对应的字符串 `"region"`、`"target"`。`insert()` 仅支持 `region`。
- `plan()` 和 `validate()` 可显式传入 `custom_ops=...`，用于解析**源图**中未注册算子的输出类型。默认沿用 `validated.custom_ops`。两者均存在时摘要必须一致。
- `to_json_dict()` 和 `from_json_dict()` 供进程内交换。`serialize()` 和 `from_bytes()` 供文件或进程间交换。反序列化无需读取模型。

### 3.4 边界分析与生成算法

1. **核对输入。** 比对模型、切分结果和 PartitionSpec 中的模型摘要，检查切分报告无错误，并确定唯一的非 host 目标。
2. **解析接口。** 优先选择 `serving_default`，否则要求唯一签名。零签名模型使用切分阶段已解析的显式接口。公开输入必须由 `Placeholder` 或 `PlaceholderWithDefault` 产生，且不能属于共享基础设施。
3. **收集数据边。** 遍历 `candidate.boundary_edges`，将 host 到 callee 的数据边归入 `inputs`，反向归入 `outputs`。以规范化的 `node:port` 为键，收集每条边的消费节点和槽位。
4. **补齐公开接口。** 若公开输入的生产节点归属 callee，将其加入 `inputs`，记录逻辑名和 callee 内使用该张量的槽位。若公开输出由 callee 产生，即使 host 没有消费节点，也将其加入 `outputs` 并保留全部公开别名。
5. **合并类型与形状。** 优先取源图证据，缺失时使用已解析的声明。类型无法确定、已知类型冲突或已知形状冲突时拒绝规划。未知秩和未知维度保留为 `null`。
6. **收集控制边。** 按方向逐条记录 `source`、`target` 和 `index`。入向控制边从 host 指向 callee，出向控制边方向相反。控制边不占逻辑张量序号。数据和控制边共用原始槽位空间，同一调用内每个 `(消费节点, index)` 只能出现一次。
7. **构造调用。** 排序并冻结边界，计算 `id`，生成 `TargetCall` 和计划。要求每个边界张量至少有一个消费者或公开名，且调用至少有一个数据输出或控制输出。仅有控制输出时允许 `outputs=[]`。

### 3.5 示例推演

假设 `gpu/add` 是 callee 唯一的计算节点，源图中有以下输入列表。模型还通过公开名 `partial` 暴露 `gpu/add:0`。

```text
gpu/add.input = ["cpu/split:1", "cpu/split:1", "^cpu/flag"]
cpu/out.input = ["gpu/add:0", "^gpu/add"]
```

| 计划位置 | 记录结果 | 下游可据此确定的关系 |
|---|---|---|
| `inputs[0]` | `tensor="cpu/split:1"` | 逻辑参数 0 取自生产节点的输出端口 1 |
| `inputs[0].consumers` | `(gpu/add, 0)`、`(gpu/add, 1)` | 一份参数供两个输入槽位使用 |
| `control_inputs[0]` | `(cpu/flag, gpu/add, 2)` | 第 2 号输入是控制依赖 |
| `outputs[0]` | `tensor="gpu/add:0"`，消费者 `(cpu/out, 0)`，公开名 `partial` | 同一结果同时供 host 计算和公开接口使用 |
| `control_outputs[0]` | `(gpu/add, cpu/out, 1)` | 数据与控制依赖即使端点相同也要分别保留 |

### 3.6 独立校验

规划器从切分结果读取候选边界。[计划校验器](../../../src/annc_partition/communication/target/validate.py) 则从 `GraphView.edges` 和节点归属重算数据边、控制边及公开映射，逐项比较顺序、消费者、类型、形状和调用标识。这样即使候选边界漏掉一条控制边，也能在返回计划前发现差异。

复核会按所选 MetaGraph 和切分声明重新绑定公开接口，并核对缓存结果。张量端口不得超过源算子可确定的输出范围。合并形状证据时保留已知维度，已知秩或维度冲突时拒绝计划。

目标收缩可能引入原图没有的环。例如 `gpu/a → cpu/mid → gpu/b` 在原图中是一条单向路径。当两个 GPU 节点合在一次调用内，`cpu/mid` 必须等调用返回才能计算，而调用又必须先取得 `cpu/mid` 的结果。

校验器从源图中排除 callee 节点与共享基础设施，保留 host 内部的数据边和控制边。令 `U` 为调用在 host 上的输入生产者和入向控制源，`D` 为调用在 host 上的输出消费者和出向控制目标。从 `D` 出发进行多源广度优先搜索，若能到达 `U` 中任一节点（含起点自身），则拒绝计划。与该调用无关的 host 内部环不会触发此项错误。

## 4. 交互设计

### 4.1 规划与发布时序

```mermaid
sequenceDiagram
    participant CLI
    participant P as Planner
    participant V as Validator
    participant O as Output
    CLI->>P: 经门面分发 plan(source, validated)
    P->>P: 解析接口、聚合边界、构造计划
    P->>V: validate(source, validated, plan)
    V->>V: 重算边界、核对身份、检查调用环
    alt 复核失败
        V-->>P: 契约或能力异常
        P-->>CLI: 终止规划
    else 复核通过
        V-->>P: None
        P-->>CLI: TargetCommunicationPlan
        CLI->>O: write_communication_plan
        O->>O: 校验身份和标签，通过后调用校验器
        O->>V: validate(source, validated, plan)
        V-->>O: 复核结果
        alt 复核失败
            O-->>CLI: OutputError
        else 允许发布
            O->>O: 写入临时目录并原子替换
            O-->>CLI: 输出目录
        end
    end
```

### 4.2 下游交接与身份校验

在切分命令中指定 `--granularity target --plan-only -o out` 后，输出目录包含 `communication-plan.json`、`partition-spec.json`、`partition-graph.json`、`validation-report.json` 和 `output-manifest.json`，不生成两侧 SavedModel，清单中 `states.models_generated=false`。不带 `--plan-only` 时，命令行在计划复核通过后接着按模型旁的描述文件改写两侧并复核，输出两侧模型，见 [target 粒度调用导出](target.md)；其中的 `communication-plan.json` 与下面读取的是同一份。

```python
import hashlib
import json
from pathlib import Path
from annc_partition.communication import TargetCommunicationPlan

out = Path("out")
raw = (out / "communication-plan.json").read_bytes()
manifest = json.loads((out / "output-manifest.json").read_bytes())
if hashlib.sha256(raw).hexdigest() != manifest["communication"]["plan_sha256"]:
    raise ValueError("communication plan digest mismatch")
plan = TargetCommunicationPlan.from_bytes(raw)
calls_by_id = {call.id: call for call in plan.calls}
```

| 标识 | 计算规则 | 使用范围 |
|---|---|---|
| `call.id` | 对 `caller`、`callee`、`nodes`、有序输入输出张量引用和两组控制边组成的对象执行稳定 JSON 编码，取 SHA256 前 16 位十六进制，加 `target_` 前缀 | 计划内定位调用。下游按不透明字符串使用 |
| `plan.sha256()` | 对完整计划的 `serialize()` 字节计算 SHA256。编码使用 UTF-8、键排序、两空格缩进和末尾换行 | 对应清单中的 `communication.plan_sha256`，文件接收方直接校验原始字节 |

调用 ID 未覆盖 dtype、shape 和数据消费者槽位，单凭 ID 无法判断两份计划是否一致。建议 Binder 和 Connect 以计划摘要确认使用同一份计划，再按 `call.id` 关联调用。具体静态描述的字段由下游定义。Connect 应保持逻辑顺序，按原始槽位一次性重建输入列表，避免先删除控制边导致下标偏移。

## 5. 异常处理与能力限制

| 场景 | 处理方式 |
|---|---|
| 字段缺失或多余、版本错误、引用方向错误、槽位冲突 | `from_bytes()` 抛出 `CommunicationContractError` |
| 模型或切分摘要不符、接口不一致、边界重算结果不同 | 规划或独立校验抛出 `CommunicationContractError` |
| 目标数不受支持、公开输入属于共享基础设施、无可观察输出、调用依赖自身结果 | 规划或独立校验抛出 `CommunicationCapabilityError` |
| 写出前复核失败或文件系统出错 | 写出接口报告 `OutputError` 或 `OSError`，CLI 以退出码 2 结束，不发布部分结果 |

反序列化检查结构和计划内部一致性。只有结合相同的剪枝图、切分结果和源模型算子契约才能验证边界是否完整。静态复核通过不代表运行时可执行或数值一致。

## 6. 扩展与兼容性

- **增加通信实现。** 由绑定和连接阶段处理新增算子的属性、拓扑和配置。只要逻辑边界不变，v3 计划可以保持不变。
- **扩展目标数。** 当前算法只分析 host 与唯一 callee 之间的调用。支持多个 callee 前，需要明确目标间直接依赖、数据路由和跨调用判环规则，并同步扩展独立校验。
- **演进字段。** v3 严格检查字段集合。增删字段或改变顺序语义时应升级版本，同步变更生产端、解析端与契约测试。

## 7. 测试与验证

| 验证目标 | 对应用例 |
|---|---|
| 字节往返、非法字段、非零端口、重复消费与控制槽位 | [契约与规划测试](../../../tests/test_target_communication.py) |
| 显式接口、共享基础设施、仅控制输出、伪造边界和调用回环 | [规划与复核测试](../../../tests/test_target_communication.py) |
| 整目标收缩、host 捷径、控制链参与成环 | [粒度测试](../../../tests/test_granularity.py) |
| 源图未注册算子的类型契约贯穿规划和复核 | [自定义算子测试](../../../tests/test_custom_ops.py) |
| 五份文件、重复运行字节一致、错误计划拒绝发布 | [CLI 测试](../../../tests/test_cli.py) 与 [写出测试](../../../tests/test_output.py) |
