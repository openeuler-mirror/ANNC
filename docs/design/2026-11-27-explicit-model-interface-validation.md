---
title: 零签名 SavedModel 显式接口：管线集成与验证
type: design
status: implemented
owner: "@li-yancheng"
created: 2026-11-27
updated: 2026-11-30
tags: [design, saved-model, explicit-interface, validation]
related:
  - 2026-11-27-explicit-model-interface.md
  - ../architecture.md
  - ../modules/reader.md
  - ../modules/communication/README.md
---

# 零签名 SavedModel 显式接口：管线集成与验证

本文接续 [契约与绑定](2026-11-27-explicit-model-interface.md)，覆盖活性剪枝、通信图转换、独立校验、审计、错误语义与验收。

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
- `README.md`、`docs/architecture.md`、`docs/modules/spec.md`：schema v5、配置示例、管线、产物和错误说明。
- `docs/modules/partition/scope.md`：说明内置零签名自动入口尚未提供接口声明入口，不暗示已经支持。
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
