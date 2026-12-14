---
title: 手工切分模型的静态合并
type: module
status: active
owner: "@WuJunCode"
created: 2026-12-04
updated: 2026-12-10
related:
  - ../architecture.md
  - cli.md
  - reader.md
---

## 1. 职责与边界

`merge/` 根据显式契约组合两个图式 TensorFlow SavedModel，在切分流程前生成独立模型副本。
静态组合顶层图；单调用改写张量引用，多副本按已知 schema 改写名称及控制流元信息。
控制依赖不明确时拒绝；默认不执行图、不平均权重、不推测编码、不新增网络调用。
未开启 `--merge` 时主流程行为保持不变。所有输出仍为 `deployable=false`。

## 2. 目录与关键文件

| 文件 | 职责 |
|---|---|
| `contract.py` | 严格 JSON 契约、引用语法和诊断 |
| `boundary.py` | 接口证据校验、命名字段自动绑定及保守删除计划 |
| `facts.py` | 根据 OpDef 观察端口类型、形状、图引用及强连通分量 |
| `merge.py` | 连接改写、元信息策略、资源复制、原子输出及审计 |
| `binding.py` | 合并后在内存绑定切分哈希，校验并原子写回用户配置 |
| `expansion.py` / `namespace.py` / `resource_plan.py` | 多副本规划、名称改写、参数及临时资源分析 |
| `recovery.py` / `recovery_worker.py` | 资源快照、独立进程调度与可选完整加载验证 |
| `parameter_recovery.py` / `initialization.py` | 统一 checkpoint 迁移、分片读取、最小初始化依赖图和启动入口规划 |
| `__init__.py` | 公共 API |

## 3. 公共接口

```python
from annc_partition.merge import merge_models
merged_pb = merge_models(
    "inputs/a.pb", "inputs/b.pb", "merge.json", "merged",
    partition_output="partitioned",
)
```

返回合并目录中的 `saved_model.pb` 路径。错误抛出 `MergeError`，格式为 `code: subject: message`。
模型读取错误继续使用 `ModelReadError`；文件系统失败由 CLI 统一诊断。

CLI 先合并再切分：

```bash
annc-partition inputs/a.pb --merge --merge-model inputs/b.pb \
  --merge-config merge.json --merge-output merged \
  --config partition.json --output partitioned
```

示例中的四个合并参数必须成组提供，且须提供 `--config` 或 `--heuristic`。
合并目录和切分目录必须独立；切分失败时保留已完成的合并目录及报告。

### 3.1 契约示例

以下为合成命名字段接口示例；节点路径和字段数量不固定。模型路径仍由 CLI 提供。

```json
{
  "primary_call": "caller/call",
  "secondary_inputs": "callee/inputs",
  "secondary_output": "callee/result:0",
  "metadata_owner": "secondary",
  "non_owner_metadata": "reject",
  "resources": "none",
  "allow_unknown_signatures": true,
  "colocation_policy": "reject"
}
```

### 3.2 字段参考与自动规划

单调用形式以下八项全部必填，不自动选择策略；缺失、额外字段和重复 JSON 键均拒绝。

| 字段 | 语义 |
|---|---|
| `primary_call` | primary 调用边界的节点名称，不带端口；不限制算子类型名称，须具备下述接口证据 |
| `secondary_inputs` | secondary 输入边界节点名称；不限制算子类型名称，须具备下述接口证据 |
| `secondary_output` | secondary 返回张量，必须显式包含 `:port`；当前支持单返回 |
| `metadata_owner` | `primary` 或 `secondary`；选择签名以外的元信息底板，不自动判断 |
| `non_owner_metadata` | `reject` 或 `discard`；另一侧其他元信息非空时拒绝或显式舍弃，并审计；签名单独处理 |
| `resources` | `none`、`primary`、`secondary`、`graph_only`，见下文 |
| `allow_unknown_signatures` | 布尔值；连接张量 dtype、rank 或维度未知时是否允许继续，不是公开 SignatureDef 的开关 |
| `colocation_policy` | `reject` 或 `drop_deleted`；后者允许移除指向已删除节点的 `loc:@`，逐项审计 |

单调用形式仅包含上述八项。多副本形式用 `calls` 替代 `primary_call`，并显式提供
`variable_policy` 和 `external_resources`，见[多调用直接连接](#多调用直接连接)。每侧必须严格只有一个 MetaGraph。
输入及输出 PB 的实际 SHA256 由工具自动计算并记录。

自动规划根据用户指定的调用/输入/返回角色及模型内的命名字段证据连接，不以算子类型名称判断是否支持。
配置中的三个接口代表调用方声明的直接张量连接意图；工具不从属性同名证明业务语义或编解码等价。
当前支持下列元数据约定，不是任意手工切分图的自动发现：

- 两侧必须提供非空、唯一、UTF-8 编码的 `NameList`；primary 与数据输入逐项对应，secondary 与输出端口逐项对应。
- 输出数量优先从嵌入或已注册的 OpDef 取得；无法取得时，支持 `OutputTypes` 或 `T` 的非空类型列表作为接口声明。
  这是明确支持的属性约定，不能用 `_output_shapes` 或算子名字猜测输出数量；caller 必须恰好一个输出，secondary 输出数必须与字段数一致。
- 优先按完整字段 ID 精确匹配，不依赖顺序或固定数量；字段名内的冒号不自动删除。
- 精确匹配失败时，仅在所有 secondary 字段具有 `:0`/`:1` 后缀、去除后字段唯一且全部匹配、每对字段均有已知兼容类型时，
  才将其作为标记归一化。这是受证据约束的兼容规则，不把后缀当作张量端口；未知类型放行不能绕过该要求。
- caller 的 `InputTypes` 如存在，数量必须与输入字段数一致，且与可观察输入类型及对应输出类型一致；
  字段类型可由该声明或原输入张量提供，不伪造未知信息。
- 唯一允许排除的额外 caller 字段仍为首位 `batch_size`，且对应张量必须可确认是 int32/int64 标量。
  这是额外的兼容规则，不仅凭字段名称忽略输入；其他额外字段拒绝，判断依据写入报告。
- secondary 返回可指定非零端口，不猜测多返回映射。边界类型/形状兼容性仍由合并引擎检查。
- 自动删除两个边界节点；secondary 上游仅清理无外部消费者、无控制输入且不受可解析元信息保护的
  Pack/Placeholder/Const/Identity。共享、有状态或未知算子保留；由此产生的重名冲突仍报错，不扩大删除范围。
- 不生成控制绑定；边界控制输入及删除节点后仍需重接的控制依赖报错。已有无关控制依赖保留。
- 内部计划及报告不包含空的 `control_bindings` 或 `control_consumer_counts`；控制依赖只检查和保留，不重接。
- 生成的绑定、删除计划、辅助字段及 `contract.boundary_evidence` 写入报告；后者列出输出数量的来源、字段匹配方式和类型证据。
  类型、端口、形状、引用和新增环继续由引擎校验。

因此，更改算子类型名称不会直接导致拒绝；缺失上述字段/数量证据、归一化有歧义或类型冲突则明确报错。
只有张量形状、只有算子名称，或者采用其他属性编码而没有当前支持的接口描述时，仍不能自动建立绑定。

### 3.2.1 primary 签名保留规则

1. 默认保留 primary 的全部签名，保留接口键、method、dtype 和 shape；与 metadata_owner 无关。
2. 签名引用被替换张量时，依据生成的明确绑定更新张量引用。
3. 签名引用已删除且无替代关系的节点或不存在的张量时报错，禁止静默删除。
4. 检查 TensorInfo 的 dtype、shape 与合并图的已知信息是否兼容；未知信息在
   `metadata.signature_observations` 中逐项记录，不伪造确定值，也不证明数值等价。
5. primary 无签名时保持无签名，不使用 secondary 的中间接口；后续可用 PartitionSpec v6 的 `model.interface`。

推理签名当前只支持 dense TensorInfo；稀疏或复合编码明确报错，不自动清除签名。
TensorFlow 保留的 `__saved_model_init_op`、`__saved_model_train_op` 必须无输入、仅有同名输出，
可以引用 Operation 或 Tensor。Operation 按裸操作名保留或映射，检查节点存在性，不拼接端口；
允许官方格式中的 DT_INVALID 和未知 rank，不接受 Tensor dtype 或已知 shape 声明。
Tensor 引用保留端口并执行已知 dtype/shape 校验。
报告中 `metadata.signature_observations.kind` 区分 `operation` 与 `tensor`。
非法 Tensor 引用格式通过 `MergeError` 诊断，CLI 返回 2，不输出未捕获异常堆栈。

### 3.3 资源策略

- `none`：没有保留的变量节点、assets 声明或资源目录。其他有状态算子仍可能存在，静态检查不宣称无副作用。
- `primary` / `secondary`：仅一个资源归属侧，必须与 metadata_owner 相同；另一侧不得保留变量或资源目录。复制 owner 的 `variables/`、`assets/`、`assets.extra/`；拒绝软链接资源树。
- `graph_only`：明确仅做图结构组合，不复制 checkpoint/assets；即使包含变量也不声称可运行。报告列出变量及资源目录，适用于离线分析。

静态模式不合并 checkpoint，也不推断运行时资源的等价性。

### 多调用直接连接

把单调用示例的 `primary_call` 换成下面三个字段，其余字段继续必填，所有调用使用相同的 secondary 接口。

```json
{
  "calls": [{"primary_call": "caller/first", "namespace": "g0"},
            {"primary_call": "caller/second", "namespace": "g1"}],
  "variable_policy": "auto",
  "external_resources": "reject"
}
```

- 调用节点不能重复；命名空间唯一、互不嵌套，`annc_shared_g` 保留给共享节点。
- `variable_policy` 为 `auto`、`share` 或 `isolate`。有参数时须显式选择共享或隔离。
  `share` 共享参数和 Saver、初始化等生命周期依赖；G 提供资源时须保留唯一加载入口。
  `isolate` 改写命名资源身份；有参数时静态模式须采用 `graph_only`。
- `external_resources` 默认为显式填 `reject`；`preserve` 仅在 `graph_only` 可保留无法分析的外部操作。
- 每套 G 独立重写数据边、控制边、控制流帧、函数引用和临时资源；未知集合或函数状态按支持边界拒绝或按契约舍弃。
- 直接连接不新增执行门控，不保留未使用参数的求值依赖。与输入无关的 G 计算也可能在相应 C 参数未求值时执行。
  有状态写入的顺序、请求互斥及运行时调用协议仍须验证；报告记录每组绑定、命名和共享节点。

### 资源恢复与验证

单调用和多调用均可启用 `--merge-recover`（API 为 `recover=True`），使用同一套参数恢复实现。
默认只迁移参数并核对标准恢复小图，不导入完整推理图。
`--merge-verify-load`（API：`verify_load=True`）额外完整加载和执行启动检查；
提供 `--merge-validation` 样本或可重复的 `--merge-op-library PATH` 时也会启用完整加载。
每侧从 PB 同级查找三个约定资源目录，缺失则记录并跳过。
恢复按原 Saver 的 RestoreV2 赋值映射读取权重。实际缺少应有 checkpoint 时失败；无 Saver 时使用显式初始化器。
有 Saver 时，只允许缺少保存映射的局部变量使用初始化器，不能静默补齐缺失的全局参数。
初始化只导入所需的最小依赖图，先恢复依赖变量，再按依赖顺序执行；不导入完整推理图。
最小图复制初始化引用的纯函数及传递依赖；有状态函数、资源或引用类型捕获仍明确拒绝。
同一变量在集合内或不同集合中的 VariableDef 必须一致，一致时去重、冲突时报错，不依赖集合遍历顺序选择。
未注册操作、未知有状态操作、请求 Placeholder、资产依赖、循环依赖或覆盖其他变量的初始化会明确失败。
启动入口依次取 `__saved_model_init_op`、`saved_model_main_op`、`legacy_init_op`，补充两侧 serving 入口。
已知入口去除遗留变量初始化依赖并重建表初始化主入口，避免加载覆盖 checkpoint；标准主入口写变量时拒绝恢复。
两侧各自有效的标准启动入口可以同时存在，合并时按节点去重并统一为一个加载入口。
统一入口写入 `saved_model_main_op` 集合，避免将无输出的启动操作暴露为推理签名。
生成入口还要检查保留节点的实际数据/控制依赖闭包；表初始化仍能到达变量写入时拒绝，不仅从检查集合中排除写入节点。
未知私有启动入口保留并记录，不能自动宣称已经验证。
两侧已知运行元信息合并，资产按来源隔离，复制时核对指纹，最终重建 checkpoint。复杂 Saveable 和未知资源需要适配。
标准 RestoreV2 分片恢复保留原 `shape_and_slices`，校验完整形状、切片范围、dtype 和目标变量形状；
通过标准恢复内核直接读取分片，不将整个大参数读入 Python 后再逐份切分。

恢复流程分为三个步骤：

1. 静态解析原恢复链，记录来源、参数键、切片、dtype、目标变量和共享/隔离映射。
2. 使用独立 CPU 小图的 RestoreV2/SaveV2 读取张量并分批写临时 checkpoint，再合并成统一 checkpoint。
   每批最多 256 个张量，估算数据量超过 64 MiB 时另开一批，单个超大张量单独写入。输出最多 256 个数据分片，超出时明确报错。
   输出按每个目标变量名保存完整的分片值，输出切片为空；C/G 同名来源不会覆盖，share 只写一次，isolate 分别写入。
   同步清除变量定义中来源 checkpoint 的 SaveSliceInfo，避免以后创建 Saver 时重新使用旧分组键。
   不向 PB 写入参数 Const，工作内存受分批缓存、单个大张量及初始化状态影响。
   标量字符串以原始字节保存和校验，包括尾随 NUL。引用变量使用原赋值节点的形状校验设置。
   CPU 小图清除原放置和共置约束。若不同原设备上的显式共享资源名会在 CPU 小图内发生冲突，则明确拒绝。
3. 静态添加新的恢复链、保存链及 SaverDef；在新进程中只导入标准变量与生成链，实际恢复并精确核对所有参数。

默认保留两侧受支持的资产描述和启动信息，但不执行表初始化、私有资源或推理；
报告中的 `startup_pending` 标明待运行入口，`startup_verified=false`。
`parameter-plan.json` 记录逐变量来源与生成节点；报告的 `parameter_values_verified`、`parameter_restore_verified`
表示参数与标准恢复小图已验证，不表示完整模型加载或业务数值等价。
未执行完整加载时，`bundle_load_verified`、`runtime_ready`、`numerically_validated` 和 `deployable` 保持 false。
从默认完整加载的版本迁移时，依赖加载结果的脚本需显式传入 `--merge-verify-load`。
`runtime_ready` 还要求实际执行推理。按错误阶段分流的脚本需识别 `parameter_plan`、`startup_plan`、`initialization`、`parameter_migration` 和 `parameter_verification`。
显式完整加载通过后更新启动和加载证据；样本执行和数值比较另行记录，`deployable` 始终为 false。
完整加载执行启动后，再逐变量精确比较 checkpoint，参数变化则报错，不将“变量已初始化”当作参数正确的证据。
完整加载失败时，已经通过参数恢复核对的 PB/checkpoint 仍保留并报错。
参数验证通过前发生失败时，回退 PB 并清理 checkpoint 和参数清单，报告同步更新写入状态。
始终保留输入不可变、资源快照和原子发布约束；失败保留诊断候选并停止后续切分。

`--merge-validation samples.json` 按 `serving_default` 或唯一业务签名的键绑定输入，并检查 dtype，避免有损转换。例如：

```json
{"cases": [{"inputs": {"x": [1.0]}, "expected": {"y": [2.0]}}], "rtol": 1e-5, "atol": 1e-6}
```

报告记录恢复、全新进程加载、样本执行和数值对照。样本执行与哈希使用同一份数据，浮点输出按容差比较。发现资源或后续恢复失败时保留候选和诊断，并停止切分。

### 3.4 与切分规则的身份绑定

启用 `--merge --config partition.json` 后，一条命令即可合并、绑定并切分，无需预生成或复制哈希。
切分配置须包含 `model` 对象；`graph_sha256` 可以省略、为 null、空字符串或与本次合并哈希不同的值。
合并成功后，工具用整个合并 PB 的实际 SHA256 替换内存配置中的该字段，严格校验其余配置，
再原子写回**用户传入的 partition.json 文件**，并直接用内存中的已绑定规则执行切分。
已有哈希正确时不重写文件；更新时发出日志，保留其他字段的 JSON 值，缩进统一为两空格。
配置文件及其目录须可写；软链接配置拒绝写回。读取到写回间检测到内容变化时拒绝覆盖。
写回失败则不进入切分；其他配置字段不合法则不写回。合并失败不修改配置；
合并及绑定成功但后续切分失败时，合并模型和更新后的配置均保留，哈希仍指向已生成的模型。
该更新不代表切分规则语义已被批准；节点规则仍须针对合并图，随后执行独立校验。
未启用 `--merge` 时，严格检查配置中声明的哈希，不自动补齐、覆盖或写回。
primary 无签名时，可在 PartitionSpec v6 中使用 `model.interface`；已有签名不可覆盖。
启发式模式不需要预填切分哈希，但仍需可解析的公开接口及有效硬件描述。

Python API `merge_models()` 仅生成合并模型。需要绑定配置时，显式调用公开 API
`bind_partition_config(path, merged_sha256)`；该 API 返回已验证的内存 PartitionSpec 并完成上述写回。

## 4. 不变量与跨模块约束

- 输入 PB 和资源只读；新目录不存在才发布；部分输出失败清理 staging。
- 输出目录不得包含或位于任一输入模型目录内，也不得与切分输出目录嵌套。
- 保留输入模型的节点顺序；序列化确定；报告包含来源哈希、选择标签、完整契约、端口观测和改写消费者数。
- 单调用形式节点重名拒绝；`calls` 形式按显式命名空间隔离 secondary 副本及已知引用，仍拒绝最终重名。
- 函数库合并：同名同内容去重，同名不同内容拒绝。函数体不切开，边界必须在顶层。
- 使用两侧嵌入 OpDef 和运行环境注册表观察类型；无法观察时不造值。
- 保留已有强连通分量内的循环；拒绝改接形成跨原分量的新环或新自环。不证明循环执行等价。
- 只检查已知类型/形状兼容；字符串协议、batch 语义、稀疏布局、请求顺序需用户确认。
- owner 的集合/SaverDef 保留并检查可直接解析的节点引用；opaque bytes 集合只列出供核验，不猜解。
  `node_list` 逐项保留引用类别：裸操作名映射为裸操作名，Tensor 名保留目标端口；混合集合合法。
  一个操作的输出映射到多个不同操作时，裸操作引用存在歧义，拒绝猜选；多个端口映射到同一操作时允许。
- OpDef 输出类型解析保留 `is_ref` 标志，包括类型列表；Ref dtype 不降为普通值类型，合并边界明确拒绝 Ref。
- TF2 object graph/captures 不支持：检测后报错，需恢复并重新导出；其他 MetaGraph 不随输出保留。
- 合并成功不绕过原切分的自定义算子、资源、控制流及通信能力校验。

## 5. 修改与扩展指引

先扩展接口协议及独立测试，再扩展转换。不得凭节点同名、相同 shape 自动连线，不允许为了通过检查
隐式增加 Cast/Reshape。状态合并、其他接口编码、命名空间和 TF2 导出的扩展条件见第 7 节。

## 6. 测试与验证

`tests/test_merge.py` 覆盖确定性、多端口、控制边、冲突、资源和元信息；多 MetaGraph 读取拒绝复用 `tests/test_reader.py`。
`tests/test_merge_e2e.py` 黑盒验证 CLI 完整合并再切分、输入不可变及失败产物处理。
`tests/test_merge_expansion*.py` 覆盖多调用、共享参数、分支、TensorArray 和初始化入口。
`tests/test_merge_recovery*.py` 覆盖恢复映射、资源隔离、资产迁移和验证证据。设置
`ANNC_PARTITION_TEST_MERGE_NUMERIC=1` 后执行可运行合成图的数值检查，不推广到用户自定义算子图。
回归还覆盖集合导入后的 Operation/Tensor 类别、非零端口、引用类型边界、操作签名、非法签名引用和 CLI 错误码；
上述开关也启用 TensorFlow 导出、合并后加载及初始化/训练签名保留的验证。

```bash
python -m unittest discover -s tests -p test_merge.py -v
python -m unittest discover -s tests -v
python tests/tools/coverage_report.py
```

## 7. 后续迭代与需要的信息

当前支持命名字段协议的自动绑定、单返回连接、保守边界删除、primary 签名保留与校验，
以及合并后切分哈希自动绑定。
以下迭代针对当前明确不支持或证据不足的场景，不意味着自动放宽现有校验。

| 迭代 | 待扩展能力及当前边界 | 所需额外信息 |
|---|---|---|
| I1 | 其他接口编码及多返回；当前不限制算子名称，但要求支持的命名字段与数量证据，且 caller 为单输出 | 其他切分工具的接口清单、字段属性编码、稳定字段 ID、输入输出对应关系和公开样例；多返回需要逐返回语义，不能猜测端口对应 |
| I2 | 两侧元信息组合及更多引用编码；多副本已支持已知引用的命名隔离，其他元信息仍选择单一 owner | Saver/资产/集合的引用编码，尤其是不透明集合的解析规范及冲突处理要求 |
| I3 | 扩展恢复到定制 Saveable、变换恢复和可变持久资源；标准 RestoreV2 切片已支持 | 完整 checkpoint/assets、变量来源 ID、更新/共享语义、恢复代码和目标 TF 版本 |
| I4 | 编解码、合批及控制依赖适配；当前仅直接张量连接，无法重接的控制依赖拒绝 | 边界算子源码或 ABI、序列化协议、batch 与请求顺序、稀疏/Ragged 表示，以及控制依赖涉及的副作用和执行顺序 |
| I5 | TF2 对象图、函数体边界及复杂签名；当前不处理非空对象图、函数体内边界和非 dense TensorInfo | 原导出代码、ConcreteFunction/captures、对象图与函数签名，以及稀疏/复合接口的组成张量和重新导出方式 |
| I6 | 可复用的运行等价验证流程；现有静态检查和合成图数值测试不能证明任意用户模型等价 | 可执行的原组合链或切分前模型、完整权重和算子环境、代表样本、预期输出、状态序列与误差阈值；已有外部验证证据应绑定模型、代码及环境版本 |
| I7 | 性能与部署验证；当前静态合并不宣称可部署或性能等价 | 自定义算子库、CPU/GPU 运行环境、真实 batch、端到端 tracing、SLA、并发及外部资源依赖 |

实际案例必须放在仓库外。仓库内代码、示例和测试只使用合成或公开模型。

## 8. 关联项

[系统架构](../architecture.md)、[CLI](cli.md)、[reader](reader.md)。
