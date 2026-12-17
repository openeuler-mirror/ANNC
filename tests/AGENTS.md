# tests/AGENTS.md — 测试系统与覆盖率

适用范围：`tests/`（含 `tests/tools/coverage_report.py`）以及本项目全部测试与覆盖率门禁。全局目标、模块边界和依赖约束见根 [AGENTS.md](../AGENTS.md)。

文档约束：遵守根 AGENTS.md 的“文档分层与规模”规则；本文件只覆盖测试与覆盖率工具，目标 ≤250 行，变更同步本文件 Changelog。

状态：UT/E2E 分层与 CI 门禁为设计；`tests/tools/coverage_report.py` 已实现，可统计整体与逐模块行覆盖率（含 CLI 子进程）。测试目录从当前的扁平 `tests/test_*.py` 迁移到 `tests/unit`/`tests/e2e` 仍待实施。

## 目标与硬约束

- 代码相关提交：修改 `src/annc_partition/**/*.py` 可执行代码的提交。此类提交必须同时包含实现与测试，新增可执行代码行覆盖率 ≥ 80%；按提交和变更集聚合双重检查。
- 测试分两层：UT 在进程内覆盖模块与组件契约，允许组合 reader/partition/validator/output，但不启动 subprocess、不执行图；E2E 以子进程黑盒调用 `python -m annc_partition`，覆盖 CLI、文件系统、原子发布和 TF 2.20 加载。
- 默认测试离线、确定性、无外部服务；库 API 的静态 Placeholder 导出只在明确传入设备绑定时测试，CLI 仍以通信产物为默认；真实模型、TF 加载和慢用例用环境变量显式开启，缺失时 skip 并写明原因，不得静默通过。
- 测试环境固定 Python 3.11 + TF 2.20.x，不要求 GPU；设置 `CUDA_VISIBLE_DEVICES=""`、`TF_CPP_MIN_LOG_LEVEL=2`，不断言 TF 日志内容。
- 测试不得修改输入模型或资源目录；不得伪造执行、数值或可部署结论。默认 E2E 必须断言 `deployable=false`、存在通信计划与 `AnncRemoteCall`；不再覆盖 Placeholder-only 或 legacy 外置 callee 产物。
- E2E 用例不导入 `annc_partition` 业务模块；模型指纹用 `hashlib` 计算，配置从 CLI 产物或独立 payload 生成，保持黑盒。
- 断言行为、诊断和可观察结果，不把私有实现写进测试；诊断用例同时断言 `code`、`subject` 和关键消息。优先公共 API，仅当私有函数承载复杂纯逻辑（如 `_control_flow_refs`、`_filter_collections`）时直接测试。
- 非目标：性能/压力、变异测试、跨平台矩阵、数值等价与部署验证；这些用例在用户指定的远程服务器门禁单独设计。

## 分层与目标目录

```text
tests/
  __init__.py
  fixtures/
    __init__.py
    models.py          # SavedModel/GraphDef/MetaGraph 构造器
    specs.py           # PartitionSpec payload 构造器
    golden/            # 稳定 JSON 期望：错误码集合、manifest 键
  tools/
    coverage_report.py # 整体/逐模块行覆盖率统计
  unit/
    __init__.py
    test_cli.py
    test_config_errors.py
    test_spec.py
    test_reader.py
    test_graph.py
    test_partition.py
    test_validator.py
    test_output.py
    test_inspect.py
    test_communication.py
  e2e/
    __init__.py
    test_cli_contract.py
    test_pipeline.py
    test_failure_atomicity.py
    test_determinism.py
    test_tf_load.py
    test_real_models.py
```

- 现有 `tests/test_*.py` 按归属迁入 `unit/` 或 `e2e/`：`test_cli.py` 中解析/accessor 留在 `unit/`，subprocess 用例迁入 `e2e/`；其余现有文件先整体迁入 `unit/`，再补纯模块用例。`tests/helpers.py` 收敛为 `tests/fixtures/models.py` 的构造器，不再保留双路径 import fallback。
- `tests/fixtures` 只构造真实 protobuf，不 mock TF 内部；每个用例用 `TemporaryDirectory` 隔离，不写仓库目录。可替换文件系统/环境边界（如读取失败、资源目录形态），但不 mock 被测模块本身。
- 共享夹具需要覆盖：多 MetaGraph/tags、SignatureDef、CollectionDef（node_list/bytes_list）、SaverDef、FunctionLibraryDef、`_output_shapes`、`_class` colocation、`cond_context`/`while_context`、变量与初始化闭包、`variables/`/`assets/`/`assets.extra/` 资源目录。
- 真实模型不进入仓库：`ANNC_PARTITION_TEST_MODEL`（任意单文件 SavedModel）、`ANNC_PARTITION_TEST_DLRM`（DLRM）按需提供；DLRM 用例先核对固定图哈希，不匹配时 skip 并写明原因。当前 v6 规范由测试夹具按图构造，不保留旧版 DLRM 配置。真实模型用例只进 nightly/manual，不参与逐提交门禁的覆盖率分母。

## 覆盖率统计工具（已实现）

```bash
python tests/tools/coverage_report.py
python tests/tools/coverage_report.py --json coverage.json --fail-under 80
python tests/tools/coverage_report.py --no-subprocess   # 快速，但 CLI 子进程不计
```

- 默认来源 `src/annc_partition`、测试目录 `tests`；输出整体行覆盖率与逐文件表格。
- 通过临时 `sitecustomize` 注入子进程追踪，`python -m annc_partition` E2E 子进程也会计入。
- 使用 AST 近似可执行语句行，不含分支覆盖率；CI 的新增行门禁仍以 `coverage.py + diff-cover` 为准。
- `__main__.py`、docstring、`if TYPE_CHECKING:`、`# pragma: no cover` 行不计入分母。
- `--fail-under` 只检查整体行覆盖率；逐提交新增行覆盖率由 CI 的 `diff-cover` 检查。
- `--json` 输出 `tests`/`total`/`modules` 三段；`modules[文件名]` 含 `covered`、`total`、`percent`、`missing`。

## UT 覆盖矩阵

| 模块 | 必须覆盖的行为 |
|---|---|
| `cli` / `main` | 选项解析、互斥与必选、accessor、`-v`/`-vv` 分级、`[annc]` 前缀、成功时 stdout 仅 NOTICE、各模块 warning 进 stderr、读/切分/校验/通信/输出各阶段错误映射到退出码 2、成功退出码 0、失败时 `-v` 输出完整报告、`--custom-ops` 解析与契约出错时退出码 2；`--call-option` 与 `--plan-only` 的解析、互斥与误用；`--granularity target` 端到端（按描述导出两侧模型与 I/O 文件且可复现、`--plan-only` 只导出计划、缺描述或缺选项时退出码 2 且不留输出目录） |
| `log` | 默认 WARNING、`-v` INFO、`-vv` DEBUG 的级别映射；`[annc]` 格式；多行与异常行前缀；`configure` 幂等、保留外部 handler、清除 NullHandler、不触碰 root；`emit_result` 写 stdout |
| `config` / `errors` | 包内 `infrastructure.json` 默认值与排序去重、非法配置报错、`stable_json_bytes` 稳定序列化、`PartitionValidationError` 摘要截断 |
| `spec` | PartitionSpec v6 全部分支：未知字段与版本拒绝、`model.interface` 严格解析/规范化/哈希、零签名显式接口与已有签名拒绝、SHA256、tags、`partition.targets[].machine_id/devices[].units`、目标 id 与保留值、直接构造校验、`partition.host`、重复项、origin、infrastructure 覆盖、文件不存在/读取失败/JSON 解析失败、稳定字节往返；自定义算子契约的版本与 `spec_kind`、`output_dtypes` 与 `output_types_attr` 二选一、dtype 名称规范化、重复算子、单文件与目录加载、空目录与读取失败、显式路径与同目录 `customop/` 的查找顺序 |
| `reader` | 单/多 MetaGraph、tags 精确匹配、空 tags、字符串 tags 拒绝、无匹配/歧义、空图、缺失文件、读取失败、解码失败、SHA/大小/版本/签名/函数计数、`copy_*` 隔离；`reader/tensors.py` 的输出 dtype 解析（节点 `OutputTypes`/契约 → 已注册 OpDef → unknown，不按属性名猜测：固定类型、类型属性与默认值、`number_attr`/`type_list_attr`、非零端口、定宽属性缺失与 OpDef 默认值、引用型输出、仅占位符读 `shape` 属性） |
| `graph` | OpClassifier 五类分类（含未注册 custom）、GraphView 节点/边/控制边/端口、scope_index 祖先与前缀、colocation 组、控制流原子区域、共享基础设施闭包（变量、写、读、传递生产者、SaverDef/初始化 collection 根）、dtype/shape unknown、FunctionCatalog、自定义算子契约只填充未注册算子的输出 dtype、`io.output_types_attr` 逐节点读取（单个类型、类型列表、缺属性/不存类型报错）、同一算子不同节点各取各的类型、节点 `OutputTypes` 优先与矛盾报错；collection 引用过滤把控制流上下文里重复的字符串引用（`loop_enter_names`、`loop_exit_names`）计入缺失判定，出口被剪枝的循环上下文随之删除 |
| `partition` | 身份与 tags 校验、N 目标 node/scope 展开、多子图归入同一 target、未知/空作用域、设备组重叠拒绝、仅基础设施单元拒绝、控制流扩展记录、边界重算（数据/控制、dtype/shape、端口、未知 dtype；dtype 与 shape 均与通信阶段同源）、指标、空侧、显式与自动 scope、公开输入 host 约束、同一 target 内设备组归属、`resolve()/validate()` 分层、`plan()` 只生成不校验、`design()` 组合独立校验、`evaluate()` 失败与成功、`resolve()`/`evaluate()` 对自定义算子契约的透传 |
| `validator` | 每个诊断码至少一例：`overlap`、`coverage`、`unknown_side`、`empty_side`、`shared_infrastructure_mismatch`、`shared_infrastructure_input`、`unresolved_input`、`control_flow_cut`、`colocation_cut`、`boundary_edge_mismatch`、`control_flow_crossing`、`resource_crossing`、`save_restore_crossing`、`custom_crossing`（无契约、控制边跨界或端口超出契约声明的输出数）、`boundary_dtype_conflict`（契约类型或已注册算子的输出类型与消费端 OpDef 要求的输入类型不一致；控制输入不占数据输入位置，消费端未注册、类型无法确定或槽位未经图确认时不判定；独立校验入口拒绝未携带或违背契约 dtype 的候选边）、`boundary_dtype_unknown`、`boundary_signature_unknown`（warning）、info `custom_op_described`（数据边、端口在契约范围内且类型一致）；静态设备重入保留准确归属与边界；报告排序、severity 分组、JSON/字节序列化 |
| `output` | 输出目录校验（等于输入目录、非目录、非空、空目录）、ConnectedPlan 双目标写出、AnncRemoteCall/callee 边界与共享基础设施、manifest `host`/`sides`/通信摘要、SignatureDef 与 Collection 删除记录、资源复制与 SHA、原子发布与失败清理、非法目标 id、携带 I/O 文件的一侧写出与 manifest 键，不合规或与模型自带文件（`saved_model.pb`、`device-binding.json`、资源目录）重名的 I/O 文件名拒绝、按 target 粒度的计划改写出的一对模型及其清单摘要（`kind`、`op_names`、`callees`、提示语）、确定性 protobuf 与 JSON 序列化；传入的 `ConnectedPlan` 与 `ValidatedPlan` 不配套、没有无 error 的复核报告、同一 target 出现两次、某侧哈希不描述其字节或传入的模型不是计划所切的那个时拒绝写出且不留输出目录，发布目录权限跟随 umask，切分未覆盖图中节点时报 `OutputError`；库 API 静态输出覆盖显式设备绑定、普通张量边界、未知 dtype/控制边拒绝及元数据过滤，CLI 始终覆盖通信产物 |
| `viewer` / `tools/partition-viewer.html` | 完整节点/内部边/控制边/shared 与各目标归属、稳定 graph JSON 与 SHA；目录消歧、四件一致性校验、`partition-spec.json` v6 接受与其他版本拒绝；环/自环布局、同侧连通分量不重叠、fit、内存 side 调整重算；按目标动态区域与图例、host 置首与目标 id 排序、跨目标切分边、共享置底、折叠后跨区域聚合边；大图默认区域展开与主组件展开、scope 前缀树/剪枝/标签、常量组聚合与 Top op 排除常量、override 优先级、自动下钻预算、聚合边样式、搜索展开上限、多层嵌套 bounds、宽 rank 换行/高瘦平衡；固定 HTML 无模型数据；节点不属于任何一侧时报 `PlannerError` |
| `inspect` / `communication` | 报告字段、设备/算子/custom op、全部告警分支、`format_text` 文本渲染、`ModelReadError` 转 `InspectError`；通信：默认签名与唯一签名解析、无签名/多非默认签名拒绝、调用区域划分与 host→device→host 合法链、多输入多输出、非零端口、未知秩/动态维度、schema v2 计划稳定序列化、caller/callee 重写、签名重建、独立复核、部署配置与线协议转换 |
| `communication/target` | 通信算子描述的词表：七种 `proto` 的 AttrValue 往返、空列表保持字段、字段不符与缺值报告、TensorFlow 节点名规则、调用节点命名、模板占位符原样替换、张量后缀、严格 JSON 接受标准文档并拒绝重复键、`NaN`/`Infinity`、BOM、非法 UTF-8 与过深嵌套；描述模型的 JSON 形状、可选字段与内容哈希；每种取值方式（字面量、四种边界来源、后缀、模板、选项）与选项的严格解析、按 target 换算；调用节点严格读取：字段集合、属性三选一、字面量按 `proto` 定型、来源与固定 `proto`、模板占位符、后缀；根、入口链与 I/O 节的严格读取，整份描述从内存与文件加载及路径诊断，模型旁描述的发现、显式覆盖与缺失时报出期望路径；I/O 文件按描述的模板渲染（列表槽位、`each`、重复槽位、字面量原样、规范字节）；读取描述要用 TensorFlow 核对 dtype 名，未安装时除严格 JSON 用例外整模块跳过并写明原因；按描述改写 caller：调用节点的输入与属性、消费者改接、控制边合并、公开输入重建、I/O 文件内容、与区域粒度 caller 的对照、确定性与输入不变、显式描述优先，以及无法物化的计划被拒绝；改写 callee：入口链的节点与属性、输入改接到扇出端口、I/O 文件内容、多端口张量的后缀标注、无数据输入时省略入口链，以及不属于该目标的节点、错位或指向未保留节点的控制边、不在 callee 上的输出与入口节点重名被拒绝；复核 caller：改写结果零错误，计划被校验器拒绝、调用 id 非法、换了别的描述、选项整数不同、选项缺失或不是整数时报出诊断而不抛异常、计划携带 endpoint、目标集合不符、模型解码失败、调用节点的算子/输入/属性集合与取值、残留节点、消费者改接、悬空引用、控制边、`SignatureDef` 与 I/O 文件，各自报出对应的诊断码、subject 与消息；复核 callee：换了别的描述、缺少调用节点与输出生产者、残留 host 节点、消费者没有改读扇出节点、入口链每个节点的算子/设备/输入/属性、外部控制输入、`SignatureDef` 与 I/O 文件；门面 `insert()` 在 target 粒度下规划、改写并复核，缺描述时拒绝，选项缺失或指向没有调用的目标时拒绝，`region` 粒度拒绝描述参数 |

## E2E 场景矩阵

| ID | 场景 | 关键断言 |
|---|---|---|
| E2E-01 | `--help` / `--version`（`python -m annc_partition` 与安装后的 `annc-partition`） | 退出码 0、关键选项与版本号一致；无 `--communication`/`--interface`，旧选项退出码 2 |
| E2E-02 | 缺少 model/`-o`、`-c` 与 `-g` 同时或都不给、未知选项/启发式 | 退出码 2、stderr 含 usage/错误原因 |
| E2E-03 | 模型路径不存在、目录输入、GraphDef-only 输入 | 退出码 2、明确诊断、无输出目录 |
| E2E-04 | `--heuristic scope` 与 rich Hardware v1 | CPU-only 硬件不能形成 Scope 规划；提供含两台机器、CPU/GPU 和所需有向直连的 Hardware 时生成 caller/callee；公开输入固定入口机器，配置可重放 |
| E2E-05 | `--config` 成功 | caller/callee、communication-plan/spec/report/graph/manifest 齐全，节点集合、AnncRemoteCall、自动签名与指标符合配置 |
| E2E-06 | 配置错误或校验失败（JSON/SHA/tags、colocation、控制流、资源、未知边界 dtype） | 退出码 2、stderr 含对应 code、不产生部分输出；`-v` 输出完整报告 |
| E2E-07 | 输出目录等于输入目录、已存在文件、非空目录 | 退出码 2、原目录内容不变 |
| E2E-08 | 空输出目录或父目录不存在 | 允许创建并替换为空目录 |
| E2E-09 | 输出阶段失败（如 `variables` 是非目录） | 退出码 2、目标目录不存在或保持空目录、无 `.out.tmp-*` 残留 |
| E2E-10 | 同一输入运行两次 | JSON 产物与各目标 `saved_model.pb` 字节一致；manifest SHA 可复核；protobuf 使用 deterministic 序列化 |
| E2E-11 | 输入不可变 | 模型文件与资源树 SHA256 前后一致 |
| E2E-12 | 默认、`-v` 与 `-vv` 输出契约 | 所有行以 `[annc]` 开头；默认 stdout 仅 NOTICE、stderr 含各模块 WARNING；`-v` 的 reader/partition/communication/output 阶段摘要进 stderr；`-vv` 含模块 debug；错误只进 stderr |
| E2E-13 | SignatureDef/Collection 跨侧引用 | 被删除的签名与集合记录在 manifest；留存的签名引用全部可解析 |
| E2E-14 | 资源快照 | `variables/`、`assets/`、`assets.extra/` 各目标完整复制，文件 SHA 与源一致；缺失目录不报错 |
| E2E-15 | TF 2.20 加载冒烟 | 合成无变量模型各目标可被 `tf.compat.v1.saved_model.loader.load` 导入；不执行推理、不声明数值一致 |
| E2E-16 | DLRM 真实模型（env-gated） | hash 匹配时，以 v6 设备组 fixture 验证两机器 Scope 规划、剪枝和通信产物；可选加载算子库后加载 caller，不匹配时明确 skip |
| E2E-17 | legacy 配置与缺签名模型 | `partition.remote` 按未知字段拒绝；零签名且无 `model.interface` 或多个非默认签名失败且无输出目录 |
| E2E-18 | v6 零签名显式接口 | 显式接口驱动剪枝、切分与通信；caller 有 `serving_default`，callee 只有调用签名；manifest interface 审计可重算；已有签名时拒绝 `model.interface` |
| E2E-19 | 自定义算子契约：`--custom-ops PATH`（文件或目录）与模型同目录的 `customop/` | 有契约的未注册算子跨边界成功，调用输入 dtype 等于契约值或节点 `output_types_attr` 属性的值，manifest `custom_ops` 记录来源路径与 SHA256，`deployable=false`；无契约或契约非法时退出码 2、stderr 含对应 code 或位置、不产生部分输出；模型与契约文件字节不变 |
| E2E-20 | target 粒度按描述导出：`--granularity target` 与模型同目录的 `callcontract/target.json`，`--call-option TARGET=INT` | 模型旁有描述时导出 caller/callee 两侧模型与各自的 I/O 文件，调用节点与入口链来自描述，清单 `communication.kind=target`，重复运行逐字节一致，`deployable=false`；`--plan-only` 只导出计划与审计文件；缺描述或缺选项时退出码 2、不留输出目录；参数误用（格式、重复、粒度不符、与 `--plan-only` 同用）在解析阶段退出码 2 |

## 覆盖率门禁

- 工具：CI 使用 `coverage.py`（dev extra，建议 `coverage[toml]>=7.6`）做行/分支采集，`diff-cover>=9` 做差异覆盖率；本地快速统计使用 `tests/tools/coverage_report.py`。继续使用 `unittest`，不引入 pytest 迁移。
- 配置：`source = ["src/annc_partition"]`、`branch = true`、`parallel = true`、`omit = ["src/annc_partition/__main__.py"]`；`exclude_lines` 只保留 `pragma: no cover`、`if TYPE_CHECKING:`、`if __name__ == .__main__.:`，不默认排除 `raise NotImplementedError`。
- 新增代码行的定义：提交在 `src/annc_partition/**/*.py` 新增或修改的可执行行（coverage 识别的语句行），不含注释、空行、docstring、纯类型块和入口块；删除行不计；纯重命名/移动通过 rename detection 排除；测试、文档、示例、配置 JSON 不计入。
- 门禁 A（逐提交）：对每个代码相关提交，checkout 该提交，运行完整 UT+E2E 覆盖率，`diff-cover coverage.xml --compare-branch=<commit>^ --fail-under=80`。实现与测试必须在同一提交，禁止先提交实现、后补测试。
- 门禁 B（变更集聚合）：对 PR/推送范围，`diff-cover coverage.xml --compare-branch=<merge-base> --fail-under=80`，防止拆小提交规避。
- 门禁 C（总量棘轮，advisory）：总覆盖率不得下降；每个里程碑至少 +2pp，直到 90%。不把总量作为阻塞条件，避免为了数字补无断言用例。
- 无新增可执行行的提交（仅文档/测试/配置/删除代码）豁免覆盖率门禁，但仍须全量测试通过；仅改配置/数据但改变行为的提交必须有行为测试（只是不计入新增行分母）。
- `# pragma: no cover` 只允许用于结构不可达或环境特定分支，必须在提交说明中给出理由；禁止用它凑 80%。
- 反作弊：禁止无断言测试、禁止 mock 被测模块、禁止仅为覆盖而调用私有函数（有行为断言的私有契约测试除外）、禁止删除/跳过既有测试来提升比例；新增诊断必须同时断言 code/subject/message。
- E2E 子进程覆盖率：`ANNC_PARTITION_COVERAGE=1` 时，E2E runner 用 `coverage run --parallel-mode -m annc_partition` 启动 CLI，`COVERAGE_FILE=.coverage.e2e`，并用 `--rcfile`/`COVERAGE_RCFILE` 指向仓库配置；本地默认用 `python -m annc_partition` 保持速度。
- 产物：`coverage.xml`、`htmlcov/`、逐提交 diff 报告与测试日志作为 CI artifact；失败时打印新增未覆盖行（file:line）。

## 推荐命令

本地快速统计：

```bash
python tests/tools/coverage_report.py
python tests/tools/coverage_report.py --json coverage.json --fail-under 80
```

CI 门禁（设计，待 dev extra 落地）：

```bash
pip install -e ".[tf,dev]"
coverage erase
COVERAGE_FILE=.coverage.unit coverage run -m unittest discover -s tests/unit -t . -v
COVERAGE_FILE=.coverage.e2e ANNC_PARTITION_COVERAGE=1 \
  python -m unittest discover -s tests/e2e -t . -v
coverage combine
coverage xml -o coverage.xml
diff-cover coverage.xml --compare-branch=origin/main --fail-under=80
```

- 迁移后本地快速反馈：`python -m unittest discover -s tests/unit -t . -v`；提交前跑完整 UT+E2E 与 `diff-cover --compare-branch=HEAD^`。
- CI 逐提交循环：对 `merge-base..HEAD` 中触及 `src/annc_partition/**/*.py` 的提交逐个 checkout（或 `git worktree`），重复上述采集，并以 `<commit>^` 为比较基准执行 `diff-cover`。
- 测试运行期不得访问网络；`coverage`/`diff-cover` 通过 dev extra 预装。CI 缓存 venv，但覆盖率数据必须每次重跑，不复用旧数据。
- 所有 subprocess 测试设置 timeout；禁止用 sleep 等待；skip 必须带原因；不复用跨用例的可变全局状态。

## 现状基线（2026-12-10，tests/tools/coverage_report.py）

411 个测试；全量子进程口径整体行覆盖率 88.9%（4715/5302 可执行行），显式接口模块、前置合并、自定义算子契约与边界 dtype 解析纳入覆盖统计。全量用例在提供完整 libstdc++ 的 node 环境下执行通过；instrumentation 注入的 `LD_LIBRARY_PATH` 可能遮蔽系统 libstdc++，导致 `GLIBCXX` 版本缺失时需显式清理该变量，或先用 `--no-subprocess` 定位业务缺口。默认跳过 3 个用例：gRPC loopback（`ANNC_PARTITION_TEST_REMOTE=1` 开启）和两项 DLRM 回归（`ANNC_PARTITION_TEST_DLRM` 指定模型，`ANNC_PARTITION_OP_LIBRARY` 可选指定算子库以加载 caller）；合并功能的数值加载用例同样默认跳过（`ANNC_PARTITION_TEST_MERGE_NUMERIC=1` 开启）；未安装 Node.js 时查看器的 35 个 JavaScript 用例同样跳过。逐模块缺口：

| 模块 | 行覆盖 | 优先补齐 |
|---|---|---|
| `communication/runtime/callee.py` | 45.3% | 真实 Session 执行、错误映射、并发上限 |
| `communication/runtime/operator.py` | 36.6% | C++ 库加载与能力握手（需服务器构建） |
| `communication/transform.py` | 77.4% | 多输出/非零端口、引用冲突与失败清理 |
| `communication/runtime/client.py` | 70.3% | RPC 错误映射与响应契约 |
| `communication/runtime/grpc_stub.py` | 72.0% | 真实 gRPC 服务注册 |
| `output/output.py` | 89.1% | 原子发布与资源错误路径 |
| `main.py` | 100.0% | 保持 |
| `reader/inspect.py` | 62.5% | 文本渲染与告警分支 |
| `communication/proto/annc_remote_pb2.py` | 42.3% | 生成代码；由 wire 往返用例覆盖 |
| `partition/prune.py` | 91.3% | 显式/签名剪枝分支 |
| `validate/validator.py` / `partition/partition.py` / `reader/graph.py` / `reader/reader.py` | 93%+ | 保持 |
| `reader/interface.py` | 96.5% | 显式接口图绑定与错误分支 |
| `reader/tensors.py` | 92.6% | shape 归一化等错误分支 |
| `communication/validate.py` | 85.9% | 接口三方核对与异常转报告 |
| `spec/interface.py` | 97.1% | 规范化与直接构造错误分支 |
| `spec/custom_ops.py` | 100.0% | 保持 |
| `spec/loader.py` | 89.0% | 文件读取、标签与未分配策略错误分支 |
| **TOTAL** | **88.9%**（4715/5302） | 优先补 callee/operator/transform |

## 风险与对策

| 风险 | 对策 |
|---|---|
| TF protobuf / SignatureDef map 序列化不稳定 | 优先 deterministic serialization；结构比较兜底；不静默放宽确定性断言 |
| 逐提交全量测试成本 | 保持 UT 轻量、E2E 子进程数量受控；缓存 venv；逐提交串行执行，不降级为抽样 |
| 外部真实模型版本漂移 | SHA256 pin；不匹配时 skip 并写明原因；nightly 记录模型版本与哈希 |
| 自定义算子不可执行 | 只做静态证据；TF load 仅限可加载模型；不声称数值或部署结论 |
| `tests/tools/coverage_report.py` 与 coverage.py 口径差异 | 本地工具用于趋势与模块定位；门禁以 coverage.py + diff-cover 为准；两者都排除入口与类型块 |

## 实施顺序与验收

1. 已完成：`tests/tools/coverage_report.py`（整体/逐模块，含子进程）。待做：dev extras、coverage 配置、`tests/unit`/`tests/e2e`/`tests/fixtures` 迁移。
2. 按上表补 UT：优先 `communication/runtime/callee`、`operator`、`transform`，再补 `output`/`inspect` 错误分支；建立“诊断码 → 用例”清单，确保每个 `ReportEntry.code` 至少一例。
3. 补 E2E：默认通信成功、失败原子性、确定性、输入不可变、TF 加载与旧选项拒绝；真实模型与 gRPC loopback 用 env-gated。
4. 启用逐提交与变更集双重门禁，记录用 `coverage.py` 重测的基线；总量棘轮。
5. nightly 跑真实模型、TF 加载与远程服务器两容器验收，不阻塞日常提交。

测试系统自身验收：

- 当前 `python -m unittest discover -s tests -v` 全绿；迁移到 `tests/unit`/`tests/e2e` 后 `python -m unittest discover -s tests -t . -v` 全绿，且 UT 与 E2E 可分别发现。
- 每个诊断码、每个 CLI 退出路径都有用例；E2E 覆盖成功与失败产物树。
- 新增代码行覆盖率 <80% 时 CI 必然失败；有可复现的失败示例。
- 无网络、无本机绝对路径、无提交的模型二进制；skip 均带原因。
- 覆盖率与确定性报告可复核；不伪造执行或数值结论。

## Changelog

| 变更总结 | 时间 | 修改人 |
|---|---|---|
| 从根 AGENTS.md 迁入测试系统设计；新增 `tests/tools/coverage_report.py` 的整体/逐模块覆盖率统计与 83.9% 基线；声明遵守全局 AGENTS.md 规模/拆分规则 | 2026-11-16 | @codex |
| 补充日志系统测试：`tests/test_log.py`、CLI `-v`/`-vv` 与 `[annc]` 流契约；基线更新为 63 测试 / 86.5% | 2026-11-16 | @li-yancheng |
| 新增 HTML 可视化 payload、安全、确定性与 DOM 渲染测试，并扩展 output/CLI 产物断言；基线更新为 70 测试 / 86.8%，visualize.py 为 97.5% | 2026-11-16 | @kimi |
| 独立查看器重构：完整 graph JSON、目录/身份校验、SVG 复合布局与加载状态测试；真实浏览器验证小图和 DLRM；基线为 74 测试 / 86.8% | 2026-11-16 | @kimi |
| 查看器折叠重构：组件/scope 层级折叠、聚合边、搜索自动展开与视觉验收；基线更新为 85 测试 / 86.8% | 2026-11-16 | @claude |
| 查看器区域优先重构：区域根/区域布局、常量组聚合、折叠后跨区域聚合边；新增 2 个 Node 契约，基线更新为 87 测试 / 86.8% | 2026-11-16 | @li-yancheng |
| 查看器原始图模式：source graph JSON 导出/校验、中立归属单一区域与 JS 契约；基线更新为 91 测试 / 86.9% | 2026-11-17 | @li-yancheng |
| 查看器浏览器内 SavedModel 解析：protobuf wire 解析、Python 导出一致性、变量/资源清单与 Node 契约；基线更新为 94 测试 / 86.9% | 2026-11-17 | @li-yancheng |
| 查看器大图默认折叠与 scope 路径：1100 节点折叠契约、路径缩短保留根/末级段；基线更新为 96 测试 / 86.9% | 2026-11-17 | @li-yancheng |
| 查看器画布空间控制：检查器宽度钳制与收起/展开、底部元数据折叠状态契约；基线更新为 98 测试 / 86.9% | 2026-11-17 | @li-yancheng |
| 查看器默认瀑布布局：同 rank 自上而下、同层对齐与布局切换契约；基线更新为 99 测试 / 86.9% | 2026-11-17 | @li-yancheng |
| schema v2 测试：双侧单元、`unassigned`、远程单元与 host↔device 边界、配对报告、纯远程输出省略 `gpu/`；新增 `test_paired.py`，基线更新为 126 测试 / 87.0% | 2026-11-18 | @li-yancheng |
| 查看器 schema v2 兼容：`partition-spec.json` v2 接受与未知版本拒绝、`remote_boundaries` 格式校验、远程调用点边界标签；基线更新为 128 测试 / 87.8% | 2026-11-18 | @li-yancheng |
| schema v3 多目标测试：目标列表、host、多子图归入同一目标、N 侧解析/校验、三目标输出与查看器动态区域；确定性 protobuf 序列化；基线更新为 151 测试 / 88.6% | 2026-11-19 | @li-yancheng |
| 检视修复：目标 id 保留 `model`、整串匹配与构造层校验、输出目录防御、查看器组件 id 与图例静态条目；基线更新为 157 测试 / 88.8% | 2026-11-20 | @li-yancheng |
| 移除配对核对：删除 `paired` 测试矩阵、覆盖率行与 `device` 契约用例，保留纯远程切分验收；基线更新为 150 测试 / 88.6% | 2026-11-20 | @li-yancheng |
| `scope` 启发式改为占位：删除默认作用域选择用例，新增显式 scope 要求、CLI 占位错误与配置成功 `-v` 用例；基线更新为 151 测试 / 88.6% | 2026-11-20 | @li-yancheng |
| 项目更名为 annc_partition：包路径、`python -m` 入口与 `ANNC_PARTITION_*` 环境变量同步 | 2026-11-19 | @li-yancheng |
| 通信模块测试：契约/legacy 配置、调用区域边界、图变换、独立复核、部署配置、线协议转换、caller/callee 输出路径与 CLI `--communication`；gRPC loopback 默认跳过，基线为 230 测试 / 82.5%（`--no-subprocess`） | 2026-11-21 | @li-yancheng |
| 推理图死节点剪除：新增 `partition/prune.py` 与 `test_prune.py`，按 SignatureDef 活性移除不可达训练更新/初始化节点；新增 DLRM env-gated 通信用例；Kimi 检视后剪枝改为 opt-in、保留 collection 元数据并补模型绑定测试，基线更新为 241 测试 / 82.8%（`--no-subprocess`），默认跳过 gRPC loopback 与 DLRM 回归 | 2026-11-21 | @claude |
| 日志归属改为模块自持：成功时 stdout 为空，reader/partition/communication/output 各自输出阶段日志与 `deployable=false` 证据告警；同步 CLI、log 测试与 E2E-12 契约 | 2026-11-22 | @li-yancheng |
| 删除 legacy 与 Placeholder-only 路径；通信成为唯一 CLI 产物，自动选择默认或唯一签名，通信计划升级 schema v2，三目标保留解析但不再静态写出 | 2026-11-25 | @kimi |
| 默认通信完整适配 schema v4 与自动 scope；保留 resolve/validate 和 NOTICE，公开输入固定 host、同设备目标合并；基线更新为 241 测试 / 86.5% | 2026-11-26 | @kimi |
| schema v5 零签名显式接口：spec 严格解析、前置图绑定、显式活性剪枝、通信独立复核、manifest interface 审计与查看器 v5；新增 `test_interface.py` | 2026-11-27 | @li-yancheng |
| 显式接口检视修复：OpDef 输出 dtype 解析、validator 三方接口核对与异常转报告、subprocess CLI E2E；基线更新为 282 测试 / 86.7% | 2026-11-28 | @li-yancheng |
| 新增 cost 启发式测试：profile 严格解析与溢出、广播/转置/NCHW/backprop 代价、seed 与割边生长、双向边界修复、控制边单区域闭合、host 冲突、子进程确定性与重放；基线更新为 323 测试 / 87.4% | 2026-11-28 | @li-yancheng |
| 剪枝回归测试：共置引用传递闭包、数据与控制依赖、循环终止、幂等性、张量 collection 保留及输入不可变 | 2026-12-01 | @codex |
| 新增自定义算子契约读取：`spec/custom_ops.py` 与 `tests/test_custom_ops.py` 复用 `config/customop` 模板的 `io`（新增 `output_dtypes`），覆盖严格解析、契约填充输出 dtype、`output_types_attr` 逐节点读取、单文件与目录加载、跨边界证据、CLI 两种来源与失败原子性；补齐 `custom_crossing` 提示、`custom_op_described`、`boundary_signature_unknown` 用例与 E2E-19；基线更新为 384 测试 / 88.3% | 2026-12-07 | @zcode |
| 检视修复（PR !364）：契约类型与消费端 OpDef 输入类型核对（`boundary_dtype_conflict`），控制边跨界与越界端口在分区校验报出，计划携带契约供通信与写出复用，未知 dtype 枚举转为 `PartitionSpecError`，布尔版本号拒绝，单个类型的 `OutputTypes` 参与冲突检查；新增 5 个用例；基线更新为 389 测试 / 88.4% | 2026-12-08 | @zcode |
| 边界 dtype 统一按 OpDef 解析：切分阶段复用 `reader/tensors.py` 的 `observed_dtype()` 与 `observed_shape()`，边界 dtype 与 shape 同通信计划一致，`boundary_dtype_conflict` 推广到全部边界边；新增 `tests/test_dtype_resolution.py`（8 个用例，期望值逐一对照 TensorFlow 自身推断），合成夹具改为 OpDef 真实属性；新增可执行行覆盖率 98.5%；基线更新为 407 测试 / 88.8% | 2026-12-09 | @zcode |
| 检视修复（边界 dtype）：消费端类型属性是当前运行时不认识的枚举时，`_consumer_input_dtype()` 返回不判定而不是抛 `TypeError`，CLI 恢复为诊断而非 traceback；并入消费端无法判定的用例；基线更新为 407 测试 / 88.8%（4702/5296） | 2026-12-09 | @zcode |
| 检视修复（边界 dtype，第二批）：输出宽度取节点属性或 OpDef 默认值，并与端口数解析共用为 `output_arity()`；引用型输出保留 `_ref`；`shape` 属性仅对占位符生效；消费端槽位按消费节点一次映射；候选边 dtype 与契约核对；dtype 类诊断的 `subject` 统一为边界张量。新增 4 个用例，SplitV 夹具改为可执行；基线更新为 411 测试 / 88.9%（4715/5302） | 2026-12-10 | @zcode |
| 输出 API 可选静态导出：迁入显式设备绑定与 Placeholder 边界写出，ConnectedPlan PB 保持原样；新增静态契约测试并同步规则 | 2026-12-11 | @codex |
| 静态校验移除区域环限制：设备重入保留归属与边界，Scope 规格可重放；CLI 仍报告 colocation 失败，通信独立检查调用区域 | 2026-12-11 | @codex |
| 新增通信算子描述（`communication/target/op_spec.py`）：AttrValue 编解码、节点名规则、模板占位符与严格 JSON 解码的词表，`AttributeSpec` 到 `CommunicationOpSpec` 的描述模型，以及属性取值、选项解析与严格读取（调用节点、入口链、I/O 节、整份描述与模型旁描述的发现）；I/O 文件按描述的模板渲染，并发布给上游的描述文件规范 `docs/modules/communication/call-op-spec.md`；新增全合成夹具 `tests/fixtures/callcontract/synthetic-target.json`、`tests/op_spec_fixture.py` 与 `tests/test_op_spec.py`（52 个用例）；`ConnectedModel.io_file` 随模型落盘并由 manifest 记录文件名与内容哈希，`tests/test_output.py` 新增 2 个用例；`tests/test_op_spec.py` 与其它依赖 TensorFlow 的模块一致，未安装时按类跳过；`output` 拒绝与模型自带文件重名的 I/O 文件名，`tests/test_output.py` 新增 1 个用例；新增 caller 与 callee 改写 `target/transform.py` 与共用的 `tests/target_fixtures.py`、`tests/test_target_transform.py`（15 个用例，用 planner 产出的计划）；`output` 的清单摘要与提示语按计划类型区分，`tests/test_output.py` 新增 1 个用例；`--granularity target` 接入模型导出：`insert()` 在 target 粒度下规划、改写并复核，`main.py` 改走写模型，新增 `--call-option` 与 `--plan-only`，原“target 粒度下 `insert()` 必须报错”的用例改为“缺描述文件时拒绝”，只导出计划的命令行用例加 `--plan-only`（`tests/test_cli.py`、`tests/test_custom_ops.py`）；`tests/test_cli.py` 新增 5 个用例、`tests/test_target_communication.py` 新增 3 个用例 | 2026-12-15 | @zcode |
| 图元数据：控制流上下文里重复的字符串引用（循环入口与出口名）计入 collection 过滤，`tests/test_graph_metadata.py` 新增 1 个用例 | 2026-12-15 | @zcode |
| 巩固模型导出链路：`output` 写出 `ConnectedPlan` 前核对它与切分配套、带着无 error 的复核报告且每侧哈希描述实际字节，并拒绝重复的 target；发布目录按 umask 创建，资源文件流式哈希；target 复核把缺失或非整数的选项记入报告，改写对指向未保留节点的控制边、描述文件对过深嵌套、查看器对未覆盖节点各报领域错误；`filter_collections` 直接取自 `common/graph_metadata`。`tests/test_output.py` 新增 6 个用例，`test_target_connected.py`、`test_op_spec.py`、`test_viewer.py` 各新增 1 个，`test_target_transform.py` 扩展 1 个，`test_output.py` 另有 1 个改为先复核再写出 | 2026-12-16 | @zcode |
| 检视修复（导出写出）：模型与计划的身份核对从静态写出推广到全部三条写出路径，传入 `ConnectedPlan` 而手头的模型不是计划所切的那个时拒绝写出；只写计划的写出，其身份报错措辞由 static export 更正为 plan-only export；`output.md` 补充共享主机上的目录权限提示；`tests/test_output.py` 新增 1 个用例 | 2026-12-17 | @zcode |
