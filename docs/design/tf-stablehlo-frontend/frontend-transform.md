# TF GraphDef → StableHLO 前端（pb2stablehlo）详细设计

| 文档控制项 | 内容 |
| --- | --- |
| 文档编号 | ANNC-TFSTABLEHLO-LLD-001 |
| 版本与日期 | 2.0，2026-12-14 |
| 文档状态 | 模块详细设计。描述当前设计意图与实现遵循度，差距见第 9 节 |
| 责任人 | ANNC TF 前端维护者 |
| 评审对象 | ANNC 架构师、TF 前端与 sink 层开发、测试负责人 |
| 源码基线 | `master@61351d0`；`addons/tensorflow/transform/`（17 个 TU，含入口 `pb2stablehlo.cpp`） |
| 上级文档 | [ANNC 总体架构](../../architecture/overview.md)（V2 stablehlo 路线一节）、[tf-stablehlo-frontend 设计组](README.md) |
| 关联文档 | [sink 层设计](sink-layer.md)（产物消费方）、[ADR-023](../../decisions/decisions.md#adr-023)（wheel 隔离构建域）、[CLI 工作流](../../guides/cli-workflows.md)、[环境变量参考](../../guides/environment-variables.md) |

## 1 概述

### 1.1 定位与作用

本组件是 V2 stablehlo 路线的**生产端**：把 TensorFlow GraphDef 转成 sink 层消费的前端产物（stablehlo 主图 + 残差载体 + 形状/算术脚手架的 `.mlir`）。

前端不自己翻译算子。主体转换交给 TF 2.20 pip wheel 内置的官方 odml legalize passes，本组件在它前后做三件事：把图整理到官方 importer 能接受的形态，用包装让官方路径多消化一些原本处理不了的形态，把最终转不了的部分原样保留成残差。无法静态推导的语义一律走残差，不做默认假设、不丢弃算子。

### 1.2 设计目标与优先级

| 编号 | 目标 | 优先级 | 判据 |
| --- | --- | --- | --- |
| G1 | 语义保真，fail-closed：无法推导的形态进入残差通道，不做默认假设 | 最高 | 未注册 op、无 dtype 槽、缺属性实例一律残差或拒绝 |
| G2 | 官方路径复用最大化：tf→stablehlo 主体交给 wheel 内 odml passes | 最高 | 本组件不自建 legalize 模式；ANNC 的 pass 只做前置包装或后置修复 |
| G3 | wheel 隔离：与项目 LLVM/MLIR 20 工具链零共享 | 最高 | `ninja -t deps` 无跨域头解析；ADR-023 |
| G4 | 默认构建零影响 | 高 | `ANNC_ENABLE_TF2ATIR_V2=OFF`（默认）时不配置、不编译本组件任何 TU |
| G5 | 每个非官方 pass 可独立 A/B | 高 | 6 个 `ANNC_NO_*` 开关逐一关闭后管线仍完成（残差回退） |
| G6 | 可追溯：产物里的 op 能回到原 GraphDef | 高 | 溯源属性只在证据唯一时写入 |

### 1.3 范围

在范围内：`addons/tensorflow/transform/` 全部 17 个 TU——pb 域改写与导入、dtype 与形状推导、MLIR pass 集、残差封装与恢复、wrap 层（shape 与 string 两组）、管线编排、`pb2stablehlo` 入口与集成测试。

范围之外：sink 层对残差的映射消费（见 [sink-layer.md](sink-layer.md)）、TF Grappler 插件与运行时回接、ONNX 前端、V2 融合。

### 1.4 术语

| 术语 | 含义 |
| --- | --- |
| 残差载体 | 转不成 stablehlo 的 TF op 的 IR 形态：通常是 `tf.residue`（产物里改名 `annc.residue`），Smuggle 护栏产生的是 `stablehlo.custom_call` |
| 包装 | 本组件的 pass 在 op 前后插入边界载体，让 odml 能处理原本处理不了的形态；legalize 之后再决定保留还是回滚 |
| 编解码包裹 | string 载荷的包装：`encodeString → op（i8 载荷）→ decodeString` |
| Smuggle 护栏 | legalize 前置的崩溃防御：把已实证会让 odml 段错误的形态提前换成 `stablehlo.custom_call` |
| 替身 | 未注册 op 在 pb 域被换成的 Placeholder，每个输出槽一个，导入后还原 |
| 语义组 | 一个 TF op 被 legalize 展开成 N 个 stablehlo op 后，这 N 个 op 因共享溯源属性构成的整体 |
| feed | 官方 importer 的入口声明，顺序即 `@main` 的函数签名 |
| 双 MLIR 世界 | 项目工具链（LLVM/MLIR 20.1.8）与 wheel 域（vendored MLIR 21.0.0git）并存的构建事实（§4.7） |

## 2 设计约束、假设与原则

### 2.1 隔离约束

| 约束 | 内容 | 违反后果 |
| --- | --- | --- |
| I1 域隔离 | 本组件仅链接 wheel 的 `libtensorflow_cc.so.2` 与其 vendored MLIR；不 include 项目 LLVM 20 头 | 头静默解析到项目域，ABI 错位段错误 |
| I2 属性构造 | 不使用 wheel 的 typed convenience 构造器（不在 `.so` 导出表内） | 链接期 undefined symbol |
| I3 NDEBUG | 跨 `.so` 边界的 absl 模板必须 NDEBUG 一致 | ODR 分裂，运行期行为不定 |
| I4 方言注册 | MLIRContext 单线程，允许未注册方言，经官方 importer 的 dummy 图注册 TF 方言 | 手搭 registry 与 `.so` 分裂，段错误 |

### 2.2 语义约束

| 约束 | 内容 | 违反后果 |
| --- | --- | --- |
| S1 fail-closed | dtype、shape、属性无法推导时进残差或拒绝，不引入默认值 | 静默错误数值 |
| S2 形状等价改写 | wrap 层只做序列域或切片域等价的边界改写；不等价的改写（广播二元、动态 Reshape 视图）禁止 | 错误数学 |
| S3 rename 时序 | 载体改名（`tf.residue` → `annc.residue`）必须晚于一切按名字溯源的 pass，且全量改名 | 溯源判定失效，或产物残留 `tf.` 拼写 |
| S4 常量不可读即放弃 | Smuggle 与维度适配器无法读取常量操作数时跳过该 op | 以安全默认值覆盖真实语义 |

### 2.3 设计原则

1. 官方路径优先：能用 odml 的不自己写；本组件的 pass 都是官方路径的前置或后置，不改写官方已能消化的形态。
2. 残差优于猜测：推不出的东西保留原图计算，交宿主执行。
3. 产物自描述：残差带完整源属性与 `residue_reason`，sink 只凭产物即可解析，不需要前端上下文。

## 3 总体设计

### 3.1 管线阶段

```mermaid
flowchart TB
  PB["GraphDef.pb"] --> S1["① 入口解析与 dtype 推导"]
  S1 --> S2["② pb 域改写"]
  S2 -- "仍有 Switch" --> FZ["官方控制流函数化<br/>再跑一次改写"]
  FZ --> S2B["官方形状富化"]
  S2 -- "没有 Switch" --> S2B
  S2B --> S3["③ 官方导入"]
  S3 --> S4["④ MLIR 域恢复"]
  S4 --> S5["⑤ legalize 管线"]
  S5 --> S6["⑥ 后置归一与溯源"]
  S6 --> ART["前端产物"]
```

| 阶段 | 做什么 | 失败语义 | 开关 |
| --- | --- | --- | --- |
| ① 入口解析与 dtype 推导 | 解析 `--input`，推导每个节点每个输出槽的 dtype | dtype 推不出即退出，`--assume-opaque-i8` 可标记哨兵 | — |
| ② pb 域改写 | 把未注册 op、变量、importer 表示不了的常量换成 Placeholder，使官方 importer 能导入 | 图结构不可恢复 → 退出码 4 | — |
| 官方形状富化 | 用 `GraphProperties` 回填 `_output_shapes` | 尽力而为，失败时图不变 | `ANNC_NO_OFFICIAL_INFER` |
| ③ 官方导入 | `GraphdefToMlirTranslateFunction`，得到 executor 域的 tf MLIR | 导入失败 → 退出码 5 | `--skip-preprocess` 跳过官方 preprocess |
| ④ MLIR 域恢复 | 扁平化、替身还原、非数值 op 与 `tf.If` 包成残差、回填形状 | 不变量失败 → 退出码 4 或 1 | — |
| TfRankInfer | rank 规则引擎，对注册 op 与残差载体推 rank | 推不出就不注记 | `ANNC_NO_TF_RANK_INFER` |
| UnrankWrap | unranked 的一元 op 包成序列视图（§4.4） | 不在名单内 → 不改写 | `ANNC_NO_UNRANK_WRAP` |
| StridedSliceDyn | 动态输入上的 `StridedSlice` 直译为 `real_dynamic_slice` | 下标静态不可证安全 → 保留残差 | `ANNC_NO_STRIDED_SLICE_DYN` |
| StringTransport | string 载荷的数据操作包成 i8（§4.5） | 不在名单内或下标不可读 → 不编码 | `ANNC_NO_STRING_TRANSPORT` |
| Smuggle 护栏 | 已知会让 odml 段错误的形态提前换成 `custom_call`（§4.6） | 命中名单才改写 | 无 |
| odml legalize | 主体转换 | 模式失败 → 残差通道 | 无 |
| StringUnwrap | 回滚没有被转换的包装（§4.5） | — | `ANNC_NO_STRING_UNWRAP` |
| ⑥ 后置归一与溯源 | 归一形状向量；剩余 `tf.*` 包成残差；打溯源属性；`tf.residue` 改名 `annc.residue` | 管线失败 → 退出码 1 | — |

ANNC 的 pass 全部排在 odml legalize 之前（前置包装）或之后（回滚）。载体改名必须放在整条管线的最后（S3）。

### 3.2 模块结构

```mermaid
classDiagram
  direction LR
  class Options["Options（CLI 输入，全程只读）"]
  class BuildCtx["BuildCtx（改写决策：入口、argify、变量）"]
  class GraphPassManager["GraphPassManager（pb 域阶段，按序执行）"]
  class CustomOpTable["CustomOpTable（未注册 op 的原 NodeDef）"]
  class RestoreOpsPass["RestoreOpsPass（替身还原）"]
  Options ..> BuildCtx : 解析 --input
  BuildCtx ..> GraphPassManager : 各阶段读写
  GraphPassManager ..> CustomOpTable : 改写时填表
  CustomOpTable ..> RestoreOpsPass : 还原时取回
  RestoreOpsPass ..> BuildCtx : feed 与变量归属
```

跨阶段传递的状态只有两个：`Options` 保存 CLI 输入，`BuildCtx` 保存改写决策（哪些节点是入口、哪些常量被 argify、哪些是变量根或读链）。节点索引与 OpDef 注册表是进程级的只读全局。

| 目录 | 职责 |
| --- | --- |
| `pb2stablehlo.cpp` | CLI 入口 |
| `common/` | 节点索引、输入引用解析、OpDef 规则、属性与 JSON 通道 |
| `graph/` | pb 域 pass 框架、dtype 推导、官方形状富化、pb 域改写、官方导入与编排 |
| `passes/` | rank 规则引擎、MLIR 域 pass、替身还原 |
| `wrap/` | unrank 包装、动态切片直译、string 包裹与回滚 |
| `pipeline/` | 属性通道与权重规划、管线编排、legalize 编排与 Smuggle |

### 3.3 线程模型

单进程、单线程。wheel 的 importer 与全部 pass 都在本进程内运行，不派生子进程，也不自建线程。

| 方面 | 设计 |
| --- | --- |
| MLIR 多线程 | `SetupMlirContext` 调用 `disableMultithreading()`：MLIR 的 worker 线程跨 `.so` 边界会段错误（I4） |
| 全局状态 | 节点索引、OpDef 注册表、合成属性表只在单线程的初始化阶段写入，之后只读 |
| 进程级缓存 | kill-switch 在首次构建管线时读一次；合成 OpDef 的查找缓存同样是函数内静态变量 |
| 可重入性 | 依赖全局状态与进程级缓存，同一进程内不能并发运行两次转换；本组件是 CLI，一次进程只转一张图 |

### 3.4 产物形态

`.mlir` 文本，带 debug info（location 承载 pb 节点名，是溯源属性的来源）：

| 内容 | 形态 |
| --- | --- |
| 主图 | `func.func @main`，带 `tf.arg_names`（入口参数名，顺序即 feed 顺序）与 `tf.entry_function` |
| 主体计算 | stablehlo op，以及 `shape.*` / `arith.*` / `tensor.*` 脚手架 |
| 残差 | `annc.residue`，或 Smuggle 产生的 `stablehlo.custom_call` |
| 降级标记 | 模块属性 `annc.control_only`：fetch 全部指向无输出节点的子图被 importer 拒绝后降级为空模块 |

默认写 stdout（`--no-dump-out` 关闭），`-o <file>` 改为写文件。

### 3.5 接口定义

**CLI**

```text
pb2stablehlo <graph.pb> [--input name[:DT[:dims]]]... [--output name]...
             [-o <file>] [--dump] [--no-dump-out] [--skip-preprocess]
             [--assume-opaque-i8] [--crash_repro <file>]
```

| 选项 | 语义 |
| --- | --- |
| `--input name[:DT[:dims]]` | 入口声明，可重复。dtype 缺省时从图推导，推不出即失败；`dims` 逗号分隔，`-1` 表示动态维 |
| `--output name` | 输出节点名，可重复；决定 `tf.entry_function`。传节点名，不带端口后缀 |
| `-o <file>` | 产物写入文件；不给则写 stdout |
| `--dump` | 打印 legalize 之前的 tf MLIR 后退出 |
| `--skip-preprocess` | 跳过官方 preprocess/freeze。不加时只有所有入口都带静态形状才冻结形状，否则整体跳过冻结 |
| `--assume-opaque-i8` | 把推不出 dtype 的槽位标成 `DT_INT8` 并记录，回归辅助 |

**退出码**

| 退出码 | 含义 |
| --- | --- |
| 0 | 成功 |
| 1 | IO 失败、proto 解析失败、重名节点；legalize 管线失败 |
| 2 | 用法错误 |
| 3 | 初始化失败：OpDef 注册表取不到，或 dummy 导入注册方言失败 |
| 4 | 图结构与类型不变量：dtype 推不出、输入引用编码非法、替身无法还原 |
| 5 | 内部阶段：官方导入、控制流函数化、归一或扁平化失败 |

**产物契约**（对 sink 与下游）

| 契约项 | 定义 |
| --- | --- |
| 残差载体 | `annc.residue`：`call_target_name` 记 `tf.` 加 op 名，`residue_reason` 记进入残差的原因，原始 op 属性全部保留 |
| 边界载体 | `call_target_name` 为 `annc.getDim`、`annc.setDim`、`annc.encodeString`、`annc.decodeString` 之一，由包装产生；sink 的映射表里有对应条目 |
| `residue_reason` | `unregistered_custom_op`、`non_numeric_type`、`control_flow_carrier`、`no_legalize_pattern`、`pattern_requires_static_shape`；Smuggle 用 `unranked`、`elem_type_mismatch`、`rank_floor` |
| 未注册 op 的属性通道 | `custom_op`（op 名）、`custom_attrs`（JSON，转不成 MLIR 属性的都留在这里）、`dtype_assumed` |
| 识别约定 | sink 以 `call_target_name` 识别，与载体名拼写无关 |
| 入口契约 | `tf.arg_names` 与 `tf.entry_function` |
| 溯源属性 | 让产物的 op 能回到原图。`annc.source_node` / `annc.source_op` 记来源节点与原 op（同一来源的 op 构成语义组），`annc.source_ports` 记结果对应 TF 的哪个输出端口，`annc.const_source` / `annc.begin_source` / `annc.prov` 记常量、切片 begin、subtract 操作数在原图中的节点名。证据不足时不标注 |

每个阶段在 stderr 打印一行摘要（如 `[unrank-wrap] wrapped=1 skipped=0 notInList=1`），是判断哪个阶段处理了什么的直接依据。

## 4 核心机制

### 4.1 pb 域改写与 dtype 推导

官方 importer 只认注册过的 op，也不接受资源句柄和它无法序列化的常量。pb 域改写把这三类东西换成 Placeholder：

| 对象 | 处理 |
| --- | --- |
| importer 无法表示的常量（如超大表） | 改为入口参数 |
| 变量及其读链 | 变量根改为以其张量真名命名的 Placeholder，读链删除，消费者重接到根；被直接以资源句柄消费的变量保持原样 |
| 未注册 op | 每个输出槽一个 Placeholder 替身，原 NodeDef 存表；替身以数据输入的生产者为控制依赖锚点，保证还原后的支配关系 |
| 控制流 | 改写后仍有 Switch 时调用官方 `FunctionalizeControlFlow`，得到 `tf.If` 与分支函数，然后重跑改写；不再被消费的死 Switch 级联删除 |

feed 顺序即函数签名：先按 CLI 顺序列出入口，再按文件顺序列出 argify 常量与变量。

dtype 的来源按优先级依次是：OpDef 的固定类型、节点上的 `type_attr`、与输出共享同一 `type_attr` 的输入、OpDef 默认值。对注册 op 再用消费者的输入 dtype 回填生产者，迭代到不动点。未注册 op 的输出 dtype 只能来自回填或 `--input` 的显式指定。

替身只在 pb 域存在，导入后立即还原：

```mlir
%0 = "annc.residue"(%arg0) {T = f32, call_target_name = "tf.MyHashOp", custom_op = "MyHashOp",
    custom_attrs = "{\22T\22:\22DT_FLOAT\22}", residue_reason = "unregistered_custom_op"}
    : (tensor<*xf32>) -> tensor<*xf32>
```

### 4.2 MLIR 域恢复与残差封装

导入得到的是 executor 域的 tf MLIR：一个 `tf_executor.graph`，里面是 island 与 fetch。恢复阶段把它整理成单层块并还原替身：

| 步骤 | 做什么 |
| --- | --- |
| 扁平化 | 把 island 内的 op 按原顺序提升到函数体，去掉控制边。提升前先预检 island 与 fetch 的形态，不符则整图不动 |
| 替身还原 | 按 location 里的节点名建作用域表，绑定 feed 与分支捕获；逐个还原未注册 op，插入点保证支配关系 |
| 非数值包装 | 结果含 string / variant / resource 的注册 op 包成残差，原因 `non_numeric_type` |
| `tf.If` 包装 | `tf.If` 整体包成残差（原因 `control_flow_carrier`），分支函数留在模块里 |
| 形状回填 | 结果 unranked 时按 `_output_shapes` 回填 rank，只升不降；分支函数的参数用调用方操作数的类型收敛 |

```mlir
%1 = "annc.residue"(%arg0, %0) {call_target_name = "tf.If", residue_reason = "control_flow_carrier",
    then_branch = @_functionalize_if_then_branch_00, else_branch = @_functionalize_if_else_branch_00} : …
```

官方导入时不裁剪不可达节点（替身链不在 fetch 可达范围内），并让 Grappler 写入的 `_output_shapes` 优先于 importer 自己的推断。

### 4.3 三层推导

| 层 | 域 | 覆盖对象 | 推断内容 | 开关 |
| --- | --- | --- | --- | --- |
| `pb2_infer` | pb | 全部节点 | dtype | 无，必经 |
| `pb2_official_infer` | pb | 注册 op | shape 与 rank | `ANNC_NO_OFFICIAL_INFER` |
| `pb2_tf_rank_infer` | MLIR | 注册 `tf.*` 与残差载体 | 仅 rank | `ANNC_NO_TF_RANK_INFER` |

残差载体是 rank 引擎的首要适用对象：官方富化只覆盖注册 op，自定义 op 的输出与残差载体的 rank 只能由规则引擎推导。引擎按「提议、提交」迭代，同一个值收到的 rank 提议不一致时冻结不注记；规则只收录 TF 有硬保证的 op，宁可缺 rank 也不要错 rank。

### 4.4 unrank 包装

`tf.Cast` 这类与形状无关的一元 op 在输入 unranked 时 odml 不处理，最终落残差。包装把张量看成行主序的一维序列，让 odml 在「rank 1、动态长度」的形态下转换它：

```text
x（unranked）→ annc.getDim → flat[?] → tf.Cast → flat'[?] → annc.setDim → y（unranked）
```

只处理 allowlist 内的一元 op（`Cast`、`Relu`、`ZerosLike` 等 24 个）以及 `Shape`、`Pack`。二元 op 不包装：广播会把错配的形状压平成错误的数学（S2）。

### 4.5 string 编解码包裹

**问题**：string 载荷对 odml 的数值域不可见，但很多承载 string 的 op 只是搬运数据（`Reshape`、`ConcatV2`、`GatherV2`、`Transpose` 等），并不读字符串内容。

**做法**：把 string 张量编码成定宽的 i8 行（`[长度 i32 | 字节载荷 | 0 填充]`，末尾追加一个行宽维度），让 op 在数值域被合法化，出口再解码。

```text
string → annc.encodeString → tensor<…x?xi8> → op（载荷改成 i8）→ annc.decodeString → string
```

allowlist 共 21 个 op，只编码承载 string 的数据操作数。编码追加了一个行宽维度，所以与最后一维有关的下标和属性要做维度适配；规则没有覆盖到的 op 转换不了就回滚。

```mermaid
sequenceDiagram
  participant ST as StringTransport（legalize 前）
  participant OD as odml legalize
  participant SU as StringUnwrap（legalize 后）
  ST->>ST: 维度适配，插入 encodeString 或打包常量
  ST->>ST: 重建 op（载荷 i8），接 decodeString
  ST->>OD: 送入 legalize
  alt 包裹中的 op 被合法化
    OD->>SU: stablehlo op
    SU->>SU: 三明治原样保留
  else 包裹中的 op 仍是 TF 形态
    OD->>SU: tf.residue
    SU->>SU: 回滚：恢复 string 操作数与结果类型，删除边界
  end
```

包装先于 legalize，当时不知道 odml 能不能转换包起来的 op，所以需要回滚这一步。行格式里的长度前缀按主机字节序写入，是前端与解码方之间的目标 ABI 约定。

### 4.6 Smuggle 护栏

odml legalize 对部分形态不是「转换失败」而是直接段错误。护栏在 legalize 之前把已实证会崩溃的形态换成 `stablehlo.custom_call`，原名进 `call_target_name`，形状决策移交 sink 与后端：

| 分支 | 依据 |
| --- | --- |
| 操作数或结果 unranked | `tf.GatherNd` 的 unranked 参数段错误（bisect 实证）；推广到所有带 unranked 操作数或结果的注册数值 op |
| `tf.Mul` 操作数元素类型不一致 | 同一批语料里只出现在 `Mul`，故不泛化 |
| Dot 家族（MatMul / BatchMatMulV2 / Einsum）rank < 2 操作数 | rank floor 违约实证 |

名单是**经验清单**：新崩溃形态靠实测发现后增补；其本质是针对上游 pattern 缺少 shape 前置检查这一前提，在本地以护栏补偿；长期方案在上游修复。

### 4.7 双 MLIR 世界隔离（构建域）

| 侧 | 依赖 |
| --- | --- |
| 项目工具链域 | 系统 LLVM/MLIR 20.1.8（sink、ATIR、lowering 全部现有组件） |
| 本组件（wheel 域） | TF 2.20 pip wheel：`libtensorflow_cc.so.2` + vendored MLIR 21.0.0git |

llvm 头按三级来源解析：本地快照 `third_party/llvm-include/` → `ANNC_TF_TRANSFORM_LLVM_INCLUDE_DIR` → sparse clone（默认取 `gitee.com/mirrors/LLVM-Project` 平台镜像，`ANNC_TF_TRANSFORM_LLVM_REPO` 可换回官方 GitHub 仓）。默认 ref 钉死为 TF v2.20.0 的 llvm-project pin `f8cb7987`，即 wheel 内嵌 MLIR 21.0.0git 的构建来源，分支 HEAD 不构成 ABI 契约；生成的 `llvm-config.h` 以构建资产入库。target 级 `BEFORE` include 压过项目全局路径；I1~I4 见 §2.1。配置期对 TF 版本、wheel 产物、llvm 头来源逐一 FATAL 门禁（含修复指引）。

## 5 关键设计决策

| 决策 | 理由 | 被否备选 | 影响 |
| --- | --- | --- | --- |
| tf→stablehlo 主体交给 wheel 内的 odml passes | 自建 legalize 模式要与 TF op 集同步维护（ADR-023） | 自建转换；与项目工具链混编（ABI 不可行） | 只能在装有 TF 2.20 wheel 的环境构建；上游缺陷需要本地护栏 |
| 转不了的 op 走残差而非拒绝或猜测 | 拒绝会让单点缺失放大为整图不可用；猜测会产生静默错误数值 | 无法转换即整体失败 | 需要载体识别、溯源与回滚 |
| 形状不可知的 op 用包装交给 odml，而不是自己翻译 | `Cast` 等一元 op 的数值语义 odml 已有，本组件只需提供等价的一维视图 | 为每个 op 手写 stablehlo 等价物 | 多出 4 个边界载体名，前端与 sink 共同维护 |
| 包装之后由 legalize 的结果决定去留 | 包装时无法预知 odml 能否转换；回滚保证不留下半截 i8 形态 | 只包装已确认可转换的 op | 多一个回滚 pass |
| Smuggle 用实测名单而不是通用检查 | 崩溃形态靠 bisect 发现，无法从 odml 源码推出 | 对所有 op 做保守包装 | 新形态要等实测后增补 |
| 未注册 op 用 Placeholder 替身过官方 importer | 官方 importer 不认未注册 op，但替身能保留槽位、dtype 与形状 | 为未注册 op 合成 OpDef 并直接导入（仅用于控制流函数化） | 多一次还原，还原失败须可见 |
| dyn-view 不迁 | 动态 Reshape 短路成 getDim/setDim 会引入一维扁平中间形态，属不需要的形状结构变化 | 原样迁移（1030 行为） | 动态 Reshape 走残差；集成测试相应断言已对齐 |
| 二元广播族移出 unrank allowlist | 压平错配形状是错误数学（T6 检视实证） | 保留（1030 行为） | unrank 二元由 Smuggle 护栏承接 |
| `--op_list` 不迁 | OpDef 来源统一为 wheel 注册表，外部 OpList 引入第二来源 | 保留 CLI 兼容 | 入口无 `--op_list` |
| shrink 落在动态维时不翻译 | 运行时钳制的 start 配常量 limit 可能越界，静态不可证安全 | 运行时钳制表达式 | 该形态残差保留 |
| 载体改名后置，识别以 `call_target_name` 为准 | `tf.` 前缀是 wheel 存活期的硬约束；按属性识别使改名不改变语义 | 尽早改名；按 op 名识别 | 溯源类 pass 必须排在改名之前 |

## 6 失败模型

| 失败类别 | 触发 | 行为 | 退出码 |
| --- | --- | --- | --- |
| 配置期门禁 | TF 非 2.20.x、wheel 缺产物、llvm 头不可用 | FATAL 加修复指引 | cmake configure 失败 |
| CLI 用法错误 | 未知选项、缺值、缺图路径 | usage 加 FATAL | 2 |
| IO/图结构 | 文件不可读、proto 解析失败、重名节点 | FATAL 加原因 | 1 |
| 方言注册失败 | dummy 导入不成功 | FATAL | 3 |
| 类型/不变量 | dtype 无法推导、替身无法还原、argify 常量或变量落在分支函数内 | FATAL（`--assume-opaque-i8` 可标记哨兵） | 4 |
| 内部阶段 | 官方导入、控制流函数化、归一或扁平化失败 | 带阶段名报错 | 5 |
| legalize 管线失败 | 任一 pass 返回失败 | 报错 | 1 |
| pass 级跳过 | §3.1 各 pass 的不适用情形 | 跳过或残差，管线继续，原因打到 stderr | 0 |

## 7 质量属性与验证

| 层 | 资产 | 覆盖 | 命令 |
| --- | --- | --- | --- |
| 单元 | `tests/unit/transform/`，7 个可执行、51 个用例，纯 CHECK 宏 | 推导规则、rank 引擎、MLIR pass、恢复、权重规划、wrap 边界、编解码包裹与回滚 | `ctest --test-dir build -R "pb2_\|Pb2CommonTest"` |
| 集成 | `tests/integration/tf_transform/` 5 文件 30 用例 | rank 恢复、切片直译与 kill-switch、包裹结构、unrank 边界、包裹回滚 | `python3 -m pytest tests/integration/tf_transform/` |
| 下游 | `tests/FileCheck/Conversion/tf-residue-v2-sink.mlir` | sink 侧消费本组件的产物形态 | `bash tests/FileCheck/run.sh Conversion` |

前端单测不用项目 GTest：GTest 头属于项目工具链域，与 wheel 的 vendored MLIR 混用会破坏隔离。

2026-12-14 在 `master@61351d0` 上的实际执行（openEuler 22.03 LTS-SP4，aarch64，LLVM/MLIR 20.1.8，TensorFlow 2.20.0）：单元 7 通过、0 失败；集成 30 通过。文中示例与第 9 节差距的证据取自另外 24 张小图的实际运行，这些图与脚本没有入库。

改动纪律：新增或修改 pass 必须补对应层用例；断言优先整图或整产物比较；kill-switch 改动须同时验证关闭路径的残差回退形态。

## 8 扩展点与演进

- **wrap allowlist 增补**：新 op 进 string 或 unrank 名单前须证明形状等价（S2）并补正反例；名单即契约，增补随测试同批交付。
- **rank 规则增补**：只收录 TF 有硬保证的 op。
- **Smuggle 名单增补**：新崩溃形态附 bisect 记录；不预判、不泛化。
- **新 kill-switch**：随 pass 引入，命名 `ANNC_NO_<PASS>`，登记 [环境变量参考](../../guides/environment-variables.md)。
- **上游修复回退**：odml 修复某崩溃形态后，对应 Smuggle 分支可移除（以 wheel 版本门为界，不保留双路径）。

## 9 现状与目标差距

| 编号 | 差距 | 计划 |
| --- | --- | --- |
| GAP-1 | string 包裹有四类产物问题：多操作数 `ConcatV2` 含非法的类型转换、`Transpose` 的置换不是合法排列、`ExpandDims` 的维度适配不生效、`Pad` 没有维度适配。`ConcatV2`、`Transpose`、`Pad` 使下游 sink 拒绝解析，`ExpandDims` 则放过了一份不一致的产物。根因均未定位 | 逐项修复 |
| GAP-2 | 集成测试只断言 op 是否出现，GAP-1 这类产物有问题的情况测不出来；也没有用例把真实产物送进 sink | 断言补上关键属性值，或直接把产物送进 sink |
| GAP-3 | `ANNC_NO_OFFICIAL_INFER` 没有集成级用例；preprocess 路径零覆盖（集成测试全走 `--skip-preprocess`） | 补用例 |
| GAP-4 | MLIR 域多数 pass 无单测：`NormalizeRefTypes`、`AnnotateShapesFromPb`、`ConvergeSignatures`、`NormalizeShapeVectors` 与溯源类 pass | 构造成本高（pb loc 链证据、verifier 外中间态）；按风险排序补，集成测试已覆盖其组合行为 |
| GAP-5 | `--output` 传入带端口的 `name:0` 时，入口契约的 `outputs` 得到 `name:0:0` | 改写入口契约时剥离端口后缀 |

## 附录 A 源码位置索引（文件级）

| 文件 | 职责 |
| --- | --- |
| `common/pb2_common.{h,cpp}` | 节点索引、输入引用、OpDef 加载、共享诊断 |
| `common/pb2_attrs.cpp` | attr 与 JSON 通道 |
| `graph/pb2_graph_pass.{h,cpp}` | pb 域 GraphPassManager 框架 |
| `graph/pb2_infer.cpp` | dtype 推导（fail-closed 入口） |
| `graph/pb2_official_infer.cpp` | 官方 GraphProperties 富化 |
| `graph/pb2_import.cpp` | pb 改写与官方导入编排 |
| `passes/pb2_tf_rank_infer.cpp` | rank 规则引擎 |
| `passes/pb2_mlir_passes.{h,cpp}` | MLIR 域 pass |
| `passes/pb2_restore_pass.cpp` | 残差恢复 |
| `pipeline/pb2_emit.cpp` | attr 双通道、权重规划 |
| `pipeline/pb2_run_pipelines.cpp` | 管线编排、shape 冻结门、rename 时序 |
| `pipeline/tf2shlo_pipeline.cc` | legalize 编排、Smuggle、签名同步 |
| `wrap/pb2_unrank_wrap.cpp` | unrank 序列视图 |
| `wrap/pb2_strided_slice.cpp` | 动态切片直译 |
| `wrap/pb2_string_transport.cpp` | 编解码包裹 |
| `wrap/pb2_string_unwrap.cpp` | 编解码包裹回滚 |
| `pb2stablehlo.cpp` | CLI 入口 |
| `tests/unit/transform/` | 7 个单测套件 |
| `tests/integration/tf_transform/` | 集成 pytest（5 文件） |

## 附录 B 修订记录

| 版本 | 日期 | 修订 |
| --- | --- | --- |
| 1.0 | 2026-11-12 | 首版：common 层、三层推导、GraphDef 导入、MLIR pass 集、restore 与 emit、wrap shape 组、wrap string 组、管线编排与入口（T1 至 T8） |
| 2.0 | 2026-12-14 | 按 `master@61351d0` 重核：补类图、时序图、线程模型与接口定义，写清各阶段的失败语义与产物契约；修正 string allowlist 数量（22 → 21）、退出码表（图结构类失败走 4，无退出码 6）；新增 GAP-1 至 GAP-5 |
