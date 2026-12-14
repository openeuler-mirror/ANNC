# StableHLO sink 层设计（residue-sink）

| 文档控制项 | 内容 |
| --- | --- |
| 文档编号 | ANNC-TFSINK-LLD-001 |
| 版本与日期 | 2.0，2026-12-14|
| 文档状态 | 模块详细设计。描述当前设计意图与实现遵循度，差距见第 9 节 |
| 责任人 | ANNC sink 层维护者 |
| 评审对象 | ANNC 架构师、TF 前端与 sink 层开发、V2 融合与后端开发、测试负责人 |
| 源码基线 | `master@61351d0`；`annc/{include,lib}/Conversion/StablehloToAtir/`（10 个文件） |
| 上级文档 | [ANNC 总体架构](../../architecture/overview.md)（V2 stablehlo 路线一节）、[tf-stablehlo-frontend 设计组](README.md) |
| 关联文档 | [前端设计（pb2stablehlo）](frontend-transform.md)（产物生产方）、[ADR-023](../../decisions/decisions.md#adr-023)、[CLI 工作流](../../guides/cli-workflows.md) |

## 1 概述

### 1.1 定位与作用

本组件是 V2 stablehlo 路线的**消费端**：把前端产物（stablehlo 主图 + TF 残差能力 op + shape/arith 脚手架）中的残差下沉为 ATIR（`atir.*_v2`），其余方言原样保留，产出 ATIR 混合 IR，供 V2 融合与 ATIR 下游 lowering、TF 运行时分区回退使用。

sink 不做全量转换。它只认领残差：StableHLO 表达不了的能力下沉为 ATIR 的补集算子，映射不了的残差显式落 `atir.unsupported`，stablehlo 主体原样保留。

```text
TF GraphDef / SavedModel
  └─ stablehlo 前端产物
     └─ 生产端：[pb2stablehlo 前端](frontend-transform.md)
       └─ [residue-sink]  ← 本层
            └─ ATIR 混合 IR（atir.*_v2 + 保留的 stablehlo/其他方言）
                 └─ V2 fusion / ATIR 下游 lowering / TF 运行时分区回退
```

### 1.2 设计目标与优先级

| 编号 | 目标 | 优先级 | 判据 |
| --- | --- | --- | --- |
| G1 | 保真承接：残差语义完整映射或显式声明不支持，不丢信息 | 最高 | `atir.unsupported` 携带 `opType` + 原始属性 + `reason`；组件测试锁定契约 |
| G2 | 框架无关：sink 驱动与接口不引用任何 TF 实现 | 最高 | 换框架 = 新增 provider 子目录实现，根文件零改动 |
| G3 | 单一映射契约：`kOpMap` 是 TF op → ATIR 目标的唯一事实来源 | 最高 | complement-only 域外 op 一律 `atir.unsupported`（fail-closed） |
| G4 | 与前端契约解耦：识别与载体名拼写无关 | 高 | F1/F2 两形态按属性识别 |
| G5 | 默认构建零影响 | 高 | 仅 `ANNC_ENABLE_TF2ATIR_V2=ON` 编译 |

### 1.3 范围

在范围内：sink 驱动（`StablehloSink`）、`ResidueProvider` 接缝、`V2OpMatcher` 查表解析、TF 适配层（`kOpMap`、属性解码与发射）、`tf_type` 兼容方言、`annc-stablehlo-sink` 工具。

范围之外：残差的产生（见[前端设计](frontend-transform.md)）、ATIR 下游 lowering 与 V2 融合、TF 运行时分区回退。融合不在本工具内，由 `annc-asm -atir-op-fusion-v2` 执行。

### 1.4 术语

| 术语 | 含义 |
| --- | --- |
| 残差 | 前端无法转成 stablehlo 的 TF 能力 op，经载体形态传递到本层 |
| F1 / F2 形态 | 残差的两种 IR 形态（§4.1），sink 均支持 |
| `kOpMap` | TF op 名 → ATIR 目标的唯一映射契约，只收 StableHLO 表达不了的 op |
| 回退哨兵 | `atir.unsupported`：映射不了的残差的落地形态，带原因与原始属性 |
| census | sink 结束后的去向统计：sunk（已下沉）/ unsupported（回退哨兵）/ kept（原位保留）三类计数 |
| `tf_type` 兼容方言 | 仅使携带 TF 类型的产物无损解析的兼容层，不参与语义 |

## 2 设计约束、假设与原则

| 约束 | 内容 | 违反后果 |
| --- | --- | --- |
| C1 框架无关 | 根目录（sink 驱动、`ResidueProvider` 接缝、`V2OpMatcher`）不引用 TF 实现 | 分层失效，换框架需改根文件 |
| C2 映射契约唯一 | 新增映射只改 `kOpMap`；驱动与 matcher 不持有个案分支 | 映射事实分散，契约不可审计 |
| C3 值域边界 | V2 op 一律 builtin 张量；`!atir.tensor` 属 V1 值域，不混用 | 类型转换器两值域混装 |
| C4 识别与名字解耦 | F2 识别依据是未注册 + `call_target_name`，与载体名拼写无关 | 前端改名破坏识别 |
| C5 不动 stablehlo 主体 | sink 只下沉残差，stablehlo 主图与脚手架方言原样保留 | 重复 lowering 或语义漂移 |

设计原则：映射失败是预期路径而非异常——每个残差要么映射、要么以带原因的 `atir.unsupported` 显式落地；驱动不因个别残差失败而中断整图转换。

## 3 总体设计

### 3.1 处理流程

```mermaid
flowchart TD
  IN["读入前端产物<br/>解析并校验"] --> PASS["residue-sink pass"]
  PASS --> Q{"是残差载体？"}
  Q -- 否 --> KEEP["原样保留"]
  Q -- 是 --> D{"去向"}
  D -- "DT_STRING 的 Const" --> C["atir.constant_v2"]
  D -- "opType 在映射表中<br/>且发射后通过校验" --> M["atir.*_v2"]
  D -- "其余" --> U["atir.unsupported<br/>带原因与原始属性"]
  C --> T["类型桥<br/>tf_type.string → atir.string"]
  M --> T
  U --> T
  KEEP --> T
  T --> OUT["统计去向，输出混合 IR"]
```

| 残差去向 | 条件 | 结果 |
| --- | --- | --- |
| 常量下沉 | opType 是 `Const`，`value` 是 string 张量 | `atir.constant_v2`，`values` 携带字符串 |
| 映射下沉 | opType 在 `kOpMap` 中，目标 op 已注册，发射后通过 verifier | `atir.*_v2` |
| 回退哨兵 | 不在 `kOpMap`；或发射后未通过 verifier | `atir.unsupported`，`reason` 为 `unknown_op` 或 `spec_mismatch` |

回退不等于失败：`atir.unsupported` 把 `opType`、原始属性和操作数完整带到下游，对应的计算最终留在 TF 原生执行。

### 3.2 模块结构

```mermaid
classDiagram
  direction LR
  class StablehloSinkPass["StablehloSinkPass（模块级 pass，驱动）"]
  class ResidueProvider["ResidueProvider（前端适配接口）"]
  class TfResidueProvider["TfResidueProvider（TF 实现，持映射表）"]
  class V2OpMatcher["V2OpMatcher（查表、组装属性、发射）"]
  class ResidueTypeConverter["ResidueTypeConverter（string 类型桥）"]
  ResidueProvider <|-- TfResidueProvider
  StablehloSinkPass ..> ResidueProvider : 三个 pattern 按优先级调用
  StablehloSinkPass ..> ResidueTypeConverter
  TfResidueProvider ..> V2OpMatcher
```

| 组件 | 职责 |
| --- | --- |
| `StablehloSink`（驱动） | 转换、类型桥、回退与统计；ConversionTarget、TypeConverter、pattern 优先级、census |
| `ResidueProvider`（接缝） | 残差识别、op 表、属性解码与发射 |
| `TfResidueProvider`（TF 实现） | `kOpMap` 契约持有方；string 常量下沉 |
| `V2OpMatcher`（查表解析） | 目标 op 解析；属性按 ODS 声明名组装；发射后本地校验，失败则回滚 |
| `TfTypeCompat` | `tf_type` 兼容方言（§4.5） |

### 3.3 时序

```mermaid
sequenceDiagram
  participant T as annc-stablehlo-sink
  participant P as StablehloSinkPass
  participant R as TfResidueProvider
  participant M as V2OpMatcher
  T->>T: 解析产物并校验，失败即退出
  T->>P: 运行 residue-sink pass
  P->>P: 建类型桥、转换目标、三个按优先级排序的 pattern
  P->>R: 对每个 op 调 isResidue 与 match
  R-->>P: ResidueView（opType 加源属性），或「不是残差」
  P->>R: emitConstant 或 emitMapped
  R->>M: resolveV2Target，emitV2Op
  M-->>R: 发射结果，校验不过时已回滚
  R-->>P: 成功，或失败后交给回退 pattern
  P->>P: 统计三类去向
  P-->>T: 混合 IR 与 census
```

### 3.4 线程模型

单进程、同步执行的 CLI。与前端不同，本工具没有调用 `disableMultithreading()`，MLIRContext 的多线程设置跟随项目工具链的构建缺省；pass 只有一个模块级 pass，不嵌套其他 pass。

`TfResidueProvider` 有两个可变计数器，用来给常量和符号 op 起兜底名（`const_<序号>`、`v2_<序号>`），没有并发保护。它们依赖的前提是 pattern 应用不会并发访问同一个 provider；这个前提工程内没有验证，见 GAP-5。

### 3.5 接口定义

**CLI**

```text
annc-stablehlo-sink <artifact.mlir> [-o <file>]
```

| 项 | 约定 |
| --- | --- |
| 输入 | 前端产物 `.mlir`，扩展名不符即拒绝 |
| 输出 | 省略 `-o` 写 stdout；指定则写文件 |
| 退出码 | 0 成功；1 表示文件不可读、解析失败、产物校验失败、pass 失败或下沉后的模块校验失败 |

**`ResidueProvider` 接口**（前端适配接缝，换前端只需实现它）

| 方法 | 约定 |
| --- | --- |
| `isResidue(op)` | 这个 op 是否由本 provider 认领。决定它是否必须被转换 |
| `match(op)` | 返回 `ResidueView`（去掉 `tf.` 前缀的 opType，加源属性字典）；不是残差返回空 |
| `hasMapping(view, ctx)` | opType 是否有映射目标。只用来给回退哨兵区分原因，缺省返回 false |
| `stringElementType(elem, ctx)` | 前端的 string 元素类型对应的 ATIR 类型，缺省返回空 |
| `emitConstant(…)` | 常量下沉，追加结果值；缺省返回 failure |
| `emitMapped(…)` | 映射下沉，追加结果值；失败表示发射被拒，驱动交给回退 pattern |

**`V2OpMatcher` 接口**

| 函数 | 约定 |
| --- | --- |
| `resolveV2Target(ctx, opType, opAliases)` | 查表得到已注册的 `atir.*_v2` 目标 op；查不到返回空 |
| `emitV2Op(rewriter, loc, target, operands, resultTypes, source, attrAliases, derived, results)` | 按目标 op 的声明组装属性并发射；本地校验不过则擦除并返回 failure |

**输入产物契约**：见 §4.1 的两种载体形态，由[前端设计](frontend-transform.md)的 §3.5 定义。

**输出产物契约**

| 产物 | 定义 |
| --- | --- |
| `atir.*_v2` | 操作数与结果类型不变；属性按目标 op 的声明名从源属性组装（§4.2）；源属性里没被消费的也带到新 op 上 |
| `atir.constant_v2` | `sym_name` 与 `values`（字符串数组） |
| `atir.unsupported` | `opType`、`metadata`（原始属性）、`reason`（`unknown_op` 或 `spec_mismatch`）、`detail` |
| 类型 | `!tf_type.string` 元素类型归一为 `!atir.string`，函数签名同步改写；其余类型不变 |

**census 输出**（stderr，每类一行）

```text
[residue-sink] stat residue-mapped: Const=1 StringToHashBucketFast=2 annc.decodeString=1 annc.encodeString=1
[residue-sink] stat residue-fallback: Unique=1 mhlo.topk=1
[residue-sink] stat residue-fallback-reason: unknown_op=2
[residue-sink] stat keep: {}
```

## 4 核心机制

### 4.1 残差识别

| 形态 | 载体 | opType 来源 | 语义属性来源 |
| --- | --- | --- | --- |
| F1 | `stablehlo.custom_call` | `call_target_name` | `backend_config`（字典或 JSON 字符串） |
| F2 | 带 `call_target_name` 的未注册 op，即 `annc.residue` | 声明值 | op 的属性字典 |

两种形态都去掉 `tf.` 前缀得到 opType，与载体名的拼写无关。前端的 Smuggle 护栏产生 F1，其余残差是 F2。

`tf.` 前缀在载体上是前端 wheel 阶段的生存前提（改名为 `annc.residue` 必须后置），属于契约而非泄漏。

### 4.2 三种去向与 pattern 优先级

驱动用一次部分转换完成下沉。三个 pattern 都是「匹配任意 op」的转换 pattern，靠 benefit 排出优先级，先尝试的失败后由后面的接手：

| pattern | benefit | 做什么 |
| --- | --- | --- |
| `ResidueConstantPattern` | 3 | string 常量下沉为 `atir.constant_v2` |
| `ResidueMappedPattern` | 2 | 按 `kOpMap` 映射下沉为 `atir.*_v2` |
| `ResidueFallbackPattern` | 1 | 落 `atir.unsupported` |

转换目标只把 provider 认领的残差判为非法：已注册的 op 原样合法，函数在签名完成类型转换后合法，`func.return` 在操作数类型合法后合法。所以映射失败不会让转换失败，只会落到回退哨兵。

映射时目标 op 的属性从源属性里取：按目标 op 的声明名依次找别名、同名、下划线写法、驼峰写法（`num_buckets` 因此落到 `numBuckets` 上），没被消费的源属性原样带到新 op 上。发射后对单个 op 做校验，只有 `sparse_segment_*` 允许补一个 `num_segments`；其余校验不过就回退，不填充会改变语义的属性。

`kOpMap` 现有 19 个条目、17 个目标：

| 类别 | TF op → ATIR V2 |
| --- | --- |
| 前端边界 | `annc.getDim` → `get_dim_v2`，`annc.setDim` → `set_dim_v2`，`annc.encodeString` → `encode_string_v2`，`annc.decodeString` → `decode_string_v2` |
| string | `StringToHashBucketFast`、`StringToNumber`、`StaticRegexReplace`、`StringSplit` |
| sparse | `SparseFillEmptyRows`、`SparseReshape`、`SparseSegmentMean`、`SparseSegmentSum`、`SparseTensorDenseMatMul`、`SparseToDense` |
| 资源与其他 | `ResourceGather`、`TopK` / `TopKV2`、`Variable` / `VariableV2` |

### 4.3 值域与类型桥

V2 op 一律使用 builtin 张量，`!atir.tensor` 属 V1 值域。string 张量就是 builtin 张量加 `!atir.string` 元素类型，不带 encoding。

类型转换器只做一件事：把 `!tf_type.string` 元素类型归一为 `!atir.string`。所以类型桥只出现在 string 域边界，其余值域不动。

### 4.4 census

sink 结束后遍历模块统计三类去向。`keep` 统计脚手架方言（stablehlo / shape / tensor / tf_executor）与未注册且不是残差的 op；被 provider 认领的残差不计入，func 与 arith 的 op 属于转换管道，也不计。

### 4.5 兼容方言 `tf_type`

只为让携带 TF 类型的产物无损解析：任意 `!tf_type.<tag>`（含 `resource<tensor<…>>` 等参数化形态）都能 parse，功能上只识别 `string`。`#tf_type.shape` 属性支持紧凑拼写 `#tf_type.shape<3x16>`（`?` 表示未知维，`*` 表示未知秩，`<>` 表示 rank-0）与列表拼写 `#tf_type.shape<[3, 16]>`，含动态维时打印为列表拼写。

### 4.6 实例：三种去向同图

前端产物里的四个残差，分别落到三种去向（`…` 处省略了溯源属性）：

```mlir
// 前端产物
%0 = "annc.residue"(%arg0) {…, call_target_name = "tf.StringToHashBucketFast", num_buckets = 1000 : i64} : (…) -> tensor<?xi64>
%1:2 = "annc.residue"(%arg0) {…, call_target_name = "tf.Unique"} : (…) -> (tensor<?x!tf_type.string>, tensor<?xi32>)
%4 = "annc.residue"() {…, call_target_name = "tf.Const", value = dense<["a", "bb", "ccc"]> : tensor<3x!tf_type.string>} : () -> tensor<3x!tf_type.string>
%6:2 = stablehlo.custom_call @mhlo.topk(%arg1) {…} : (…) -> (tensor<4x3xf32>, tensor<4x3xi32>)

// sink 产物
%0 = "atir.string_to_hash_bucket_fast_v2"(%arg0) <{numBuckets = 1000 : i64}> {…} : (…) -> tensor<?xi64>   // 映射下沉，num_buckets 落到 numBuckets
%1:2 = atir.unsupported {…, opType = "Unique", reason = "unknown_op"} (%arg0) : (…) -> (tensor<?x!atir.string>, tensor<?xi32>)   // 不在映射表，回退
%4 = "atir.constant_v2"() <{sym_name = "const_0", values = ["a", "bb", "ccc"]}> : () -> tensor<3x!atir.string>   // 常量下沉
%6:2 = atir.unsupported {…, opType = "mhlo.topk", reason = "unknown_op"} (%arg1) : (…)   // opType 是 mhlo.topk 而不是 TopKV2，见 GAP-3
```

前端的四个边界载体（`annc.getDim` 等）同理映射为 `atir.get_dim_v2` 等补集算子，中间的 stablehlo op 原样保留。

## 5 关键设计决策

| 决策 | 理由 | 被否备选 | 影响 |
| --- | --- | --- | --- |
| ATIR V2 只收补集 | StableHLO 已能表达的 op 不在 ATIR 里重复定义 | 全量 stablehlo → ATIR | 下游要同时面对 stablehlo 与残差两种拼写 |
| 以 `call_target_name` 识别，不看载体名 | 前端的改名时序由 wheel 的约束决定，按属性识别使改名不改变语义 | 按 op 名识别 | 前端改名不破坏识别（C4） |
| 驱动与前端经 `ResidueProvider` 解耦 | 驱动、类型桥、统计与前端无关 | 驱动内写 TF 分支 | 换前端只需实现 provider（C1） |
| rank gate 移除 | 前端已产 rank 契约，sink 侧二次 gate 属重复防线 | 保留双保险 | unranked 残差直接映射 |
| `detail` 字段恒空 | provider 接口不回传发射拒绝原因，驱动无从填写证据 | 扩展接口回传原因 | 待 provider 扩展后回填，见 GAP-1 |
| `Concat` 不映射 | `concat_dim` 与 `axis` 的位置差异，静态不可证等价 | 按版本分别映射 | Concat 保持残差，由宿主回接 |

## 6 失败模型

| 情形 | 结果 |
| --- | --- |
| 输入文件不可读、扩展名不符 | 报错，退出码 1 |
| 产物解析失败、校验失败 | 报错，退出码 1；拒绝下沉 |
| 残差不在 `kOpMap`，或目标 op 未注册 | `atir.unsupported`，`reason = unknown_op` |
| 发射后本地 verify 仍失败 | `atir.unsupported`，`reason = spec_mismatch` |
| 已注册的非残差 op | 原位保留，计入 census |
| 转换驱动报告失败 | pass 失败，退出码 1 |
| 下沉后的模块校验失败 | 报错，退出码 1 |

## 7 质量属性与验证

| 层 | 资产 | 覆盖 | 命令 |
| --- | --- | --- | --- |
| 组件契约 | `tests/unit/annc/stablehlo_sink_component_test.cpp`（11 用例） | F1/F2 契约、映射表全目标可解析、V2 op 与常量发射契约、`tf_type` 解析 | `ctest --test-dir build -R StablehloSink` |
| pass 端到端 | `tests/unit/annc/stablehlo_sink_pass_test.cpp`（7 用例） | F1/F2 下沉、unknown 回退、脚手架保留、string 类型桥、unranked 映射 | 同上 |
| FileCheck | `tests/FileCheck/Conversion/tf-residue-v2-sink.mlir` | 手写载体经工具下沉的结果 | `bash tests/FileCheck/run.sh Conversion` |

`kOpMap` 增删必须同步组件测试的「全目标可解析」用例；新增哨兵填充域须补 `spec_mismatch` 反例。

2026-12-14 在 `master@61351d0` 上的实际执行（openEuler 22.03 LTS-SP4，aarch64，LLVM/MLIR 20.1.8，TensorFlow 2.20.0）：单元 18 通过、0 失败；FileCheck `tf-residue-v2-sink.mlir` 通过。另外把 25 张小图的真实前端产物逐张送进 sink，15 张通过，10 张被拒绝；被拒绝的全部是 string 包裹的产物，原因在前端，见 GAP-2。

## 8 扩展点与演进

- **让一类残差进入 ATIR**：`kOpMap` 加条目，必要时在 `AtirOpsV2.td` 加 op；补组件测试与 FileCheck。
- **接入其他前端**：实现 `ResidueProvider`，sink 根目录不引入前端实现。
- **回填 `detail`**：provider 接口增加拒绝原因的回传后，驱动把证据写进回退哨兵。

## 9 现状与目标差距

| 编号 | 差距 | 计划 |
| --- | --- | --- |
| GAP-1 | `detail` 恒空：provider 接口不回传拒绝原因，排障只到 `reason` 粒度 | provider 扩展拒绝原因查询后回填 |
| GAP-2 | 没有用例把真实的 `pb2stablehlo` 产物送进 sink，输入侧的契约问题测不出来。实测 25 张产物中 10 张被拒绝：多操作数 string `ConcatV2` 4 张、string `Transpose` 4 张、运行时 string `Slice` 1 张、非零 padding 的 string `Pad` 1 张 | 前端修复对应缺陷（见前端设计第 9 节 GAP-1 至 GAP-4）；补串联用例 |
| GAP-3 | `TopK` / `TopKV2` 在映射表里，但 odml 把 `TopKV2` 转成 `custom_call @mhlo.topk`，sink 看到的 opType 是 `mhlo.topk`，这两个条目够不到 | 确认条目的预期来源；若确无来源则移除，或让 sink 把 `mhlo.topk` 也识别为 `TopKV2` |
| GAP-4 | string `Const` 落成 `atir.constant_v2` 时，`sym_name` 只取 location 里的名字，取不到就用 `const_<序号>`，没有回退到已有的 `annc.source_node` | location 无名时回退取 `annc.source_node` |
| GAP-5 | provider 的兜底名计数器没有并发保护，依赖 pattern 应用串行这一前提，工程内未验证 | 确认 MLIR dialect conversion 在此配置下的并发行为，或显式关闭多线程 |
| GAP-6 | `AtirOpsV2.td` 头注释引用的决策日志 `schema-evolution.md` 不在仓库内，补集算子的准入依据不可追溯；`resource_identity_v2` 与 `resource_variable_v2` 已定义但没有生产方 | 修正引用或补文档；确认两个 op 的去向 |

## 附录 A 源码位置索引（文件级）

| 文件 | 职责 |
| --- | --- |
| `include/.../StablehloSink.h`、`lib/.../StablehloSink.cpp` | sink 驱动（转换/类型桥/census） |
| `include/.../ResidueProvider.h` | 前端适配接缝接口 |
| `include/.../V2OpMatcher.h`、`lib/.../V2OpMatcher.cpp` | 目标解析与属性组装 |
| `lib/.../TfTypeCompat.cpp` | `tf_type` 兼容方言 |
| `lib/.../tf/TfResidueProvider.cpp` | TF 实现（`kOpMap` / 解码 / 发射） |
| `include/.../Passes.td` | pass 声明 |
| `annc/tools/annc-stablehlo-sink/annc-stablehlo-sink.cpp` | CLI 入口 |
| `tests/unit/annc/stablehlo_sink_{component,pass}_test.cpp` | 组件 / pass 测试 |
| `tests/FileCheck/Conversion/tf-residue-v2-sink.mlir` | 端到端 FileCheck |

## 附录 B 修订记录

| 版本 | 日期 | 修订 |
| --- | --- | --- |
| 1.0 | 2026-11-12 | 首版：stablehlo 方言集成与值域；`ResidueProvider` 接缝、TF 适配层、`V2OpMatcher`、`tf_type` 兼容方言；sink 驱动；CLI 工具与 FileCheck |
| 2.0 | 2026-12-14 | 按 `master@61351d0` 重核：补三种去向与属性组装规则、类图、时序图、线程模型与接口定义；`#tf_type.shape` 解析已实现，移除对应差距；更新测试数量；新增 GAP-2 至 GAP-6 |
