---
title: cli 模块
type: module
status: active
owner: "@li-yancheng"
created: 2026-11-30
updated: 2026-12-18
tags: [module, cli]
related:
  - README.md
  - common.md
  - ../guides/getting-started.md
---

# cli 模块

## 1. 职责与边界

`cli/` 与 `main.py` 共同构成管线入口。`cli/` 只负责命令行解析与选项访问，`main.py` 只负责按顺序调用各阶段并把领域异常映射为退出码。阶段内部逻辑由各自模块承担。

- 输入：命令行参数、模型路径、PartitionSpec 或启发式 id、输出目录。
- 输出：退出码、stdout 结果行、stderr 诊断日志、磁盘产物。
- 边界：本模块解析参数、编排调用、汇总失败；它解析模型内容、生成候选、判定合法性或写文件的行为由下游模块实现。

## 2. 目录与关键文件

| 文件 | 角色 |
|---|---|
| `cli/cli.py` | `Cli`：argparse 定义、参数校验、选项访问器。 |
| `cli/__init__.py` | 导出 `Cli`。 |
| `main.py` | `main()`：六阶段编排、领域异常到退出码的映射、成功 NOTICE。 |
| `__main__.py` | 以 `python -m annc_partition` 调用 `main()`。 |

## 3. 公共接口

入口有两个等价形式：安装后的 `annc-partition`，以及 `python -m annc_partition`。

| 选项 | 必填 | 说明 |
|---|---|---|
| `SAVED_MODEL` | 是 | 单个 `saved_model.pb` 文件路径。 |
| `--merge` | 否 | 在原切分流程前合并两个图式 SavedModel。 |
| `--merge-model PATH` | 合并时 | 第二个模型 PB。 |
| `--merge-config PATH` | 合并时 | [merge 契约](merge.md)，与切分规则独立；合并后自动绑定并写回 `--config` 中的真实 PB 哈希。 |
| `--merge-output DIR` | 合并时 | 新目录，保存合并 PB 和报告；与输入、切分输出分离。 |
| `--merge-recover` | 否 | 统一恢复两侧参数及受支持的初始化状态，验证标准恢复小图，不导入完整推理图。 |
| `--merge-verify-load` | 否 | 配合恢复开关，额外完整加载模型并执行启动检查，见 [merge](merge.md)。 |
| `--merge-validation JSON` / `--merge-op-library PATH` | 否 | 恢复时的样本和可重复算子库参数，也会启用完整加载验证。 |
| `-c`、`--config PATH` | 二选一 | PartitionSpec v6 JSON 文件。 |
| `-g`、`--heuristic ID` | 二选一 | `scope`、`sketch` 或 `sketch-v2`。 |
| `--hardware PATH` | 否 | rich Hardware v1 JSON，仅与 `-g scope` 搭配；描述设备、物理机器、入口设备与有向链路。 |
| `--fetch [NAME=]NODE[:PORT]` | 否 | 为零签名模型声明输出，可重复使用。命中精排时忽略此参数及其别名。要使用指定输出，请同时传入 `--skip-finerank-filter`。省略端口时取 0。可配合自动切分或未声明接口的手动 SPEC。 |
| `--skip-finerank-filter` | 否 | 关闭自动精排输出选择，跳过[精排分支提取](partition/README.md#32-graphpartitioner)，保留全局剪枝。回放映射后的完整图 SPEC 时加此选项。 |
| `--op-affinity PATH` | 否 | 覆盖包内算子亲和策略的 JSON，仅与 `-g scope` 搭配。 |
| `--custom-ops PATH` | 否 | TensorFlow 未注册算子的 customop 契约：`PATH` 为单个契约文件或契约目录；缺省读取被切分模型同目录的 `customop/`（未给 `--merge` 时即 `SAVED_MODEL` 同目录），两种来源都可缺省。 |
| `--granularity {region,target}` | 否 | 默认 `region` 按区域调用改写并导出两侧模型；`target` 把每个非 host 目标整体作为一次调用，按模型旁的[通信算子描述文件](communication/call-op-spec.md)改写并导出两侧模型，见 [target 粒度调用导出](communication/target.md)。 |
| `--plan-only` | 否 | 仅配合 `--granularity target`：只导出算子无关的[通信计划](communication/target-plan.md)和审计文件，不读描述文件，也不生成模型。 |
| `--call-option TARGET=INT` | 否 | 为某个非 host 目标提供一个整数，供调用算子描述里 `option` 来源的属性取值，如 `gpu=8`；可重复，每个目标至多一次。仅配合 `--granularity target`，且不能与 `--plan-only` 同用。 |
| `-o`、`--output DIR` | 是 | 产物目录；每次运行原子发布一份完整结果。 |
| `-v`、`--verbose` | 否 | 可重复；`-v` 输出 INFO，`-vv` 输出 DEBUG。 |
| `-V`、`--version` | 否 | 输出版本号并退出。 |

使用 `-g scope`、`-g sketch` 或 `-g sketch-v2` 时，CLI 先查找固定出口 `model_2/main_2/finerank_out:0`。如果命中且模型不含对象图，就从该出口回溯剪枝。若存在 `model_2/main_2/finerank_cache_out:0`，则同时保留该出口及其依赖。即使已有签名或传入了 `--fetch`，也会删除其他分支独占的计算节点。

命中精排时，CLI 忽略所有 `--fetch` 声明，包括指向精排出口的别名，并提示忽略了哪些输出。零签名模型固定使用 `rank_stage_4` 和可用的 `rank_stage_4_cache`。有签名时，在副本上保留与精排接口匹配的签名信息。随后按分数出口提取规划副本。

如需其他分支，使用 `--skip-finerank-filter` 同时关闭精排剪枝和规划副本提取。手写 SPEC、跳过过滤或未命中固定出口时，沿用原有的公开接口剪枝规则。

未启用精排剪枝时，`--fetch scores=head/scores:0 --fetch head/classes:1` 会导出名为 `scores` 和 `head/classes:1` 的输出。省略别名时，端口 0 使用节点名，其他端口使用完整张量名。工具沿所选输出向上查找依赖，遇到 `Placeholder` 或 `PlaceholderWithDefault` 即将其作为公开输入。输出类型和形状取自原图，未注册算子的输出类型也可由 customop 契约提供，未知维度保留为 unknown。生成的接口写入 `partition-spec.json`。使用 `target` 模式时，请按 caller 导出的 `tensor_stream.conf` 取值，远端输出会映射到调用节点的返回端口。在常规剪枝路径上，`--fetch` 与已有签名或接口声明冲突时会报错。

执行契约：

- 退出码 `0` 表示切分设计、通信计划与独立复核全部通过；退出码 `2` 表示参数错误或任一阶段失败。
- 成功时 stdout 只包含一行 `[annc]` 前缀的 NOTICE，说明结果仍为 `deployable=false`；进度、警告与错误全部写 stderr。
- `--help`、`--version` 与参数错误由 argparse 直接输出，不经过日志模块。

`main()` 的阶段顺序固定：

1. `Cli().parse()` 解析参数，随后 `log.configure(cli.verbosity)`。
2. `SavedModelReader().read()` 静态读取模型；`CustomOpCatalog.discover()` 加载自定义算子契约，契约不合法时以 `PartitionSpecError` 退出。
3. `GraphPartitioner().plan(..., prune_dead=True)` 先按公开接口剪枝，再按需提取规划分支，将解析后的设备归属映射回活跃图。
4. `PartitionValidator().validate()` 独立重算；存在 error 时在通信前终止。
5. 两种粒度都调用 `insert()`：`region` 生成并复核按区域调用的连接模型；`target` 读取描述文件，生成[算子无关的计划](communication/target-plan.md)，按描述改写两侧并复核。`--plan-only` 时 `target` 只调用 `plan()`，止于计划。
6. 通过 `write_partitioned_model()` 原子发布模型与审计文件；`--plan-only` 时通过 `write_communication_plan()` 只发布计划与审计文件。成功后调用 `emit_result()`。

### 可选 Sketch 二进制

安装 Sketch wheel 后，用 `-g sketch` 或 `-g sketch-v2` 运行自动切分。生成的 SPEC 保存在 `-o DIR` 指定目录的 `partition-spec.json` 中。 [ANNC 安装说明](../../README.md#可选安装-sketch)

```bash
python -m annc_partition saved_model.pb -g sketch -o out
```

`-g sketch` 使用 v1，`-g sketch-v2` 允许扩展格式变换节点。零签名模型可用 `--fetch` 指定公开输出，ANNC 根据输出推导公开输入。

两种策略都支持下列种子选择参数。省略参数时沿用已安装 Sketch 的默认行为。

| 参数 | 作用 |
|---|---|
| `--ops MatMul,BatchMatMulV2,Softmax` | 按区分大小写的算子类型筛选种子，多个类型用逗号分隔。设备标注和成本模型两种模式都生效。后续凸包扩展仍可纳入其他类型的节点。 |
| `--ignore-device` | 忽略图中的 GPU 标注，按成本估算选择种子。该开关不带值，需要支持此选项的 Sketch wheel。 |
| `--threshold NS` | 成本模式下选择 `cpu_ns - gpu_ns > NS` 的节点。单位为纳秒，接受整数，Sketch 默认值为 `20000`。单独设置阈值不会切换种子来源。 |

支持设备标注的 Sketch 默认按 GPU 标注选择种子。三项参数仅用于 `-g sketch` 和 `-g sketch-v2`，显式传入的值分别写入 v6 的 `origin.ops`、`origin.ignore_device` 和 `origin.threshold_ns`。回放映射后的完整图时使用 `-c partition-spec.json --skip-finerank-filter`。

省略 CPU 核数或频率时，Sketch 会探测运行切分命令的机器。对应值无法取得时，分别回退到 8 核或 2,500 MHz。Sketch 1.0.0 默认使用 32 GB/s 的 CPU 内存带宽和 V100 GPU 预设。实际使用的设备参数记录在 SPEC 的 `origin.device`。Sketch 返回的候选需要提供 `origin.kind`、`origin.variant` 和 `origin.device`。缺少字段时，CLI 报出字段名并返回退出码 `2`。

`--unknown-dim N` 指定成本估算时采用的未知维度大小，取正整数，Sketch 1.0.0 默认取 1。两种策略均支持，模型张量形状保留未知维度。显式传入时，SPEC 的 `origin.unknown_dim` 记录该值。

| 部署硬件参数 | 用途 |
|---|---|
| `--cpu-cores`、`--cpu-freq-mhz`、`--cpu-bandwidth-gbps` | 设置主图可用的 CPU 核数、频率（MHz）和内存带宽（GB/s）。 |
| `--gpu-preset` | 选择 GPU 基础参数。版本 1.0.0 支持 v100、a100、a10、t4、rtx3090、none。 |
| `--gpu-cores`、`--gpu-freq-mhz`、`--gpu-bandwidth-gbps`、`--gpu-arch` | 按项覆盖预设的 SM 数量、频率（MHz）、显存带宽（GB/s）及计算能力。 |

```bash
python -m annc_partition saved_model.pb -g sketch-v2 \
  --cpu-cores 16 --cpu-freq-mhz 2500 --cpu-bandwidth-gbps 75 \
  --gpu-preset a100 --gpu-freq-mhz 1200 -o out
```

候选方案仍需通过 ANNC 的独立校验和通信检查。没有可用 GPU 子图或控制边跨调用区域时会报错。用 `-c` 重放已导出的 SPEC 无需安装扩展。

## 4. 不变量与跨模块约束

- 参数来源互斥：`-c` 与 `-g` 恰好提供一个；`--hardware` 与 `--op-affinity` 仅配合 `-g scope` 使用；`--plan-only` 与 `--call-option` 仅配合 `--granularity target`，且两者互斥。
- `--granularity target` 不带 `--plan-only` 时必须有描述文件：模型旁的 `callcontract/target.json` 缺失即报错，不退回任何内置算子名。
- `--custom-ops` 对配置与启发式两种来源都生效；它与同目录的缺省 `customop/` 只能二选一，显式路径优先。
- `--heuristic` 的取值来自 `partition.BUILTIN_HEURISTICS`，新增启发式通过注册表扩展，CLI 不维护独立名单。
- 参数解析成功后立即配置日志；`src/annc_partition` 内只通过 `common/log.py` 输出，禁止 `print` 与自建 handler。
- 失败路径统一返回退出码 `2`；`-v` 时附加完整校验报告，报告内容由阶段模块序列化。
- 输出目录必须由 `-o` 显式给出；覆盖、非空目录与输入目录等拒绝规则由 `output` 模块执行。
- 成功 NOTICE 固定声明静态结论边界，数值验收与部署结论来自独立执行报告。

## 5. 修改与扩展指引

- 新增选项：在 `Cli.__init__` 注册参数，在 `parse()` 写入 `_options`，补充访问器，并同步本文件与 [getting-started](../guides/getting-started.md)。
- 新增启发式：实现 `partition.Heuristic` 协议并注册到 `BUILTIN_HEURISTICS`；CLI 的 `choices` 自动生效。
- 新增流程阶段：保持 `main()` 作为薄编排层，阶段异常在 `common/errors.py` 定义并映射到退出码；同步提示文本与测试。
- 调整日志或 NOTICE：同步 `tests/test_cli.py`、`tests/test_log.py` 与 [tests/AGENTS.md](../../tests/AGENTS.md) 中的输出契约条目。

## 6. 测试与验证

| 测试文件 | 覆盖内容 |
|---|---|
| `tests/test_cli.py` | 选项解析、互斥与必填、访问器、`-v` 分级、退出码、stdout/stderr 契约；`--call-option` 与 `--plan-only` 的解析与误用；`--granularity target` 的端到端：按描述导出两侧模型与 I/O 文件且可复现，`--plan-only` 只导出计划，缺描述文件或缺选项时退出码 `2` 且不留输出目录。 |
| `tests/test_log.py` | `[annc]` 格式、级别映射、`configure()` 与 `emit_result()`。 |
| `tests/test_scope_cli.py`、`tests/test_sketch.py` | Sketch 参数透传、种子选择开关、来源记录和配置回放。 |
| `tests/test_custom_ops.py` | `--custom-ops` 解析、同目录 `customop/` 的查找、契约出错时的退出码与输出原子性。 |

```bash
python -m unittest tests.test_cli tests.test_log tests.test_custom_ops -v
```

E2E 场景 E2E-01、E2E-02、E2E-12、E2E-19 覆盖帮助、参数错误、输出契约与自定义算子契约，矩阵见 [tests/AGENTS.md](../../tests/AGENTS.md)。

## 7. 关联项

- 选项对应的配置字段：[spec.md](spec.md)。
- 自定义算子契约的格式：[spec.md](spec.md) §3.9。
- 启发式实现：[partition/scope.md](partition/scope.md)。
- 失败诊断与日志规则：[common.md](common.md)、[troubleshooting](../guides/troubleshooting.md)。
- 安装与最小示例：[getting-started](../guides/getting-started.md)。
