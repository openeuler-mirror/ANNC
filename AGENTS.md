# AGENTS.md — annc_partition 开发原则

本文件适用于整个仓库，只定义最关键、长期稳定的开发约束。子目录可提供更具体的 `AGENTS.md`；修改前先阅读并遵循最近层级的规则。

## 项目边界

- 本项目面向 TensorFlow 2.20 SavedModel，提供多目标切分、独立校验、默认 `AnncRemoteCall` 通信插入与可审计产物；库 API 可显式请求静态 Placeholder 导出，CLI 始终生成通信产物。
- 当前输入为单个 `saved_model.pb`；通信计划与 caller/callee 图变换已经实现，只有静态证据时必须保持 `deployable=false`。公开接口自动选择 `serving_default` 或唯一 SignatureDef；零签名模型可使用 PartitionSpec v6 的 `model.interface` 内联声明，已有签名时不可覆盖，仍不接受独立接口映射文件。
- 首版运行时只引入 gRPC 请求/响应、`AnncRemoteCall` C++ 算子与两个容器所需的最小运行时。静态规划提供 `scope`、`sketch` 和 `sketch-v2` 启发式，Sketch 通过可选的预编译 Python 扩展生成候选切分方案。首版不引入运行时 profiling、模型编译后端、通用插件系统或隐式外部服务调用。
- 仓库提交只包含开源模型相关内容：提交信息、代码、测试、示例与文档统一使用公开开源模型，任何客户相关模型信息均不进入仓库。

## 核心架构

- 主流程保持 `reader → partition → validate → communication → output`，公共 API 由各模块的 `__init__.py` 导出；CLI 始终执行推理活性剪枝，默认生成通信模型，选择 `--granularity target` 时独立校验并导出通信计划，库输出 API 允许显式省略 `ConnectedPlan` 以写出静态分区，两目标以外的通信留待后续扩展并明确报错。
- `reader` 以原始字节为事实源，不修改输入；`partition` 只生成切分方案；`validate` 独立重算合法性；`communication` 只生成部署无关的计划与独立模型副本；`output` 只写经过校验的计划。
- 启发式只提供候选方案，不能替代独立校验；静态 `inspect` 只解析 protobuf，不加载、初始化或执行图。
- 自定义算子、控制流、变量与资源操作默认不得跨切分边界；共享基础设施按既有闭包规则保留，例外必须有明确证据。
- shape、dtype、rank 未知时保留 unknown，不得用 `0` 或空列表伪造信息。

## 工程原则

- 使用 Python 3.11+ 与 TensorFlow 2.20.x，遵循现有模块边界、命名和代码风格，不预设框架无关适配层。
- 保持输入模型与资源不可变，只修改独立副本；输出和 JSON 序列化必须确定、可复现。
- 所有日志必须经过 `common/log.py` 统一输出：`src/annc_partition` 内只使用 `getLogger(__name__)` 记录，不调用 `print`、不添加输出 handler、不调用 `basicConfig`；显示等级只在 `common/log.py` 的 `verbosity` 映射中定义，包级 `NullHandler` 仅用于未配置时静默。
- CLI 解析成功后统一调用 `common/log.py` 的 `configure()`，结果通过 `emit_result()` 写 stdout，诊断通过 logger 写 stderr，并保持 `[annc]` 格式；解析阶段的 `--help`、`--version` 与参数错误由 argparse 直接输出，不经过日志模块。
- 不伪造加载、执行、性能或数值结论；静态校验通过不等于可部署。
- 行为变更必须同步测试与用户文档，只提交与当前任务有关的修改，不引用本机路径或私有材料。

## 验证

```bash
python -m unittest discover -s tests -v
python tests/tools/coverage_report.py
```

- 代码变更必须附带相应测试；测试保持离线、确定性和输入不可变。
- 测试分层、覆盖率门禁与统计工具的详细规则见 [tests/AGENTS.md](tests/AGENTS.md)。

## 文档分层与规模

- 根 `AGENTS.md` 只保留关键开发原则；目录级文件承载专属规则，同一规则只在一处维护。
- 文档入口为 [docs/README.md](docs/README.md)：指南写使用流程，模块文档写字段级参考与修改指引，[docs/architecture.md](docs/architecture.md) 写系统叙事与跨模块契约。
- 新增或移动文档时同步 [文档门户](docs/README.md) 与 [模块地图](docs/modules/README.md)；frontmatter、命名与篇幅规则以门户为准。
- `.superpowers/` 与 `docs/superpowers/` 属于本地 agent 工作目录，保持忽略、不提交；需要长期保留的设计结论并入对应模块文档或 [系统架构](docs/architecture.md)。
- Changelog 只记录大版本变更，通常按 1–3 个月或更长周期归并；不记录逐日改动、局部修复或实现细节，细粒度历史以 Git 为准。
