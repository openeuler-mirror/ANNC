---
title: common 模块
type: module
status: active
owner: "@li-yancheng"
created: 2026-11-30
updated: 2026-12-15
tags: [module, common]
related:
  - README.md
  - cli.md
---

# common 模块

## 1. 职责与边界

`common/` 提供跨阶段的共享基础：领域错误分类、确定性日志通道、包内默认配置、稳定 JSON 序列化与图元数据过滤。它不依赖任何上层模块，被所有阶段引用。

- 输入：各阶段抛出的错误、日志记录、`infrastructure.json`。
- 输出：异常类型、`[annc]` 格式日志、stdout 结果行、规范化初始化 collection。
- 边界：业务判定留在所属阶段；本模块提供错误类型、输出通道与共享过滤策略。

## 2. 目录与关键文件

| 文件 | 角色 |
|---|---|
| `common/errors.py` | `PlannerError` 基类与各阶段错误；`stable_json_bytes()`。 |
| `common/log.py` | `configure()`、`emit_result()`、控制台格式器与级别映射。 |
| `common/config.py` | `default_init_collections()` 读取包内 `infrastructure.json`。 |
| `common/graph_metadata.py` | collection 引用过滤、控制流上下文引用解析与张量引用辅助函数。 |
| `common/infrastructure.json` | 默认初始化 collection 名单。 |
| `common/__init__.py` | 包说明与导出边界。 |

## 3. 公共接口

### 3.1 错误分类

| 类型 | 触发阶段 | 语义 |
|---|---|---|
| `PlannerError` | 全局 | 所有领域异常的基类。 |
| `PartitionSpecError` | spec、partition | JSON、schema、模型指纹或单元引用错误。 |
| `PartitionResolveError` | partition | 节点归属或控制流扩展失败。 |
| `PartitionValidationError` | validate | 候选未通过独立校验，携带完整报告。 |
| `CommunicationContractError` | communication | 无法从声明接口推导调用契约。 |
| `CommunicationCapabilityError` | communication | 区域需要首版不支持的能力。 |
| `CommunicationTransformError` | communication | caller 或 callee 图无法在不伪造的前提下重写。 |
| `CommunicationValidationError` | communication | 计划或重写图未通过独立复核，携带完整报告。 |

两个校验错误在构造时生成摘要：最多列出前 5 条 `code: subject`，其余以计数追加；完整报告通过 `.report` 访问。

### 3.2 日志通道

- `configure(verbosity=0, *, stream=None)`：为包级 logger 安装唯一控制台 handler，级别为 0→WARNING、1→INFO、≥2→DEBUG；重复调用保持幂等，保留外部 handler，清除 `NullHandler`，不触碰 root logger。
- `emit_result(text)`：把结果行写入 stdout，每行加 `[annc] ` 前缀，供 CLI 成功 NOTICE 使用。
- 格式固定为 `[annc] <level>: <module>: <message>`，不带时间戳、进程号与颜色，便于测试与日志比对。

### 3.3 默认配置与序列化

- `default_init_collections()`：读取 `infrastructure.json` 的 `init_collections`，校验为非空字符串列表，排序去重后缓存返回。
- `stable_json_bytes(payload)`：`json.dumps(indent=2, sort_keys=True)` 加尾换行，用于所有审计 JSON 的确定性序列化。

### 3.4 图元数据过滤

- `filter_collections(meta, present, *, check_placeholder_ports=False)`：原地过滤传入 MetaGraph 副本的 collection，返回排序后的已删除 collection 名称元组；调用方负责提供独立副本。
- 默认只检查节点是否保留，供 communication 复用现有行为。显式启用 `check_placeholder_ports=True` 时，node_list 与控制流上下文中指向 `Placeholder`、`PlaceholderWithDefault` 非零端口的引用视为缺失；原始节点仍可引用非零端口。
- `VALUE_COLLECTIONS` 中的变量、资源与初始化 collection 保持原样；一般 bytes 条目沿用节点名检查，opaque 值与无法解析的控制流上下文保留，数值与 any 列表保持原样。
- `tensor_node()`、`tensor_port()` 与 `reference_present()` 处理张量引用；`control_flow_refs()` 递归提取控制流上下文、嵌套上下文与映射中的引用，忽略 `context_name` 和 `branch`。重复的字符串字段（如 `WhileContextDef` 的 `loop_enter_names`、`loop_exit_names`）逐项计入，所以出口或入口节点已被剪枝的循环，其上下文会随 collection 一起删除，导出的模型里不会留下指向不存在节点的引用。

## 4. 不变量与跨模块约束

- 日志归属：`src/annc_partition` 内只使用 `getLogger(__name__)`；输出 handler、级别映射与格式集中在 `common/log.py`。
- stdout 只承载结果：日志与诊断写 stderr，`print` 仅出现在 `emit_result()`。
- 错误类型按阶段划分；新增阶段时在 `errors.py` 定义专属类型，由 `main.py` 映射退出码。
- `stable_json_bytes` 的键排序与缩进是产物哈希的一部分；修改序列化会改变 manifest、计划与报告哈希。
- 默认初始化 collection 同时服务于剪枝与共享基础设施闭包；覆盖入口是 PartitionSpec 的 `infrastructure.init_collections`。

## 5. 修改与扩展指引

- 新增错误类型：继承 `PlannerError`，在 `main.py` 捕获并映射，补测试断言消息与报告字段。
- 调整日志格式：同步 `tests/test_log.py` 与 [tests/AGENTS.md](../../tests/AGENTS.md) 的输出契约。
- 调整默认 collection：更新 `infrastructure.json`，核对剪枝结果与共享基础设施闭包，并同步 [spec.md](spec.md) 的 `infrastructure` 说明。
- 新增共享工具：优先放入现有文件；出现第二个消费者时再抽取，避免建立单用途抽象。

## 6. 测试与验证

| 测试文件 | 覆盖内容 |
|---|---|
| `tests/test_log.py` | 级别映射、格式、`configure()` 幂等、`emit_result()` 通道。 |
| `tests/test_spec.py` | 默认 collection、稳定序列化、错误摘要。 |
| `tests/test_graph_metadata.py` | 默认与严格端口策略、collection 保留与删除、嵌套控制流、opaque 值与解析失败、重复的循环入口与出口引用。 |
| `tests/test_cli.py` | 错误到退出码的映射、stdout/stderr 分流。 |

```bash
python -m unittest tests.test_log tests.test_spec tests.test_cli -v
python -m unittest tests.test_graph_metadata tests.test_communication tests.test_communication_contracts -v
```

## 7. 关联项

- 日志与退出码契约：[cli.md](cli.md)。
- 配置覆盖入口：[spec.md](spec.md)。
- 全局开发约束：[AGENTS.md](../../AGENTS.md)。
