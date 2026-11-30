---
title: 多目标 PartitionSpec v4 设计
status: implemented
created: 2026-11-19
tags: [annc, partition, spec, multi-target]
related:
  - ../../architecture.md
  - 2026-11-21-communication-module-design.md
  - ../../../AGENTS.md
---

# 多目标 PartitionSpec v4 设计

## 1. 目标

PartitionSpec v4 用统一 `targets` 数组声明一个或多个部署目标及其图单元，替代固定 CPU/GPU 字段。配置只描述模型身份与归属，不描述远程调用桩、外置 callee、公开接口映射或部署地址。

当前 CLI 只对两目标生成 caller/callee 通信模型。三目标及更多目标继续由配置、解析和独立校验支持，作为后续多 callee 扩展基础，不再生成 Placeholder-only 静态模型。

## 2. 配置结构

```json
{
  "schema_version": 4,
  "model": {
    "graph_sha256": "<saved_model.pb sha256>",
    "tags": ["serve"]
  },
  "partition": {
    "targets": [
      {"id": "cpu", "units": [{"kind": "scope", "id": "input_layer"}]},
      {"id": "gpu", "units": [{"kind": "scope", "id": "mlp_top_layer"}]},
      {"id": "npu", "units": [{"kind": "node", "id": "logits"}]}
    ],
    "host": "cpu",
    "unassigned": "cpu"
  },
  "infrastructure": {
    "init_collections": ["saved_model_main_op"]
  },
  "origin": {
    "kind": "manual",
    "id": "example"
  }
}
```

顶层只接受 `schema_version`、`model`、`partition`、`infrastructure` 和 `origin`。`partition` 只接受 `targets`、`host` 和 `unassigned`。旧 `partition.remote` 按未知字段拒绝。

## 3. 字段语义

### 3.1 `model`

- `graph_sha256` 绑定输入文件字节，防止配置误用于其他模型。
- `tags` 精确选择 MetaGraph；多 MetaGraph 时必须提供。
- 公开接口不在此声明：运行时规划阶段自动选择 `serving_default` 或唯一 SignatureDef。

### 3.2 `targets`

每个目标包含：

- `id`：匹配 `^[a-z][a-z0-9_-]{0,31}$`，不得重复，也不得使用 `shared`、`remote` 或 `model` 等保留标签。
- `units`：`node` 或 `scope` 单元数组，可为空；重复单元规范化去重。

同一目标可聚合多个不连通子图，目标 id 同时用于内部归属和产物目录名。

### 3.3 `host`

`host` 必须是已声明目标，缺省为 `cpu`。两目标通信中，host 是 caller，另一个目标是 callee。host 必须包含至少一个计算节点。

### 3.4 `unassigned`

未被任何单元覆盖的计算节点可填充到指定目标，或使用 `reject` 终止。缺省为 `reject`。共享基础设施不属于未分配计算节点。

## 4. 归属消解

单元展开遵循确定性特异性：

1. `node` 优先于 `scope`；
2. 深 scope 优先于浅 scope；
3. 同特异性被多个目标声明时直接报错；
4. 控制流区域和 colocation 组保持原子性；
5. 变量、初始化与 save/restore 闭包作为共享基础设施剥离；
6. 所有计算节点必须完整、互斥地归属，目标不得为空。

候选只表达归属、边界和静态指标，合法性由独立校验器重新计算。

## 5. 与通信管线的关系

```text
PartitionSpec v4
  → resolver：N 目标候选
  → validator：N 目标结构与区域 DAG
  → communication：当前只接受两目标
  → output：caller/callee 与审计文件
```

三目标可通过 spec 解析和独立校验，但进入通信计划时明确报“仅支持两个目标”，且不创建输出目录。这样保留后续扩展所需的数据结构，同时避免把静态模型误当成可部署三目标产物。

后续多 callee 需要扩展：

- 多 callee 部署配置与调用级 endpoint；
- 跨区域和嵌套调用执行顺序；
- 多目标模型签名与身份绑定；
- 逐调用和端到端数值验收；
- 故障恢复与并发语义。

## 6. 序列化与迁移

规范化 JSON 按键排序、固定缩进并保留尾换行，目标与单元按稳定规则排序。`partition-spec.json` 可直接作为下一次配置输入，规范字节哈希写入通信计划和 manifest。

schema v3 升级到 v4 只需把 `schema_version` 改为 `4`，`model`、`partition`、`infrastructure` 和 `origin` 保持不变。

schema v1/v2 不自动迁移，加载时给出提示：

- 固定 `partition.cpu` / `partition.gpu` 改为 `targets`；
- 补充 `partition.host`；
- `unassigned` 使用目标 id 或 `reject`；
- 删除 `partition.remote`，legacy 远程场景不再支持。

## 7. 测试边界

测试覆盖：

- 两目标与三目标声明、排序和稳定序列化；
- node/scope 特异性、冲突、未分配填充和空目标；
- 控制流、colocation、共享基础设施和区域 DAG；
- 三目标候选解析与独立校验；
- 三目标在 CLI 通信阶段拒绝且无输出目录；
- `partition.remote` 旧配置拒绝；
- 两目标默认通信产物及确定性。

测试不得把三目标 spec 可解析解释为三目标通信或可部署已经实现。
