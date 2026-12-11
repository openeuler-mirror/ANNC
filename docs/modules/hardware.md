---
title: Hardware 模块
type: module
status: active
owner: "@li-yancheng"
created: 2026-12-05
updated: 2026-12-11
tags: [module, hardware, configuration]
related:
  - README.md
  - spec.md
  - partition/README.md
  - partition/scope.md
---

# Hardware v1 契约

## 1. 职责与边界

`annc_partition.hardware.Hardware` 是配套 PartitionSpec v6 的 rich 硬件事实类型。Scope 已直接读取这个公共类型的设备、入口和有向直连事实，当前仍输出 v5 PartitionSpec。输入使用 `config/hardware/hardware-spec.json` 的 rich v1：`schema_version: 1`、`cpu`、`xpu`、`communication`，可选 `host_device_id`。加载只读取显式事实，不探测部署设备，也不表示资源已经激活。

调用方可以建立设备索引和路由图，但不能重新定义设备类型、资源来源或 unknown 语义。

## 2. 文件与接口

| 入口 | 职责 |
|---|---|
| `Hardware.from_payload(payload)` | 校验 rich v1 并构造不可变公共对象。 |
| `Hardware.load(path)` | 从 JSON 文件读取同一格式。 |
| `Hardware.to_json_dict()` | 返回完整原事实的独立副本。 |
| `devices`、`machines`、`host`、`host_machine_id` | 由原设备、物理归属和入口事实提供只读查询。 |
| `connected(a,b)`、`route(a,b)` | 查询显式链路和方向路由。 |

调用方从 `annc_partition.hardware` 导入 `Hardware`。

`to_json_dict()` 保留原 schema、设备类型、资源数值、单位、`value_source`、`mode`、`on_unknown`、成本与能力标签；单位换算结果不写回配置，缺省入口的推导也不添加到原 payload。

`cpu`、`xpu`、`communication` 块的 `value_source` 均可省略或为 `null`；声明非空值时仅接受字符串 `measured` 或 `estimated`。

## 3. 设备、机器和链路

`cpu.devices` 声明 CPU；`xpu.devices[].kind` 保留 `gpu`、`npu`、`tpu` 的真实区分。设备 ID 全局唯一。设备通过 `physical_node_id` 归属机器；若声明 `communication.physical_nodes`，每个设备必须指向目录中的机器。没有目录时，只按已明确给出的归属分组；缺失归属保持未知，不按名称或数组顺序猜测。

缺省入口字段仅在恰好一个 CPU 时可确定入口；多 CPU 必须显式声明 `host_device_id`。入口必须是已声明 CPU，`host_machine_id` 来自该设备的物理归属。

`communication.links[].endpoint_device_ids` 按顺序给出两个不同的已知设备。`directed: true` 只允许第一个端点到第二个端点；缺省或 `false` 表示双向。链路 ID 与路径不可重复。`route(a,b)` 沿显式方向确定性 BFS，同设备返回自身路径，未知或不可达返回 `None`。

原 [`hardware-spec.json`](../../config/hardware/hardware-spec.json) 保持 rich v1 原始事实：`cpu0`、`npu0` 属于 `node0`，`npu1` 属于 `node1`。CPU/GPU 双机回归使用同格式的 [`cpu-entry-two-machine.json`](../../config/hardware/cpu-entry-two-machine.json)。

## 4. 内存事实与保守性

Hardware 原样保留 `memory.available`、`memory.capacity` 的 `value/unit/mode/on_unknown`，加载时校验已声明事实的数值、单位与策略。hard unknown 且 `on_unknown=reject` 时拒绝；objective、缺失和 unknown 不构成已知容量。原单位与 `value_source` 保持不变，不添加运行时内存可用性结论。

## 5. 支持域与错误

未知设备/机器、重复 ID、非 CPU 入口、悬空链路、非法方向及无效内存事实产生 `PartitionSpecError`。测试夹具直接使用公共 rich v1 Hardware。

Hardware 可解析不等于算法或 kernel 支持。CPU、GPU、NPU 等真实类型不互相替换，具体支持域由消费方检查。手工物理校验、本地绑定和实际 kernel 支持是独立门禁。

## 6. 修改与测试

新增资源消费规则须明确单位、优先级、unknown policy，并保留原始事实；不能引入平行 Hardware 或参数证据模型。扩展设备种类时分别补规划、独立校验、本地绑定和运行证据。

`tests/test_hardware.py` 验证原格式、类型与物理归属保真、方向路由，以及原始内存事实校验。

## 7. 关联项

- [PartitionSpec v6](spec-v6.md)
- [Scope 算法及支持范围](partition/scope.md)
