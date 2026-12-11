---
title: PartitionSpec v6 契约
type: module
status: active
owner: "@li-yancheng"
created: 2026-12-10
updated: 2026-12-11
tags: [module, spec, configuration]
related:
  - spec.md
  - hardware.md
  - README.md
---

# PartitionSpec v6 契约

## 1. 职责与边界

`annc_partition.spec.v6` 定义设备分组和物理机器归属。v6 可通过独立的设备归属解析与校验函数在库中使用；现有运行入口仍使用 `annc_partition.spec` 中的 v5 契约。两个入口隔离，不提供版本转换或回退。

## 2. 公共接口

```python
from annc_partition.hardware import Hardware
from annc_partition.spec.v6 import (
    PartitionSpec,
    TargetSpec,
    DeviceGroupSpec,
    PartitionUnitSpec,
    load_partition_spec,
)
```

v6 PartitionSpec 固定使用 `schema_version: 6`。每个 target 包含 `id`、`machine_id` 与非空 `devices` 数组；每个 device group 包含 `device_id` 与归属该设备的 `units`。同一物理机器只能对应一个 target，设备分组不允许重复设备 id。payload 只接受当前 schema 定义的字段。

配置与 Hardware 的字段细节分别见 [Hardware v1](hardware.md)。

## 3. 加载与测试

使用 `load_partition_spec()` 或 `spec_from_payload()` 严格加载 v6 payload。模型类型、加载器和序列化哈希都从 `annc_partition.spec.v6` 显式导入，不影响现有 v5 的公共导出。

```bash
python -m unittest tests.test_spec_v6 tests.test_hardware tests.test_device_placement -v
```

## 4. 设备归属解析与独立校验

`partition.placement.resolve_device_placement(view, spec, hardware, infrastructure)` 接受原图 `GraphView`、v6 spec、公共 Hardware 和已识别的共享基础设施节点，返回 `(sides, target_machines, node_devices, notes)`。它展开 node/scope 单元和控制流原子区域，核对机器/设备归属、入口机器、计算节点的完整覆盖与互斥，排除共享基础设施；不生成通信边界或部署产物。

`validate.placement.check_device_placement(spec, view, infrastructure, hardware, entry)` 独立重算归属，通过 `entry(severity, code, subject, message)` 收集诊断，并返回 target→machine、node→target、node→device 和设备位置映射。它不调用上述解析函数；模型身份与完整图合法性仍由完整运行管线处理。

## 5. 接入状态

CLI、分区器、Scope、Sketch、viewer 和现有样例仍按 v5 运行；Scope 已使用公共 rich Hardware。v6 归属函数仅由显式库调用使用，不接入 v5 运行流程。后续整体迁移时，唯一分区解析器与独立校验器会复用这些函数，并删除 v5 契约及隔离的 `spec.v6` 包。
