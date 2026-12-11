---
title: PartitionSpec v6 契约
type: module
status: active
owner: "@li-yancheng"
created: 2026-12-10
updated: 2026-12-10
tags: [module, spec, configuration]
related:
  - spec.md
  - hardware.md
  - README.md
---

# PartitionSpec v6 契约

## 1. 职责与边界

`annc_partition.spec.v6` 是尚未接入运行时的 v6 配置契约。它独立定义设备分组和物理机器归属；现有运行入口仍使用 `annc_partition.spec` 中的 v5 契约。这个模块不提供 v5 自动转换或回退。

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
python -m unittest tests.test_spec_v6 tests.test_hardware -v
```

## 4. 接入状态

此提交只新增数据契约和验证器。CLI、分区器、Scope、Sketch、viewer 和现有样例仍按当前 v5 运行；后续整体迁移完成前，不要将 v6 配置传给现有 CLI。
