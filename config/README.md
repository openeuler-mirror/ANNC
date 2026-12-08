# 配置索引

本目录保存 PartitionSpec v5 示例、模拟硬件与规划输入契约示例：

- `partition/dlrm-mlp-gpu.json`：两目标 PartitionSpec。
- `partition/dlrm-three-target.json`：三目标扩展。
- `hardware/hardware-spec.json`：CPU、XPU 与通信资源示例，同时作为自动 scope 的拓扑输入。
- `customop/customop-spec.json`：自定义算子契约模板，一个算子一份。切分管线读取其中的 `io`（`output_dtypes` 或 `output_types_attr` 给出输出 dtype，是算子跨目标边界的证据）；放置设备、计算/内存/带宽依赖、成本与执行能力各块尚无消费者。

- PartitionSpec 字段定义：见 [spec 模块](../docs/modules/spec.md)。
- 硬件拓扑投影：见 [scope 模块](../docs/modules/partition/scope.md)。
- 部署配置：见 [runtime 模块](../docs/modules/communication/runtime.md)。
- 版本迁移（v2→v5）与常见错误：见 [排障指南](../docs/guides/troubleshooting.md)。
