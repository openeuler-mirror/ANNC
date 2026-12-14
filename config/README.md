# 配置索引

本目录保存当前硬件事实、自动规划输入与自定义算子契约示例：

- `hardware/hardware-spec.json`：rich Hardware v1 的 CPU、XPU 与通信资源示例。
- `hardware/cpu-entry-two-machine.json`：CPU/GPU 两机器 rich Hardware 示例，保留 CPU-A↔GPU-B 直达链路，可用于手动 PartitionSpec 重放；自动 Scope 规划请使用文档中的 CPU-A↔CPU-B↔GPU-B 树拓扑。
- `customop/customop-spec.json`：自定义算子契约模板，一个算子一份。切分管线读取其中的 `io`（`output_dtypes` 或 `output_types_attr` 给出输出 dtype，是算子跨目标边界的证据）；放置设备、计算/内存/带宽依赖、成本与执行能力各块尚无消费者。

- PartitionSpec v6 字段定义：见 [spec 模块](../docs/modules/spec.md)。
- Hardware 与自动 scope：见 [Hardware 模块](../docs/modules/hardware.md) 和 [scope 模块](../docs/modules/partition/scope.md)。
- 部署配置：见 [runtime 模块](../docs/modules/communication/runtime.md)。
- 当前字段错误：见 [排障指南](../docs/guides/troubleshooting.md)。
