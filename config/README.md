# 配置索引

本目录保存 PartitionSpec v5 示例、rich Hardware v1 与规划输入契约示例：

- `partition/dlrm-mlp-gpu.json`：两目标 PartitionSpec。
- `partition/dlrm-three-target.json`：三目标扩展。
- `hardware/hardware-spec.json`：CPU、NPU 与通信资源事实示例；当前 Scope 不支持 NPU。
- `hardware/cpu-entry-two-machine.json`：供自动 Scope 回归使用的 CPU/GPU rich Hardware v1 输入，声明入口与有向链路。
- `customop/customop-spec.json`：自定义算子契约模板，一个算子一份。切分管线读取其中的 `io`（`output_dtypes` 或 `output_types_attr` 给出输出 dtype，是算子跨目标边界的证据）；放置设备、计算/内存/带宽依赖、成本与执行能力各块尚无消费者。

- PartitionSpec 字段定义：见 [spec 模块](../docs/modules/spec.md)。
- 硬件事实：见 [Hardware 模块](../docs/modules/hardware.md)；Scope 支持范围见 [scope 模块](../docs/modules/partition/scope.md)。
- 部署配置：见 [runtime 模块](../docs/modules/communication/runtime.md)。
- 版本迁移（v2→v5）与常见错误：见 [排障指南](../docs/guides/troubleshooting.md)。
