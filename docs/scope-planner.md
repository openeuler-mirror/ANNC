# 自动 scope 规划

入口为 --heuristic scope --hardware PATH。输入只有原始 SavedModel 和模拟硬件，不要求节点、scope 名单或目标归属。--op-affinity PATH 可替换包内小策略。旧的 ScopeHeuristic("explicit/scope") 库模式保留。

## 四模块

1. **硬件与策略。** devices 只有唯一 id 与 cpu/gpu 类型；links 是无向直连，host 指 CPU。无真实探测、容量、时延、带宽或 kernel 支持推断。省略硬件时构造明确的模拟 CPU-only，报告 cannot_split 且不导出。默认 op 仅 GatherV2/ResourceGather/LookupTableFindV2 与 MatMul/BatchMatMulV2/Conv2D，两组不可重复。
2. **scope 分析。** 先按原始命名树选完整 scope，再统计每个 scope 内全部节点的代表 op：仅 CPU 命中则 CPU，仅 GPU 命中则 GPU，两者都有或都没有则 unresolved。中性 Const/Reshape 等留在所属 scope，不逐节点跨 scope 寻找锚点。仅纯包装层可穿透：无直接计算节点、只有一个结构子 scope，且穿透前后命中证据完全相同。节点名等于 scope 名时按标准 selector 将该节点及后代一起纳入完整 scope。共享基础设施可提供所属 scope 的 op 证据，但不变成计算成员，纯共享分支不独立作为亲和锚点。只有已选 unresolved 单元在 scope 商图上补全：查最近原始单向明确生产者；最近生产者类型冲突时，允许类型一致的最近消费者消歧；有向证据仍冲突时按生产者优先及稳定 id 取舍，两侧都无锚点时再沿无向数据邻接回退。控制边不参与，补全结果不成为新锚点，仍无依据时失败。根部无 scope 的节点独立保留；每个计算节点恰好覆盖一次。
3. **放置与合并。** 既有 colocation/控制流区域、不可跨界源算子和控制边形成 same_partition；same_device 内部约束与之分开，host_required 同时绑定逻辑 host。按稳定拓扑顺序，硬约束优先、同类型设备 id 优先，组冲突取稳定首成员偏好。允许满足硬约束的跨类型回退，不证明 kernel 可执行。每条跨设备依赖必须直连，禁止多跳假设。随后只合并同具体设备、直接邻接且收缩无环的分区；每次更新图直至稳定。至少两部署单元，不为凑数造 GPU 分区。
4. **配置适配。** 公开 Placeholder/PlaceholderWithDefault 通过 host_required 固定到 caller，再按具体设备合并规划分区，形成两目标通信所需的 caller/callee；底层放置 API 的多目标表达保持不变。每个最终部署目标使用稳定 part_NNN，记录原始哈希及 tags、unassigned=reject。origin.planning 仅保留最终 target→设备 id/type 映射、模拟来源、`communication=annc_remote_call` 和静态能力状态，不改 schema v5；scope 树、命中、成员清单、约束和搜索/合并过程不写入下游配置。host 从主机设备的非空合法分区取稳定首项，无兼容项则失败。resolver 重算归属必须与规划一致，再由独立 validator 和通信 validator 判合法后原子导出。

## 使用

~~~bash
annc-partition model/saved_model.pb -g scope \
  --hardware config/hardware/simulated-cpu-gpu.json -o out/auto
annc-partition model/saved_model.pb -c out/auto/partition-spec.json -o out/replay
~~~

硬件和策略参数只能配合自动入口。当前自动入口不提供 `model.interface` 声明方式，零签名模型仍需先用手工 v5 配置声明显式接口；`-g scope` 生成的 spec 不包含接口字段。生成 spec 只承载最终结论和必要状态，不导出分析明细，也不另建分析报告；自动规划与配置重放都执行解析、独立切分校验、通信计划、caller/callee 重写、通信复核和导出。失败使用现有 PartitionSpecError、日志与报告，不引入独立 DFX 体系；不成功时不产生部分导出目录。

## 简化及演进

- 模拟硬件只证明假设直连；真实环境稳定后再增加发现适配。
- 六 op、无 shape/角色/模式识别；已选完整 scope 不拆，内部中性节点随 scope。实际误判后才补必要类型/最小特征，命名边界仍限制可选粒度。
- 固定锚点拓扑补全与稳定贪心不保证性能最优或全局可解。出现有证据的可行反例后再增最小重试，不加入容量/时延伪数据。
- 先放置后局部合并，无通信成本、负载均衡、迁移搜索、回溯或粒度重选。通信数据具备后再评估联合优化。
- 公共 schema 不作为完整物理部署协议。CPU-only 不切分，少于两部署单元失败；能力缺失保持 unknown，不把亲和性当支持限制。
- 验证静态配置、归属、边界、通信计划、caller/callee 图重写与导出；加载只证明 TensorFlow 能导入/恢复相应子模型。真实跨进程执行、设备轨迹和数值一致性必须另行验收，静态产物始终 deployable=false。

## 测试

- tests/test_scope_planner.py：配置、完整 scope 判型与拓扑补全、放置/合并约束、标准配置及独立校验；相同规则的变体用 subTest，共用已有 protobuf 夹具。
- tests/test_scope_cli.py：CLI 导出、跨 hash seed 重复、配置重放、参数失败及策略覆盖。真实 DLRM 为同文件内的可选加载用例，默认跳过，不维护独立验收脚本或报告格式。
- 中间对象只保留下阶段所需字段；失败沿用 PartitionSpecError 的定位消息，不保存完整分析树、命中清单、放置映射副本或过程轨迹。

~~~bash
PYTHONPATH=src python -m unittest tests.test_scope_planner tests.test_scope_cli -v
ANNC_PARTITION_TEST_DLRM=model/saved_model.pb PYTHONPATH=src \
  python -m unittest tests.test_scope_cli.ScopeCliTests.test_dlrm_partition_and_load -v
~~~
