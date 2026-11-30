# tools — 本地辅助工具

## `partition-viewer.html`

固定、离线的计算图查看器。同一个文件可以连续加载不同切分输出目录，也可以直接加载原始图 JSON；不内嵌任何模型数据，数据只在浏览器本地解析。

### 查看切分结果

1. 用当前版本生成一次切分输出，确保目录里包含：
   - `partition-graph.json`
   - `partition-spec.json`
   - `validation-report.json`
   - `output-manifest.json`
2. 用浏览器打开 `tools/partition-viewer.html`。
3. 点击“选择切分目录”，选择上面的输出目录（也可以选择它的父目录，查看器会寻找同一目录下四件齐全的候选）。

查看器只读取这四份 JSON，不读取 SavedModel、`variables/` 或 `assets/`；数据只在浏览器本地解析和校验，不上传，也不需要启动服务。

切分目录按 schema v5 产物解析：接受 `partition-spec.json` 的 `schema_version: 5`，同时兼容 v1–v4 历史产物；`partition-graph.json` 的节点 `side` 取目标 id 或 `shared`，`host` 字段决定置首区域。legacy 远程单元与 `remote_boundaries` 已不再生成或展示。

### 直接查看 SavedModel 目录或 .pb 文件

用浏览器打开 `tools/partition-viewer.html`：

- 点击“选择 SavedModel 目录”，选择包含 `saved_model.pb` 的目录；目录中没有 `saved_model.pb` 但只有一个 `.pb` 时（例如 `reconstructed_model.pb`），也会直接使用该文件。
- 或者点击“选择 .pb 文件”，直接选择单个 SavedModel protobuf。

查看器会在浏览器内直接解析 protobuf：

- 只读取 `.pb` 的字节，不加载、不初始化、不执行模型。
- `variables/`、`assets/`、`assets.extra/` 只列出文件路径和大小，不读取文件内容，因此大变量文件不会进入内存；选择单个 `.pb` 时不会带上同目录的变量清单。
- 如果目录里有多个同层级的 `.pb`，会要求直接选择其中一个 `.pb` 文件，或选择更具体的模型目录。
- 多 MetaGraph 时默认显示第一个，状态栏会标注 `MetaGraph 1/N`；需要精确按 tags 选择时使用下面的导出脚本。
- 浏览器无法查询 TensorFlow 算子注册表，custom op 的 category 按静态列表近似为标准类型；需要与 Python 完全一致的分类时使用导出脚本。

### 通过独立 JSON 查看原始图

先用 `export_graph.py` 导出未切分的顶层拓扑。它只解析 SavedModel protobuf，不加载、不初始化、不执行图：

```bash
python tools/export_graph.py /path/to/saved_model.pb -o /tmp/model-graph.json
```

多 MetaGraph 文件用逗号分隔 tags 选择：

```bash
python tools/export_graph.py /path/to/saved_model.pb -o /tmp/model-graph.json --tags serve
```

然后用浏览器打开 `tools/partition-viewer.html`，点击“选择原始图 JSON”，选择导出的文件。

原始图 JSON 包含 `kind: "source"`、`graph_sha256`、`tags`、`source` 元数据和完整 `nodes`/`edges`；节点没有目标归属。原始图模式只显示一个“原始计算图”区域，按连通组件与 scope 折叠，不显示归属过滤、切分边、PartitionSpec 或切分校验诊断。

如果浏览器在 `file://` 下禁用 `crypto.subtle`，查看切分目录时会明确报错而不是跳过 SHA256 校验。此时可以在仓库根目录启动一个本地静态服务：

```bash
python -m http.server 8000
```

然后访问 `http://localhost:8000/tools/partition-viewer.html`。原始图 JSON 不做 SHA256 校验；直接选择 SavedModel 目录时，如果 `crypto.subtle` 不可用，`graph_sha256` 显示为 `null`，但图仍可正常解析和展示。

### 切分模式能看到什么

- 顶层按各目标与共享基础设施划分区域；host 置首，其余目标按 id 排序，共享基础设施置底。
- 区域内按同侧连通分量画虚线框，再按 scope 前缀树折叠；小模型直接展开全部算子。
- 节点数超过 1000 的大图默认只展开区域，组件保持折叠；点击组件卡后再逐层展开 scope，避免首屏出现过多卡片和节点。
- scope 面板和折叠卡标题显示 `L<深度> · <name scope 路径>`；路径过长时保留根段和末级段，完整路径在 tooltip 与节点检查器中。
- 大模型点击区域卡、组件卡、scope 卡或常量组卡可逐层展开/折叠。
- `Const`/`ConstV2` 聚合为“常量组”卡，Top op 统计不包含常量。
- 折叠后的跨组连线会聚合到最近可见单元，并显示 `×N` 计数；CPU↔GPU 边为橙色。
- 工具栏支持默认视图、全部展开、全部折叠、适应整图、缩放、搜索和归属过滤（各目标、共享基础设施）；搜索命中被折叠时会自动展开祖先，命中过多时只标注折叠卡。

### 布局方向

- 默认“瀑布”：按拓扑 rank 自上而下排列，依赖流方向从屏幕上方指向下方；同一 rank 的节点横向居中对齐，分叉同层展开，超过 2400px 自动换行。
- 同层节点顺序使用相邻层的重心对齐，尽量让连线少交叉。
- “紧凑”：保留原来的面积平衡平铺布局，适合超宽屏或横向比较。
- 切换布局只改变坐标，不改变节点、边、折叠状态、搜索过滤或当前选中的节点。

### 画布空间

- 右侧节点检查器可点击“收起”缩成 44px 竖栏，再点竖栏恢复；拖动检查器左边缘可在 220–560px 之间调宽，双击分隔条恢复默认宽度。
- 底部元数据面板可点击“收起元数据”折叠为单行，只保留节点/边/切分边摘要；再次点击展开。
- 收起侧栏或底部面板后，画布尺寸变化会保留当前缩放和平移，不会重新适配。
- 选择原始图时，底部标题显示“原始图元数据”；选择切分目录时显示“切分元数据”。

### 原始图模式能看到什么

- 只有一个“原始计算图”区域；内部按无向连通组件分组，再按 scope 前缀树折叠。
- 节点数超过 1000 的图默认只显示组件卡；展开组件后按 scope 层级继续下钻。
- scope 标题同样显示深度与完整路径，便于区分同名 scope。
- 节点为中立配色，不推断目标归属；边保留完整数据/控制依赖。
- 搜索、折叠、全部展开/折叠、缩放、平移和节点详情与切分模式一致。
- 底部显示原始图元数据（文件路径、graph SHA256、tags、节点/边计数），而不是 PartitionSpec 与校验诊断。

### 边界

- 查看器展示的是静态切分证据或原始拓扑，不代表通信、数值验证或部署已完成。
- 旧版输出没有 `partition-graph.json`，需要用当前版本重新生成后才能显示完整拓扑。
- 原始图模式不展开 FunctionDef 函数体，函数保持 opaque。
- 本版不开放算子归属编辑，也不会把前端调整写回模型或重新校验。
