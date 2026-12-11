---
title: 图查看器指南
type: guide
status: active
owner: "@li-yancheng"
created: 2026-11-30
updated: 2026-11-30
tags: [guide, viewer, visualization]
related:
  - ../README.md
  - getting-started.md
  - ../modules/output.md
---

# 图查看器指南

`tools/partition-viewer.html` 是固定、离线的计算图查看器。同一文件可以连续加载不同切分输出目录，也可以直接加载原始图 JSON 或 SavedModel；文件本身不内嵌模型数据，数据只在浏览器本地解析。

## 1. 查看切分结果

1. 用当前版本生成一次切分输出，确保目录包含：
   - `partition-graph.json`
   - `partition-spec.json`
   - `validation-report.json`
   - `output-manifest.json`
2. 用浏览器打开 `tools/partition-viewer.html`。
3. 点击“选择切分目录”，选择上述输出目录；也可以选择其父目录，查看器会寻找四件齐全的候选。

查看器只读取这四份 JSON，不读取 SavedModel、`variables/` 或 `assets/`；数据只在浏览器本地解析与校验，不上传，也不需要启动服务。

切分目录按当前 schema 解析：`partition-spec.json` 必须使用 `schema_version: 6`；查看器不加载旧版 PartitionSpec。`partition-graph.json` 的节点 `side` 取目标 id 或 `shared`，`host` 字段决定置首区域。

## 2. 直接查看 SavedModel 或 .pb 文件

- 点击“选择 SavedModel 目录”，选择包含 `saved_model.pb` 的目录；目录中只有一个 `.pb` 且名称不同时，该文件被直接使用。
- 或者点击“选择 .pb 文件”，选择单个 SavedModel protobuf。

浏览器内解析规则：

- 只读取 `.pb` 字节，不加载、不初始化、不执行模型。
- `variables/`、`assets/`、`assets.extra/` 只列出路径与大小，不读取内容，大变量文件不进入内存；选择单个 `.pb` 时不带同目录变量清单。
- 目录存在多个同层级 `.pb` 时，要求直接选择具体文件或更具体的模型目录。
- 多 MetaGraph 默认显示第一个，状态栏标注 `MetaGraph 1/N`；按 tags 精确选择时使用导出脚本。
- 浏览器无法查询 TensorFlow 算子注册表，custom op 按静态列表近似分类；需要与 Python 完全一致时使用导出脚本。

## 3. 查看原始图 JSON

`tools/export_graph.py` 导出未切分的顶层拓扑，只解析 SavedModel protobuf：

```bash
python tools/export_graph.py /path/to/saved_model.pb -o /tmp/model-graph.json
python tools/export_graph.py /path/to/saved_model.pb -o /tmp/model-graph.json --tags serve
```

然后打开 `tools/partition-viewer.html`，点击“选择原始图 JSON”。

原始图 JSON 包含 `kind: "source"`、`graph_sha256`、`tags`、`source` 元数据与完整 `nodes`/`edges`；节点不带目标归属。原始图模式只显示一个“原始计算图”区域，按连通组件与 scope 折叠，不显示归属过滤、切分边、PartitionSpec 或切分校验诊断。

## 4. 浏览器限制

`file://` 下禁用 `crypto.subtle` 时，查看切分目录会明确报错，而不跳过 SHA256 校验。此时在仓库根目录启动本地静态服务：

```bash
python -m http.server 8000
```

访问 `http://localhost:8000/tools/partition-viewer.html`。原始图 JSON 不做 SHA256 校验；直接选择 SavedModel 目录时，若 `crypto.subtle` 不可用，`graph_sha256` 显示为 `null`，图仍可解析与展示。

## 5. 切分模式

- 顶层按各目标与共享基础设施划分区域；host 置首，其余目标按 id 排序，共享基础设施置底。
- 区域内按同侧连通分量画虚线框，再按 scope 前缀树折叠；小模型直接展开全部算子。
- 节点数超过 1000 的大图默认只展开区域，组件保持折叠；点击组件卡后逐层展开 scope。
- scope 面板与折叠卡标题显示 `L<深度> · <name scope 路径>`；路径过长时保留根段与末级段，完整路径在 tooltip 与节点检查器中。
- 大模型点击区域卡、组件卡、scope 卡或常量组卡可逐层展开/折叠。
- `Const`/`ConstV2` 聚合为“常量组”卡，Top op 统计排除常量。
- 折叠后的跨组连线聚合到最近可见单元，并显示 `×N` 计数；CPU↔GPU 边为橙色。
- 工具栏支持默认视图、全部展开、全部折叠、适应整图、缩放、搜索与归属过滤；搜索命中被折叠时自动展开祖先，命中过多时只标注折叠卡。

## 6. 布局与画布

布局：

- 默认“瀑布”：按拓扑 rank 自上而下排列，依赖流从屏幕上方指向下方；同一 rank 横向居中，分叉同层展开，超过 2400px 自动换行。
- 同层节点顺序使用相邻层重心对齐，减少连线交叉。
- “紧凑”：面积平衡平铺布局，适合超宽屏或横向比较。
- 切换布局只改变坐标，节点、边、折叠状态、搜索过滤与选中节点保持。

画布：

- 右侧节点检查器可收起为 44px 竖栏，再点恢复；拖动左边缘在 220–560px 之间调宽，双击分隔条恢复默认宽度。
- 底部元数据面板可折叠为单行，保留节点/边/切分边摘要；再次点击展开。
- 收起侧栏或底部面板后，画布尺寸变化保留当前缩放与平移。
- 原始图模式底部显示“原始图元数据”，切分模式显示“切分元数据”。

## 7. 原始图模式

- 只有一个“原始计算图”区域；内部按无向连通组件分组，再按 scope 前缀树折叠。
- 节点数超过 1000 的图默认只显示组件卡；展开组件后按 scope 层级下钻。
- scope 标题显示深度与完整路径，便于区分同名 scope。
- 节点为中立配色，不推断目标归属；边保留完整数据与控制依赖。
- 搜索、折叠、全部展开/折叠、缩放、平移与节点详情与切分模式一致。
- 底部显示文件路径、graph SHA256、tags、节点/边计数，不显示 PartitionSpec 与校验诊断。

## 8. 边界

- 查看器展示静态切分证据或原始拓扑，通信、数值验证与部署状态以执行报告为准。
- 旧版输出缺少 `partition-graph.json`，需要用当前版本重新生成后才能显示完整拓扑。
- 原始图模式不展开 FunctionDef 函数体，函数保持 opaque。
- 本版不开放算子归属编辑，前端调整不会写回模型或触发重新校验。

## 9. 关联项

- 产物结构：[output 模块](../modules/output.md)。
- 快速上手：[getting-started](getting-started.md)。
- 大图与 JSON 契约测试：`tests/test_viewer.py`、`tests/test_viewer_html.py`。
