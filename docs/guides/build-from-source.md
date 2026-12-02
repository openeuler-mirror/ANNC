# 从源码构建

适用场景：需要自行编译 ANNC（本地开发、调试、定制构建选项）。依赖安装见[安装 ANNC](../getting-started/installation.md)。

## 一键构建（推荐）

默认构建公共工具以及 TensorFlow、ONNX 两个前端，无需安装 TensorFlow 或 ONNX Runtime。

```shell
./build.sh --install-prefix "$HOME/ANNC"
```

构建插件时，按[TensorFlow 用户指南](../getting-started/quickstart-tf.md#1-构建-tensorflow-插件)或[ONNX Runtime 用户指南](../getting-started/quickstart-onnx-runtime.md#1-构建-annc-插件)准备依赖，再使用 `--enable-tf` 或 `--enable-ort`。两种插件都需要时使用 `--all`。所选插件安装到 `<install-prefix>/${CMAKE_INSTALL_LIBDIR}`（通常是 `lib` 或 `lib64`）。

LLVM/MLIR 使用外部工具链（CMake `find_package`，不锁定版本），不再下载或编译 LLVM；nlohmann/json 由 CMake 在 configure 时 `FetchContent` 获取到 `third_party/json/`。openEuler 24.03 用系统 `llvm-toolset-20`；openEuler 22.03 仓库只有 LLVM/MLIR 12.0.1，需自建 LLVM/MLIR 20 并通过 `ANNC_LLVM_BIN` 或 `-DLLVM_DIR`/`-DMLIR_DIR` 指定，见[安装 ANNC](../getting-started/installation.md#4-llvm--mlir-与-nlohmannjson)。

RELEASE 模式下 KDNN 自动从 release zip 下载并解压（默认构建不启用 KDNN 后端，需同时打开 adaptor）：

```shell
./build.sh --enable-kdnn-adaptor --kdnn-source RELEASE --kdnn-lib-variant sve-threadpool
```

`--kdnn-source` 只决定 KDNN 源码/预编译包的来源；未设置 `--enable-kdnn-adaptor`（即 CMake `ANNC_ENABLE_KDNN_ADAPTOR=OFF`，默认）时 KDNN 不会进入构建，得到的产物不含 KDNN 后端。

只调试 ANNC 代码、不重编 third_party（json）：

```shell
./build.sh --annc-debug
```

## 手动构建

手动构建不会经过 `build.sh` 的 proto 预生成步骤；在干净检出上先运行（关闭对应前端时可跳过相应脚本）：

```shell
bash tf_protos_minimal.sh -d "$PWD"
bash frontends/onnx/protos/onnx_protos_minimal.sh -d "$PWD"
```

LLVM/MLIR 的查找顺序为 `-DLLVM_DIR`/`-DMLIR_DIR` → 环境变量 `ANNC_LLVM_BIN` → `LLVM_ROOT`/`MLIR_ROOT` → `llvm-config-{22,21,20} --cmakedir`。标准 `llvm-toolset-20` 安装且 `llvm-config-20` 在 `PATH` 时无需导出；工具链在自定义前缀时：

```shell
export ANNC_LLVM_BIN=<LLVM 20 的 bin 目录>
# 或：export LLVM_DIR=<.../lib64/cmake/llvm>
#     export MLIR_DIR=<.../lib64/cmake/mlir>
```

自建的安装树同样适用。若直接使用 LLVM 构建树而不安装，MLIR 的配置位于 `<llvm-build>/tools/mlir/cmake/modules`，需显式传 `-DMLIR_DIR`（该布局不在 `ANNC_LLVM_BIN` 的前缀推断范围内）。

然后配置并构建。需要 TensorFlow 插件时指定 `-DANNC_ENABLE_TENSORFLOW_ADDON=ON`，CMake 会根据 TensorFlow SDK 的编译参数检测 ABI 和 C++ 标准。

```shell
mkdir -p build && cd build
cmake -G Ninja .. \
  -DCMAKE_INSTALL_PREFIX="$HOME/ANNC" \
  -DCMAKE_BUILD_TYPE=Release
ninja && ninja install
```

## `build.sh` 常用选项

- `--build-type [Debug|Release|RelWithDebInfo]`：构建类型（默认 Release）
- `--install-prefix <path>`：安装路径（默认 `./install`）
- `--gemm-package-dir <path>`：指定解压后的 GEMM-ASM 完整包根目录（默认 `third_party/annc-gemm-kernels`；对应 CMake 选项 `ANNC_GEMM_PACKAGE_DIR`）
- `--require-gemm-package`：CMake 配置时强制要求完整 GEMM-ASM 包可用；缺包或版本不兼容时配置失败（对应 `ANNC_REQUIRE_GEMM_PACKAGE=ON`）
- `--enable-python` / `--disable-python`：构建 / 不构建 ANNC Python 绑定（默认关闭；开启时自动安装 pybind11 / nanobind）
- `--clean`：清理构建目录后重新构建
- `--no-install-deps`：跳过 pybind11 / nanobind 自动安装（仅 `--enable-python` 相关）
- `--annc-debug`：只以调试模式编译 ANNC 代码（`-g3 -O0 -UNDEBUG`），third_party 保持原构建类型、不重编
- 框架选择（互斥）：`--enable-tf` 只构建 TF 前端/addon；`--enable-ort`（兼容别名 `--enable-ort-ep`）只构建 ORT 加速栈——ONNX 前端与 ORT EP 视为一个整体，总是同时构建；`--all` 构建 TF 前端、当前 TF 环境对应的插件（1.15 或 2.20）、ONNX 前端和 ORT EP。不传时构建两个前端，两个框架插件均关闭
- `--enable-onnx-stablehlo`：准备 ONNX-MLIR 并构建 ONNX 的 StableHLO 前端（默认关闭，需启用 ONNX）
- `--dry-run`：打印解析后的框架开关并退出，不 configure/build
- `--disable-tensorflow`：关闭 TensorFlow 前端（`annc-tf2atir`、`annc-converter`、`annc-tf-pipeline`）及其 addon（legacy/custom 模式；与 `--enable-tf`/`--all` 冲突）
- `--disable-tensorflow-addon`：只关闭 TF addon（`annc_optimizer`、`annc_fused_op`），TF 前端工具仍构建（legacy/custom 模式；与 `--enable-tf`/`--all` 冲突）
- `--disable-onnx`：关闭 ONNX 前端（`annc-onnx2atir`）（legacy/custom 模式；与 `--enable-ort`/`--all` 冲突）
- `--kdnn-source [LOCAL|REMOTE|RELEASE]`：KDNN 来源（`build.sh` 默认 `RELEASE`，CMake 默认 `LOCAL`）；`LOCAL` 用本地 `third_party/KDNN`，`REMOTE` 从 git 仓库 FetchContent
- `--enable-kdnn-adaptor` / `--disable-kdnn-adaptor`：启用/关闭内置 KDNN adaptor kernel（默认关闭）；关闭时 KDNN 来源选项不产生实际集成
- `--kdnn-lib-variant <variant>`：RELEASE 模式下选择库变体（默认 `sve-threadpool`）
- `--kdnn-dir <path>`：LOCAL 模式下的本地 KDNN 树（默认 `third_party/KDNN`；仅 `--kdnn-source LOCAL` 有效）
- `--regen-tf-protos` / `--regen-onnx-protos`：强制重新生成 TF / ONNX protobuf 源码
- `--coverage`：以覆盖率插桩方式配置；首次启用需配合 `--clean`（会重建 `build/`），复用既有构建目录的绕过方式见[覆盖率报告](#覆盖率报告gcov)

## CMake 选项参考

| CMake 选项 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `LLVM_ENABLE_EH` | `ON`/`OFF` | `ON`（首配默认，缓存值可 `-D` 覆盖） | ANNC 自有代码使用 C++ 异常；源码构建的 LLVM 默认 `OFF` 并注入 `-fno-exceptions`，此处对齐两种工具链。配置为 `OFF` 时直接报错退出。注意该开关同样作用于 `third_party/stablehlo` 等经 `add_mlir_library` 构建的目标（去掉 `-fno-exceptions/-fno-unwind-tables`）。异常不得跨越 MLIR 库栈帧（MLIR 以无 EH 构建），`try/catch` 仅限 ANNC 代码内 |
| `LLVM_ENABLE_RTTI` | `ON`/`OFF` | `ON`（首配默认，缓存值可 `-D` 覆盖） | 与 EH 同步；配置为 `OFF` 时同样报错退出。MLIR 的 `TypeID` 不依赖 C++ RTTI |
| `ANNC_DEBUG` | `ON`/`OFF` | `OFF` | 只以调试模式编译 ANNC 自有代码（`-g3 -O0 -UNDEBUG`），third_party 构建类型不变、不重编；对应 `build.sh --annc-debug` |
| `ANNC_ENABLE_TENSORFLOW` | `ON`/`OFF` | `ON` | 构建 TF 前端工具（`annc-tf2atir`、`annc-converter`、`annc-tf-pipeline`）并编译预生成的 TF proto（proto 由 `build.sh` 或脚本预生成）；对应 `build.sh --disable-tensorflow` |
| `ANNC_ENABLE_TENSORFLOW_ADDON` | `ON`/`OFF` | `OFF`（首次配置时同时启用 TF V2 和 TF 前端则为 `ON`） | 构建并安装 TF addon（`annc_optimizer`、`annc_fused_op`），启用插件测试；为 `ON` 要求 `ANNC_ENABLE_TENSORFLOW=ON`；对应 `build.sh --disable-tensorflow-addon` |
| `ANNC_ENABLE_ONNX` | `ON`/`OFF` | `ON` | 构建 ONNX 前端（`annc-onnx2atir` 及其 GTest）并编译预生成的 ONNX proto（proto 由 `build.sh` 或脚本预生成）；对应 `build.sh --disable-onnx` |
| `ANNC_ENABLE_ONNXRUNTIME_EP` | `ON`/`OFF` | `OFF` | 构建并安装 ONNX Runtime EP 插件 `libannc_ep.so`（`addons/onnxruntime/`）；要求 `ANNC_ENABLE_ONNX=ON`，对应 `build.sh --enable-ort`/`--all` |
| `ANNC_ENABLE_ONNXRUNTIME_STABLEHLO` | `ON`/`OFF` | `OFF` | 构建 ONNX → StableHLO 转换工具，依赖 `third-party/onnx-mlir` 及其配套构建树；由 `build.sh --enable-onnx-stablehlo` 开启 |
| `ANNC_ENABLE_STABLEHLO_FRONTEND` | `ON`/`OFF` | `OFF` | 构建 `annc-stablehlo-opt`，用于在 StableHLO 上匹配、绑定原图和提取 kernel；由 `build.sh --enable-onnx-stablehlo` 开启 |
| `ANNC_ENABLE_PYTHON` | `ON`/`OFF` | `OFF` | 构建 ANNC Python 绑定；开启时需要 pybind11/nanobind 与 `llvm-toolset-20-python3-mlir` 提供的 MLIR Python 绑定源码；对应 `build.sh --enable-python` |
| `ANNC_ONNXRUNTIME_INCLUDE_DIR` | 路径 | 空 | ORT 1.26.0 的 session 头文件目录（含 `onnxruntime_c_api.h`、`onnxruntime_ep_c_api.h`）；EP 开启时必填，缺失即 configure 失败，不自动下载 SDK |
| `ANNC_EP_ORT_BUILD_TREE` | 路径 | 空 | 宿主 ORT 构建树的 `Release/` 目录，提供原生池所需的 common/cpuinfo 及 packed-B 所需的 MLAS/KleidiAI 四个归档；EP 开启时必填 |
| `ANNC_KERNEL_MLAS` | `ON`/`OFF` | `OFF`（`ANNC_ENABLE_ONNXRUNTIME_EP=ON` 时强制 `ON`） | 启用 MLAS GEMM kernel 后端；构建 ORT EP 时自动启用，无需手动设置；构建期需 `ANNC_MLAS_INCLUDE_DIR` 与宿主 MLAS/KleidiAI 归档，运行期由 `ANNC_EP_ORT_BUILD_TREE` 解析四个归档 |
| `ANNC_MLAS_INCLUDE_DIR` | 路径 | 空 | ORT 源码树的 `onnxruntime/core/mlas/inc`（含 `mlas.h`）；`ANNC_KERNEL_MLAS=ON` 时必填 |
| `ANNC_GEMM_PACKAGE_DIR` | 路径 | `third_party/annc-gemm-kernels` | GEMM-ASM 完整二进制包目录；包含基础归档、codegen 共享库、公开头文件、CMake 配置和 manifest，配置时校验 API 1、kernel ABI 1、Swish 能力标记及包内文件哈希；无需私有源码 |
| `ANNC_REQUIRE_GEMM_PACKAGE` | `ON`/`OFF` | `OFF` | 可选的构建期强校验；适合 CI、发布构建等场景。开启时 CMake configure 阶段缺少兼容完整 GEMM-ASM 包即失败，避免运行时才报错；关闭时允许只构建普通工具，但 GEMM microkernel、prepack 和 epilogue 请求会明确报错。`build.sh` 对应 `--require-gemm-package` |
| `ANNC_ENABLE_KDNN_ADAPTOR` | `ON`/`OFF` | `OFF` | 构建 KDNN 后端的内置 kernel adaptor；对应 `build.sh --enable-kdnn-adaptor`，仅 AArch64 |
| `ANNC_KDNN_SOURCE` | `LOCAL`/`REMOTE`/`RELEASE` | `LOCAL`（`build.sh` 默认覆盖为 `RELEASE`） | KDNN 来源模式；仅在 `ANNC_ENABLE_KDNN_ADAPTOR=ON` 时参与集成 |
| `ANNC_KDNN_DIR` | 路径 | `third_party/KDNN` | LOCAL 模式下 KDNN 树根目录 |
| `ANNC_KDNN_RELEASE_DIR` | 路径 | `third_party/kdnn-release` | RELEASE 模式下 release 包解压与整理目录 |
| `ANNC_KDNN_RELEASE_URL` | URL | `https://gitcode.com/boostkit/boostsra/releases/download/v1.2.0/BoostKit-boostcore-kdnn_3.1.0.zip` | RELEASE 模式 zip 包下载地址 |
| `ANNC_KDNN_RELEASE_SHA256` | 字符串 | `61a4b0b55a80ca742b43dde638b7fdd63c7ef36f26f3615e4f1ad008750217a8` | RELEASE 模式 zip 包 SHA256 校验值；留空则跳过校验 |
| `ANNC_KDNN_LIB_VARIANT` | 字符串 | `sve-threadpool` | RELEASE 模式下库变体，可选 `sve-threadpool`、`sve-omp`、`sve2-threadpool`、`sve2-omp` |
| `ANNC_ENABLE_STABLEHLO` | `ON`/`OFF` | `OFF` | 构建 stablehlo artifact sink 层（v1.9.7 Embedded 模式，要求 LLVM/MLIR 20.1.8 工具链与 `third_party/stablehlo`）；TF stablehlo 前端 / stablehlo sink 迁移线的依赖，见下文「StableHLO artifact sink 层」 |

所有框架组合都会构建通用 `annc-partition` 查询入口。当前该目标仅提供占位流程（各阶段返回 `not implemented`），不注册真实 TF 切分能力，也不改变既有前端、addon 或后端开关。

### GEMM-ASM 完整包

`ANNC_GEMM_PACKAGE_DIR` 指定完整 GEMM-ASM 包，默认路径为
`third_party/annc-gemm-kernels`。包内基础归档、codegen 共享库、公开头文件、
CMake 配置和 manifest 必须作为一个版本化整体存在；不再支持单独指定或替换
基础 `.a`。缺包时普通编译工具仍可构建，但 GEMM microkernel、静态 RHS
预打包和 epilogue 请求会明确报错。补齐完整包后须重新配置和构建。

包解压在其他目录时，可通过 `build.sh` 或直接调用 CMake 指定 package 根目录。
使用 `build.sh` 时：

```shell
./build.sh --gemm-package-dir /opt/annc-gemm-kernels
```

该路径会传入 CMake 的 `ANNC_GEMM_PACKAGE_DIR`。复用已有 `build/` 时若更改包路径，
需加 `--clean` 重新配置：

```shell
./build.sh --clean --gemm-package-dir /opt/annc-gemm-kernels
```

直接使用 CMake 时：

```shell
cmake -S . -B build -G Ninja \
  -DANNC_GEMM_PACKAGE_DIR=/opt/annc-gemm-kernels
cmake --build build
cmake --install build
```

CI 或发布构建需要在配置阶段拒绝缺包时，`build.sh` 可组合使用两个选项：

```shell
./build.sh --gemm-package-dir /opt/annc-gemm-kernels --require-gemm-package
```

直接使用 CMake 时等价于添加 `-DANNC_REQUIRE_GEMM_PACKAGE=ON`。
复用已有 `build/` 时，若更改强制检查开关，也需加 `--clean` 重新配置。

路径必须直接包含 `manifest.json`、`cmake/`、`include/` 和对应库文件，不能指向
`annc-gemm-kernels.tar.gz`。安装时整包复制到
`<prefix>/<libdir>/annc-gemm-kernels/`；安装后的 ANNC 编译工具通过相对 RPATH
加载 codegen 库，无需设置运行时包路径环境变量。

### TF stablehlo V2 路线（sink 层与 V2 工具）

`ANNC_ENABLE_TF2ATIR_V2=ON` 开启整条 V2 路线：stablehlo 方言集成与 sink
层，以及 V2 工具（`annc-converter-v2`、`annc-stablehlo-sink`，随各自批次
并入同一开关）。V2 融合（`-atir-op-fusion-v2` pass 与配套 FileCheck/单测）
随同一开关编译，OFF 构建不含任何 V2 源。TF 2.20 环境下同一开关还包含 `pb2stablehlo`（GraphDef
→ StableHLO 前端，`addons/tensorflow/transform/`，增量交付中）：wheel
隔离编译——需 TF 2.20 pip wheel（配置期门禁版本），llvm 头按
`third_party/llvm-include` 本地快照 → `ANNC_TF_TRANSFORM_LLVM_INCLUDE_DIR`
→ sparse clone（默认 `gitee.com/mirrors/LLVM-Project` 平台镜像，
`ANNC_TF_TRANSFORM_LLVM_REPO`/`_REF` 可覆盖；默认 ref 钉死为 TF v2.20.0
在 `third_party/xla/third_party/llvm/workspace.bzl` 记录的 llvm-project
commit `f8cb7987`——wheel 内嵌 MLIR 21.0.0git 的构建来源，勿改用会前进的
release/21.x 分支）三级解析，与项目 LLVM/MLIR 工具链完全隔离。默认 OFF，不触碰历史构建路径。

#### stablehlo 集成（sink 层依赖）

`ANNC_ENABLE_TF2ATIR_V2=ON` 时进入 stablehlo v1.9.7 的 Embedded 集成：
stablehlo 以 `EXCLUDE_FROM_ALL` 子目录加入构建，并通过全局属性快照/还原
使只有被 ANNC 目标显式链接的 stablehlo 库参与编译；默认构建（OFF）完全
不触碰 stablehlo。该层是 TF stablehlo 前端（pb2stablehlo）与 stablehlo
sink 转换层的方言依赖，要求外部工具链为 LLVM/MLIR 20.1.8（stablehlo
v1.9.x 的配套版本）。

V2 pass 复用采用源码级定向集成：`ANNCStablehloShapePasses` 只编译当前路线
调用的 StableHLO pass 源文件，不链接聚合的 `StablehloPasses` target，以免
把 VHLO 和无关转换一并纳入 ANNC 构建。这个选择只缩小构建范围，不提供
LLVM/MLIR API 兼容层：被选中的 pass 仍须能针对 ANNC 使用的工具链编译。
若某个必需的上游 pass 本身不兼容，改为链接整个 pass target 或使用另一套
工具链编译的预构建库都不能消除它与本地 MLIR C++ API 的接口约束；应使用
兼容的 StableHLO/LLVM 组合，或在 ANNC 中实现所需逻辑并针对 IR 行为补测试。
当前定向编译的具体源码列表以
[`annc/lib/Dialect/Atir/Passes/CMakeLists.txt`](../../annc/lib/Dialect/Atir/Passes/CMakeLists.txt)
为准。MLIR 与 StableHLO 均不承诺跨版本的 C++ API 源码兼容，详见
[MLIR Developer Guide](https://mlir.llvm.org/getting_started/DeveloperGuide/#breaking-changes)
和 [StableHLO compatibility](https://github.com/openxla/stablehlo/blob/main/docs/compatibility.md)。

依赖获取（不入库，`third_party/*` 已被忽略）：首次以
`ANNC_ENABLE_TF2ATIR_V2=ON` 配置时，CMake 自动从 GitCode 平台镜像浅克隆
stablehlo v1.9.7（`gitcode.com/gh_mirrors/st/stablehlo`，为 GitHub 仓库的
平台级同步镜像，其 v1.9.7 tag 与上游 openxla/stablehlo 指向同一 commit
`e34c3f6`）；目录已存在时直接复用，不再重新拉取。手动拉取（可换用官方源
`https://github.com/openxla/stablehlo.git`）仍等效：

```shell
git -C third_party clone --depth 1 --branch v1.9.7 \
  https://gitcode.com/gh_mirrors/st/stablehlo.git stablehlo
```

构建与验证（推荐使用独立构建目录，与默认 `build/` 互不干扰；
`build-stablehlo/` 已被忽略）：

```shell
export ANNC_LLVM_BIN=/path/to/llvm20/bin
cmake -S . -B build-stablehlo -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=$(command -v gcc) \
  -DCMAKE_CXX_COMPILER=$(command -v g++) \
  -DCMAKE_CXX_FLAGS=-fPIC \
  -DANNC_ENABLE_TF2ATIR_V2=ON \
  -DLLVM_DIR=/path/to/llvm20/lib/cmake/llvm \
  -DMLIR_DIR=/path/to/llvm20/lib/cmake/mlir
cmake --build build-stablehlo --target \
  "stablehlo/stablehlo/dialect/libStablehloOps.a"
```

configure 成功时输出 `ANNC: stablehlo artifact sink layer enabled
(v1.9.x embedded)`；ANNC 当前仅消费 stablehlo 方言/变换核心库族
（如 `libStablehloOps.a`）。stablehlo 自带的 `stablehlo-opt` 等工具会
连带编译 `conversions/tosa` 等转换，其 TOSA 代码面向 stablehlo v1.9.x
配套的 LLVM 21 API，在 20.1.8 工具链下不保证可编译，且非 ANNC 消费
目标，不作为验证口径。

#### annc-converter-v2（PRELOAD 插件）

同一开关构建 `annc_graph_rewriter`（TensorFlow GraphDef 重写插件，与 ANNC
的 LLVM/MLIR 栈进程隔离）。部署形态不链接任何 TF 库：构建只要求显式宿主
SDK 头，TF/protobuf 符号保持未定义、由 predictor 进程加载插件时解析。
树内构建沿用 `addons/tensorflow` 对目标 TensorFlow（默认为
`ANNC_TENSORFLOW_PYTHON_EXECUTABLE` 指向的 pip 包）解析出的头文件与
`ANNC_TENSORFLOW_CXX11_ABI`，留空即自动探测。探测在 TensorFlow addon 子树里
完成，所以 V2 路线要求 addon 开启：`build.sh` 拒绝
`--enable-tf2atir-v2 --disable-tensorflow-addon`；直接调用 CMake 关闭 addon
（`ANNC_ENABLE_TENSORFLOW_ADDON=OFF`）时没有探测：须显式设置
`ANNC_TENSORFLOW_CXX11_ABI`，头文件取自 `ANNC_TENSORFLOW_PYTHON_EXECUTABLE`
指向的 TensorFlow（未设置时退回通用的 `Python3_EXECUTABLE`，该解释器须能
`import tensorflow`），或改用显式的 `ANNC_TENSORFLOW_INCLUDE_DIR`。部署机的 standalone 构建没有
可探测的 Python TensorFlow，`ANNC_TENSORFLOW_CXX11_ABI` 必须显式设
`0`/`1`。树内构建时单元测试
（`ConverterV2.FusionMeta.*`、`ConverterV2.GraphDefRewriter*`）随 `ctest`
注册，其可执行需要一个 TF 符号提供者（显式 `ANNC_TENSORFLOW_LIBRARIES`
或 Python TensorFlow，与 `tensorflow_addons` 同一解析流程）；与 v1 的
行为差异（JSON-only 元数据、站点丢弃语义、别名策略等）见
[addons/tensorflow/annc-converter-v2/README.md](../../addons/tensorflow/annc-converter-v2/README.md)。

部署机上的 standalone 插件构建（零 TF 库探测、零 Python）：

```shell
cmake -S addons/tensorflow/annc-converter-v2 -B build-v2 \
  -DANNC_TENSORFLOW_PRELOAD=ON \
  -DANNC_TENSORFLOW_INCLUDE_DIR=<TF_ROOT>/install/annc-tensorflow-headers/include \
  -DANNC_TENSORFLOW_CXX11_ABI=1
cmake --build build-v2    # 产物 build-v2/libannc_graph_rewriter.so
```

`-DNDEBUG` 为 SDK protobuf 头的硬性要求，`ANNC_DEBUG=ON` 与本组件不兼容
（配置期报错）。

## 验证安装

```shell
export PATH="$HOME/ANNC/bin:$PATH"

printf 'module {}\n' | annc-opt
```

正常输出空模块后，可继续按用户指南运行[TensorFlow 示例](../getting-started/quickstart-tf.md#2-运行推荐模型)或[ONNX Runtime 自检](../getting-started/quickstart-onnx-runtime.md#14-验证插件安装)。开发验证按所选构建组合运行相应套件。

```shell
python3 -m pytest tests/
ctest --test-dir build --output-on-failure
```

### 覆盖率报告（gcov）

覆盖率插桩只作用于 ANNC 作用域（LLVM 为外部工具链，不插桩）。但 `build.sh` 的缓存一致性检查会把 `ANNC_ENABLE_COVERAGE` 与既有 `CMakeCache.txt` 比对：在已存在的构建目录上直接加 `--coverage` 会被拒绝并要求 `--clean`，而 `--clean` 会清空整个 `build/`（含 third_party/json，将重新获取）。

```shell
./build.sh --coverage --clean      # 首次启用覆盖率（会重建 build/）
cd build && ninja coverage
# HTML 报告：build/coverage/index.html
```

若要复用既有 `build/`、只重编 ANNC，可跳过 `build.sh`，直接在该目录重配：

```shell
cd build && cmake -DANNC_ENABLE_COVERAGE=ON .. && ninja
```

Release 下行覆盖准确、分支覆盖为近似值；需精确分支覆盖须清理后用 Debug 配置：`rm -rf build && ./build.sh --coverage --build-type Debug`。

## 注意事项

- KDNN backend（`ANNC_ENABLE_KDNN_ADAPTOR=ON`）仅支持 AArch64 平台。
- RELEASE 模式需要系统安装 `unzip`、`rpm2cpio`、`cpio`（openEuler：`sudo yum install -y unzip rpm cpio`）。
- LOCAL / RELEASE 自动检测 KDNN packed-B 接口及链接符号，仅在可用时构建对应适配器；ANNC 原生预打包能力始终构建，不受影响。
- REMOTE 源码构建自动应用 `patches/kdnn_rhs_packed` 补丁，提供 packed-B 接口。
- `--build-type Debug` 会把 third_party（json）一起重编；只调试 ANNC 时改用 `--annc-debug`。
- 切换 Python 环境或 TensorFlow 版本后需重新运行 CMake（configure 时自动检测 TF）。

## ONNX 的 StableHLO 前端

装好 ONNX 和 ORT EP 的构建依赖后，在仓库根目录执行：

```bash
./build.sh --enable-ort --enable-onnx-stablehlo
```

脚本会初始化缺失的 ONNX-MLIR 子模块，并把依赖构建到
`build/third-party/onnx-mlir-build`。这条路径要求 ONNX-MLIR 和 ANNC 共用 LLVM/MLIR 20.1.x，
已在 openEuler 的 20.1.8 工具链上验证。
随后 ANNC 在同一个构建目录中编译并安装 StableHLO 前端、公共后端和 ORT EP。
标准工具链路径可自动识别，自定义安装路径可通过 `ANNC_LLVM_BIN` 指定。

`./build.sh --enable-ort` 仍构建默认 ATIR 路径。启用 StableHLO 的构建产物在推理时可用
`ANNC_ONNX_USE_STABLEHLO=1` 选择 StableHLO 路径。

手动调用 CMake 时，可先运行[依赖准备脚本](../../addons/onnxruntime/stablehlo/README.md)，
再开启 `ANNC_ENABLE_ONNXRUNTIME_STABLEHLO=ON` 和 `ANNC_ENABLE_STABLEHLO_FRONTEND=ON`。
使用默认依赖构建目录时，CMake 会自动定位工具和源码。使用其他目录时，通过
`-DANNC_ONNX_MLIR_BUILD_DIR=<目录>` 指定，并让两次构建使用相同的 LLVM/MLIR 配置。
[CLI 工作流](cli-workflows.md#onnx-的-stablehlo-前端)
