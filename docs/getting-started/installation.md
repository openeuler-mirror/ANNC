# 安装 ANNC

本文介绍如何在 openEuler（AArch64）上从源码安装 ANNC。转换或编译模型时，可以单独安装命令行工具。在 TensorFlow 或 ONNX Runtime 中运行模型时，可以在同一次构建中安装工具和对应的插件。各方式的命令见[构建并安装 ANNC](#6-构建并安装-annc)。

## 环境要求

| 项目 | 要求 |
| --- | --- |
| 操作系统 | openEuler-24.03-LTS-SP4（系统 `llvm-toolset-20`）；openEuler-22.03-LTS-SP4（需自建 LLVM/MLIR 20） |
| 处理器 | 鲲鹏 920X（AArch64） |
| LLVM / MLIR | LLVM/MLIR 20（24.03 基线 20.1.8，不锁定小版本）；CMake `find_package(LLVM CONFIG)` / `find_package(MLIR CONFIG)` 使用外部工具链 |
| 磁盘空间 | ANNC 构建目录约数 GB；22.03 自建 LLVM/MLIR 另需更多空间 |

## 前置条件

- 可访问 Gitee 镜像：CMake 通过 `FetchContent` 获取 nlohmann/json（header-only）。
- 具备 `sudo` 权限安装系统包。
- Git、curl、Python 3 及 `pip3`。

## 步骤

### 1. 获取源码

```shell
git clone https://gitcode.com/openeuler/ANNC.git --branch master
cd ANNC
```

下文命令均在本仓库根目录下执行。

### 2. 安装 Python 依赖

按用途选择依赖。只使用命令行工具时可直接进入步骤 3。

| 用途 | Python 环境 |
| --- | --- |
| 在 TensorFlow 中推理 | 按[TensorFlow 指南](quickstart-tf.md#1-构建-tensorflow-插件)准备与应用一致的 1.15 或 2.20 环境。 |
| 在 ONNX Runtime 中推理 | 按[ONNX Runtime 指南](quickstart-onnx-runtime.md#1-构建-annc-插件)准备 1.26.0 环境及同一次构建的库。 |
| 构建 ANNC Python 绑定 | `--enable-python` 需要 `pybind11` 和 `nanobind`，构建脚本默认会安装这两项。 |

### 3. 安装系统依赖

基础系统依赖（两种 OS 相同）：

```shell
sudo yum install -y cmake ninja-build gcc gcc-c++ python3-devel \
  gtest-devel openssl-devel unzip rpm cpio
sudo yum install -y protobuf-devel protobuf-compiler
```

LLVM/MLIR 按 OS 版本二选一。openEuler 24.03 直接安装系统工具链：

```shell
sudo yum install -y llvm-toolset-20-llvm llvm-toolset-20-llvm-devel \
  llvm-toolset-20-llvm-libs llvm-toolset-20-llvm-static \
  llvm-toolset-20-llvm-mlir llvm-toolset-20-llvm-mlir-devel \
  llvm-toolset-20-llvm-mlir-static llvm-toolset-20-python3-mlir \
  llvm-toolset-20-clang
```

openEuler 22.03 没有 `llvm-toolset-20`：everything 仓库只提供 LLVM/MLIR 12.0.1，EPOL 只提供 `llvm15`/`clang15`（不含 MLIR），均不满足 ANNC 所需的 MLIR 20，需按步骤 4 自建。

| 依赖 | 用途 |
| --- | --- |
| `cmake` / `ninja-build` | 构建系统（`build.sh` 默认使用 Ninja 生成器） |
| `gcc` / `gcc-c++` | 默认 C/C++ 编译器（`build.sh` 的 `CC`/`CXX` 默认值） |
| `llvm-toolset-20-*` | 仅 openEuler 24.03：LLVM/MLIR 20 工具链，含 CMake 配置、MLIR 头文件/库、静态归档、`clang`、Python 绑定源码 |
| 自建 LLVM/MLIR | 仅 openEuler 22.03：仓库无可用包，见步骤 4 |
| `python3-devel` | pybind11 / nanobind 扩展需要的 `Python.h`（仅 `--enable-python`） |
| `gtest-devel` | C++ 单元测试（CTest） |
| `openssl-devel` | TensorFlow 插件及相关测试编译时需要的 OpenSSL 头文件与库 |
| `unzip` / `rpm`（提供 `rpm2cpio`） / `cpio` | KDNN RELEASE 模式解包 release zip；`build.sh` 默认 `--kdnn-source RELEASE`，在 CMake 之前检查这三个命令 |
| `protobuf-devel` / `protobuf-compiler` | 两个框架前端均需要。构建时用 `protoc` 校验或重新生成协议源码。 |

### 4. LLVM / MLIR 与 nlohmann/json

ANNC 需要 LLVM/MLIR 20（不锁定小版本），由 CMake `find_package(LLVM CONFIG)` / `find_package(MLIR CONFIG)` 使用外部工具链。

**openEuler 24.03**：使用系统 `llvm-toolset-20-*`。标准安装路径（或 `llvm-config-20` 在 `PATH`）时无需额外环境变量；自定义前缀时导出 `ANNC_LLVM_BIN=<LLVM bin 目录>`，或传 `-DLLVM_DIR`/`-DMLIR_DIR`。

**openEuler 22.03**：仓库的 LLVM/MLIR 12.0.1 与 ANNC 所需的 MLIR 20 跨越多个大版本，不能直接使用，需自建。获取 [LLVM 20.1.8 源码](https://github.com/llvm/llvm-project/releases/tag/llvmorg-20.1.8)，在 llvm-project 根目录执行以下命令，完成后返回 ANNC 源码根目录。

```shell
cmake -G Ninja -S llvm -B llvm-build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$HOME/llvm" \
  -DLLVM_ENABLE_PROJECTS="clang;mlir" \
  -DLLVM_TARGETS_TO_BUILD="AArch64" \
  -DLLVM_ENABLE_ASSERTIONS=OFF
ninja -C llvm-build install
```

安装后让 CMake 找到它，两种方式任选：

```shell
export ANNC_LLVM_BIN="$HOME/llvm/bin"   # build.sh 与 CMake 均可识别

# 或手动 configure 时显式指定（安装目录为 lib64 时把 lib 换成 lib64）
cmake ... \
  -DLLVM_DIR="$HOME/llvm/lib/cmake/llvm" \
  -DMLIR_DIR="$HOME/llvm/lib/cmake/mlir"
```

若直接复用 LLVM 构建树而不安装，MLIR 的配置目录是 `<llvm-build>/tools/mlir/cmake/modules`，需显式传 `-DMLIR_DIR`。`--enable-python` 还要求自建产物包含共享 MLIR 库与 MLIR Python 绑定（`-DMLIR_ENABLE_BINDINGS_PYTHON=ON`），否则保持 Python 绑定关闭。

nlohmann/json 仍由 CMake `FetchContent` 在 configure 时获取到 `third_party/json/`（header-only）。

运行期 `annc`/`annc-onnx-pipeline` 从 `ANNC_LLVM_BIN`（缺省为构建期记录值）解析 `mlir-opt`/`mlir-translate`/`opt`/`llc`/`clang`；目标机工具链路径与构建机不同时，需在运行环境导出。

> `build.sh --enable-python` 会在缺失时自动安装 `pybind11` / `nanobind`（默认不构建 Python 绑定）；传入 `--no-install-deps` 可关闭自动安装。TensorFlow 需自行安装。

### 5. GEMM 二进制依赖包

使用 GEMM epilogue 时，将可信渠道交付的完整 GEMM-ASM 包放入
`third_party/annc-gemm-kernels/`：基础 `libannc_gemm_microkernels.a`、
`libannc_gemm_codegen.so` 及版本链接、`include/`、`cmake/`、
`manifest.json` 和许可证一同保留。ANNC 默认就地发现并校验整包，
无需 GEMM-ASM 私有源码，也无需预装系统 SDK。不要分别替换两个库。

ASM 仓库的正式交付物是 `annc-gemm-kernels.tar.gz`。首次安装或更换版本时，确保目标目录为空或尚未创建。若压缩包内的清单路径是 `annc-gemm-kernels/manifest.json`，在 ANNC 源码根目录执行以下命令。

```shell
mkdir -p third_party
tar -xzf /path/to/annc-gemm-kernels.tar.gz -C third_party
```

若压缩包根目录直接包含 `manifest.json`，先创建 `third_party/annc-gemm-kernels/`，再解压到该目录。两种方式解压后都应能看到 `third_party/annc-gemm-kernels/manifest.json`。

使用自定义包目录时，在构建命令中加 `--gemm-package-dir /path/to/package`。
该目录应直接包含 `manifest.json`、`cmake/`、`include/` 和库文件。
构建必须包含 GEMM-ASM 时，加 `--require-gemm-package` 在配置阶段校验。
直接使用 CMake 时，对应选项为 `-DANNC_GEMM_PACKAGE_DIR=/path/to/package` 和 `-DANNC_REQUIRE_GEMM_PACKAGE=ON`。

ANNC 安装会将整包复制到 `<prefix>/<libdir>/annc-gemm-kernels/`，
编译工具通过相对 RPATH 加载 codegen；基础归档同时保持原有
`<prefix>/<libdir>/libannc_gemm_microkernels.a` 链接位置。模型执行
只使用已生成和链接的机器码，不加载 codegen 库。版本、元数据与失败边界见
[GEMM codegen 集成契约](../design/gemm/gemm-epilogue-codegen.md)。

### 6. 构建并安装 ANNC

完成依赖准备后，在 ANNC 源码根目录按用途选择一条命令。默认安装目录为 `install/`。

| 用途 | 构建命令 | 安装内容 |
| --- | --- | --- |
| 只转换或编译模型 | `./build.sh --disable-tensorflow-addon` | 公共编译工具、TensorFlow 和 ONNX 前端 |
| 在 TensorFlow 1.15 或 2.20 中推理 | `./build.sh --enable-tf` | 公共编译工具、TensorFlow 前端，以及与当前 TensorFlow 版本匹配的图优化器和融合算子插件 |
| 在 ONNX Runtime 1.26.0 中推理 | `./build.sh --enable-ort` | 公共编译工具、ONNX 前端和 ONNX Runtime 执行插件 |
| 同时接入 TensorFlow 和 ONNX Runtime | `./build.sh --all` | 公共编译工具、两种前端、当前 TensorFlow 版本的插件和 ONNX Runtime 执行插件 |

## 验证

用已安装的工具读取一个空 MLIR 模块。

```shell
printf 'module {}\n' | ./install/bin/annc-opt
```

输出空的 `module` 并正常退出，说明工具可运行。验证插件可运行 [TensorFlow 商品打分示例](examples/graphdef.py)或 [ONNX Runtime 矩阵乘用例](quickstart-onnx-runtime.md#14-验证插件安装)。构建选项、测试与覆盖率见[从源码构建](../guides/build-from-source.md)。

## 常见问题

### 构建前端时找不到 protoc

安装 `protobuf-compiler` 后，在构建终端执行 `protoc --version`，能显示版本后重新运行构建命令。TensorFlow 协议生成脚本在找不到系统 `protoc` 时会尝试下载备用版本。ONNX 前端需要可用的 `protoc`。

### 编译模型时提示缺少 GEMM-ASM 包

按[步骤 5](#5-gemm-二进制依赖包)核对解压后的包根目录。若之前已在同一源码目录构建过普通工具，在原构建命令后加 `--clean --require-gemm-package`。这会重建 `build/`，并在配置阶段检查完整包。构建成功后再编译模型。
