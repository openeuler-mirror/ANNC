# 在 ONNX Runtime 中使用 ANNC

本文介绍如何在 ONNX Runtime 1.26.0 的 Python 程序中启用 ANNC。程序照常加载 `.onnx` 模型。ONNX Runtime 把符合融合规则的计算交给 ANNC 插件，其余计算由默认的 CPU 执行提供程序处理。

首次使用时，先[构建插件](#1-构建-annc-插件)，用仓库自带的矩阵乘模型验证安装。想体验完整模型，可继续[运行评分示例](#2-运行双任务评分模型)，查看预测分数和推理延迟。已构建插件、希望接入自己的模型时，按[第 1.4 节](#14-验证插件安装)设置运行环境，再按[第 3 节](#3-在已有-python-推理程序中启用-annc)修改程序。

## 1. 构建 ANNC 插件

在鲲鹏服务器上按安装指南[获取 ANNC 源码](installation.md#1-获取源码)、[安装系统依赖](installation.md#3-安装系统依赖)，并按操作系统版本[准备 LLVM/MLIR](installation.md#4-llvm--mlir-与-nlohmannjson)。插件使用 ONNX Runtime 1.26.0 的头文件和编译生成的库，运行时也要使用同一次构建生成的 Python 包。

| 现有环境 | 操作顺序 |
| --- | --- |
| 尚未安装 ONNX Runtime，或只有 pip 安装的 Python 包 | [1.2 构建 ONNX Runtime](#12-从源码构建-onnx-runtime) → [1.3 编译插件](#13-编译插件) → [1.4 验证安装](#14-验证插件安装) |
| 已有同一次构建的 Python 包、源码和 Release 构建目录 | [1.1 指定构建产物](#11-使用已有的-onnx-runtime-构建产物) → [1.3 编译插件](#13-编译插件) → [1.4 验证安装](#14-验证插件安装) |

### 1.1 使用已有的 ONNX Runtime 构建产物

激活推理使用的 Python 环境。将 `ORT_SRC` 设为 ONNX Runtime 源码根目录，将 `ANNC_EP_ORT_BUILD_TREE` 设为包含 `libonnxruntime_mlas.a` 的 Release 构建目录。

```bash
export ORT_SRC=/path/to/onnxruntime
export ANNC_EP_ORT_BUILD_TREE=/path/to/ort-build/Release
python3 -I -c 'import onnxruntime as ort; print(ort.__version__)'
```

版本应为 `1.26.0`。核对下列文件后，直接[编译插件](#13-编译插件)。

| 位置 | 必需文件 |
| --- | --- |
| `$ORT_SRC/include/onnxruntime/core/session/` | `onnxruntime_c_api.h`、`onnxruntime_ep_c_api.h` |
| `$ORT_SRC/onnxruntime/core/mlas/inc/` | `mlas.h` |
| `$ANNC_EP_ORT_BUILD_TREE/` | `libonnxruntime_mlas.a`、`libonnxruntime_common.a` |
| 上述构建目录的 `_deps/` | `kleidiai-build/libkleidiai.a`、`pytorch_cpuinfo-build/libcpuinfo.a` |
| Python 包的 `onnxruntime/capi/` | `libonnxruntime.so.1.26.0` |

### 1.2 从源码构建 ONNX Runtime

执行以下步骤前，请先准备 GCC 12 和 Python 3.11，确认当前终端可以运行 `python3.11`。openEuler 22.03 LTS SP4 用户如需启用 GCC 12，可参考[openEuler GCC Toolset 使用指南](https://docs.openeuler.org/en/docs/22.03_LTS_SP4/server/development/gcc/gcc_toolset_user_guide.html)。

创建 Python 虚拟环境，在其中安装 CMake 3.31.6 和构建所需的 Python 包。

```bash
sudo dnf install patch
python3.11 -m venv /path/to/ort-venv
source /path/to/ort-venv/bin/activate
python3 -m pip install cmake==3.31.6 numpy==1.26.4 packaging setuptools==75.8.0 wheel build
```

ONNX Runtime 源码由微软维护。上游仓库无法访问时，可用以下命令从 GitCode 镜像获取 1.26.0 的发布提交。构建脚本会初始化所需的子模块。[微软上游仓库](https://github.com/microsoft/onnxruntime) · [微软发布的 1.26.0 版本及提交号](https://www.nuget.org/packages/Microsoft.ML.OnnxRuntime/1.26.0)

```bash
git init onnxruntime
cd onnxruntime
git remote add origin https://gitcode.com/GitHub_Trending/on/onnxruntime.git
git fetch --depth 1 origin 8c546c37b43caaca1fa25db430dab94b901cf277
git checkout --detach FETCH_HEAD
export ORT_SRC="$PWD"
```

构建共享库和 Python wheel，同时启用 SVE 和 KleidiAI。安装 wheel 后，检查输出版本为 `1.26.0`。`python3 -I` 会从当前环境读取已安装的包，跳过当前目录的同名源码。

```bash
./build.sh --config Release --build_dir "$PWD/build" --cmake_generator Ninja \
  --build_shared_lib --build_wheel --skip_tests --compile_no_warning_as_error \
  --cmake_extra_defines FETCHCONTENT_TRY_FIND_PACKAGE_MODE=NEVER \
  onnxruntime_BUILD_UNIT_TESTS=OFF onnxruntime_USE_SVE=ON onnxruntime_USE_KLEIDIAI=ON
export ANNC_EP_ORT_BUILD_TREE="$PWD/build/Release"
python3 -m pip install "$ANNC_EP_ORT_BUILD_TREE"/dist/onnxruntime-1.26.0-*.whl
python3 -I -c 'import onnxruntime as ort; print(ort.__version__)'
```

### 1.3 编译插件

在同一终端切换到 ANNC 源码根目录，指定 ONNX Runtime 头文件，再构建工具和插件。

```bash
cd /path/to/ANNC
export ANNC_ONNXRUNTIME_INCLUDE_DIR="$ORT_SRC/include/onnxruntime/core/session"
export ANNC_MLAS_INCLUDE_DIR="$ORT_SRC/onnxruntime/core/mlas/inc"
./build.sh --enable-ort
```

推理时，ANNC 还要从 ONNX Runtime 的 Release 目录读取静态库来链接内核，请保留该目录。

### 1.4 验证插件安装

从第 1.3 节继续时，保持当前终端和目录，直接执行下面的“设置插件路径”。如果使用新终端，先激活编译插件时配套的 Python 环境，指定同一个 Release 目录，再进入 ANNC 源码根目录。

```bash
source /path/to/ort-venv/bin/activate
export ANNC_EP_ORT_BUILD_TREE=/path/to/ort-build/Release
cd /path/to/ANNC
```

**设置插件路径。** 在 ANNC 源码根目录执行以下命令。工具和插件默认安装在 `install/` 下。如果构建时指定了 `--install-prefix`，将 `install_dir` 设为该目录。

```bash
ANNC_SRC="$PWD"
install_dir="$ANNC_SRC/install"
export ANNC_EP_LIBRARY="$(find "$install_dir" -name libannc_ep.so -print -quit)"
export ANNC_KERNEL_LIB_PATH="$(dirname "$ANNC_EP_LIBRARY")"
export ANNC_EP_PIPELINE="$install_dir/bin/annc-onnx-pipeline"
```

在 ANNC 源码根目录运行自带的矩阵乘模型。脚本生成一组输入，对比 CPU 和 ANNC 的输出。以下命令仅在这次运行中启用矩阵乘融合和调试日志。

```bash
ANNC_EP_FUSION_TENSORDOT_MATMUL=1 ANNC_EP_DEBUG=1 \
  python3 tests/integration/ort_ep/ftdmm_aot_e2e.py --ep-library "$ANNC_EP_LIBRARY"
```

看到 `[annc-ep] ctx compute:` 表示插件执行了矩阵乘融合节点。`session 1: numeric match` 和 `session 2: numeric match` 表示两个 ANNC 会话的输出都与 CPU 在允许误差内一致。

## 2. 运行双任务评分模型

CGC 模型（`model4.onnx`）接收已编码的特征向量，分别为两个任务打分。输出 `Sigmoid_9:0` 和 `Sigmoid_10:0` 各给出一个介于 0 和 1 之间的评分。示例脚本生成 4 条样本，分别用 CPU 和启用 ANNC 的会话运行整个模型。

### 2.1 获取模型

本例使用 GitCode 用户 `gcw_DS17sIxY` 在个人测试仓库中提供的 `model4.onnx`（约 111 MiB）。已有同一文件时，直接在第 2.2 节指定其路径即可。首次下载时，若尚未安装 Git LFS，先执行 `sudo dnf install git-lfs`。在第 1.4 节使用的终端中，进入存放模型的目录，取出指定版本的文件。[示例模型来源](https://gitcode.com/gcw_DS17sIxY/onnxruntime/tree/a86cb19a6fe64c3c44e635453e95d69712961b3c/onnxruntime_test)

```bash
cd /path/to/models
git init ort-models
cd ort-models
git lfs install --local
git remote add origin https://gitcode.com/gcw_DS17sIxY/onnxruntime.git
git sparse-checkout set --no-cone /onnxruntime_test/model4.onnx
git fetch --depth 1 --filter=blob:none origin a86cb19a6fe64c3c44e635453e95d69712961b3c
git checkout --detach FETCH_HEAD
```

### 2.2 运行预测并比较延迟

模型在处理特征向量时用到了张量收缩后的矩阵乘法，因此启用对应的融合规则。在第 2.1 节的 `ort-models` 目录中直接运行[评分示例](examples/onnx_cgc.py)。如果使用已有的模型文件，将命令末尾的模型路径换成该文件的路径。

```bash
ANNC_EP_FUSION_TENSORDOT_MATMUL=1 \
  python3 "$ANNC_SRC/docs/getting-started/examples/onnx_cgc.py" onnxruntime_test/model4.onnx
```

- **看评分。** 脚本并排打印第一条样本的两项 CPU 和 ANNC 评分，并检查整批结果是否在允许误差内一致。
- **看 ANNC 是否生效。** 脚本从这次预测的执行记录中统计实际运行的 ANNC 融合节点。如果全部计算都回落到 CPU，脚本会报错。
- **看本机性能。** `每批平均延迟` 是预热后处理同一批 4 条样本的平均耗时。`延迟降低比例` 以 CPU 为基准，正值表示启用 ANNC 后更快，负值表示更慢。

## 3. 在已有 Python 推理程序中启用 ANNC

先用现有程序在 CPU 上运行一次 `.onnx` 模型，记下输入和预测结果作为对照。启用 ANNC 需要在这个程序中注册插件，并修改创建推理会话的代码。完整用法可参考[第 2 节的评分程序](examples/onnx_cgc.py)。

### 3.1 选择融合规则

在启动程序的终端开启与模型计算对应的规则。例如，第 2 节的评分模型只用到第一行。四个开关默认关闭。如果不清楚模型能用哪种规则，可以在测试终端开启全部四项，再按第 3.3 节查看是否有计算交给 ANNC。

| 希望 ANNC 优化的计算 | 启动应用前执行的命令 |
| --- | --- |
| 张量收缩后的矩阵乘 | `export ANNC_EP_FUSION_TENSORDOT_MATMUL=1` |
| 层归一化 | `export ANNC_EP_FUSION_LAYER_NORM=1` |
| 带掩码的逐元素乘法 | `export ANNC_EP_FUSION_MASKED_MUL=1` |
| 批量矩阵乘后加偏置 | `export ANNC_EP_FUSION_BATCHED_MATMUL_ADD=1` |

### 3.2 修改推理程序

**注册插件。** 在原程序创建第一个推理会话之前加入以下代码，每个进程只需执行一次。`ANNC_EP_LIBRARY` 是[第 1.4 节](#14-验证插件安装)设置的插件路径。

```python
import ctypes
import os
from pathlib import Path

import onnxruntime as ort
import onnxruntime.capi.onnxruntime_pybind11_state as rtpy

runtime = Path(rtpy.__file__).with_name("libonnxruntime.so.1.26.0")
ctypes.CDLL(str(runtime), mode=ctypes.RTLD_GLOBAL)
rtpy.register_execution_provider_library(
    "AnncExecutionProvider", os.environ["ANNC_EP_LIBRARY"]
)
```

**修改会话的 `providers` 参数。** 在原来的 `ort.InferenceSession(...)` 调用中把 ANNC 放在 CPU 前面。下例同时开启执行记录，供首次预测后查看哪些节点由 ANNC 执行。若程序已有 `options`，沿用该对象，从 `options.enable_profiling` 这一行开始。

```python
options = ort.SessionOptions()
options.enable_profiling = True
session = ort.InferenceSession(
    model_path,
    sess_options=options,
    providers=["AnncExecutionProvider", "CPUExecutionProvider"],
)
```

保留原来的 `session.run(...)` 调用。首次验证时，在这行之后加上 `print(session.end_profiling())`，程序会打印本次执行记录的文件路径。

### 3.3 确认 ANNC 参与预测

用第 3 节开头记录的同一组输入运行一次程序，检查两项结果。

- **预测结果。** 与之前记录的 CPU 输出逐项比较。输出形状应相同，浮点结果的差异应在模型允许的误差内，整数或字符串结果应相同。
- **执行记录。** 按打印出的路径打开 JSON 文件，搜索 `AnncExecutionProvider`。如果有一条记录的 `cat` 为 `Node`，且 `args.provider` 为 `AnncExecutionProvider`，说明 ANNC 执行了这个节点。[找不到 ANNC 节点时的排查方法](#41-模型能推理但执行记录里没有-annc-节点)

## 4. 常见问题

### 4.1 模型能推理，但执行记录里没有 ANNC 节点

先确认融合开关在应用启动前已开启，且创建会话时 `AnncExecutionProvider` 排在 CPU 前面。如果执行记录中仍找不到 ANNC 节点，在新缓存目录中重跑一次，让插件打印本次编译结果。

```bash
export ANNC_EP_CACHE_DIR=$(mktemp -d)
ANNC_EP_DEBUG=1 python3 /path/to/your_app.py
```

| 日志 | 含义和下一步 |
| --- | --- |
| `runtime compile failed` | 编译失败。查看该行的错误，核对第 1.4 节的路径。 |
| `sites=0` | 编译器没有找到符合已启用规则的计算。这次预测可以继续由 CPU 完成。 |
| `sites` 大于 0 | 用 `find "$ANNC_EP_CACHE_DIR" -name sites.json` 找到编译报告，其中的 `pattern` 是命中的规则名。如果 `claimed=0`，这些计算都没有交给 ANNC，可查看同一日志中的 `drop site` 提示。 |

### 4.2 示例能运行，自己的程序提示找不到 `crtbeginS.o`

第 1.4 节的矩阵乘用例在 openEuler 上会尝试补上 GCC 12 的运行库路径。自己的应用出现 `cannot find crtbeginS.o` 时，在启动应用的终端执行 `gcc -print-file-name=crtbeginS.o`。

- 如果只返回文件名，先检查 GCC 安装。
- 如果返回完整路径，检查 `LIBRARY_PATH` 是否包含文件所在目录。如果 clang 仍报错，检查 clang 能否找到该 GCC 安装目录，修正后重新运行应用。[内核链接排查步骤](../../tests/ort-ep-build-and-deploy.md#41-clang-链接-kernel-时找不到-crtbeginso)
