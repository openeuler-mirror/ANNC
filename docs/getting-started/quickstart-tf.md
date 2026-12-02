# 在 TensorFlow 中使用 ANNC

本文介绍如何在 TensorFlow 1.15 或 2.20 中使用 ANNC 加速推理。先按[第 1 节](#1-构建-tensorflow-插件)构建与 TensorFlow 版本匹配的插件。已有对应工具和插件时，可直接选择以下一项。

- 首次体验 ANNC，按[第 2 节](#2-运行推荐模型)运行 Wide & Deep 推荐模型，比较预测分数和每秒处理的样本数。
- 已有读取 `.pb` 模型的 Python 程序，按[第 3 节](#3-用-annc-编译-tensorflow-计算图)编译模型并修改程序。
- 已用 TensorFlow Serving 部署 SavedModel，按[第 4 节](#4-在-tensorflow-serving-中启用-annc)为现有服务启用优化。

## 1. 构建 TensorFlow 插件

在鲲鹏服务器上按安装指南[获取 ANNC 源码](installation.md#1-获取源码)、[安装系统依赖](installation.md#3-安装系统依赖)，并按操作系统版本[准备 LLVM/MLIR](installation.md#4-llvm--mlir-与-nlohmannjson)。如需使用 GEMM-ASM，在构建前[准备 GEMM 依赖包](installation.md#5-gemm-二进制依赖包)。

准备好依赖后，在本页选择 [TensorFlow 2.20](#11-准备-tensorflow-220-环境) 或 [TensorFlow 1.15](#12-准备-tensorflow-115-环境)，然后按[第 1.3 节](#13-构建插件)构建一次。两个版本都需要时，为每个版本单独打开终端，使用各自的 Python 环境和 ANNC 源码目录，避免混用编译参数或覆盖插件。

### 1.1 准备 TensorFlow 2.20 环境

已有 TensorFlow 2.20 环境时，激活后即可构建插件。如需新建环境，在 ANNC 源码根目录执行以下命令，使用 Python 3.11 创建虚拟环境并安装[仓库声明的依赖](../../requirements.txt)。

```bash
python3.11 -m venv /path/to/tf220-venv
source /path/to/tf220-venv/bin/activate
python3 -m pip install -r requirements.txt
```

### 1.2 准备 TensorFlow 1.15 环境

本节使用 Ascend 提供的 TensorFlow 1.15 AArch64 wheel。已有 Python 3.7 环境时，直接激活该环境。

<details>
<summary>需要新建 Python 3.7 环境时，用 conda 创建</summary>

如果尚未安装 conda，先下载 [Miniconda AArch64 安装程序](https://repo.anaconda.com/miniconda/Miniconda3-py311_24.11.1-0-Linux-aarch64.sh)，在下载目录执行以下命令。

```bash
bash Miniconda3-py311_24.11.1-0-Linux-aarch64.sh -b -p "$HOME/miniconda3"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
```

创建并激活 Python 3.7 环境。

```bash
conda create -n annc-tf115 -c conda-forge python=3.7 'pip<24.1' numpy=1.19.5 h5py=2.10
conda activate annc-tf115
```

</details>

下载 [TensorFlow 1.15.0 AArch64 wheel](https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/MindX/OpenSource/python/packages/tensorflow-1.15.0-cp37-cp37m-manylinux2014_aarch64.whl)，在下载目录安装。下面两个编译参数与该 wheel 匹配。使用其他 TensorFlow 1.15 安装包时，按该包的 C++ 标准和二进制接口（ABI）设置。

```bash
python3 -m pip install numpy==1.19.5 protobuf==3.20.3 h5py==2.10.0 ./tensorflow-1.15.0-*.whl
export ANNC_TENSORFLOW_CXX_STANDARD=14
export ANNC_TENSORFLOW_CXX11_ABI=0
```

### 1.3 构建插件

在选定的 Python 环境中进入 ANNC 源码根目录。确认输出为目标 TensorFlow 版本，再执行构建。

```bash
cd /path/to/ANNC
python3 -c 'import tensorflow as tf; print(tf.__version__)'
./build.sh --enable-tf
find install -name libannc_fused_op.so
```

编译工具位于 `install/bin/annc-tf-pipeline`。最后一条命令显示融合算子插件的路径，图优化插件 `libannc_optimizer.so` 也在该目录中。

## 2. 运行推荐模型

Wide & Deep 根据样本的数值特征和类别特征预测点击概率。脚本 `wide_and_deep.py` 在 TensorFlow 中加载训练好的模型，用同一批 96 条样本比较启用 ANNC 前后的预测分数和吞吐量。

### 2.1 获取模型和权重

进入存放模型的目录，从 openEuler 社区仓库取出本示例指定版本的 Wide & Deep 模型和权重。[openEuler/sra_benchmark](https://atomgit.com/openeuler/sra_benchmark)

```bash
cd /path/to/models
git clone --filter=blob:none --no-checkout https://atomgit.com/openeuler/sra_benchmark.git
cd sra_benchmark
model=modelzoo/wide_and_deep/result/model_WIDE_AND_DEEP/1731296400/1
git sparse-checkout set "$model"
git checkout --detach b7dc9ed372bb94fc7b18d09594cbd633e710d5f7
```

### 2.2 运行预测

在获取模型的同一终端、同一目录中，使用构建插件时的 Python 环境运行[预测示例](examples/wide_and_deep.py)。将 `ANNC_LIB_DIR` 设为 `libannc_fused_op.so` 所在目录的绝对路径。

```bash
export ANNC_LIB_DIR=/path/to/ANNC/install/lib64
export ANNC_FUSED_OP_PATH="$ANNC_LIB_DIR/libannc_fused_op.so"
export ANNC_PIPELINE_PATH=/path/to/annc-tf-pipeline
python3 /path/to/ANNC/docs/getting-started/examples/wide_and_deep.py "$model"
```

从输出中查看两项结果。

- **预测是否成功。** 看到 `预测结果一致` 和实际执行的 ANNC 融合节点数，说明 96 条样本的预测分数与原生 TensorFlow 在允许误差内一致，且 ANNC 参与了预测。分数超出误差或没有融合节点执行时，脚本会报错。
- **本机吞吐量变化。** `每秒处理样本数` 给出预热后原生 TensorFlow 和启用 ANNC 时各自的吞吐量。`吞吐量变化` 以原生 TensorFlow 为基准，正值表示加速，负值表示变慢。

## 3. 用 ANNC 编译 TensorFlow 计算图

本节适用于从 `.pb` 文件加载 TensorFlow 计算图（GraphDef）的 Python 程序。用一组输入运行现有推理程序，记下预测结果作为对照。

使用与程序的 TensorFlow 版本匹配的[编译工具和插件](#13-构建插件)。完整用法可参考[商品打分示例程序](examples/graphdef.py)。

### 3.1 编译模型

`--output_tensor` 填原程序调用 `sess.run` 读取的输出张量名。例如，`sess.run("scores:0", feed_dict=feeds)` 对应 `--output_tensor scores:0`。如果传入的是张量对象，如 `sess.run(scores, feed_dict=feeds)`，可用 `scores.name` 查看名称。

名称以原图为准。若导入计算图时额外添加了前缀，填写时去掉该前缀。需要保留多个输出时，为每个输出各写一个 `--output_tensor`。

```bash
/path/to/annc-tf-pipeline --input_graphdef /path/to/model.pb \
  --output_tensor '<输出张量名>' \
  --output_graphdef annc-model/rewritten.pb --work_dir annc-model
```

编译后的图保存在 `annc-model/rewritten.pb`。请将整个 `annc-model/` 目录保留在编译时的位置，新图还会读取其中的配套文件。

### 3.2 修改 Python 推理程序

**加载插件。** 在原有的 `import tensorflow as tf` 之后、导入计算图之前加入以下代码。这段代码适用于 TensorFlow 1.15 和 2.20。

```python
import ctypes
from pathlib import Path

runtime = Path(tf.sysconfig.get_lib()) / "python/_pywrap_tensorflow_internal.so"
ctypes.CDLL(str(runtime), mode=ctypes.RTLD_GLOBAL)
tf.load_op_library("/path/to/libannc_fused_op.so")
```

**改读新图。** 将程序读取的模型文件改为编译生成的 `annc-model/rewritten.pb`。输入数据和 `sess.run` 调用沿用原来的写法。

**确认 ANNC 参与了预测。** 在原启动命令前加上 `ANNC_FUSED_PROFILE=1 ANNC_FUSED_PROFILE_INTERVAL=1` 以开启融合算子执行计数，用同一组输入再运行一次。

比较两次的预测分数，差异应在模型允许的误差内。查看 TensorFlow 的 INFO 日志，若 `[ANNC-FUSED-PROFILE]` 记录中的 `count` 大于 0，说明 ANNC 融合算子实际参与了这次预测。[未看到执行计数时的排查方法](#52-输出正确但没有融合算子的执行计数)

## 4. 在 TensorFlow Serving 中启用 ANNC

先用现有客户端对已部署的 SavedModel 做一次预测，记下这组输入和返回结果作为对照。

### 4.1 在服务中启用 ANNC 优化

1. **加载插件。** 将与服务端 TensorFlow 版本和 ABI 匹配的 `libannc_optimizer.so` 和 `libannc_fused_op.so` 放在同一目录。在原启动命令的 `tensorflow_model_server` 前加上 `LD_PRELOAD=/path/to/libannc_optimizer.so`。服务程序需导出 Grappler 图优化器的注册符号。

2. **启用图优化器。** 按服务使用的配置文件启用 `ANNCOptimizer`。[ANNC 会话配置样例](../../tensorflow_addons/session_config.pbtxt)

   - **Serving 2.20** 可在原启动命令中加上 `--tensorflow_session_config_file=/path/to/session_config.pbtxt`。如果已有会话配置，将样例中的 `optimizers: "ANNCOptimizer"` 和同名 `custom_optimizers` 配置项加入原文件的 `graph_options.rewrite_options`。[Serving 2.20 启动参数](https://github.com/tensorflow/serving/blob/2.20.0/tensorflow_serving/model_servers/main.cc)
   - **Serving 1.15** 使用 `--platform_config_file=/path/to/platform.pbtxt`，在平台配置文件的 `tensorflow` 条目中，将 ANNC 会话配置写入 `legacy_config.session_config`。已有平台配置文件的 Serving 2.20 也按此方式修改原文件。[Serving 1.15 启动参数](https://github.com/tensorflow/serving/blob/1.15.0/tensorflow_serving/model_servers/main.cc)

   <details>
   <summary>首次创建 platform.pbtxt</summary>

   将下列内容保存为 `platform.pbtxt`，用 [session_config.pbtxt](../../tensorflow_addons/session_config.pbtxt) 的完整内容替换注释行。

   ```text
   platform_configs {
     key: "tensorflow"
     value { source_adapter_config {
       [type.googleapis.com/tensorflow.serving.SavedModelBundleSourceAdapterConfig] {
         legacy_config {
           saved_model_tags: "serve"
           session_config {
             # 在此插入 session_config.pbtxt 的内容
           }
         }
       }
     } }
   }
   ```

   </details>

3. **开启执行计数并重启服务。** 在服务的启动环境中指定编译工具，并开启融合算子执行计数。`ANNC_FUSED_PROFILE_INTERVAL=1` 让服务在每次执行融合算子时记录计数，便于在第 4.2 节核对预测请求。

   ```bash
   export ANNC_PIPELINE_PATH=/path/to/annc-tf-pipeline
   export ANNC_FUSED_PROFILE=1 ANNC_FUSED_PROFILE_INTERVAL=1
   ```

   用修改后的启动命令重启服务，等待原来的 SavedModel 加载完成。

### 4.2 确认 ANNC 参与预测

用原来的客户端和同一组输入再做一次预测，将返回结果与之前记录的结果逐项比较，差异应在模型允许的误差内。

查看服务端 INFO 日志中 `[ANNC-FUSED-PROFILE]` 的记录，`count` 表示对应融合计算的累计执行次数。在没有其他请求时重复发送同一请求，若同一个 `key` 的 `count` 随之增加，说明 ANNC 融合算子参与了这次预测。[未看到执行计数时的排查方法](#52-输出正确但没有融合算子的执行计数)

测量推理性能前，从服务的启动环境中移除 `ANNC_FUSED_PROFILE` 和 `ANNC_FUSED_PROFILE_INTERVAL`，再重启服务。若从终端启动，可在该终端执行 `unset ANNC_FUSED_PROFILE ANNC_FUSED_PROFILE_INTERVAL`。

## 5. 常见问题

### 5.1 构建 TensorFlow 1.15 插件时找不到头文件

若构建时提示找不到 `tensorflow/core/public/version.h` 或 `unsupported/Eigen/CXX11/ThreadPool`，将安装 TensorFlow 时使用的 wheel 解压到空目录。若解压内容包含 `tensorflow-1.15.0.data/purelib/`，在解压根目录执行以下命令合并头文件。

```bash
cp -a tensorflow-1.15.0.data/purelib/. .
```

找到同时包含上述两个文件的头文件根目录，将 `ANNC_TENSORFLOW_INCLUDE_DIR` 指向它。例如，头文件位于解压目录下的 `tensorflow_core/include` 时，执行 `export ANNC_TENSORFLOW_INCLUDE_DIR="$PWD/tensorflow_core/include"`。回到 ANNC 源码根目录，重新运行 `./build.sh --enable-tf`。

### 5.2 输出正确，但没有融合算子的执行计数

确认推理进程已启用执行计数并显示 TensorFlow 的 INFO 日志，然后按运行方式排查。

**Python 程序加载了编译后的图。** 在原程序读入 `rewritten.pb` 后，用以下代码列出融合节点及对应的规则名。`graph_def` 为原程序读入的计算图。

```python
for node in graph_def.node:
    if node.op == "ANNCFused":
        print(node.name, node.attr["fusion_pattern"].s.decode())
```

如果代码没有打印节点名，检查编译命令中的输出张量名，以及模型中的计算是否符合启用的融合规则。如果打印了节点名，从应用读取的输出张量反向检查计算图。若输出张量只依赖原生算子，本次预测就不会执行 ANNC 算子。

**通过 TensorFlow Serving 预测。** 在服务端日志中查找 `ANNCOptimizer initialized` 和 `ANNCOptimizer loaded fused op library`，分别确认图优化器已初始化、融合算子插件已加载。若优化器未初始化，核对[第 4.1 节](#41-在服务中启用-annc-优化)的启动参数和会话配置。若出现 `ANNCOptimizer could not load fused op library`，按同一行给出的库路径和错误原因检查插件。修正后重启服务，按[第 4.2 节](#42-确认-annc-参与预测)再次预测并查看计数。
