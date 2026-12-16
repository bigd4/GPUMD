# 在 GPUMD 和 GPU-Sampling 中使用 HotPP native CUDA

用 `hotpp_native` 加载 **HotPP v1 短程 MiaoNet 离线模型**。GPUMD 负责积分和生成有向邻居，HotPP 负责原生 CUDA 推理和反向传播。支持 16、32、64、128 通道。模型权重只上传一次，MD 循环不调用 Python、TorchScript 或 autograd。GPU-Sampling 的 MetaD、OPES 等偏置仍使用它们各自的后端。

## 编译

需要 Linux 或 WSL、C++17、CMake 3.20 及以上、CUDA Toolkit、cuBLAS 和 OpenSSL 的 libcrypto。两个仓库要配套，HotPP 的 `hotpp/native_cuda/offline.h` 需包含 `Model::prepare_atoms`。下面的命令从 GPUMD 根目录执行，构建目录放在源码树外。把路径和 GPU 架构改为本机实际值，89 是 RTX 4090 的示例。

```bash
export HOTPP_ROOT=/path/to/hotpp
export BUILD=$HOME/build/gpumd-hotpp
cmake -S src -B "$BUILD" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=89 -DHOTPP_ROOT="$HOTPP_ROOT" \
  -DBUILD_GPU_SAMPLING=OFF
cmake --build "$BUILD" --target gpumd hotpp-probe --parallel 8
```

只编译 GPUMD 时无需 LibTorch。要同时使用 GPU-Sampling，在已配置好匹配 CUDA 的 LibTorch 环境中执行下面的命令。原有的 `.pt`、`.pt2` 校验仍然有效。

```bash
export BUILD=$HOME/build/sampling-hotpp
cmake -S src -B "$BUILD" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=89 -DHOTPP_ROOT="$HOTPP_ROOT" \
  -DBUILD_GPU_SAMPLING=ON -DUSE_GAS=ON -DLIBTORCH_ROOT="$LIBTORCH_ROOT"
cmake --build "$BUILD" --target gpu-sampling gpumd hotpp-probe --parallel 8
```

保留构建目录中的 `hotpp-native/libhotpp_native.so`。单独移动可执行文件时，把该库所在目录加入运行进程的 `LD_LIBRARY_PATH`。默认构建不传 `HOTPP_ROOT` 即关闭这个势。

## 准备模型和输入

在 HotPP 的 Python 环境中导出一次。以下示例只适用于可信的完整模型对象。Lightning 检查点要先按训练配置还原模型并严格加载权重。不要将 TorchScript、`.pt2` 或普通 state_dict 当成模型对象。

```python
import torch
from hotpp.native_cuda.archive import export_model

model = torch.load("model.pt", map_location="cpu", weights_only=False)
model = model.float().eval().requires_grad_(False)
sha256 = export_model(model, "model.hotpp", compensated=True)
print(sha256)
```

`compensated=True` 在支持的 GPU 和模型上开启补偿加速。使用有打包权重的模型需要 SM80 或更新架构。需要严格 FP32 对照时改为 `False` 并换输出文件名。导出器会拒绝覆盖已有文件。v1 格式采用 inline 径向表，目前不支持 PME、按中心元素区分的读出等扩展。

新建 `hotpp.in`。第一行列出的元素决定 GPUMD 类型顺序，每个元素都必须在模型中。可以只写本次模拟用到的子集。模型提供截断半径。

```text
hotpp_native 2 H He
fixed_capacity auto
```

准备常规 `model.xyz`，在 `run.in` 里使用下面的命令。

```text
potential hotpp.in model.hotpp
```

已有时间步长、系综和输出命令按体系正常设置。GPU-Sampling 的偏置命令放在主势命令之后。单卡运行，原子数在一次势实例的生命周期内保持不变。

## 运行参数和日志

首行之后每行一个选项，顺序不限。空行和 `#` 注释会被忽略。下面是一组适合固定密度 MD 的设置。

```text
hotpp_native 2 H He
fixed_capacity auto
capacity_factor 1.125
workspace_limit_mb 0
neighbor_graph 1
verbose 1
```

| 选项 | 默认 | 用途 |
| --- | --- | --- |
| `verbose` | 1 | 0 关闭 HotPP 常规日志，保留错误。1 输出初始化和状态变化。2 额外计时并汇总 |
| `capacity_factor` | 1.125 | 自动定容或扩容时取 max(E + 32, floor(E × 系数))，上限受引擎索引范围约束。系数至少 1，不能与显式固定边数同时设置 |
| `workspace_limit_mb` | 0 | 正整数按 MiB 限制推理工作区。0 自动选择。内存紧张时可能重计算，低于可执行计划需求会报错 |
| `neighbor_graph` | 1 | 固定容量时允许捕获建表图。0 每次直接启动建表核函数。推理图独立复用 |

补偿设置随模型导出，不能在此处指定。未知参数和重复设置会报错。

默认输出包括文件与哈希、设备、模型、元素、当前有向边数、平均邻居数、容量利用率、图捕获次数以及缓冲区大小。`Compensated request` 来自归档，`Tensor Core body` 表示捕获的消息传递前向路径确实选择了 Tensor Core 内核，`packed matrices` 表示另一路矩阵打包是否启用。两项可以不同。`recomputation` 区分输入恢复与按层重算。固定容量时建表图从 pending 转为 captured，盒子或指针变化后可能失效。

`verbose 2` 每次调用用 CUDA 事件分开测量建表和推理，首个和每 100 个力调用输出一次，并在退出时打印平均耗时及捕获次数。初次建表包含准备开销。计数包括积分前的初始算力，可能比 MD 步数多。详细模式逐次同步 GPU，正式测速用等级 1 或 0。显存合计只含模型上传、图工作区和邻居相关设备数组，不含 CUDA 上下文、图对象及 GPUMD 自身数组。

## 容量和速度

| 映射文件中的容量选项 | 行为 | 建议用途 |
| --- | --- | --- |
| `fixed_capacity auto` | 首帧统计有向边数 E，预留额外 max(32, floor(E/8)) 个位置。之后在 GPU 上验证上限 | 邻居数变化小的高速 MD |
| `fixed_capacity 500000` | 显式指定整个体系的有向边数上限，例中为 500000 | 已用多帧测过峰值的体系 |
| 省略 | 每步读回 8 字节的边计数，超限时扩容并重建当前帧 | 大幅变胞、压缩或初始密度不确定 |

所有模式都用当前坐标和晶胞重建邻居。固定容量模式不回读逐步计数。超限会触发 CUDA 错误并终止，不能继续使用该步结果。可调大容量或去掉 fixed_capacity 行后从有效结构重新开始。容量过大会增加图工作区和遍历填充槽的开销。

晶胞和输入缓冲区固定时，固定容量模式会复用建表 CUDA Graph。变胞后使用新的盒矩阵，连续相同的盒子可再次捕获。小周期盒按晶格平移枚举多重镜像，保留非零平移的自身镜像。非周期方向不复制。坐标差在 FP64 中计算，模型按原生混合精度路径运行。能量、力和 virial 直接累加到 GPUMD 的 FP64 数组，单位依次为 eV、eV/Å 和 eV。每条有向边 i→j 对 j 的 virial 贡献为 `-r_ij ⊗ ∂E/∂r_ij`，九分量顺序为 xx、yy、zz、xy、xz、yz、yx、zx、zy。

Berendsen 控压时，GPUMD 在算力之后缩放晶胞和坐标，随后才写出 `dump.xyz`。逐帧复算时要恢复算力时的几何。各向同性缩放可保留该帧分数坐标并换回上一步的晶胞，首帧用初始晶胞。

## 回归和测速

在 HotPP 测试环境中执行。第一个脚本生成小模型，用 ASE 和 FP64 自动微分核对有向边、原子能、力及九分量原子 virial，包含扩容、过载、元素映射、变胞和混合边界。第二个脚本接受本地模型和单帧结构，默认跑固定容量。使用 `--dynamic` 测量自动扩容模式。根据体系设置 `--dt`，单位是 fs。

```bash
export PYTHONPATH="$HOTPP_ROOT:${PYTHONPATH:-}"
python tests/hotpp/check_native.py "$BUILD/hotpp-probe"
python tests/hotpp/benchmark.py "$BUILD" model.hotpp model.xyz \
  --executable gpumd --steps 100 --dt 0.01
```

脚本对同一原生离线模型、坐标、FP64 周期偏移和边容量交替测量三条路径。每条先预热，随后执行七个窗口。每个窗口两端都同步 GPU。

- `native` 复用已准备的有向边，输出总能、力和总 virial。
- `per_atom` 复用配对输入，把结果写入 GPUMD 逐原子数组。
- `potential` 调用完整势接口，包含类型和坐标处理、建表及网络计算。
- `md` 单独运行真实 NVE，包含积分和热力学计算，每个窗口末输出一次热力学量以同步。使用固定种子的初速度，适合测速。请另行验证实际温度、时间步、能量漂移和目标物性。

`potential_throughput_fraction` 等于原生耗时中位数除以完整势接口耗时中位数。MD 与固定帧测量的坐标轨迹、计时位置不同，分别报告。
