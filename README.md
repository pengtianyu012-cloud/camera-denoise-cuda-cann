# 运动相机夜景视频降噪 · CUDA / 昇腾 CANN 训练对照

从连续三帧低照度 RGB 视频恢复干净的中心帧。应用背景参考大疆面向消费者的 Osmo Action SuperNight 公开说明。模型、合成数据和代码为独立教学实现。适合学习训练迁移、精度对齐和在 950DT 上开展小规模性能实验。输入是已处理的 RGB，实际相机 RAW、ISP 管线及夜景画质需要另行标定。

[大疆 SuperNight 产品说明](https://repair.dji.com/help/content?customId=en-us03400011417&documentType=artical&lang=en&paperDocType=paper&re=US&spaceId=34)

## 模型和迁移点

把三帧 RGB 堆叠为 9 个通道，用两层 3×3 卷积提取局部特征。权重分支为每个像素预测三帧的 softmax 权重，残差分支学习修复细节。输出为三帧加权和加上 RGB 残差。模型按空间位置融合相邻帧，没有显式光流对齐，快速运动可能产生重影。训练使用像素 MSE 和 AdamW。两版共享模型、数据、优化器、验证和权重格式。

| 实现 | 源码 | 计算与梯度 |
|---|---|---|
| CUDA | [cuda/fusion.py](cuda/fusion.py) | Triton 编译为 NVIDIA kernel。每个并行块按像素分片，一次前向完成三帧融合。反向计算每帧梯度和权重梯度，RGB 共用权重，权重梯度在三个颜色通道上求和 |
| CANN | [cann/fusion.py](cann/fusion.py) | TorchNPU 调用昇腾算子。拆出三个帧视图，以乘法和两次 addcmul 完成融合，避免显式构造整块五维乘积张量。反向由 PyTorch autograd 生成。具体内核数、格式转换与峰值内存以设备 trace 为准 |
| 参考 | [camera_lab/model.py](camera_lab/model.py) | 广播相乘再沿时间维求和，同时作为两端可以选择的对照实现 |

两个可学习路径均参与反向传播。设输出像素为 y[c] = Σ w[t]·x[t,c]，上游梯度为 g[c]，则融合层的输入梯度为 w[t]·g[c]，权重梯度为 Σ x[t,c]·g[c]（对 c 求和）。权重分支之后还有 softmax 和卷积的梯度。

## 启动环境

克隆仓库后，在项目根目录执行命令。

```bash
git clone https://github.com/pengtianyu012-cloud/camera-denoise-cuda-cann.git
cd camera-denoise-cuda-cann
```
使用 Linux、Python 3.11 或更高版本。两种加速器各用独立环境。

- CUDA 使用带 CUDA 驱动、CUDA 版 PyTorch 和匹配 Triton 的 Linux 镜像。检查命令为 `python -c "import torch,triton; print(torch.cuda.is_available(),torch.version.cuda,triton.__version__)"`。设备可用性应为 True。使用随该 PyTorch 版本配套的 Triton。
- 950DT 使用面向该型号的训练镜像，按配套表选择固件、驱动、CANN、算子包、PyTorch 和 torch_npu。在已加载 CANN 环境的终端运行 `python -c "import torch,torch_npu; print(torch.npu.is_available(),torch_npu.__version__,torch.npu.get_device_name(0))"`。设备可用性应为 True。CANN 9.2 发布说明列有 950DT 支持。记录实际镜像版本，便于跨机器复查。
- CPU 可使用 `python -m pip install torch --index-url https://download.pytorch.org/whl/cpu`，直接运行参考训练。

[PyTorch 安装选择器](https://pytorch.org/get-started/locally/) · [CANN 版本与安装](https://www.hiascend.com/cann/download) · [CANN 9.2 发布说明](https://www.hiascend.com/productbulletins/detail/830) · [Addcmul 产品支持](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/API/aolapi/context/ops-math/aclnnAddcmul%26aclnnInplaceAddcmul.md)

## 单卡训练

分别在对应机器执行。默认按样本种子在 CPU 上生成相同的纹理、局部平移、信号相关噪声及读出噪声。独立验证种子覆盖另一组样本。

```bash
python -m cuda.train --steps 200 --batch 4 --size 48 --out runs/cuda
python -m cann.train --steps 200 --batch 4 --size 48 --out runs/cann
```

每次输出 model.pt 和 metrics.json。模型文件可在另一后端用 load_state_dict 加载。指标包括带噪中心帧、三帧平均和模型输出的 PSNR、稳态训练吞吐、各 rank 峰值已分配设备内存的最大值。PSNR 按所有验证像素的总体 MSE 折算，范围 [0,1]。默认吞吐包含取数和传输，排除预热和验证。BF16 选项用于训练，验证统一使用 FP32。

**真实素材**可用 `--data /path/to/clips`。将每段独立视频存成 train/*.pt 或 val/*.pt，每个文件用 `torch.save({"noisy": noisy, "clean": clean}, path)` 生成。张量均是浮点 [T,3,H,W]，数值在 [0,1]。两者须逐帧、逐像素对齐，T 至少为 3，H 和 W 均不小于裁剪尺寸。同一次拍摄只放一个 split，避免验证时遇到训练片段的相邻帧。加载器从同一位置裁剪连续三帧和中心帧标签，适用于已拆成短片段的训练数据。

## 验证同一次更新

1. 在其中一台机器生成一次 fixture.pt，将同一个文件复制到两台训练机。文件含输入、目标、初始权重，两端 AdamW 均从空状态开始。
2. 在各自设备重放一步 FP32 训练。把 cuda-step.pt 和 cann-step.pt 收集到同一目录，再比较。

```bash
python -m camera_lab.parity fixture fixture.pt
python -m camera_lab.parity replay cuda fixture.pt cuda-step.pt
python -m camera_lab.parity replay npu fixture.pt cann-step.pt
python -m camera_lab.parity compare cuda-step.pt cann-step.pt
```

比较预测、loss、输入梯度、各层权重梯度及一次更新的权重变化。默认 atol=1e-5、rtol=1e-4，任何一项超限退出码为非零。这是诊断起点。若出现偏差，先对照 CPU 重放并定位第一处超限，再讨论训练精度容限。长期收敛另看独立验证集。

## 在 950DT 上定位优化收益

| 实验 | 如何运行 | 如何解读 |
|---|---|---|
| 算子迁移 | 相同 seed、尺寸与步数各跑 `--fusion reference` 和 `--fusion native`，指定不同的 --out | 比较质量、吞吐、峰值内存。小张量的多次下发可能抵消少一次中间张量的收益 |
| 计算与输入流水 | 做吞吐实验时添加 `--resident-batch --warmup 10`，再和相同尺寸的新批次训练比较 | 常驻批次重复训练相同样本，仅用于分离数据供应开销 |
| 精度与容量 | 固定输入尺寸，先测 FP32，再添加 `--bf16`，按 4、8、16 递增 --batch | 卷积可走自动混合精度，融合、softmax 和损失使用 FP32。改变全局批量会改变收敛条件 |
| 性能时间线 | `python -m camera_lab.profile npu --size 128 --batch 4 --out traces/npu`。CUDA 对照把 npu 改为 cuda | 预热后采集驻留数据的完整训练步，查看卷积、布局转换、融合前后向与设备空闲区间。可加 --fusion reference |
| 多卡 | 如下分别用 torchrun 启动 NCCL / HCCL | 固定每卡批量测扩展效率 E = 多卡吞吐 / (卡数 × 单卡吞吐)。质量对照另行固定有效全局批量及样本数 |

```bash
torchrun --standalone --nproc-per-node=2 -m cuda.train --steps 200 --out runs/cuda2
torchrun --standalone --nproc-per-node=2 -m cann.train --steps 200 --out runs/cann2
```

## 已执行的验证

CPU 参考训练使用 Python 3.12、PyTorch 2.15.0+cpu、seed 17、200 步、每步 4 个 48×48 样本，独立验证集为 32 个合成样本。中心帧 PSNR 为 **25.41 dB**，三帧简单平均为 **28.67 dB**，训练模型为 **33.39 dB**。可用下列命令复现。

```bash
OMP_NUM_THREADS=2 python -m camera_lab.train --steps 200 --batch 4 --size 48 --out runs/cpu
OMP_NUM_THREADS=1 TRITON_INTERPRET=1 python -m unittest discover -s tests -v
```

四项测试覆盖帧融合值与梯度、非整块尾部像素、CPU 单步权重更新以及真实片段的裁剪对齐。完整解释器测试需要 Triton 和 NumPy，已使用 Triton 3.5.1。CUDA 前后向均已离线编译为 SM80 cubin。上述检查在 CPU 环境完成；GPU/NPU 实机运行、跨设备误差、BF16 性能与 NCCL/HCCL 扩展效率需要使用训练卡复测。CPU 双进程 Gloo 启动在本次运行环境受套接字限制。
