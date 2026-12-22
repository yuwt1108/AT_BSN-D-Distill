# AT-BSN-D-Distill

用 [AT-BSN (D)](https://github.com/hnmizuho/AT-BSN) 作为教师，通过离线二次蒸馏训练两个轻量级 RGB 去噪模型。FastUNet5 保留五次下采样，将基础通道数从 48 缩至 32 或 24，并通过全局残差学习像素修正量。

**如何选模型**　如果目标是在 RTX 3060 上处理 1224 × 1024 图像并达到每秒 30 帧，优先试 [ch=24](ckpts/best_ch24.pth)。它的前向耗时为 **26.36 ms**，比教师快 **2.37 倍**，参数量减少约 **75%**。[ch=32](ckpts/best_ch32.pth) 在 SIDD 验证集上的 PSNR 最高，比 ch=24 高约 0.03 dB。

[模型对比](#模型对比) · [去噪效果](#去噪效果) · [推理速度](#推理速度) · [快速开始](#快速开始) · [蒸馏原理](#蒸馏原理) · [网络结构](#网络结构) · [复现训练](#复现训练)

## 模型对比

原论文的 **Student C** 是本项目二次蒸馏的教师 **AT-BSN (D)**。Student A 和 B 将下采样次数从 5 次减至 2 次，FastUNet5 则保留 5 次下采样，把基础通道数从 48 减至 32 或 24。

下表汇总论文结果和训练中期的实验记录。最后一列为 RTX 3060 在 1224 × 1024、FP16 下的早期测速记录。部署选型请参考[最优权重复测](#sidd-验证集)和[统一测速](#推理速度)。

| 模型 | U-Net 结构 | 参数量 | SIDD Val PSNR | ΔPSNR | 耗时 / FPS |
| --- | --- | ---: | ---: | ---: | ---: |
| Student C（教师） | 5 次下采样，48 通道 | 1.00M | 实测 37.85 dB，论文 37.88 dB | 基准 | 63.5 ms / 15.7 |
| Student B | 2 次下采样，每级解码 4 层卷积 | 0.86M | 37.76 dB | −0.12 dB | 未测 |
| Student A | 2 次下采样，48 通道 | 0.12M | 36.98 dB | −0.90 dB | 31.0 ms / 32.2¹ |
| FastUNet5 ch=32（第 51 轮） | 5 次下采样，32 通道 | 0.45M | 37.83 dB | −0.02 dB | 35.1 ms / 28.5 |
| FastUNet5 ch=24（第 67 轮） | 5 次下采样，24 通道 | 0.25M | 37.80 dB | −0.05 dB | 25.3 ms / 39.5 |

- **比较基准**　Student A、B 的 PSNR 来自[原论文表 3](https://arxiv.org/pdf/2303.16783#page=8)，相对论文 Student C 的 37.88 dB 计算。两个 FastUNet5 相对本项目实测教师的 37.85 dB 计算。
- **训练进展**　继续训练后，[ch=32](logs/train_ch32.log) 在第 111 轮达到 **37.94 dB**，[ch=24](logs/train_ch24.log) 在第 105 轮达到 **37.91 dB**，均略高于实测教师。
- **测速说明**　¹ Student A 的速度沿用早期记录，尚未用本仓库脚本复核。Student B 在原分辨率上使用 96 通道的中间特征，缺少实测耗时，不能仅凭参数量判断速度。

## 去噪效果

三个模型处理同一张 288 × 480 的 RGB 图像。点击图片可查看原尺寸 PNG。

<table width="100%">
  <tr>
    <th width="25%" align="center">噪声输入</th>
    <th width="25%" align="center">AT-BSN (D) · 48</th>
    <th width="25%" align="center">FastUNet5 · 32</th>
    <th width="25%" align="center">FastUNet5 · 24</th>
  </tr>
  <tr>
    <td width="25%" align="center" valign="top"><a href="噪声图片/test_03_noisy_0750.png"><img src="噪声图片/test_03_noisy_0750.png" alt="输入图，密集彩色噪声覆盖建筑" width="100%"></a></td>
    <td width="25%" align="center" valign="top"><a href="docs/results/test_03_noisy_0750_atbsn_d.png"><img src="docs/results/test_03_noisy_0750_atbsn_d.png" alt="教师去噪结果" width="100%"></a></td>
    <td width="25%" align="center" valign="top"><a href="docs/results/test_03_noisy_0750_ch32.png"><img src="docs/results/test_03_noisy_0750_ch32.png" alt="32 通道学生去噪结果" width="100%"></a></td>
    <td width="25%" align="center" valign="top"><a href="docs/results/test_03_noisy_0750_ch24.png"><img src="docs/results/test_03_noisy_0750_ch24.png" alt="24 通道学生去噪结果" width="100%"></a></td>
  </tr>
</table>

可以对照屋顶斜边、左侧窗框和天空。两个学生的输出很接近，窗框轮廓比教师输出更明显，天空仍有少量色斑。这张示例没有配对的干净图，仅供观察。下表的指标来自独立的 SIDD 验证集。

### SIDD 验证集

| 模型与权重 | 参数量 | 最优轮次 | PSNR ↑ (dB) | RGB SSIM ↑ | 相对教师 ΔPSNR |
| --- | ---: | ---: | ---: | ---: | ---: |
| [AT-BSN (D)](teacher_ckpt/atbsn-d_best_siddmedium_37p91_6w2.pth) | 1,003,011 | — | 37.8501 | 0.90343 | — |
| [FastUNet5 ch=32](ckpts/best_ch32.pth) | 447,491 | 111 | **37.9444** | **0.90523** | +0.0943 dB |
| [FastUNet5 ch=24](ckpts/best_ch24.pth) | **252,675** | 105 | 37.9102 | 0.90521 | +0.0602 dB |

在 1,280 对 SIDD 验证图上统一复测。输出裁到有效值域后四舍五入至 8 bit，逐图计算 RGB PSNR 和 SSIM，再求平均。SSIM 按 RGB 三通道计算，采用 11 × 11 高斯窗口（σ = 1.5）和零填充。原仓库使用 Y 通道计算 SSIM，数值不能直接横比。学生权重按验证集 PSNR 选取，表中的小幅提升仅代表该验证集。

## 推理速度

输入为 **1224 × 1024**（宽 × 高），batch size 为 1，PyTorch FP16。每格依次为平均单帧耗时和由耗时换算的 FPS。

| 模型 | RTX 3060 · ms / FPS | RTX 3090 · ms / FPS | 相对教师加速比（3060 / 3090） |
| --- | ---: | ---: | ---: |
| AT-BSN (D) | 62.39 / 16.03 | 23.80 / 42.01 | 1.00× / 1.00× |
| FastUNet5 ch=32 | 33.43 / 29.92 | 12.13 / 82.44 | 1.87× / 1.96× |
| **FastUNet5 ch=24** | **26.36 / 37.94** | **9.52 / 105.05** | **2.37× / 2.50×** |

两张卡均用 [demo.py](demo.py) 测试。RTX 3060 使用 PyTorch 2.5.1，RTX 3090 使用 PyTorch 2.2.1，均为 CUDA 12.1。每个模型预热 20 次，用 CUDA Events 对 100 次前向计时。输入为显存中的随机张量，计入模型内部的尺寸补齐和裁剪，不含文件读写、CPU/GPU 传输、后处理和显示。

30 FPS 的整帧预算约为 33.33 ms。RTX 3060 上 ch=24 给其他环节留下约 7 ms，实际视频帧率还要结合采集和显示流程测量。

## 快速开始

在仓库根目录运行。请先安装适合本机的 PyTorch，以及 NumPy 和 Pillow。仓库已包含教师权重和学生权重，运行示例无需下载 SIDD。

```bash
python -m pip install numpy pillow
python demo.py
python demo.py --input path/to/noisy.png --out runs/my_results
python demo.py --benchmark
```

- 默认处理上方示例，输出到 `runs/demo/`。文件名后缀分别为 `_atbsn_d.png`、`_ch32.png` 和 `_ch24.png`。
- 图片推理使用 FP32，自动选择 CUDA 或 CPU。测速使用 FP16，需要 CUDA。仅部署学生时，无需加载教师。
- [best_ch24.pth](ckpts/best_ch24.pth) 和 [best_ch32.pth](ckpts/best_ch32.pth) 保存验证集最优结果。`latest_ch*.pth` 为第 150 轮权重。

## 蒸馏原理

原论文用不同盲点大小的 AT-BSN 教师共同训练非盲点网络 AT-BSN (D)。本项目从这个已经蒸馏好的网络出发，把它作为固定教师，再分别训练两个更窄的学生。两个学生互相独立。

```mermaid
flowchart LR
    X["320 张 SIDD Medium 噪声图"] --> T["冻结 AT-BSN (D)"]
    T --> P["离线保存 320 张伪标签"]
    X --> A["成对裁剪、翻转、旋转"]
    P --> A
    A -->|"噪声块"| S["FastUNet5 · 24 或 32"]
    S --> L["逐像素 L1 损失"]
    A -->|"伪标签块"| L
    L -.->|"仅更新学生"| S
```

1. **生成伪标签**　[step1_gen_pseudo_gt.py](step1_gen_pseudo_gt.py) 从官方权重加载 `DoubleNet`，只调用 `net.nbsn`。教师接收 0–255 的 RGB 图像。大图默认以 1024 像素分块，每侧预留 64 像素上下文，拼接时保留中心区域，最终保存为 8 bit PNG。
2. **训练学生**　[step2_train_distill.py](step2_train_distill.py) 按相对路径匹配原图与伪标签，同步增强后归一化到 [0, 1]。离线标签可供两个学生重复使用，训练时无需再次运行教师。
3. **验证选模**　每轮用真实干净图计算验证指标。干净图不参与梯度更新。

设 $x$ 为归一化后的噪声图块，$p$ 为同位置的教师伪标签，$R_\theta$ 为学生预测的修正量。最终输出与训练目标为

$$
\hat{y}=x+R_\theta(x), \qquad
\mathcal{L}=\frac{1}{N}\sum_{i=1}^{N}|\hat{y}_i-p_i|.
$$

其中 $N$ 为一个批次中所有图像的像素通道值总数。学生学习的是让输入接近教师输出所需的修正量。

## 网络结构

[FastUNet5](models/student.py) 沿用 [教师非盲点分支](models/arch_atbsn.py) 的五级 U-Net 拓扑。下图中 $C$ 取 24 或 32，虚线表示跨层拼接。尺度相对于补齐后的输入。

```mermaid
flowchart LR
    X["RGB 输入"] --> I["起始卷积 · C"]
    I --> E1["1/2 · C"] --> E2["1/4 · C"] --> E3["1/8 · C"]
    E3 --> E4["1/16 · C"] --> B["1/32 · C<br/>瓶颈"]
    B --> D5["1/16 · 2C"] --> D4["1/8 · 2C"] --> D3["1/4 · 2C"]
    D3 --> D2["1/2 · 2C"] --> D1["原尺寸 · 3<br/>修正量"]
    E4 -.-> D5
    E3 -.-> D4
    E2 -.-> D3
    E1 -.-> D2
    X -.-> D1
    D1 --> Add(("+"))
    X --> Add
    Add --> Y["RGB 输出"]
```

| 模块 | 计算方式 |
| --- | --- |
| 尺寸处理 | 右侧和下侧反射填充至 32 的倍数，输出裁回原尺寸。例如 1224 × 1024 在网络内为 1248 × 1024。 |
| 编码器 | 起始 3 × 3 卷积后，连续五次执行卷积和 2 × 2 最大池化。编码通道始终为 $C$。 |
| 瓶颈与解码器 | 瓶颈卷积后最近邻上采样。各级拼接同尺度特征，再做两次 3 × 3 卷积。前四级解码后上采样，最后一级拼接原始 RGB 输入。 |
| 全局残差 | 中间层采用 LeakyReLU（负斜率 0.1），末层为线性卷积，可输出正负修正量。与输入相加后，在保存图片时裁到有效范围。 |

## 复现训练

准备 SIDD Medium sRGB 的 320 张噪声图，以及 1,280 对同名验证图。将 `NSP_REPO` 设为包含 `datasets` 的目录，默认值为当前目录。训练需要 CUDA。

```text
datasets/SIDD/
├── SIDD_Medium_Srgb/Data/<scene>/*_NOISY_*.PNG
└── valid_data/
    ├── sidd_v_noisy/*.png
    └── sidd_v_clean/*.png
```

```bash
export NSP_REPO=/path/to/data_root
python step1_gen_pseudo_gt.py
python step2_train_distill.py --mid_ch 24 --out_dir runs/ch24
python step2_train_distill.py --mid_ch 32 --out_dir runs/ch32
```

第一步在 `pseudo_gt/SIDD_Medium/` 生成约 3.6 GB 的伪标签。若更换教师权重，请换用新的 `--out_dir`，并在第二步用 `--pseudo_root` 指向同一目录，避免复用旧标签。仓库不包含 SIDD 数据集或伪标签。

| 训练项 | 默认值 |
| --- | --- |
| 采样 | 每张图缓存 32 对 288 × 288 区域，共 10,240 对。训练时随机裁为 256 × 256。 |
| 数据增强 | 同步水平翻转、垂直翻转和 90° 整数倍旋转 |
| 优化器 | AdamW，初始学习率 5 × 10⁻⁴，权重衰减 10⁻⁴ |
| 调度 | 余弦退火，最低学习率 10⁻⁶ |
| 训练 | 150 轮，批大小 32，自动混合精度，随机种子 10 |

训练记录见 [教师验证与伪标签生成](logs/step1_pseudo.log)、[ch=24](logs/train_ch24.log) 和 [ch=32](logs/train_ch32.log)。

## 参考

教师网络和预训练权重来自 [hnmizuho/AT-BSN](https://github.com/hnmizuho/AT-BSN)。原论文为 Chen 等人的 [Exploring Efficient Asymmetric Blind-Spots for Self-Supervised Denoising in Real-World Scenarios](https://arxiv.org/abs/2303.16783)（CVPR 2024）。
