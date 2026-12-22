# 7_ATBSN-D-Distill

将官方蒸馏好的 **ATBSN_D**（1.00M, 5 层 U-Net, 本项目实测 SIDD Val 37.85 dB）进一步二次蒸馏到瘦身版 5 层 U-Net `FastUNet5(mid_ch=24 / 32)`，保留完整 5 层大感受野以压制重度噪声色斑，同时在 RTX 3060 1224×1024 上测试推理速度（`ch=24` 约 39.5 FPS，`ch=32` 约 28.5 FPS）。

## 目录结构
- `models/arch_atbsn.py`：官方 ATBSN_D 教师结构定义
- `models/student.py`：瘦身 5 层 U-Net `FastUNet5`（`[0, 1]` 输入输出、自动 32 倍数填充、全局残差）
- `teacher_ckpt/atbsn-d_best_siddmedium_37p91_6w2.pth`：官方 ATBSN_D 教师权重
- `pseudo_gt/SIDD_Medium/`：ATBSN_D 生成的 320 张离线教师伪标签
- `ckpts/`：`best_ch24.pth`（0.25M）、`best_ch32.pth`（0.45M）
- `logs/`：伪标签生成与训练日志

## 复现实验

教师网络与预训练权重来自 [AT-BSN](https://github.com/hnmizuho/AT-BSN)。本项目使用教师的非盲点分支离线生成伪标签，再用 L1 损失训练两个带全局残差的学生网络。训练日志中的最优结果如下。

| 学生模型 | 最优轮次 | SIDD Val PSNR (dB) | RGB SSIM |
| --- | ---: | ---: | ---: |
| FastUNet5 ch=24 | 105 | 37.91 | 0.9052 |
| FastUNet5 ch=32 | 111 | 37.94 | 0.9052 |

使用安装了 CUDA 版 PyTorch、NumPy 和 Pillow 的 Python 环境。在项目根目录执行下列命令。将环境变量 NSP_REPO 设为包含 datasets 目录的路径，默认使用当前目录。

~~~bash
export NSP_REPO=/path/to/data_root
python step1_gen_pseudo_gt.py
python step2_train_distill.py --mid_ch 24 --out_dir runs/ch24
python step2_train_distill.py --mid_ch 32 --out_dir runs/ch32
~~~

请自行准备 SIDD 数据。仓库未包含原始数据集和约 3.6 GB 的伪标签，第一步会在本地重建伪标签。已有权重可直接加载，无需重新训练。

~~~text
datasets/SIDD/
├── SIDD_Medium_Srgb/Data/<scene>/*_NOISY_*.PNG
└── valid_data/
    ├── sidd_v_noisy/*.png
    └── sidd_v_clean/*.png
~~~
