<div align="center">

# PanoGen

### Generative Panoramic Image Stitching

**非官方实现（Unofficial Implementation）**

[English](README.md) | [简体中文](README_zh-CN.md)

[CVPRW 2026 论文](https://openaccess.thecvf.com/content/CVPR2026W/LoViF/html/Tuli_Generative_Panoramic_Image_Stitching_CVPRW_2026_paper.html) · [效果展示](#效果展示) · [方法与实现](#方法与实现) · [快速开始](#快速开始) · [引用](#引用)

[![Unofficial Implementation](https://img.shields.io/badge/Implementation-Unofficial-orange.svg)](#)
[![CVPRW 2026](https://img.shields.io/badge/CVPRW%202026-LoViF-blue.svg)](https://openaccess.thecvf.com/content/CVPR2026W/LoViF/html/Tuli_Generative_Panoramic_Image_Stitching_CVPRW_2026_paper.html)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3%2B-ee4c2c.svg)](https://pytorch.org/)

<br/>

<img src="assets/teaser.jpg" width="100%" alt="PanoGen 主图：8 张多视角照片生成 5331x1978 全景图">

</div>

> 论文 *"Generative Panoramic Image Stitching"*（Tuli, Kamali, Lindell, CVPRW 2026）的非官方 PyTorch 实现，前端几何配准与投影由 **Pano360**（VGGT-Omega 相机估计与 ERP 投影）驱动。

---

## 效果展示

以下为 8 视图峡谷场景 `littleplane_8` 上的真实生成结果（动态 ERP 画布 `5331 × 1978`，微调 3,000 步，全局 batch 32，DDPM 50 步，CFG 1.5，32 px 羽化）。

### 推理初态、合成模式与外扩细节放大

<p align="center">
  <img src="assets/results/littleplane_8_composition.jpg" width="100%" alt="Anchor 初态、合成模式与局部外扩细节放大对比">
</p>

### 动态展示：全景视窗平移与小行星投影

<p align="center">
  <table>
    <tr>
      <td align="center" width="56%">
        <img src="assets/panorama_demo.gif" width="100%" alt="5331x1978 生成全景图的水平平移预览"><br/>
        <em>全景视窗平移预览</em>
      </td>
      <td align="center" width="44%">
        <img src="assets/little_planet_demo.gif" width="88%" alt="生成全景图的小行星立体投影旋转展示"><br/>
        <em>小行星投影（基于 Pano360 真实 157° × 58° 球面坐标）</em>
      </td>
    </tr>
  </table>
</p>

### DDPM 去噪步数对比

<p align="center">
  <img src="assets/results/littleplane_8_steps_sweep.jpg" width="100%" alt="DDPM 10、30、50 步对比">
</p>

| DDPM 步数 | LoFTR 匹配数 ↑ | Mean L2 ↓ (px) | Median L2 ↓ (px) | 横向 16 px 边带差（均值 / 最大） | 纵向 16 px 边带差（均值 / 最大） |
|---:|---:|---:|---:|---:|---:|
| 10 | 514 | 23.32 | 17.45 | 1.51 / 3.89 | 2.06 / 3.57 |
| 30 | **534** | **21.19** | 17.10 | **1.33** / 4.94 | 2.39 / 4.57 |
| **50（默认）** | 517 | 21.49 | **16.48** | 1.72 / 5.43 | **1.57 / 2.96** |

---

## 方法与实现

<p align="center">
  <img src="assets/framework.png" width="100%" alt="Generative Panoramic Image Stitching (CVPRW 2026) 原论文方法框架图">
</p>
<p align="center">
  <em>原论文方法框架图（Tuli et al., CVPRW 2026）。本实现中前端几何配准与投影模块由 <b>Pano360</b> 实现。</em>
</p>

1. **稀疏 ERP 布局导出（`prepare_layout.py`）**：调用 **Pano360 / VGGT-Omega** 对 $N \ge 2$ 张重叠多视角图像估计相机位姿，并将每张图独立投影至公共动态 ERP 画布（$H_{\text{pano}} \times W_{\text{pano}}$），选取最靠近画布中心的视图作为 Anchor。
2. **位置条件场景微调（`train.py`）**：以 12 通道全局二维正弦位置编码（S1.1）和可训练的 `PositionContextEncoder` $E_{\text{ctx}}$（$512\times 512 \rightarrow 77\times 1024$，S1.2）替代 SD2 Inpainting 的文本编码器。训练时施加全局相似变换扰动、RealFill 随机掩码与 $1 - m_{\text{valid}}$ 的并集、latent 空间条件 $(1-m)\odot z_{\text{crop}}$ 及有效区噪声 MSE 损失，仅微调 Self-Attention（`attn1`）LoRA、全参数 Cross-Attention（`attn2`）与 $E_{\text{ctx}}$。
3. **由内向外 BFS 分块外扩（`generate.py`、`select_seed.py`）**：推理从仅含单张中心 Anchor 的画布出发，在均匀 $512\times 512$ 重叠网格（约 20% 重叠）上按距 Anchor 质心由近到远的 BFS 顺序执行 50 步 DDPM 与 CFG（$s=1.5$、空条件 $c_{\text{ctx}}=0$），并以 32 px 羽化融合；可选通过 `select_seed.py` 使用 Kornia LoFTR 对多个随机种子排序选优。

---

## 环境安装

### 1. 克隆 PanoGen 与 Pano360 仓库

本项目依赖 [**Pano360**](https://github.com/KiMomota/Pano360) 仓库进行相机估计与 ERP 投影，请将两个仓库并列克隆：

```bash
git clone https://github.com/KiMomota/PanoGen.git
git clone https://github.com/KiMomota/Pano360.git
```

并将 VGGT-Omega 相机权重放置于 `Pano360/model/vggt_omega_1b_512.pt`。

### 2. 安装依赖

```bash
cd PanoGen
python3 -m venv .venv
source .venv/bin/activate

# 按本机 CUDA 版本安装 PyTorch（示例：CUDA 12.6）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# 安装核心依赖
pip install -r requirements.txt
```

基础扩散模型（`sd2-community/stable-diffusion-2-inpainting`，固定 revision `5f74973cbb64c8568780732c17f43eb269d63a0d`）在首次运行时自动从 Hugging Face Hub 下载（仅下载 VAE、9 通道 UNet 与 DDPM scheduler）；本地缓存后可加 `--local-files-only` 离线运行。

---

## 快速开始

### 一键端到端运行（双卡）

```bash
python run_panorama.py \
  --cuda-devices 0 1 \
  --image-folder inputs/littleplane_8 \
  --output-dir outputs/my_scene \
  --pano360-root ../Pano360 \
  --camera-checkpoint ../Pano360/model/vggt_omega_1b_512.pt
```

### 分步运行

```bash
# 1. 使用 Pano360 导出逐视图稀疏 ERP 布局
python prepare_layout.py \
  --image-folder inputs/littleplane_8 \
  --output-dir outputs/my_scene/layout \
  --pano360-root ../Pano360 \
  --checkpoint ../Pano360/model/vggt_omega_1b_512.pt

# 2. 单场景位置感知微调（全局 batch 32 = 每卡 batch × GPU 数 × 梯度累积）
CUDA_VISIBLE_DEVICES=0,1 accelerate launch --num_processes 2 \
  train.py \
  --metadata outputs/my_scene/layout/metadata.json \
  --output-dir outputs/my_scene/checkpoints \
  --model sd2-community/stable-diffusion-2-inpainting \
  --model-revision 5f74973cbb64c8568780732c17f43eb269d63a0d \
  --max-train-steps 4000 \
  --per-device-batch-size 16 \
  --gradient-accumulation-steps 1 \
  --mixed-precision fp16 \
  --gradient-checkpointing

# 3. 有序 BFS 分块外扩生成全景图
CUDA_VISIBLE_DEVICES=0 python generate.py \
  --metadata outputs/my_scene/layout/metadata.json \
  --checkpoint outputs/my_scene/checkpoints/checkpoint-final.pt \
  --output outputs/my_scene/results/panorama.png \
  --steps 50 --overlap 0.2 --guidance-scale 1.5 --feather-radius 32 --seed 1236

# 4. （可选）多 Seed LoFTR 选优
CUDA_VISIBLE_DEVICES=0 python select_seed.py \
  --reference /path/to/reference_pano.jpg \
  --metadata outputs/my_scene/layout/metadata.json \
  --generated outputs/my_scene/results/seed_*.png \
  --output-json outputs/my_scene/results/loftr_selection.json
```

完整多 Seed 批处理脚本见 [`scripts/run_pipeline.sh`](scripts/run_pipeline.sh)，详细参数可通过 `python <script>.py --help` 查看。

### 单元测试

```bash
PYTHONPATH=. python -m unittest discover -s tests -v
```

---

## 目录结构

```text
PanoGen/
├── prepare_layout.py     # 阶段 1：Pano360 稀疏 ERP 布局导出
├── train.py              # 阶段 2：位置感知 SD2 Inpainting 单场景微调
├── generate.py           # 阶段 3：由内向外 BFS 重叠分块外扩
├── select_seed.py        # 阶段 3b：LoFTR 多 Seed 选优
├── run_panorama.py       # 双卡一键端到端脚本
├── panogen/              # 核心包（layout、position、E_ctx、dataset、diffusion、inference、seed_selection）
├── scripts/              # run_pipeline.sh
├── assets/               # Teaser 主图、原论文框架图、效果对比图、平移与小行星投影 GIF
└── tests/                # 核心单元测试
```

---

## 引用

如果本项目对您的研究有帮助，请引用原论文与 Pano360：

```bibtex
@InProceedings{Tuli_2026_CVPRW,
    author    = {Tuli, Mathieu and Kamali, Kaveh and Lindell, David B.},
    title     = {Generative Panoramic Image Stitching},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) Workshops},
    year      = {2026}
}
```

```bibtex
@inproceedings{zhu2026pano360,
    title     = {Pano360: Perspective to Panoramic Vision with Geometric Consistency},
    author    = {Zhu, Zhengdong and Xue, Weiyi and Yang, Zuyuan and Zhou, Wenlve and Zhou, Zhiheng},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
    pages     = {7600--7609},
    year      = {2026}
}
```

---

## 许可证

本仓库许可证待项目所有者最终指定。第三方基础模型遵循其原有许可（Stable Diffusion 2 Inpainting：CreativeML Open RAIL++-M；VGGT-Omega：Meta 非商业研究许可）。
