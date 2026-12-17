<div align="center">

# PanoGen

### Generative Panoramic Image Stitching

**Unofficial Implementation**

[English](README.md) | [简体中文](README_zh-CN.md)

[CVPRW 2026 Paper](https://openaccess.thecvf.com/content/CVPR2026W/LoViF/html/Tuli_Generative_Panoramic_Image_Stitching_CVPRW_2026_paper.html) · [Visual Results](#visual-results) · [Method](#method) · [Quick Start](#quick-start) · [Citation](#citation)

[![Unofficial Implementation](https://img.shields.io/badge/Implementation-Unofficial-orange.svg)](#)
[![CVPRW 2026](https://img.shields.io/badge/CVPRW%202026-LoViF-blue.svg)](https://openaccess.thecvf.com/content/CVPR2026W/LoViF/html/Tuli_Generative_Panoramic_Image_Stitching_CVPRW_2026_paper.html)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3%2B-ee4c2c.svg)](https://pytorch.org/)

<br/>

<img src="assets/teaser.jpg" width="100%" alt="PanoGen teaser: 8 multi-view photos to 5331x1978 generated panorama">

</div>

> Unofficial PyTorch implementation of *"Generative Panoramic Image Stitching"* (Tuli, Kamali, and Lindell, CVPRW 2026), replacing the AutoStitch frontend with **Pano360** (VGGT-Omega camera estimation and equirectangular projection).

---

## Visual Results

Qualitative results on the 8-view `littleplane_8` scene (`5331 × 1978` dynamic ERP canvas, 3,000 fine-tuning steps, global batch 32, DDPM 50 steps, CFG 1.5, 32 px feathering).

### Anchor Initialization, Composition Modes & Detail Crops

<p align="center">
  <img src="assets/results/littleplane_8_composition.jpg" width="100%" alt="Anchor starting canvas, composition modes, and zoomed detail crops">
</p>

### Dynamic Previews: Panoramic Pan & Little Planet Projection

<p align="center">
  <table>
    <tr>
      <td align="center" width="56%">
        <img src="assets/panorama_demo.gif" width="100%" alt="Horizontal panning preview across the generated 5331x1978 panorama"><br/>
        <em>Panoramic Viewport Pan</em>
      </td>
      <td align="center" width="44%">
        <img src="assets/little_planet_demo.gif" width="88%" alt="Rotating Little Planet stereographic projection of the generated panorama"><br/>
        <em>Little Planet Projection (exact 157° × 58° spherical arc via Pano360)</em>
      </td>
    </tr>
  </table>
</p>

### DDPM Denoising Steps Comparison

<p align="center">
  <img src="assets/results/littleplane_8_steps_sweep.jpg" width="100%" alt="DDPM 10, 30, and 50 steps comparison">
</p>

| DDPM Steps | LoFTR Matches ↑ | Mean L2 ↓ (px) | Median L2 ↓ (px) | Horizontal 16 px Seam Diff (Mean / Max) | Vertical 16 px Seam Diff (Mean / Max) |
|---:|---:|---:|---:|---:|---:|
| 10 | 514 | 23.32 | 17.45 | 1.51 / 3.89 | 2.06 / 3.57 |
| 30 | **534** | **21.19** | 17.10 | **1.33** / 4.94 | 2.39 / 4.57 |
| **50 (Default)** | 517 | 21.49 | **16.48** | 1.72 / 5.43 | **1.57 / 2.96** |

---

## Method

<p align="center">
  <img src="assets/framework.png" width="100%" alt="Original framework figure from Generative Panoramic Image Stitching (CVPRW 2026)">
</p>
<p align="center">
  <em>Framework overview from the original paper (Tuli et al., CVPRW 2026). In this implementation, the geometric warping frontend is powered by <b>Pano360</b>.</em>
</p>

1. **Sparse ERP Layout (`prepare_layout.py`)**: Uses **Pano360 / VGGT-Omega** to estimate camera poses from $N \ge 2$ overlapping views and projects each image independently onto a shared dynamic ERP canvas ($H_{\text{pano}} \times W_{\text{pano}}$). The centermost view is selected as the anchor.
2. **Position-Conditioned Fine-Tuning (`train.py`)**: Replaces Stable Diffusion 2 Inpainting's text encoder with a 12-channel global 2D sinusoidal positional encoding (S1.1) and a trainable `PositionContextEncoder` $E_{\text{ctx}}$ ($512\times 512 \rightarrow 77\times 1024$, S1.2). Training applies global similarity-transform perturbation, RealFill random masks unioned with $1 - m_{\text{valid}}$, latent-space masked conditioning $(1-m)\odot z_{\text{crop}}$, and valid-mask noise MSE loss while updating only self-attention (`attn1`) LoRA, full cross-attention (`attn2`), and $E_{\text{ctx}}$.
3. **Iterative BFS Tiled Outpainting (`generate.py`, `select_seed.py`)**: Initializes the canvas with the single center anchor view and expands outward in BFS order over a uniform $512\times 512$ tile grid (~20% overlap) using DDPM (50 steps), CFG ($s=1.5$, null context $c_{\text{ctx}}=0$), and 32 px feathering. Optionally ranks multiple random seeds using Kornia LoFTR matches (`select_seed.py`).

---

## Installation

### 1. Clone PanoGen and Pano360

PanoGen relies on [**Pano360**](https://github.com/KiMomota/Pano360) for camera estimation and ERP layout export. Clone both repositories side by side:

```bash
git clone https://github.com/KiMomota/PanoGen.git
git clone https://github.com/KiMomota/Pano360.git
```

Place the VGGT-Omega camera checkpoint at `Pano360/model/vggt_omega_1b_512.pt`.

### 2. Install Dependencies

```bash
cd PanoGen
python3 -m venv .venv
source .venv/bin/activate

# Install PyTorch matching your CUDA version (example: CUDA 12.6)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# Install PanoGen dependencies
pip install -r requirements.txt
```

The base diffusion backbone (`sd2-community/stable-diffusion-2-inpainting`, pinned revision `5f74973cbb64c8568780732c17f43eb269d63a0d`) downloads automatically from Hugging Face Hub on first run (VAE, 9-channel UNet, and DDPM scheduler only). Pass `--local-files-only` for offline runs.

---

## Quick Start

### End-to-End (Single Command, 2 GPUs)

```bash
python run_panorama.py \
  --cuda-devices 0 1 \
  --image-folder inputs/littleplane_8 \
  --output-dir outputs/my_scene \
  --pano360-root ../Pano360 \
  --camera-checkpoint ../Pano360/model/vggt_omega_1b_512.pt
```

### Step-by-Step

```bash
# 1. Export per-view sparse ERP layout with Pano360
python prepare_layout.py \
  --image-folder inputs/littleplane_8 \
  --output-dir outputs/my_scene/layout \
  --pano360-root ../Pano360 \
  --checkpoint ../Pano360/model/vggt_omega_1b_512.pt

# 2. Scene-specific fine-tuning (global batch 32 = per_device × num_gpus × grad_accum)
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

# 3. Iterative BFS tiled panorama generation
CUDA_VISIBLE_DEVICES=0 python generate.py \
  --metadata outputs/my_scene/layout/metadata.json \
  --checkpoint outputs/my_scene/checkpoints/checkpoint-final.pt \
  --output outputs/my_scene/results/panorama.png \
  --steps 50 --overlap 0.2 --guidance-scale 1.5 --feather-radius 32 --seed 1236

# 4. (Optional) Multi-seed LoFTR selection
CUDA_VISIBLE_DEVICES=0 python select_seed.py \
  --reference /path/to/reference_pano.jpg \
  --metadata outputs/my_scene/layout/metadata.json \
  --generated outputs/my_scene/results/seed_*.png \
  --output-json outputs/my_scene/results/loftr_selection.json
```

See [`scripts/run_pipeline.sh`](scripts/run_pipeline.sh) for a configurable multi-seed bash script, or run `python <script>.py --help` for all options.

### Unit Tests

```bash
PYTHONPATH=. python -m unittest discover -s tests -v
```

---

## Project Structure

```text
PanoGen/
├── prepare_layout.py     # Stage 1: Pano360 sparse ERP layout export
├── train.py              # Stage 2: Position-aware SD2 Inpainting fine-tuning
├── generate.py           # Stage 3: Outward BFS overlapping tile outpainting
├── select_seed.py        # Stage 3b: LoFTR multi-seed ranking
├── run_panorama.py       # End-to-end 2-GPU runner
├── panogen/              # Core library (layout, position, E_ctx, dataset, diffusion, inference, seed_selection)
├── scripts/              # run_pipeline.sh
├── assets/               # Teaser, framework figure, results, panning & Little Planet GIFs
└── tests/                # Core unit tests
```

---

## Citation

If you find this work useful, please cite the original paper and Pano360:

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

## License

The license for this repository is pending confirmation by the repository owner. Third-party models remain under their respective licenses (Stable Diffusion 2 Inpainting: CreativeML Open RAIL++-M; VGGT-Omega via Pano360: Meta Non-Commercial Research License).
