"""Sparse single-view panorama crop dataset with global similarity perturbation and RealFill masks."""

from __future__ import annotations

import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as functional
from PIL import Image
from torch.utils.data import Dataset

from .position import positional_encoding_crop


class SparsePanoramaDataset(Dataset):
    """按同一全局坐标裁出 RGB、有效区、inpaint mask 和位置编码。

    论文的每个 ``x_pano^(i)`` 只含第 i 张 warped reference。这里把每个
    ROI 及其全局左上角分开保存，采样时再放进 512×512 黑色稀疏 crop，
    与物化整张稀疏画布等价，但显著减少磁盘和内存占用。
    """

    def __init__(
        self,
        metadata_path: Path,
        *,
        crop_size: int = 512,
        samples_per_epoch: int = 4096,
        position_channels: int = 12,
        f_min: float = 1.0,
        f_max: float = 50.0,
        perturb: bool = True,
        max_rotation_degrees: float = 3.0,
        max_translation_pixels: int = 24,
        min_scale: float = 0.97,
        max_scale: float = 1.03,
        minimum_valid_fraction: float = 0.01,
    ) -> None:
        self.metadata_path = metadata_path.resolve()
        self.layout_dir = self.metadata_path.parent
        self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        canvas = self.metadata["canvas"]
        self.canvas_height = int(canvas["height"])
        self.canvas_width = int(canvas["width"])
        self.views = self.metadata["views"]
        self.crop_size = crop_size
        self.samples_per_epoch = samples_per_epoch
        self.position_channels = position_channels
        self.f_min = f_min
        self.f_max = f_max
        self.perturb = perturb
        self.max_rotation_degrees = max_rotation_degrees
        self.max_translation_pixels = max_translation_pixels
        self.min_scale = min_scale
        self.max_scale = max_scale
        self.minimum_valid_fraction = minimum_valid_fraction
        if crop_size > self.canvas_height or crop_size > self.canvas_width:
            raise ValueError(
                f"Crop {crop_size} exceeds canvas "
                f"{self.canvas_width}x{self.canvas_height}"
            )
        if not self.views:
            raise ValueError("Layout metadata contains no views")

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, _: int) -> dict[str, torch.Tensor]:
        # 先随机选一张 sparse panorama，再围绕其有效像素随机选 crop。
        # 最多重试 20 次，避免采到几乎全空、无法贡献 valid loss 的区域。
        for _attempt in range(20):
            view_index = random.randrange(len(self.views))
            view = self.views[view_index]
            image, valid = self._load_roi(view)
            transform = self._sample_similarity_transform() if self.perturb else None
            left, top = self._sample_crop_origin(view, valid, transform)
            rgb_crop, valid_crop = self._extract_crop(
                image,
                valid,
                view,
                left,
                top,
                transform,
            )
            valid_crop = (valid_crop >= 0.5).float()
            if float(valid_crop.mean()) < self.minimum_valid_fraction:
                continue
            inpaint_mask = self._make_inpaint_mask(valid_crop)
            # 必须与 RGB 使用相同的全局 crop (left, top)，对应公式 (3)。
            position = positional_encoding_crop(
                canvas_height=self.canvas_height,
                canvas_width=self.canvas_width,
                top=top,
                left=left,
                height=self.crop_size,
                width=self.crop_size,
                channels=self.position_channels,
                f_min=self.f_min,
                f_max=self.f_max,
            )
            return {
                "pixel_values": rgb_crop.mul(2.0).sub(1.0),
                "valid_mask": valid_crop,
                "inpaint_mask": inpaint_mask,
                "position": position,
                "view_index": torch.tensor(view_index, dtype=torch.long),
                "crop_xy": torch.tensor((left, top), dtype=torch.long),
            }
        raise RuntimeError("Failed to sample a crop with sufficient valid pixels")

    def _load_roi(self, view: dict) -> tuple[torch.Tensor, torch.Tensor]:
        with Image.open(self.layout_dir / view["roi_image"]) as image_file:
            image_numpy = np.array(image_file.convert("RGB"), copy=True)
        with Image.open(self.layout_dir / view["valid_mask"]) as mask_file:
            mask_numpy = np.array(mask_file.convert("L"), copy=True)
        image = torch.from_numpy(image_numpy).permute(2, 0, 1).float().div(255.0)
        valid = torch.from_numpy(mask_numpy).unsqueeze(0).float().div(255.0)
        return image, valid

    def _sample_crop_origin(
        self,
        view: dict,
        valid: torch.Tensor,
        transform: np.ndarray | None = None,
    ) -> tuple[int, int]:
        valid_y, valid_x = torch.where(valid[0] >= 0.5)
        if not len(valid_x):
            raise RuntimeError(f"View {view['index']} contains no valid pixels")
        selected = random.randrange(len(valid_x))
        corner_x, corner_y = (int(value) for value in view["corner_canvas"])
        center_x = corner_x + int(valid_x[selected])
        center_y = corner_y + int(valid_y[selected])
        if transform is not None:
            center_x, center_y = (
                transform[:, :2] @ np.array((center_x, center_y), dtype=np.float64)
                + transform[:, 2]
            )
        jitter = self.crop_size // 4
        left = int(round(center_x)) - self.crop_size // 2 + random.randint(-jitter, jitter)
        top = int(round(center_y)) - self.crop_size // 2 + random.randint(-jitter, jitter)
        left = min(max(left, 0), self.canvas_width - self.crop_size)
        top = min(max(top, 0), self.canvas_height - self.crop_size)
        return left, top

    def _extract_crop(
        self,
        image: torch.Tensor,
        valid: torch.Tensor,
        view: dict,
        left: int,
        top: int,
        transform: np.ndarray | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if transform is not None:
            return self._extract_transformed_crop(
                image,
                valid,
                view,
                left,
                top,
                transform,
            )
        rgb_crop = torch.zeros((3, self.crop_size, self.crop_size), dtype=torch.float32)
        valid_crop = torch.zeros((1, self.crop_size, self.crop_size), dtype=torch.float32)
        roi_x, roi_y = (int(value) for value in view["corner_canvas"])
        intersection_left = max(left, roi_x)
        intersection_top = max(top, roi_y)
        intersection_right = min(left + self.crop_size, roi_x + image.shape[-1])
        intersection_bottom = min(top + self.crop_size, roi_y + image.shape[-2])
        if intersection_left >= intersection_right or intersection_top >= intersection_bottom:
            return rgb_crop, valid_crop
        source_x = slice(intersection_left - roi_x, intersection_right - roi_x)
        source_y = slice(intersection_top - roi_y, intersection_bottom - roi_y)
        target_x = slice(intersection_left - left, intersection_right - left)
        target_y = slice(intersection_top - top, intersection_bottom - top)
        rgb_crop[:, target_y, target_x] = image[:, source_y, source_x]
        valid_crop[:, target_y, target_x] = valid[:, source_y, source_x]
        rgb_crop.mul_(valid_crop)
        return rgb_crop, valid_crop

    def _sample_similarity_transform(self) -> np.ndarray:
        """采样作用于整张稀疏全景、发生在 RAND_CROP 之前的变换。"""
        # 论文只公开“random similarity transformation”，未给范围；以下
        # 旋转/平移/缩放默认值均是本复现的显式工程假设。
        angle = random.uniform(
            -self.max_rotation_degrees, self.max_rotation_degrees
        )
        translation = [
            random.randint(
                -self.max_translation_pixels, self.max_translation_pixels
            ),
            random.randint(
                -self.max_translation_pixels, self.max_translation_pixels
            ),
        ]
        scale = random.uniform(self.min_scale, self.max_scale)
        center = (self.canvas_width / 2.0, self.canvas_height / 2.0)
        transform = cv2.getRotationMatrix2D(center, angle, scale)
        transform[:, 2] += np.asarray(translation, dtype=np.float64)
        return transform

    def _extract_transformed_crop(
        self,
        image: torch.Tensor,
        valid: torch.Tensor,
        view: dict,
        left: int,
        top: int,
        transform: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """直接采样“全局 similarity transform 后的 sparse panorama crop”。

        只对目标 512×512 网格做逆映射，避免为每个训练样本物化整张全景。
        变换中心仍是全景中心，所以结果与先变换全局 sparse panorama、再裁剪
        等价，不会像旧实现那样围绕每个随机 crop 的中心各自旋转。
        """
        inverse = cv2.invertAffineTransform(transform)
        output_y, output_x = torch.meshgrid(
            torch.arange(self.crop_size, dtype=torch.float64),
            torch.arange(self.crop_size, dtype=torch.float64),
            indexing="ij",
        )
        destination = torch.stack(
            (
                output_x + float(left),
                output_y + float(top),
                torch.ones_like(output_x),
            ),
            dim=-1,
        )
        inverse_tensor = torch.from_numpy(inverse).to(dtype=torch.float64)
        source_global = destination @ inverse_tensor.T
        roi_x, roi_y = (int(value) for value in view["corner_canvas"])
        source_x = source_global[..., 0] - float(roi_x)
        source_y = source_global[..., 1] - float(roi_y)
        grid = torch.stack(
            (
                (2.0 * (source_x + 0.5) / float(image.shape[-1])) - 1.0,
                (2.0 * (source_y + 0.5) / float(image.shape[-2])) - 1.0,
            ),
            dim=-1,
        ).to(dtype=torch.float32)
        rgb_crop = functional.grid_sample(
            image.unsqueeze(0),
            grid.unsqueeze(0),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        ).squeeze(0)
        valid_crop = functional.grid_sample(
            valid.unsqueeze(0),
            grid.unsqueeze(0),
            mode="nearest",
            padding_mode="zeros",
            align_corners=False,
        ).squeeze(0)
        return rgb_crop.mul(valid_crop), valid_crop

    def _make_inpaint_mask(self, valid: torch.Tensor) -> torch.Tensor:
        # S1.4 指定“random shapes following Tang et al. [RealFill]”。RealFill
        # 的公开实现以全 1 mask 开始，挖去 1..29 个 3%..25% 尺寸的矩形，
        # 再以 50% 概率反转；另有 10% 样本全遮挡。这样同时训练大范围
        # outpainting 与局部 inpainting。旧实现只有少量小形状，导致模型
        # 几乎没有学过推理时的大面积缺失条件。
        if random.random() < 0.1:
            random_tensor = torch.ones_like(valid)
        else:
            random_tensor = torch.ones_like(valid)
            minimum_size = max(1, int(0.03 * self.crop_size))
            maximum_size = max(minimum_size + 1, int(0.25 * self.crop_size))
            margin = max(1, int(0.01 * self.crop_size))
            for _ in range(random.randrange(1, 30)):
                width = random.randrange(minimum_size, maximum_size)
                height = random.randrange(minimum_size, maximum_size)
                x = random.randint(margin, self.crop_size - margin - width)
                y = random.randint(margin, self.crop_size - margin - height)
                random_tensor[:, y : y + height, x : x + width] = 0.0
            if random.random() < 0.5:
                random_tensor = 1.0 - random_tensor
        # ROI 外部也是 outpainting 目标，因此 m=max(random_shapes,1-valid)。
        boundary_mask = 1.0 - valid
        return torch.maximum(random_tensor, boundary_mask)
