"""Pano360 / VGGT-Omega frontend layout exporter for per-view sparse ERP panoramas."""

from __future__ import annotations

import gc
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image


LOGGER = logging.getLogger(__name__)


def export_pano360_layout(
    *,
    image_folder: Path,
    output_dir: Path,
    pano360_root: Path,
    checkpoint: Path,
    device_name: str = "cuda",
    image_resolution: int = 256,
    preprocess_mode: str = "balanced",
) -> Path:
    """用 Pano360 估计相机并保存独立 ERP warped ROI、mask 和坐标。

    这是用户指定的前端替换：论文使用 SIFT+homography+cylindrical warp；
    此处使用 Pano360/VGGT-Omega 相机估计和 ERP 投影。论文训练需要的是
    每张图各自的 sparse panorama，因此不运行 seam、曝光补偿或 blending。
    """
    pano360_root = pano360_root.resolve()
    if str(pano360_root) not in sys.path:
        sys.path.insert(0, str(pano360_root))

    from pano360.camera import decode_cameras
    from pano360.io import discover_images, load_rgb_images, preprocess_images
    from pano360.model import (
        load_camera_model,
        predict_camera_poses,
        release_device_memory,
        resolve_device,
    )
    from pano360.stitching.projection import warp_images

    # Pano360 自动发现目录内全部支持格式，因此 N 不写死，可接收随机张数。
    image_paths = discover_images(image_folder)
    images = load_rgb_images(image_paths)
    model_batch = preprocess_images(
        images, mode=preprocess_mode, image_resolution=image_resolution
    )
    device = resolve_device(device_name)
    LOGGER.info(
        "Pano360 camera inference: %d images, tensor=%s, device=%s",
        len(images),
        tuple(model_batch.images.shape),
        device,
    )
    model = load_camera_model(checkpoint, device)
    predictions = predict_camera_poses(model, model_batch.images, device)
    cameras = decode_cameras(
        predictions,
        model_size_hw=tuple(model_batch.images.shape[-2:]),
        transforms=model_batch.transforms,
        share_intrinsics=False,
        for_bundle_adjustment=False,
    )
    del predictions, model_batch, model
    release_device_memory(device)

    warped = warp_images(
        images,
        cameras,
        "erp",
        device,
    )
    # Hpano/Wpano 来自 Pano360 所有 warped ROI 的实际包围框；ERP 不再
    # 带固定 2:1 canvas_override，画布会随输入图像及相机姿态自然变化。
    left, top, canvas_width, canvas_height = warped.canvas_roi
    output_dir.mkdir(parents=True, exist_ok=True)
    roi_dir = output_dir / "warped_rois"
    mask_dir = output_dir / "valid_masks"
    roi_dir.mkdir(exist_ok=True)
    mask_dir.mkdir(exist_ok=True)

    view_records: list[dict] = []
    centroids: list[tuple[float, float]] = []
    # 关键：逐视图独立保存，不能把粗融合图当作所有训练样本。论文的训练
    # 集合是 {x_pano^(i)}，每个稀疏 panorama 只包含一张 warped reference。
    for index, (path, image, mask, corner, size, camera) in enumerate(
        zip(
            image_paths,
            warped.images,
            warped.masks,
            warped.corners,
            warped.sizes,
            warped.cameras,
        )
    ):
        roi_name = f"view_{index:04d}.png"
        mask_name = f"view_{index:04d}.png"
        mask_numpy = (
            mask.squeeze(0).float().clamp(0, 1).mul(255).round().byte().cpu().numpy()
        )
        image_numpy = (
            image.float()
            .clamp(0, 1)
            .mul(mask.float())
            .mul(255)
            .round()
            .byte()
            .permute(1, 2, 0)
            .cpu()
            .numpy()
        )
        Image.fromarray(image_numpy, mode="RGB").save(roi_dir / roi_name)
        Image.fromarray(mask_numpy, mode="L").save(mask_dir / mask_name)

        nonzero_y, nonzero_x = np.nonzero(mask_numpy > 127)
        if len(nonzero_x):
            valid_left = int(nonzero_x.min())
            valid_top = int(nonzero_y.min())
            valid_right = int(nonzero_x.max()) + 1
            valid_bottom = int(nonzero_y.max()) + 1
            centroid_x = float(corner[0] - left + nonzero_x.mean())
            centroid_y = float(corner[1] - top + nonzero_y.mean())
        else:
            valid_left = 0
            valid_top = 0
            valid_right = int(size[0])
            valid_bottom = int(size[1])
            centroid_x = float(corner[0] - left + size[0] / 2)
            centroid_y = float(corner[1] - top + size[1] / 2)
        centroids.append((centroid_x, centroid_y))
        view_records.append(
            {
                "index": index,
                "source": str(path.resolve()),
                "roi_image": str((roi_dir / roi_name).relative_to(output_dir)),
                "valid_mask": str((mask_dir / mask_name).relative_to(output_dir)),
                "corner_global": [int(corner[0]), int(corner[1])],
                "corner_canvas": [int(corner[0] - left), int(corner[1] - top)],
                "size": [int(size[0]), int(size[1])],
                "valid_bbox_roi": [
                    valid_left,
                    valid_top,
                    valid_right - valid_left,
                    valid_bottom - valid_top,
                ],
                "centroid_canvas": [centroid_x, centroid_y],
                "camera": {
                    "focal": float(camera.focal),
                    "ppx": float(camera.ppx),
                    "ppy": float(camera.ppy),
                    "aspect": float(camera.aspect),
                    "rotation": np.asarray(camera.R).tolist(),
                },
            }
        )

    # 论文从居中的 warped reference 开始生成。Pano360 不暴露 AutoStitch
    # 的“注册中心图”概念，故选择有效区质心最接近画布中心的视图作为 anchor。
    center = np.asarray([canvas_width / 2.0, canvas_height / 2.0])
    distances = [
        float(np.linalg.norm(np.asarray(centroid) - center)) for centroid in centroids
    ]
    anchor_index = int(np.argmin(distances))

    metadata = {
        "version": 1,
        "backend": "Pano360",
        "image_folder": str(image_folder.resolve()),
        "pano360_root": str(pano360_root),
        "checkpoint": str(checkpoint.resolve()),
        "projection": warped.projection,
        "image_resolution": image_resolution,
        "preprocess_mode": preprocess_mode,
        "panorama_size_source": "Pano360 warped ROI bounds",
        "canvas": {
            "global_roi": [left, top, canvas_width, canvas_height],
            "height": canvas_height,
            "width": canvas_width,
        },
        "anchor_index": anchor_index,
        "views": view_records,
    }
    metadata_path = output_dir / "metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    LOGGER.info(
        "Saved Pano360 layout to %s; canvas=%dx%d; anchor=%d",
        output_dir,
        canvas_width,
        canvas_height,
        anchor_index,
    )
    del warped, images
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return metadata_path
