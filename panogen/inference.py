"""Iterative BFS overlapping tile outpainting for position-aware panorama synthesis (Paper Section 3.4)."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as functional
from PIL import Image
from tqdm.auto import tqdm

from .context_encoder import PositionContextEncoder
from .diffusion import (
    configure_paper_finetuning,
    load_backbone,
    load_checkpoint,
)
from .position import positional_encoding_crop


LOGGER = logging.getLogger(__name__)


def generate_panorama(
    *,
    metadata_path: Path,
    checkpoint_path: Path,
    output_path: Path,
    model_name_or_path: str | None = None,
    device_name: str = "cuda",
    dtype: torch.dtype = torch.float16,
    tile_size: int = 512,
    overlap: float = 0.2,
    num_inference_steps: int = 50,
    guidance_scale: float = 1.5,
    seed: int = 0,
    feather_radius: int = 32,
    composition_mode: str = "generated_only",
    anchor_index: int | None = None,
    local_files_only: bool = False,
    progress_dir: Path | None = None,
) -> Path:
    metadata_path = metadata_path.resolve()
    layout_dir = metadata_path.parent
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    checkpoint_header = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False
    )
    configuration = checkpoint_header["configuration"]
    canvas_height = int(metadata["canvas"]["height"])
    canvas_width = int(metadata["canvas"]["width"])
    _validate_checkpoint_canvas(
        configuration=configuration,
        canvas_height=canvas_height,
        canvas_width=canvas_width,
    )
    model_name_or_path = model_name_or_path or configuration["model"]
    position_channels = int(configuration["position_channels"])
    f_min = float(configuration.get("f_min", 1.0))
    f_max = float(configuration.get("f_max", 50.0))
    lora_rank = int(configuration["lora_rank"])
    lora_alpha = int(configuration.get("lora_alpha", lora_rank))
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    vae, unet, scheduler = load_backbone(
        model_name_or_path,
        dtype=dtype,
        local_files_only=local_files_only,
        revision=configuration.get("model_revision"),
    )
    configure_paper_finetuning(
        unet, lora_rank=lora_rank, lora_alpha=lora_alpha
    )
    context_encoder = PositionContextEncoder(input_channels=position_channels)
    load_checkpoint(
        checkpoint_path, unet=unet, context_encoder=context_encoder
    )
    vae.to(device=device, dtype=dtype).eval()
    unet.to(device=device, dtype=dtype).eval().requires_grad_(False)
    context_encoder.to(device=device, dtype=dtype).eval().requires_grad_(False)

    trained_crop_size = int(configuration.get("crop_size", 512))
    if tile_size != trained_crop_size:
        raise ValueError(
            f"Tile size {tile_size} does not match the trained crop size "
            f"{trained_crop_size}"
        )
    if tile_size > canvas_height or tile_size > canvas_width:
        raise ValueError("Tile size exceeds the panorama canvas")
    anchor_index = (
        int(metadata["anchor_index"]) if anchor_index is None else int(anchor_index)
    )
    # 论文从“位于画布中心的一张稀疏全景”出发，而不是从多图粗融合结果
    # 出发。Pano360 仅替代前端配准，因此这里仍只放置一个 anchor view。
    canvas, generated = _anchor_canvas(layout_dir, metadata, anchor_index)
    if composition_mode not in {"generated_only", "legacy"}:
        raise ValueError(f"Unsupported composition mode: {composition_mode}")
    anchor_canvas = canvas.copy()
    anchor_mask = generated.copy()
    if composition_mode == "generated_only":
        # Keep source RGB only for the anchor. Every other final pixel is a
        # weighted combination of decoded diffusion tiles, including overlap.
        generated_sum = np.zeros_like(canvas, dtype=np.float32)
        generated_weight = np.zeros(canvas.shape[:2], dtype=np.float32)
        tile_weight = _tile_feather_weight(tile_size, feather_radius)
    anchor_record = metadata["views"][anchor_index]
    anchor_center = tuple(float(value) for value in anchor_record["centroid_canvas"])
    tiles = _tile_boxes(canvas_height, canvas_width, tile_size, overlap)
    x_positions = sorted({box[0] for box in tiles})
    y_positions = sorted({box[1] for box in tiles})
    pending = list(tiles)
    generator = torch.Generator(device=device).manual_seed(seed)
    latent_scale = float(vae.config.scaling_factor)
    scheduler.set_timesteps(num_inference_steps, device=device)
    if progress_dir is not None:
        progress_dir.mkdir(parents=True, exist_ok=True)
        Image.fromarray(canvas).save(progress_dir / "tile_000_anchor.png")

    progress = tqdm(total=len(tiles), desc="outpainting tiles")
    tile_counter = 0
    while pending:
        # 补充材料 S1.9：按距 anchor 质心由近到远、以 BFS 方式扩散。
        # 因而优先选择与已生成区域相交的 tile，再比较几何距离。
        available = [
            box
            for box in pending
            if generated[
                box[1] : box[1] + box[3],
                box[0] : box[0] + box[2],
            ].any()
        ]
        candidates = available if available else pending
        box = min(
            candidates,
            key=lambda item: _box_distance(item, anchor_center),
        )
        pending.remove(box)
        left, top, width, height = box
        current_mask = generated[top : top + height, left : left + width]
        # 与训练掩码语义一致：m=1 表示待生成，m=0 表示已知参考区域。
        # ``unknown`` 是画布真正尚未生成的区域，供最终 feather/composite
        # 使用。扩散条件的 hard mask 需要再向已知重叠区内扩一段：模型常在
        # hard-mask 边缘产生暗像素；把该边缘移入已有内容，再按原始边界
        # feather，暗边会落在 alpha=0 一侧，而不会被写进最终画布。
        unknown = (~current_mask).astype(np.float32)
        if unknown.max() <= 0:
            progress.update(1)
            continue
        conditioning_known = _erode_known_mask(current_mask, feather_radius)
        conditioning_unknown = (~conditioning_known).astype(np.float32)
        image_tile = canvas[top : top + height, left : left + width]
        generated_tile = _denoise_tile(
            image_tile=image_tile,
            unknown_mask=conditioning_unknown,
            top=top,
            left=left,
            canvas_height=canvas_height,
            canvas_width=canvas_width,
            position_channels=position_channels,
            f_min=f_min,
            f_max=f_max,
            vae=vae,
            unet=unet,
            context_encoder=context_encoder,
            scheduler=scheduler,
            generator=generator,
            device=device,
            dtype=dtype,
            latent_scale=latent_scale,
            guidance_scale=guidance_scale,
        )
        if composition_mode == "generated_only":
            ys, xs = slice(top, top + height), slice(left, left + width)
            _accumulate_generated_tile(
                generated_sum, generated_weight, generated_tile,
                tile_weight, top=top, left=left,
            )
            weights = generated_weight[ys, xs]
            canvas[ys, xs] = np.clip(
                generated_sum[ys, xs] / np.maximum(weights[..., None], 1e-8) * 255,
                0, 255,
            ).round().astype(np.uint8)
            anchor_here = anchor_mask[ys, xs]
            canvas[ys, xs][anchor_here] = anchor_canvas[ys, xs][anchor_here]
        else:
            # Historical implementation: preserves previous canvas pixels
            # beyond the 32 px feather band inside the known overlap.
            alpha = _feather_mask(unknown, feather_radius)
            existing = image_tile.astype(np.float32) / 255.0
            composed = existing * (1.0 - alpha[..., None]) + generated_tile * alpha[..., None]
            canvas[top : top + height, left : left + width] = np.clip(
                composed * 255.0, 0, 255
            ).round().astype(np.uint8)
        generated[top : top + height, left : left + width] = True
        tile_counter += 1
        if progress_dir is not None:
            Image.fromarray(canvas).save(
                progress_dir / f"tile_{tile_counter:03d}.jpg",
                quality=92,
            )
        progress.update(1)
    progress.close()

    if composition_mode == "generated_only" and np.any((~anchor_mask) & (generated_weight <= 0)):
        raise RuntimeError("Some non-anchor panorama pixels received no generated tile")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas, mode="RGB").save(output_path)
    mask_path = output_path.with_name(f"{output_path.stem}_generated_mask.png")
    Image.fromarray(generated.astype(np.uint8) * 255, mode="L").save(mask_path)
    if composition_mode == "generated_only":
        Image.fromarray(anchor_mask.astype(np.uint8) * 255, mode="L").save(
            output_path.with_name(f"{output_path.stem}_anchor_mask.png")
        )
    # 每张结果保存完整推理参数。论文未公开 sigma/羽化半径，因此不能只靠
    # 文件名猜测实验设置。
    generation_configuration = {
        "metadata": str(metadata_path),
        "checkpoint": str(checkpoint_path.resolve()),
        "model": model_name_or_path,
        "model_revision": configuration.get("model_revision"),
        "canvas": {"height": canvas_height, "width": canvas_width},
        "anchor_index": anchor_index,
        "tile_size": tile_size,
        "overlap": overlap,
        # ``overlap`` 是论文指定的目标值；任意 Pano360 动态画布通常不能被
        # 固定 512 tile 整除，因此同时记录最终均匀网格的真实重叠量。
        "tile_grid": {
            "columns": len(x_positions),
            "rows": len(y_positions),
            "x_positions": x_positions,
            "y_positions": y_positions,
            "horizontal_overlaps_pixels": _adjacent_overlaps(
                x_positions, tile_size
            ),
            "vertical_overlaps_pixels": _adjacent_overlaps(
                y_positions, tile_size
            ),
        },
        "num_inference_steps": num_inference_steps,
        "guidance_scale": guidance_scale,
        "seed": seed,
        "latent_initialization": (
            "paper Section 3.1 reverse-process prior: "
            "Gaussian noise * scheduler.init_noise_sigma"
        ),
        "feather_radius": feather_radius,
        "conditioning_mask_expansion": feather_radius,
        "composition_mode": composition_mode,
        "source_pixel_policy": (
            "anchor RGB only; all non-anchor final pixels are feather-weighted diffusion tile outputs"
            if composition_mode == "generated_only" else "historical canvas overwrite"
        ),
    }
    config_path = output_path.with_name(
        f"{output_path.stem}_generation.json"
    )
    config_path.write_text(
        json.dumps(generation_configuration, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    LOGGER.info("Generated panorama saved to %s", output_path)
    return output_path


def _validate_checkpoint_canvas(
    *,
    configuration: dict,
    canvas_height: int,
    canvas_width: int,
) -> None:
    """拒绝把按另一套 Pano360 画布训练的权重用于当前位置编码。"""
    checkpoint_canvas = configuration.get("canvas")
    if checkpoint_canvas is None:
        # 兼容尺寸字段加入前生成的 checkpoint：从其训练 metadata 读取。
        training_metadata = configuration.get("metadata")
        if training_metadata:
            training_metadata_path = Path(training_metadata)
            if training_metadata_path.is_file():
                training_layout = json.loads(
                    training_metadata_path.read_text(encoding="utf-8")
                )
                checkpoint_canvas = training_layout.get("canvas")
    if checkpoint_canvas is None:
        raise ValueError(
            "Checkpoint does not record its Pano360 panorama size; retrain it "
            "with the current layout before inference"
        )
    checkpoint_size = (
        int(checkpoint_canvas["height"]),
        int(checkpoint_canvas["width"]),
    )
    requested_size = (canvas_height, canvas_width)
    if checkpoint_size != requested_size:
        raise ValueError(
            "Checkpoint/layout panorama size mismatch: checkpoint was trained "
            f"for {checkpoint_size[1]}x{checkpoint_size[0]}, but Pano360 layout "
            f"is {requested_size[1]}x{requested_size[0]}; regenerate training "
            "data and retrain instead of rescaling the panorama"
        )


@torch.inference_mode()
def _denoise_tile(
    *,
    image_tile: np.ndarray,
    unknown_mask: np.ndarray,
    top: int,
    left: int,
    canvas_height: int,
    canvas_width: int,
    position_channels: int,
    f_min: float,
    f_max: float,
    vae,
    unet,
    context_encoder,
    scheduler,
    generator: torch.Generator,
    device: torch.device,
    dtype: torch.dtype,
    latent_scale: float,
    guidance_scale: float,
) -> np.ndarray:
    image = (
        torch.from_numpy(np.ascontiguousarray(image_tile))
        .permute(2, 0, 1)
        .unsqueeze(0)
        .to(device=device, dtype=dtype)
        .div(127.5)
        .sub(1.0)
    )
    mask = (
        torch.from_numpy(unknown_mask)
        .unsqueeze(0)
        .unsqueeze(0)
        .to(device=device, dtype=dtype)
    )
    # 推理采用确定性的 posterior mode；训练阶段则按 SD 习惯从 posterior
    # 采样。二者都使用 VAE 配置中的 scaling_factor。
    image_latents = vae.encode(image).latent_dist.mode() * latent_scale
    latent_size = image_latents.shape[-2:]
    mask_latent = functional.interpolate(mask, size=latent_size, mode="nearest")
    # 论文式 (1-m)⊙z：先编码完整 crop，再在 latent 空间施加 mask。
    # 不能替换为“像素域先遮挡、再单独编码”，否则不再对应公式 (3)/(S1)。
    masked_image_latents = (1.0 - mask_latent) * image_latents
    position = positional_encoding_crop(
        canvas_height=canvas_height,
        canvas_width=canvas_width,
        top=top,
        left=left,
        height=image_tile.shape[0],
        width=image_tile.shape[1],
        channels=position_channels,
        f_min=f_min,
        f_max=f_max,
        device=device,
        dtype=dtype,
    ).unsqueeze(0)
    # E_ctx 输出 B×77×1024，直接替代 SD2.1 的文本条件。
    context = context_encoder(position)
    # 论文第 3.5 节的 classifier-free guidance：无条件分支令 c_ctx=0。
    null_context = torch.zeros_like(context)

    noise = torch.randn(
        masked_image_latents.shape,
        generator=generator,
        device=device,
        dtype=dtype,
    )
    # 正文 3.1 明确反向扩散从 z_T~N(0,I) 开始。Algorithm 1 另写成
    # E_SD(x_pano[b])+epsilon，却没有给出 sigma；实测该写法会把稀疏
    # 全景的黑色未知区注入 z_T，导致内容失真。参考图已经通过后面的
    # 9 通道 inpainting 条件传入，因此初始 latent 只保留标准高斯噪声。
    latents = _initialize_gaussian_latents(noise, scheduler)
    timesteps = scheduler.timesteps
    for timestep in timesteps:
        latent_input = torch.cat((latents, latents), dim=0)
        latent_input = scheduler.scale_model_input(latent_input, timestep)
        model_input = torch.cat(
            (
                latent_input,
                mask_latent.repeat(2, 1, 1, 1),
                masked_image_latents.repeat(2, 1, 1, 1),
            ),
            dim=1,
        )
        # 9 通道 UNet 输入依次为 [z_t(4), m(1), (1-m)⊙z_crop(4)]。
        predicted = unet(
            model_input,
            timestep,
            encoder_hidden_states=torch.cat((null_context, context), dim=0),
        ).sample
        unconditional, conditional = predicted.chunk(2)
        # CFG = eps_uncond + s * (eps_cond - eps_uncond)，论文 s=1.5。
        predicted = unconditional + guidance_scale * (conditional - unconditional)
        latents = scheduler.step(
            predicted, timestep, latents, generator=generator
        ).prev_sample

    decoded = vae.decode(latents / latent_scale).sample
    return (
        decoded.add(1.0)
        .div(2.0)
        .clamp(0.0, 1.0)
        .squeeze(0)
        .permute(1, 2, 0)
        .float()
        .cpu()
        .numpy()
    )


def _initialize_gaussian_latents(
    noise: torch.Tensor,
    scheduler,
) -> torch.Tensor:
    """按正文 3.1 构造反向扩散的标准高斯初态。"""
    return noise * scheduler.init_noise_sigma


def _anchor_canvas(
    layout_dir: Path,
    metadata: dict,
    anchor_index: int,
) -> tuple[np.ndarray, np.ndarray]:
    canvas_height = int(metadata["canvas"]["height"])
    canvas_width = int(metadata["canvas"]["width"])
    if not 0 <= anchor_index < len(metadata["views"]):
        raise IndexError(f"Invalid anchor view index: {anchor_index}")
    record = metadata["views"][anchor_index]
    with Image.open(layout_dir / record["roi_image"]) as image_file:
        roi = np.array(image_file.convert("RGB"), copy=True)
    with Image.open(layout_dir / record["valid_mask"]) as mask_file:
        mask = np.array(mask_file.convert("L"), copy=True) > 127
    canvas = np.zeros((canvas_height, canvas_width, 3), dtype=np.uint8)
    generated = np.zeros((canvas_height, canvas_width), dtype=bool)
    left, top = (int(value) for value in record["corner_canvas"])
    src_x = max(0, -left)
    src_y = max(0, -top)
    dst_x = max(0, left)
    dst_y = max(0, top)
    width = min(roi.shape[1] - src_x, canvas_width - dst_x)
    height = min(roi.shape[0] - src_y, canvas_height - dst_y)
    if width <= 0 or height <= 0:
        raise RuntimeError("Anchor view does not intersect the panorama canvas")
    roi_crop = roi[src_y : src_y + height, src_x : src_x + width]
    mask_crop = mask[src_y : src_y + height, src_x : src_x + width]
    destination = canvas[dst_y : dst_y + height, dst_x : dst_x + width]
    destination[mask_crop] = roi_crop[mask_crop]
    generated[dst_y : dst_y + height, dst_x : dst_x + width][mask_crop] = True
    return canvas, generated


def _erode_known_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    """只沿 tile 内的 unknown/known 界面把 hard-mask 边界移入已知区。"""
    known = mask.astype(bool)
    if radius <= 0 or not known.any() or known.all():
        return known.copy()
    # 不能用普通 morphology erosion：重叠带经常接触 tile 外边界，普通
    # erosion 会从图像边框也向内吃掉 known strip，窄重叠甚至会被清空。
    distance = cv2.distanceTransform(
        known.astype(np.uint8),
        cv2.DIST_L2,
        cv2.DIST_MASK_PRECISE,
    )
    return distance > float(radius)


def _tile_boxes(
    canvas_height: int,
    canvas_width: int,
    tile_size: int,
    overlap: float,
) -> list[tuple[int, int, int, int]]:
    if not 0 <= overlap < 1:
        raise ValueError("overlap must be in [0, 1)")
    stride = max(1, int(round(tile_size * (1.0 - overlap))))
    x_positions = _axis_positions(canvas_width, tile_size, stride)
    y_positions = _axis_positions(canvas_height, tile_size, stride)
    return [
        (left, top, tile_size, tile_size)
        for top in y_positions
        for left in x_positions
    ]


def _axis_positions(length: int, tile_size: int, stride: int) -> list[int]:
    """均匀放置 tile，并让实际重叠尽量接近论文的目标值。

    论文第 3.4 节要求：先取 20% overlap；若末端 tile 越界，则减小
    overlap，直到所有 tile 均匀落在画布内。动态 Pano360 画布不能被固定
    512 tile 整除时，区间数只能取 ``last / stride`` 两侧的整数。

    旧实现始终向下取整。2953 px 宽的画布因此把目标 102 px 重叠骤降到
    23--24 px，扣除推理 mask 的边界带后几乎没有 latent 级上下文，造成
    规则性色块和接缝。这里比较相邻两个可覆盖网格，选择实际 stride 最
    接近目标 stride 的一个；首末 tile 仍固定在画布边界且所有 tile 等距。
    """
    last = length - tile_size
    if last <= 0:
        return [0]
    # 区间至少要覆盖画布；再比较目标区间数左右两个整数。以实际 stride
    # 和目标 stride 的距离作为误差，避免参数写 20% 而实际只剩约 5%。
    minimum_intervals = max(1, math.ceil(last / tile_size))
    ideal_intervals = last / float(stride)
    candidates = {
        max(minimum_intervals, math.floor(ideal_intervals)),
        max(minimum_intervals, math.ceil(ideal_intervals)),
    }
    interval_count = min(
        candidates,
        key=lambda count: (abs(last / count - stride), count),
    )
    return [
        int(round(index * last / interval_count))
        for index in range(interval_count + 1)
    ]


def _adjacent_overlaps(positions: list[int], tile_size: int) -> list[int]:
    """返回最终网格中每对相邻 tile 的真实像素重叠。"""
    return [
        tile_size - (right - left)
        for left, right in zip(positions, positions[1:])
    ]


def _box_distance(
    box: tuple[int, int, int, int],
    center: tuple[float, float],
) -> float:
    left, top, width, height = box
    return math.hypot(left + width / 2 - center[0], top + height / 2 - center[1])


def _feather_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    """构造连续的单侧 alpha：未知区为 1，已知侧在 ``radius`` 内降至 0。

    未知区的旧画布是黑色占位，不能做对称羽化；否则黑色会混回新内容。
    旧实现对二值 mask 做 GaussianBlur 后再与原 mask 取最大值，导致 alpha
    在边界从 1 突降到约 0.5，本身就制造了一条 tile 接缝。
    """
    unknown = mask >= 0.5
    if radius <= 0:
        return unknown.astype(np.float32)
    if not unknown.any():
        return np.zeros_like(mask, dtype=np.float32)
    if unknown.all():
        return np.ones_like(mask, dtype=np.float32)

    # distanceTransform 为每个已知像素计算到最近未知像素的距离。未知侧保持
    # 完全不透明；已知侧从边界处接近 1，线性衰减到 0，保证 alpha 连续。
    known = (~unknown).astype(np.uint8)
    distance = cv2.distanceTransform(known, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    known_alpha = np.clip(1.0 - distance / float(radius), 0.0, 1.0)
    return np.where(unknown, 1.0, known_alpha).astype(np.float32)


def _tile_feather_weight(tile_size: int, radius: int) -> np.ndarray:
    """Positive raised-cosine edge weights for blending generated tile overlap."""
    if radius <= 0:
        return np.ones((tile_size, tile_size), dtype=np.float32)
    positions = np.arange(tile_size, dtype=np.float32)
    distance = np.minimum(positions + 0.5, tile_size - positions - 0.5)
    phase = np.clip(distance / float(radius), 0.01, 1.0)
    ramp = np.sin(phase * (np.pi / 2.0)).astype(np.float32) ** 2
    return np.outer(ramp, ramp).astype(np.float32)


def _accumulate_generated_tile(
    generated_sum: np.ndarray,
    generated_weight: np.ndarray,
    generated_tile: np.ndarray,
    tile_weight: np.ndarray,
    *,
    top: int,
    left: int,
) -> None:
    """Add only diffusion output; no original or previous canvas RGB is copied."""
    height, width = generated_tile.shape[:2]
    ys, xs = slice(top, top + height), slice(left, left + width)
    weights = tile_weight[:height, :width]
    generated_sum[ys, xs] += generated_tile.astype(np.float32) * weights[..., None]
    generated_weight[ys, xs] += weights
