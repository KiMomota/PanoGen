"""LoFTR correspondence-based multi-seed selection excluding the anchor view (Paper S1.9)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from kornia.feature import LoFTR


def _anchor_mask(metadata_path: Path) -> Image.Image:
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    height = int(metadata["canvas"]["height"])
    width = int(metadata["canvas"]["width"])
    record = metadata["views"][int(metadata["anchor_index"])]
    with Image.open(metadata_path.parent / record["valid_mask"]) as source:
        local_mask = source.convert("L")
    mask = Image.new("L", (width, height), 0)
    left, top = (int(value) for value in record["corner_canvas"])
    mask.paste(local_mask, (left, top))
    return mask


def _prepare_image(path: Path, anchor: Image.Image) -> tuple[torch.Tensor, torch.Tensor]:
    with Image.open(path) as source:
        image = source.convert("L").resize((512, 512), Image.Resampling.BILINEAR)
    anchor_array = np.asarray(
        anchor.resize((512, 512), Image.Resampling.NEAREST)
    ) > 127
    image_array = np.asarray(image, dtype=np.float32) / 255.0
    image_array[anchor_array] = 0.0
    tensor = torch.from_numpy(image_array.copy()).unsqueeze(0).unsqueeze(0)
    return tensor, torch.from_numpy(anchor_array.copy())


def _filter_and_score_matches(
    keypoints_reference: torch.Tensor,
    keypoints_generated: torch.Tensor,
    confidence: torch.Tensor,
    excluded_mask: torch.Tensor,
    valid_reference: torch.Tensor,
) -> dict[str, float | int]:
    if not len(keypoints_reference):
        return {"match_count": 0, "mean_l2": float("inf"), "median_l2": float("inf"), "mean_confidence": 0.0}
    reference_xy = keypoints_reference.round().long().clamp(0, 511)
    generated_xy = keypoints_generated.round().long().clamp(0, 511)
    keep = (
        ~excluded_mask[reference_xy[:, 1], reference_xy[:, 0]]
        & ~excluded_mask[generated_xy[:, 1], generated_xy[:, 0]]
        & valid_reference[reference_xy[:, 1], reference_xy[:, 0]]
    )
    distances = torch.linalg.vector_norm(
        keypoints_reference[keep] - keypoints_generated[keep], dim=1
    )
    selected_confidence = confidence[keep]
    if not len(distances):
        return {"match_count": 0, "mean_l2": float("inf"), "median_l2": float("inf"), "mean_confidence": 0.0}
    return {
        "match_count": int(len(distances)),
        "mean_l2": float(distances.mean()),
        "median_l2": float(distances.median()),
        "mean_confidence": float(selected_confidence.mean()),
    }


@torch.inference_mode()
def select_seed_output(
    *,
    reference_path: Path,
    metadata_path: Path,
    generated_paths: list[Path],
    device_name: str = "cuda",
) -> dict:
    if not generated_paths:
        raise ValueError("At least one generated panorama is required")
    device = torch.device(device_name)
    anchor = _anchor_mask(metadata_path.resolve())
    reference, excluded = _prepare_image(reference_path, anchor)
    valid_reference = reference[0, 0] > (3.0 / 255.0)
    matcher = LoFTR(pretrained="outdoor").to(device).eval()
    reference = reference.to(device)
    results = []
    for path in generated_paths:
        generated, _ = _prepare_image(path, anchor)
        matches = matcher({"image0": reference, "image1": generated.to(device)})
        score = _filter_and_score_matches(
            matches["keypoints0"].cpu(),
            matches["keypoints1"].cpu(),
            matches["confidence"].cpu(),
            excluded,
            valid_reference,
        )
        results.append({"path": str(path.resolve()), **score})
    best = min(
        results,
        key=lambda item: (-int(item["match_count"]), float(item["median_l2"])),
    )
    return {
        "reference": str(reference_path.resolve()),
        "metadata": str(metadata_path.resolve()),
        "resize": [512, 512],
        "anchor_excluded": True,
        "matcher": "Kornia LoFTR outdoor",
        "results": results,
        "selected": best["path"],
    }
