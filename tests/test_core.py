from __future__ import annotations

import json
import math
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from panogen.context_encoder import PositionContextEncoder
from panogen.dataset import SparsePanoramaDataset
from panogen.inference import (
    _erode_known_mask,
    _feather_mask,
    _initialize_gaussian_latents,
    _tile_boxes,
    _validate_checkpoint_canvas,
)
from panogen.position import positional_encoding_crop
from panogen.seed_selection import _filter_and_score_matches


class PositionEncodingTests(unittest.TestCase):
    def test_paper_frequency_equation(self) -> None:
        encoding = positional_encoding_crop(
            canvas_height=4,
            canvas_width=4,
            top=1,
            left=1,
            height=1,
            width=1,
        )
        normalized_coordinate = -0.5
        frequencies = [math.exp(index * math.log(50.0) / 3.0) for index in range(3)]
        expected_x = []
        for frequency in frequencies:
            phase = math.pi * normalized_coordinate * frequency
            expected_x.extend((math.sin(phase), math.cos(phase)))
        torch.testing.assert_close(
            encoding[:6, 0, 0],
            torch.tensor(expected_x, dtype=encoding.dtype),
        )

    def test_shape_range_and_global_position(self) -> None:
        first = positional_encoding_crop(
            canvas_height=1024,
            canvas_width=2048,
            top=0,
            left=0,
        )
        second = positional_encoding_crop(
            canvas_height=1024,
            canvas_width=2048,
            top=256,
            left=256,
        )
        self.assertEqual(first.shape, (12, 512, 512))
        self.assertLessEqual(float(first.max()), 1.0)
        self.assertGreaterEqual(float(first.min()), -1.0)
        self.assertFalse(torch.equal(first, second))

    def test_context_shape(self) -> None:
        position = torch.zeros((1, 12, 512, 512))
        encoder = PositionContextEncoder()
        with torch.no_grad():
            context = encoder(position)
        self.assertEqual(context.shape, (1, 77, 1024))


class TilingTests(unittest.TestCase):
    def test_gaussian_latent_uses_scheduler_initial_sigma(self) -> None:
        class Scheduler:
            init_noise_sigma = 1.25

        scheduler = Scheduler()
        noise = torch.tensor([[1.0, -2.0]])
        initialized = _initialize_gaussian_latents(noise, scheduler)
        torch.testing.assert_close(initialized, torch.tensor([[1.25, -2.5]]))

    def test_checkpoint_rejects_different_pano360_canvas(self) -> None:
        with self.assertRaisesRegex(ValueError, "panorama size mismatch"):
            _validate_checkpoint_canvas(
                configuration={"canvas": {"height": 1536, "width": 3072}},
                canvas_height=4096,
                canvas_width=8192,
            )

    def test_tiles_cover_canvas(self) -> None:
        boxes = _tile_boxes(1536, 3072, 512, 0.2)
        coverage = np.zeros((1536, 3072), dtype=bool)
        for left, top, width, height in boxes:
            coverage[top : top + height, left : left + width] = True
        self.assertTrue(coverage.all())
        # 动态画布无法严格得到 20% 时，在相邻两个均匀网格中选择实际
        # stride 最接近目标 410 px 的方案，不能无条件向较少 tile 取整。
        self.assertEqual(len(boxes), 28)

    def test_dynamic_canvas_keeps_overlap_close_to_paper_target(self) -> None:
        boxes = _tile_boxes(1895, 2953, 512, 0.2)
        x_positions = sorted({left for left, _top, _width, _height in boxes})
        y_positions = sorted({top for _left, top, _width, _height in boxes})
        self.assertEqual(x_positions, [0, 407, 814, 1220, 1627, 2034, 2441])
        self.assertEqual(y_positions, [0, 461, 922, 1383])
        horizontal_overlaps = [
            512 - (right - left)
            for left, right in zip(x_positions, x_positions[1:])
        ]
        # 旧实现只有 23--24 px；修正后为 105--106 px，约等于目标 20%。
        self.assertGreaterEqual(min(horizontal_overlaps), 105)

    def test_feather_keeps_unknown_pixels_opaque(self) -> None:
        mask = np.zeros((64, 64), dtype=np.float32)
        mask[:, 32:] = 1.0
        feather = _feather_mask(mask, radius=8)
        self.assertTrue(np.all(feather[:, 32:] == 1.0))
        self.assertTrue(np.all(feather[:, 0] == 0.0))
        self.assertGreater(float(feather[:, 31].mean()), 0.8)
        # 边界必须连续；旧 GaussianBlur+maximum 会在这里从 1 跳到约 0.5。
        self.assertLess(float((feather[:, 32] - feather[:, 31]).mean()), 0.2)
        self.assertTrue(np.all(np.diff(feather[0, :32]) >= -1e-6))

    def test_anchor_edge_is_left_for_regeneration(self) -> None:
        known = np.zeros((64, 64), dtype=bool)
        known[8:56, 8:56] = True
        eroded = _erode_known_mask(known, radius=4)
        self.assertTrue(eroded[32, 32])
        self.assertFalse(eroded[8, 32])
        self.assertLess(int(eroded.sum()), int(known.sum()))

    def test_mask_expansion_does_not_erode_from_tile_border(self) -> None:
        known = np.zeros((32, 32), dtype=bool)
        known[:, 16:] = True
        eroded = _erode_known_mask(known, radius=4)
        self.assertFalse(eroded[:, 19].any())
        self.assertTrue(eroded[:, 20:].all())
        # 右侧是 tile 边框而不是 unknown 界面，不能从这里反向侵蚀。
        self.assertTrue(eroded[:, -1].all())

    def test_seed_score_excludes_anchor_matches(self) -> None:
        excluded = torch.zeros((512, 512), dtype=torch.bool)
        excluded[100, 100] = True
        valid = torch.ones((512, 512), dtype=torch.bool)
        score = _filter_and_score_matches(
            torch.tensor([[100.0, 100.0], [200.0, 200.0]]),
            torch.tensor([[100.0, 100.0], [203.0, 204.0]]),
            torch.tensor([0.9, 0.8]),
            excluded,
            valid,
        )
        self.assertEqual(score["match_count"], 1)
        self.assertAlmostEqual(score["mean_l2"], 5.0)


class DatasetTests(unittest.TestCase):
    def test_realfill_masks_include_large_missing_regions(self) -> None:
        dataset = object.__new__(SparsePanoramaDataset)
        dataset.crop_size = 512
        valid = torch.ones((1, 512, 512), dtype=torch.float32)
        random.seed(2025)
        fractions = [
            float(dataset._make_inpaint_mask(valid).mean()) for _ in range(64)
        ]
        # RealFill 的 50% 反转产生局部修补和大面积外推两类样本；10% 的
        # 全 1 mask 还会训练完全未知的条件。固定随机种子使测试可复现。
        self.assertTrue(any(fraction < 0.35 for fraction in fractions))
        self.assertTrue(any(fraction > 0.65 for fraction in fractions))
        self.assertTrue(any(fraction == 1.0 for fraction in fractions))

    def test_sparse_roi_crop(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "warped_rois").mkdir()
            (root / "valid_masks").mkdir()
            image = np.zeros((400, 400, 3), dtype=np.uint8)
            image[..., 1] = 200
            mask = np.full((400, 400), 255, dtype=np.uint8)
            Image.fromarray(image).save(root / "warped_rois/view_0000.png")
            Image.fromarray(mask).save(root / "valid_masks/view_0000.png")
            metadata = {
                "canvas": {"height": 1024, "width": 2048},
                "anchor_index": 0,
                "views": [
                    {
                        "index": 0,
                        "roi_image": "warped_rois/view_0000.png",
                        "valid_mask": "valid_masks/view_0000.png",
                        "corner_canvas": [800, 300],
                        "size": [400, 400],
                        "centroid_canvas": [1000, 500],
                    }
                ],
            }
            path = root / "metadata.json"
            path.write_text(json.dumps(metadata))
            dataset = SparsePanoramaDataset(
                path,
                perturb=False,
                samples_per_epoch=1,
            )
            sample = dataset[0]
            self.assertEqual(sample["pixel_values"].shape, (3, 512, 512))
            self.assertEqual(sample["position"].shape, (12, 512, 512))
            self.assertGreater(float(sample["valid_mask"].mean()), 0.05)
            self.assertGreater(float(sample["inpaint_mask"].mean()), 0.0)

    def test_identity_global_transform_matches_sparse_roi_crop(self) -> None:
        dataset = object.__new__(SparsePanoramaDataset)
        dataset.crop_size = 32
        image = torch.rand((3, 20, 24))
        valid = torch.ones((1, 20, 24))
        view = {"corner_canvas": [11, 7]}
        direct = dataset._extract_crop(image, valid, view, left=5, top=3)
        transformed = dataset._extract_crop(
            image,
            valid,
            view,
            left=5,
            top=3,
            transform=np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        )
        torch.testing.assert_close(transformed[0], direct[0], atol=1e-6, rtol=0.0)
        torch.testing.assert_close(transformed[1], direct[1], atol=0.0, rtol=0.0)


if __name__ == "__main__":
    unittest.main()
