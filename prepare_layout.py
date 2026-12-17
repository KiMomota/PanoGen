"""CLI to export per-view sparse ERP panorama layouts using Pano360."""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

from panogen.layout import export_pano360_layout


def _default_pano360_root() -> Path:
    env_val = os.environ.get("PANOGEN_PANO360_ROOT")
    if env_val:
        return Path(env_val)
    return Path(__file__).resolve().parent.parent / "Pano360"


def build_parser() -> argparse.ArgumentParser:
    pano360_root = _default_pano360_root()
    parser = argparse.ArgumentParser(
        description="Estimate cameras with Pano360 and export per-view sparse ERP layouts."
    )
    parser.add_argument(
        "--image-folder",
        type=Path,
        required=True,
        help="Directory containing input multi-view images of the same scene.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for metadata.json, warped_rois/, and valid_masks/.",
    )
    parser.add_argument(
        "--pano360-root",
        type=Path,
        default=pano360_root,
        help="Path to the Pano360 repository root (or set PANOGEN_PANO360_ROOT).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=pano360_root / "model" / "vggt_omega_1b_512.pt",
        help="Path to the VGGT-Omega camera estimation checkpoint.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="cuda",
        help="Compute device for camera estimation and ERP warping.",
    )
    parser.add_argument(
        "--image-resolution",
        type=int,
        default=256,
        help="Input resolution for Pano360 camera pose inference.",
    )
    parser.add_argument(
        "--preprocess-mode",
        choices=("balanced", "max_size"),
        default="balanced",
        help="Image preprocessing mode passed to Pano360.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    export_pano360_layout(
        image_folder=args.image_folder,
        output_dir=args.output_dir,
        pano360_root=args.pano360_root,
        checkpoint=args.checkpoint,
        device_name=args.device,
        image_resolution=args.image_resolution,
        preprocess_mode=args.preprocess_mode,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
