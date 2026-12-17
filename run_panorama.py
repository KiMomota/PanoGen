"""Run Pano360 layout, scene fine-tuning, and PanoGen panorama generation."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
REVISION = "5f74973cbb64c8568780732c17f43eb269d63a0d"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    pano360_default = Path(os.environ.get("PANOGEN_PANO360_ROOT", str(ROOT.parent / "Pano360")))
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--image-folder", type=Path, help="Directory of input views")
    source.add_argument("--images", type=Path, nargs="+", help="Input views in the given order")
    p.add_argument("--cuda-devices", nargs=2, required=True, metavar=("GPU_A", "GPU_B"),
                   help="Two physical CUDA device IDs, for example 0 1")
    p.add_argument("--output-dir", type=Path, required=True, help="Output directory for layout, checkpoints, and panorama.png")
    p.add_argument("--python", type=Path, default=Path(sys.executable), help="Python interpreter path")
    p.add_argument("--pano360-root", type=Path, default=pano360_default, help="Path to Pano360 root (or set PANOGEN_PANO360_ROOT)")
    p.add_argument("--camera-checkpoint", type=Path,
                   default=pano360_default / "model" / "vggt_omega_1b_512.pt",
                   help="Path to VGGT-Omega camera checkpoint")
    p.add_argument("--train-steps", type=int, default=3000, help="Number of fine-tuning optimizer steps")
    p.add_argument("--per-device-batch-size", type=int, default=16, help="Batch size per GPU")
    p.add_argument("--gradient-accumulation-steps", type=int, default=1, help="Gradient accumulation steps")
    p.add_argument("--seed", type=int, default=1236, help="Random seed for panorama generation")
    p.add_argument("--image-resolution", type=int, default=256, help="Input resolution for Pano360 camera estimation")
    p.add_argument("--checkpoint", type=Path, help="Use an existing scene checkpoint; skip training")
    p.add_argument("--local-files-only", action="store_true", help="Load Hugging Face models from local cache only")
    p.add_argument("--dry-run", action="store_true", help="Print commands without running them")
    return p


def main() -> int:
    args = parser().parse_args()
    if len(set(args.cuda_devices)) != 2 or any(not re.fullmatch(r"\d+", v) for v in args.cuda_devices):
        raise ValueError("--cuda-devices requires two different numeric GPU IDs")
    if args.train_steps < 1 or args.per_device_batch_size < 1 or args.gradient_accumulation_steps < 1:
        raise ValueError("Training steps and batch sizes must be positive")
    if args.images:
        images = [p.resolve() for p in args.images]
    else:
        folder = args.image_folder.resolve()
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        images = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if len(images) < 2:
        raise ValueError("At least two input images are required")
    for image in images:
        if not image.is_file() or image.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(f"Missing or unsupported input image: {image}")
    output = args.output_dir.resolve()
    input_dir = output / "inputs"
    layout = output / "layout"
    training = output / "training"
    panorama = output / "panorama.png"
    # Keep the venv launcher path: resolving its symlink can bypass the venv.
    python = str(args.python.absolute())
    camera_checkpoint = args.camera_checkpoint.resolve()
    if not camera_checkpoint.is_file():
        raise FileNotFoundError(camera_checkpoint)
    if not args.dry_run:
        input_dir.mkdir(parents=True, exist_ok=True)
        for i, source in enumerate(images):
            target = input_dir / f"view_{i:04d}{source.suffix.lower()}"
            if target.exists() or target.is_symlink():
                if not target.is_symlink() or target.resolve() != source:
                    raise FileExistsError(f"Input slot already exists with different content: {target}")
            else:
                target.symlink_to(source)
    else:
        print(f"Would link {len(images)} views into {input_dir}", flush=True)

    def run(command: list[str], gpu_ids: str) -> None:
        print("+", " ".join(command), flush=True)
        if not args.dry_run:
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = gpu_ids
            subprocess.run(command, cwd=ROOT, env=env, check=True)

    gpu_a, gpu_b = args.cuda_devices
    run([python, str(ROOT / "prepare_layout.py"), "--image-folder", str(input_dir),
         "--output-dir", str(layout), "--pano360-root", str(args.pano360_root.resolve()),
         "--checkpoint", str(camera_checkpoint), "--device", "cuda",
         "--image-resolution", str(args.image_resolution)], gpu_a)
    checkpoint = args.checkpoint.resolve() if args.checkpoint else training / "checkpoint-final.pt"
    if args.checkpoint:
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
    else:
        train = [python, "-m", "accelerate.commands.launch", "--num_processes", "2",
                 str(ROOT / "train.py"), "--metadata", str(layout / "metadata.json"),
                 "--output-dir", str(training), "--model",
                 "sd2-community/stable-diffusion-2-inpainting", "--model-revision", REVISION,
                 "--max-train-steps", str(args.train_steps), "--per-device-batch-size",
                 str(args.per_device_batch_size), "--gradient-accumulation-steps",
                 str(args.gradient_accumulation_steps), "--mixed-precision", "fp16",
                 "--gradient-checkpointing"]
        if args.local_files_only:
            train.append("--local-files-only")
        run(train, f"{gpu_a},{gpu_b}")
    generate = [python, str(ROOT / "generate.py"), "--metadata", str(layout / "metadata.json"),
                "--checkpoint", str(checkpoint), "--output", str(panorama),
                "--device", "cuda", "--steps", "50", "--overlap", "0.2",
                "--guidance-scale", "1.5", "--seed", str(args.seed),
                "--feather-radius", "32", "--composition-mode", "generated_only"]
    if args.local_files_only:
        generate.append("--local-files-only")
    run(generate, gpu_a)
    print(f"Panorama: {panorama}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
