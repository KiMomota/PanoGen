"""CLI for LoFTR correspondence-based multi-seed selection (Paper S1.9)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from panogen.seed_selection import select_seed_output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Rank multi-seed generated panoramas against a reference using LoFTR matches (anchor excluded)."
    )
    parser.add_argument(
        "--reference",
        type=Path,
        required=True,
        help="Path to the geometric reference stitched panorama.",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        required=True,
        help="Path to layout metadata.json (used to exclude the anchor region).",
    )
    parser.add_argument(
        "--generated",
        type=Path,
        nargs="+",
        required=True,
        help="One or more generated candidate panorama image paths.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        required=True,
        help="Output JSON file path for detailed LoFTR scores and selected candidate.",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="Compute device for LoFTR matching (e.g., cuda, cpu).",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    result = select_seed_output(
        reference_path=args.reference,
        metadata_path=args.metadata,
        generated_paths=args.generated,
        device_name=args.device,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
