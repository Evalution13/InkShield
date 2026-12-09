"""Create One-DM style and Laplace condition trees from protected references."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch

from inkshield.protection import surrogate


def relative_path(row: dict[str, str]) -> Path:
    value = (row.get("relative_path") or "").replace("\\", "/").strip()
    if not value:
        value = f"{row['writer'].strip()}/{row['image'].strip()}"
    return Path(value)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare One-DM style and Laplace conditions.")
    parser.add_argument("--reference_root", required=True)
    parser.add_argument("--reference_manifest", required=True)
    parser.add_argument("--output_root", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    root = Path(args.reference_root)
    output = Path(args.output_root)
    rows = list(csv.DictReader(Path(args.reference_manifest).open(newline="", encoding="utf-8")))
    device = torch.device(args.device)
    for index, row in enumerate(rows, start=1):
        rel = relative_path(row)
        image = surrogate.load_grayscale_image(root / rel, device)
        surrogate.save_grayscale_tensor(image, output / "style_root" / "test" / rel)
        surrogate.save_laplace_tensor(surrogate.laplace_tensor(image), output / "laplace_root" / "test" / rel)
        print(f"[{index}/{len(rows)}] wrote {rel}", flush=True)


if __name__ == "__main__":
    main()
