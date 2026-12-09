from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

from inkshield.evaluation.common import reporting
from inkshield.protection.masks import MASK_MODES, build_masks
from inkshield.protection.reference_metrics import build_lpips_model, lpips_value, psnr, ssim


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
MASK_MODE_CHOICES = tuple(MASK_MODES) + ("auto",)

PER_IMAGE_FIELDS = [
    "method",
    "writer",
    "image",
    "relative_path",
    "clean_path",
    "protected_path",
    "mask_mode",
    "mask_threshold",
    "edge_threshold",
    "edge_width",
    "soft_width",
    "foreground_dilation",
    "attack_psnr",
    "attack_ssim",
    "attack_lpips",
    "attack_lpips_masked",
    "linf",
    "l2",
    "l2_per_pixel",
    "attack_mae",
    "attack_mse",
    "fg_abs",
    "bg_abs",
    "edge_abs",
    "stroke_abs",
    "fg_energy_ratio",
    "bg_energy_ratio",
    "edge_energy_ratio",
    "stroke_energy_ratio",
    "mask_coverage",
]

PER_WRITER_FIELDS = [
    "method",
    "writer",
    "num_images",
    "attack_psnr",
    "attack_ssim",
    "attack_lpips",
    "attack_lpips_masked",
    "linf",
    "l2",
    "l2_per_pixel",
    "attack_mae",
    "attack_mse",
    "fg_abs",
    "bg_abs",
    "edge_abs",
    "stroke_abs",
    "fg_energy_ratio",
    "bg_energy_ratio",
    "edge_energy_ratio",
    "stroke_energy_ratio",
    "mask_coverage",
]

SUMMARY_FIELDS = [
    "method",
    "num_images",
    "num_writers",
    "mask_mode",
    "attack_psnr",
    "attack_ssim",
    "attack_lpips",
    "attack_lpips_masked",
    "linf",
    "l2",
    "l2_per_pixel",
    "attack_mae",
    "attack_mse",
    "fg_abs",
    "bg_abs",
    "edge_abs",
    "stroke_abs",
    "fg_energy_ratio",
    "bg_energy_ratio",
    "edge_energy_ratio",
    "stroke_energy_ratio",
    "mask_coverage",
]


def infer_mask_mode(method_name: str, protected_root: Path) -> str:
    text = f"{method_name} {protected_root.as_posix()}".lower()
    if "soft_edge" in text:
        return "soft_edge"
    for mode in ("foreground", "global", "stroke", "edge"):
        if mode in text:
            return mode
    return "global"


def manifest_relative_path(row: dict) -> str:
    rel = (row.get("clean_relative_path") or row.get("relative_path") or "").replace("\\", "/").strip()
    if rel:
        return rel
    writer = str(row.get("writer", "")).strip()
    image = str(row.get("image", "")).strip()
    if writer and image:
        return f"{writer}/{image}"
    raise ValueError(f"Cannot resolve image path from manifest row: {row}")


def image_name_from_rel(rel_path: str) -> str:
    return Path(rel_path).name


def writer_from_rel(rel_path: str) -> str:
    parts = Path(rel_path).parts
    return parts[0] if parts else ""


def read_manifest_records(manifest_path: Path):
    records = []
    with manifest_path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rel = manifest_relative_path(row)
            writer = str(row.get("writer", "")).strip() or writer_from_rel(rel)
            if not writer:
                raise ValueError(f"Cannot resolve writer from manifest row: {row}")
            records.append({"writer": writer, "relative_path": rel, "image": image_name_from_rel(rel)})
    if not records:
        raise ValueError(f"No rows found in manifest: {manifest_path}")
    return records


def list_root_records(clean_root: Path):
    records = []
    for path in sorted(clean_root.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            rel = path.relative_to(clean_root).as_posix()
            records.append({"writer": writer_from_rel(rel), "relative_path": rel, "image": path.name})
    if not records:
        raise ValueError(f"No images found under clean root: {clean_root}")
    return records


def load_grayscale(path: Path, device: torch.device, resize_height: int = 0) -> torch.Tensor:
    image = Image.open(path).convert("L")
    if resize_height and image.height != resize_height:
        width = max(1, round(image.width * resize_height / image.height))
        image = image.resize((width, resize_height), Image.BILINEAR)
    byte_tensor = torch.ByteTensor(torch.ByteStorage.from_buffer(image.tobytes()))
    tensor = byte_tensor.float().view(image.height, image.width).div(255.0)
    return tensor.unsqueeze(0).unsqueeze(0).to(device)


def masked_mean_abs(delta: torch.Tensor, mask: torch.Tensor) -> float:
    denom = mask.sum().clamp_min(1.0)
    return float((delta.abs() * mask).sum().div(denom).detach().cpu())


def masked_squared_energy_ratio(delta: torch.Tensor, mask: torch.Tensor) -> float:
    energy = delta.square()
    total = energy.sum().clamp_min(1e-12)
    return float((energy * mask).sum().div(total).detach().cpu())


def perturbation_row(clean: torch.Tensor, protected: torch.Tensor, masks, lpips_model) -> dict:
    delta = protected - clean
    numel = delta[0].numel()
    l2_value = float(delta.flatten(1).norm(p=2, dim=1).mean().detach().cpu())
    return {
        "attack_psnr": psnr(clean, protected),
        "attack_ssim": ssim(clean, protected),
        "attack_lpips": lpips_value(clean, protected, lpips_model, None),
        "attack_lpips_masked": lpips_value(clean, protected, lpips_model, masks.attack),
        "linf": float(delta.abs().max().detach().cpu()),
        "l2": l2_value,
        "l2_per_pixel": l2_value / math.sqrt(numel),
        "attack_mae": float(delta.abs().mean().detach().cpu()),
        "attack_mse": float(delta.square().mean().detach().cpu()),
        "fg_abs": masked_mean_abs(delta, masks.foreground),
        "bg_abs": masked_mean_abs(delta, masks.background),
        "edge_abs": masked_mean_abs(delta, masks.edge),
        "stroke_abs": masked_mean_abs(delta, masks.stroke),
        "fg_energy_ratio": masked_squared_energy_ratio(delta, masks.foreground),
        "bg_energy_ratio": masked_squared_energy_ratio(delta, masks.background),
        "edge_energy_ratio": masked_squared_energy_ratio(delta, masks.edge),
        "stroke_energy_ratio": masked_squared_energy_ratio(delta, masks.stroke),
        "mask_coverage": float(masks.attack.mean().detach().cpu()),
    }


def mean_row(rows, fieldnames, extra):
    row = dict(extra)
    for field in fieldnames:
        if field in row:
            continue
        row[field] = reporting.mean(r.get(field) for r in rows)
    return row


def write_config(path: Path, args, resolved_mask_mode: str):
    config = vars(args).copy()
    config["resolved_mask_mode"] = resolved_mask_mode
    path.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run(args):
    clean_root = Path(args.clean_root).resolve()
    protected_root = Path(args.protected_root).resolve()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not clean_root.is_dir():
        raise FileNotFoundError(f"Missing clean root: {clean_root}")
    if not protected_root.is_dir():
        raise FileNotFoundError(f"Missing protected root: {protected_root}")

    records = read_manifest_records(Path(args.manifest)) if args.manifest else list_root_records(clean_root)
    if args.max_images and args.max_images > 0:
        records = records[: args.max_images]

    device = torch.device(args.device)
    lpips_model = build_lpips_model(args.lpips, args.lpips_net, device)
    mask_mode = infer_mask_mode(args.method_name, protected_root) if args.mask_mode == "auto" else args.mask_mode

    per_image = []
    missing = []
    for index, record in enumerate(records, start=1):
        rel = record["relative_path"]
        clean_path = clean_root / rel
        protected_path = protected_root / rel
        if not clean_path.is_file() or not protected_path.is_file():
            missing.append(
                {
                    "writer": record["writer"],
                    "image": record["image"],
                    "relative_path": rel,
                    "clean_path": clean_path.as_posix(),
                    "protected_path": protected_path.as_posix(),
                    "missing_clean": int(not clean_path.is_file()),
                    "missing_protected": int(not protected_path.is_file()),
                }
            )
            if args.strict:
                raise FileNotFoundError(f"Missing pair for {rel}: clean={clean_path.is_file()} protected={protected_path.is_file()}")
            continue

        clean = load_grayscale(clean_path, device, args.resize_height)
        protected = load_grayscale(protected_path, device, args.resize_height)
        if clean.shape != protected.shape:
            raise ValueError(f"Shape mismatch for {rel}: clean {tuple(clean.shape)} vs protected {tuple(protected.shape)}")

        masks = build_masks(
            clean,
            mode=mask_mode,
            threshold=args.mask_threshold,
            edge_threshold=args.edge_threshold,
            edge_width=args.edge_width,
            soft_width=args.soft_width,
            foreground_dilation=args.foreground_dilation,
        )
        row = {
            "method": args.method_name,
            "writer": record["writer"],
            "image": record["image"],
            "relative_path": rel,
            "clean_path": clean_path.as_posix(),
            "protected_path": protected_path.as_posix(),
            "mask_mode": mask_mode,
            "mask_threshold": args.mask_threshold,
            "edge_threshold": args.edge_threshold,
            "edge_width": args.edge_width,
            "soft_width": args.soft_width,
            "foreground_dilation": args.foreground_dilation,
        }
        row.update(perturbation_row(clean, protected, masks, lpips_model))
        per_image.append(row)

        if args.progress_every and index % args.progress_every == 0:
            print(f"[wmpe stealth] {index}/{len(records)} {rel}")

    reporting.write_csv(output_dir / "per_image_stealth.csv", per_image, PER_IMAGE_FIELDS)
    reporting.write_csv(
        output_dir / "missing.csv",
        missing,
        ["writer", "image", "relative_path", "clean_path", "protected_path", "missing_clean", "missing_protected"],
    )

    by_writer = defaultdict(list)
    for row in per_image:
        by_writer[row["writer"]].append(row)
    per_writer = [
        mean_row(rows, PER_WRITER_FIELDS, {"method": args.method_name, "writer": writer, "num_images": len(rows)})
        for writer, rows in sorted(by_writer.items())
    ]
    reporting.write_csv(output_dir / "per_writer_stealth.csv", per_writer, PER_WRITER_FIELDS)

    summary = mean_row(
        per_image,
        SUMMARY_FIELDS,
        {
            "method": args.method_name,
            "num_images": len(per_image),
            "num_writers": len(by_writer),
            "mask_mode": mask_mode,
        },
    )
    reporting.write_csv(output_dir / "summary.csv", [summary], SUMMARY_FIELDS)
    reporting.write_summary(output_dir / "summary.txt", summary)
    write_config(output_dir / "config.json", args, mask_mode)
    print(f"Wrote WMPE stealth evaluation to {output_dir}")
