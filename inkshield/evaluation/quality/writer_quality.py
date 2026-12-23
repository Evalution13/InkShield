from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from inkshield.evaluation.quality_backend import core, fid_kid, hwd_bfid
from inkshield.evaluation.common import image_io, reporting


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

PER_WRITER_FIELDS = [
    "method",
    "writer",
    "num_gen",
    "num_real",
    "real_sha256",
    "writer_hwd",
    "writer_fid_crop64",
    "writer_kid_crop64",
    "writer_bfid",
    "writer_bkid",
    "fid_status",
    "bfid_status",
    "ink_ratio_mean",
    "blank_rate",
    "width_mean",
    "height_mean",
    "aspect_mean",
    "bad_geometry_rate",
    "status",
]

PER_IMAGE_SHAPE_FIELDS = [
    "method",
    "writer",
    "image",
    "relative_path",
    "path",
    "width",
    "height",
    "aspect",
    "ink_ratio",
    "is_blank",
    "bad_geometry",
]

SUMMARY_FIELDS = [
    "method",
    "num_writers",
    "valid_writers",
    "fid_writers",
    "bfid_writers",
    "total_gen",
    "total_real",
    "mean_writer_hwd",
    "median_writer_hwd",
    "worst10_writer_hwd",
    "mean_writer_fid_crop64",
    "median_writer_fid_crop64",
    "worst10_writer_fid_crop64",
    "mean_writer_kid_crop64",
    "mean_writer_bfid",
    "mean_writer_bkid",
    "mean_ink_ratio",
    "mean_blank_rate",
    "mean_bad_geometry_rate",
]

MISSING_FIELDS = ["method", "writer", "gen_dir", "real_dir", "status"]


def image_files(root: Path, max_images: int = 0):
    files = sorted(
        path
        for path in Path(root).rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    return files[:max_images] if max_images and max_images > 0 else files


def writer_dirs(root: Path, max_writers: int = 0):
    dirs = sorted(path for path in Path(root).iterdir() if path.is_dir())
    return dirs[:max_writers] if max_writers and max_writers > 0 else dirs


def finite_float(value):
    if value in ("", None):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def numeric_values(rows, key):
    return [value for value in (finite_float(row.get(key)) for row in rows) if value is not None]


def median_value(rows, key):
    values = numeric_values(rows, key)
    if not values:
        return ""
    return float(np.median(np.asarray(values, dtype=np.float64)))


def worst10_value(rows, key):
    values = numeric_values(rows, key)
    if not values:
        return ""
    values = np.sort(np.asarray(values, dtype=np.float64))
    count = max(1, int(math.ceil(len(values) * 0.1)))
    return float(values[-count:].mean())


def otsu_threshold_u8(gray: np.ndarray) -> float:
    gray = gray.astype(np.uint8, copy=False)
    hist = np.bincount(gray.reshape(-1), minlength=256).astype(np.float64)
    total = gray.size
    sum_total = np.dot(np.arange(256, dtype=np.float64), hist)
    weight_bg = 0.0
    sum_bg = 0.0
    best_score = -1.0
    best_threshold = 127
    for threshold in range(256):
        weight_bg += hist[threshold]
        if weight_bg <= 0:
            continue
        weight_fg = total - weight_bg
        if weight_fg <= 0:
            break
        sum_bg += threshold * hist[threshold]
        mean_bg = sum_bg / weight_bg
        mean_fg = (sum_total - sum_bg) / weight_fg
        score = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
        if score > best_score:
            best_score = score
            best_threshold = threshold
    return float(best_threshold)


def image_shape_row(path: Path, gen_root: Path, method: str, writer: str, args):
    image = Image.open(path).convert("L")
    width, height = image.size
    aspect = float(width / max(1, height))
    gray = np.asarray(image, dtype=np.uint8)
    threshold = otsu_threshold_u8(gray)
    ink = gray <= threshold
    ink_ratio = float(ink.mean())
    is_blank = int(ink_ratio <= args.blank_ink_threshold)
    bad_geometry = int(
        is_blank
        or width < args.min_width
        or height < args.min_height
        or aspect < args.bad_aspect_min
        or aspect > args.bad_aspect_max
    )
    rel = path.relative_to(gen_root).as_posix()
    return {
        "method": method,
        "writer": writer,
        "image": path.name,
        "relative_path": rel,
        "path": path.as_posix(),
        "width": width,
        "height": height,
        "aspect": aspect,
        "ink_ratio": ink_ratio,
        "is_blank": is_blank,
        "bad_geometry": bad_geometry,
    }


class QualityModels:
    def __init__(self, args, device):
        self.args = args
        self.device = device
        self.hwd_model = hwd_bfid.build_local_hwd_model(device, args.hwd_weights)
        # Both FID variants use the same checkpoint. Load it locally before either model is built.
        hwd_bfid.patch_inception_weights(args.inception_weights)
        self.fid_model = fid_kid.build_model(args.fid_dims, device, args.inception_root)
        self.bfid_model = None
        self.bfid_error = None
        try:
            if args.local_bfid_backend == "hwd_inception":
                self.bfid_model = hwd_bfid.build_hwd_inception_model(args.fid_dims, device, args.inception_weights)
            else:
                self.bfid_model = fid_kid.build_model(args.fid_dims, device, args.inception_root)
        except Exception as exc:
            self.bfid_error = str(exc)

    def writer_distribution_metrics(self, gen_files, real_files):
        row = {}

        row["writer_hwd"] = hwd_bfid.local_hwd(
            gen_files,
            real_files,
            self.hwd_model,
            self.args.batch_size,
            self.args.height,
            self.device,
        )

        gen_act = fid_kid.activations(
            gen_files,
            self.fid_model,
            self.args.batch_size,
            self.args.fid_dims,
            self.device,
            "crop64",
        )
        real_act = fid_kid.activations(
            real_files,
            self.fid_model,
            self.args.batch_size,
            self.args.fid_dims,
            self.device,
            "crop64",
        )
        if getattr(self.args, "strict", False) and (
            len(gen_act) != len(gen_files) or len(real_act) != len(real_files)
        ):
            raise ValueError("FID feature counts do not match the validated generated and real image counts")
        kid_mean, _, _ = fid_kid.kid(
            real_act,
            gen_act,
            self.args.kid_subsets,
            self.args.kid_subset_size,
            self.args.kid_seed,
        )
        try:
            row["writer_fid_crop64"] = fid_kid.fid(real_act, gen_act)
            row["writer_kid_crop64"] = kid_mean
            row["fid_status"] = "ok"
        except fid_kid.InsufficientFIDFeatures as exc:
            row["fid_status"] = f"N/A: {exc}"

        try:
            if self.bfid_model is None:
                raise ValueError(self.bfid_error or "BFID model unavailable")
            row["writer_bfid"], row["writer_bkid"] = self.bfid_metrics(gen_files, real_files)
            row["bfid_status"] = "ok"
        except Exception as exc:
            row["bfid_status"] = f"N/A: {exc}"
        return row

    def bfid_metrics(self, gen_files, real_files):
        gen_bact = hwd_bfid.bfid_activations(
            gen_files,
            self.bfid_model,
            self.args.batch_size,
            self.args.height,
            self.args.fid_dims,
            self.device,
        )
        real_bact = hwd_bfid.bfid_activations(
            real_files,
            self.bfid_model,
            self.args.batch_size,
            self.args.height,
            self.args.fid_dims,
            self.device,
        )
        if getattr(self.args, "strict", False) and (
            len(gen_bact) != len(gen_files) or len(real_bact) != len(real_files)
        ):
            raise ValueError("BFID feature counts do not match the validated generated and real image counts")
        bkid_mean, _, _ = fid_kid.kid(
            real_bact,
            gen_bact,
            self.args.kid_subsets,
            self.args.kid_subset_size,
            self.args.kid_seed,
        )
        return fid_kid.fid(real_bact, gen_bact), bkid_mean


def shape_summary(shape_rows):
    return {
        "ink_ratio_mean": reporting.mean(row["ink_ratio"] for row in shape_rows),
        "blank_rate": reporting.mean(row["is_blank"] for row in shape_rows),
        "width_mean": reporting.mean(row["width"] for row in shape_rows),
        "height_mean": reporting.mean(row["height"] for row in shape_rows),
        "aspect_mean": reporting.mean(row["aspect"] for row in shape_rows),
        "bad_geometry_rate": reporting.mean(row["bad_geometry"] for row in shape_rows),
    }


def writer_row(method, writer, gen_files, real_files, shape_rows):
    row = {
        "method": method,
        "writer": writer,
        "num_gen": len(gen_files),
        "num_real": len(real_files),
        "writer_hwd": "",
        "writer_fid_crop64": "",
        "writer_kid_crop64": "",
        "writer_bfid": "",
        "writer_bkid": "",
        "fid_status": "",
        "bfid_status": "",
        "status": "ok",
    }
    row.update(shape_summary(shape_rows))
    return row


def summary_row(method, writer_rows):
    valid = [row for row in writer_rows if row.get("status") == "ok"]
    return {
        "method": method,
        "num_writers": len(writer_rows),
        "valid_writers": len(valid),
        "fid_writers": sum(reporting.finite_float(row["writer_fid_crop64"]) is not None for row in valid),
        "bfid_writers": sum(reporting.finite_float(row["writer_bfid"]) is not None for row in valid),
        "total_gen": sum(int(row.get("num_gen") or 0) for row in writer_rows),
        "total_real": sum(int(row.get("num_real") or 0) for row in writer_rows),
        "mean_writer_hwd": reporting.mean(row["writer_hwd"] for row in valid),
        "median_writer_hwd": median_value(valid, "writer_hwd"),
        "worst10_writer_hwd": worst10_value(valid, "writer_hwd"),
        "mean_writer_fid_crop64": reporting.mean(row["writer_fid_crop64"] for row in valid),
        "median_writer_fid_crop64": median_value(valid, "writer_fid_crop64"),
        "worst10_writer_fid_crop64": worst10_value(valid, "writer_fid_crop64"),
        "mean_writer_kid_crop64": reporting.mean(row["writer_kid_crop64"] for row in valid),
        "mean_writer_bfid": reporting.mean(row["writer_bfid"] for row in valid),
        "mean_writer_bkid": reporting.mean(row["writer_bkid"] for row in valid),
        "mean_ink_ratio": reporting.mean(row["ink_ratio_mean"] for row in valid),
        "mean_blank_rate": reporting.mean(row["blank_rate"] for row in valid),
        "mean_bad_geometry_rate": reporting.mean(row["bad_geometry_rate"] for row in valid),
    }


def write_config(path: Path, args):
    path.write_text(json.dumps(vars(args), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def real_reference_digest(paths, root):
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
        file_digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                file_digest.update(block)
        digest.update(file_digest.digest())
    return digest.hexdigest()


def run(args) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    gen_root = Path(args.gen_dir)
    real_root = Path(args.real_dir)
    strict = getattr(args, "strict", False)
    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")
    models = QualityModels(args, device)

    per_writer = []
    per_image_shape = []
    missing = []

    for gen_writer_dir in writer_dirs(gen_root, args.max_writers):
        writer = gen_writer_dir.name
        real_writer_dir = real_root / writer
        gen_files = image_files(gen_writer_dir, args.max_images_per_writer)
        real_files = image_files(real_writer_dir, args.max_images_per_writer) if real_writer_dir.is_dir() else []
        if strict:
            if not gen_files or not real_files:
                raise ValueError(f"{writer}: expected generated and real reference images")
            for path in gen_files + real_files:
                image_io.require_decodable(path)
        shape_rows = [image_shape_row(path, gen_root, args.method_name, writer, args) for path in gen_files]
        per_image_shape.extend(shape_rows)

        row = writer_row(args.method_name, writer, gen_files, real_files, shape_rows)
        if strict:
            row["real_sha256"] = real_reference_digest(real_files, real_root)
        if not real_writer_dir.is_dir():
            row["status"] = "real folder not found"
            missing.append(
                {
                    "method": args.method_name,
                    "writer": writer,
                    "gen_dir": gen_writer_dir.as_posix(),
                    "real_dir": real_writer_dir.as_posix(),
                    "status": row["status"],
                }
            )
            per_writer.append(row)
            continue
        if not gen_files or not real_files:
            row["status"] = "no generated images" if not gen_files else "no real images"
            missing.append(
                {
                    "method": args.method_name,
                    "writer": writer,
                    "gen_dir": gen_writer_dir.as_posix(),
                    "real_dir": real_writer_dir.as_posix(),
                    "status": row["status"],
                }
            )
            per_writer.append(row)
            continue

        print(f"[wmpe quality] writer={writer} gen={len(gen_files)} real={len(real_files)}", flush=True)
        try:
            row.update(models.writer_distribution_metrics(gen_files, real_files))
        except Exception as exc:
            if strict:
                raise ValueError(f"{writer}: quality metrics failed: {exc}") from exc
            row["status"] = f"error: {exc}"
            missing.append(
                {
                    "method": args.method_name,
                    "writer": writer,
                    "gen_dir": gen_writer_dir.as_posix(),
                    "real_dir": real_writer_dir.as_posix(),
                    "status": row["status"],
                }
            )
        per_writer.append(row)

    if strict and not per_writer:
        raise ValueError("No writers found for quality evaluation")
    summary = summary_row(args.method_name, per_writer)
    reporting.write_csv(output_dir / "per_writer_quality.csv", per_writer, PER_WRITER_FIELDS)
    reporting.write_csv(output_dir / "per_image_shape.csv", per_image_shape, PER_IMAGE_SHAPE_FIELDS)
    reporting.write_csv(output_dir / "summary.csv", [summary], SUMMARY_FIELDS)
    reporting.write_summary(output_dir / "summary.txt", summary)
    reporting.write_csv(output_dir / "missing.csv", missing, MISSING_FIELDS)
    write_config(output_dir / "config.json", args)

    if strict:
        incomplete = [
            row["writer"] for row in per_writer
            if any(reporting.finite_float(row[key]) is None for key in ("writer_hwd", "writer_fid_crop64"))
        ]
        if incomplete:
            raise ValueError(f"Required Table 1 quality metrics unavailable for writers: {incomplete[:5]}")
    print(f"Wrote WMPE writer-quality evaluation to {output_dir}")
