from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image

from inkshield.evaluation.common import image_io, reporting


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

PER_IMAGE_FIELDS = [
    "method",
    "writer",
    "image",
    "relative_path",
    "path",
    "target_text",
    "pred_text",
    "norm_target",
    "norm_pred",
    "cer",
    "wer",
    "exact_match",
    "valid_ocr",
    "empty_pred",
]

PER_WRITER_FIELDS = [
    "method",
    "writer",
    "num_images",
    "cer_mean",
    "cer_median",
    "wer_mean",
    "wer_median",
    "exact_match_rate",
    "valid_ocr_rate",
    "empty_pred_rate",
]

SUMMARY_FIELDS = [
    "method",
    "num_images",
    "num_writers",
    "num_missing",
    "cer_mean",
    "cer_median",
    "wer_mean",
    "wer_median",
    "exact_match_rate",
    "valid_ocr_rate",
    "empty_pred_rate",
]


def normalize_text(text: str, *, case_sensitive: bool = False, keep_punctuation: bool = False) -> str:
    text = str(text or "").strip()
    if not case_sensitive:
        text = text.lower()
    if not keep_punctuation:
        text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def levenshtein(a, b) -> int:
    a = list(a)
    b = list(b)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(
                min(
                    prev[j] + 1,
                    cur[j - 1] + 1,
                    prev[j - 1] + (ca != cb),
                )
            )
        prev = cur
    return prev[-1]


def char_error_rate(pred: str, target: str) -> float:
    target_chars = list(target)
    denom = max(1, len(target_chars))
    return levenshtein(list(pred), target_chars) / denom


def word_error_rate(pred: str, target: str) -> float:
    target_words = target.split()
    denom = max(1, len(target_words))
    return levenshtein(pred.split(), target_words) / denom


def writer_from_relative_path(rel_path: str) -> str:
    parts = Path(rel_path).parts
    return parts[0] if parts else ""


def infer_target_from_image(image_name: str) -> str:
    return Path(image_name).stem


def manifest_relative_path(row: dict) -> str:
    rel = (
        row.get("relative_path")
        or row.get("clean_relative_path")
        or row.get("generated_relative_path")
        or ""
    )
    rel = rel.replace("\\", "/").strip()
    if rel:
        return rel
    writer = str(row.get("writer", "")).strip()
    image = str(row.get("image", "")).strip()
    if writer and image:
        return f"{writer}/{image}"
    raise ValueError(f"Cannot resolve relative path from manifest row: {row}")


def manifest_target_text(row: dict, image_name: str) -> str:
    text = str(row.get("target_text") or row.get("text") or row.get("word") or "").strip()
    return text if text else infer_target_from_image(image_name)


def read_manifest_records(gen_dir: Path, manifest_path: Path):
    records = []
    with manifest_path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rel = manifest_relative_path(row)
            image = Path(rel).name
            writer = str(row.get("writer") or writer_from_relative_path(rel)).strip()
            if not writer:
                raise ValueError(f"Cannot resolve writer from manifest row: {row}")
            records.append(
                {
                    "writer": writer,
                    "image": image,
                    "relative_path": rel,
                    "path": gen_dir / rel,
                    "target_text": manifest_target_text(row, image),
                }
            )
    if not records:
        raise ValueError(f"No rows found in manifest: {manifest_path}")
    return records


def list_generation_records(gen_dir: Path):
    records = []
    for path in sorted(gen_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        rel = path.relative_to(gen_dir).as_posix()
        writer = writer_from_relative_path(rel)
        records.append(
            {
                "writer": writer,
                "image": path.name,
                "relative_path": rel,
                "path": path,
                "target_text": infer_target_from_image(path.name),
            }
        )
    if not records:
        raise ValueError(f"No images found under generation root: {gen_dir}")
    return records


def load_records(args):
    gen_dir = Path(args.gen_dir)
    if args.manifest:
        records = read_manifest_records(gen_dir, Path(args.manifest))
    else:
        records = list_generation_records(gen_dir)
    if args.max_images and args.max_images > 0:
        records = records[: args.max_images]
    return records


class FilenameEchoBackend:
    def predict(self, records):
        return [record["target_text"] for record in records]


class TrOCRBackend:
    def __init__(self, args):
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        local_files_only = bool(getattr(args, "local_files_only", False))
        self.processor = TrOCRProcessor.from_pretrained(args.trocr_path, local_files_only=local_files_only)
        self.model = VisionEncoderDecoderModel.from_pretrained(
            args.trocr_path,
            local_files_only=local_files_only,
        )
        self.device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
        self.model.to(self.device)
        self.model.eval()
        self.max_new_tokens = args.max_new_tokens

    def predict(self, records):
        images = [Image.open(record["path"]).convert("RGB") for record in records]
        inputs = self.processor(images=images, return_tensors="pt").pixel_values.to(self.device)
        with torch.no_grad():
            generated = self.model.generate(inputs, max_new_tokens=self.max_new_tokens)
        return self.processor.batch_decode(generated, skip_special_tokens=True)


def build_backend(args):
    if args.ocr_backend == "filename_echo":
        return FilenameEchoBackend()
    if args.ocr_backend == "trocr":
        return TrOCRBackend(args)
    raise ValueError(f"Unsupported OCR backend: {args.ocr_backend}")


def evaluate_record(record, pred_text: str, args):
    norm_target = normalize_text(
        record["target_text"],
        case_sensitive=args.case_sensitive,
        keep_punctuation=args.keep_punctuation,
    )
    norm_pred = normalize_text(
        pred_text,
        case_sensitive=args.case_sensitive,
        keep_punctuation=args.keep_punctuation,
    )
    cer = char_error_rate(norm_pred, norm_target)
    wer = word_error_rate(norm_pred, norm_target)
    exact_match = int(norm_pred == norm_target)
    empty_pred = int(norm_pred == "")
    valid_ocr = int((not empty_pred) and cer <= args.valid_cer_threshold)
    return {
        "method": args.method_name,
        "writer": record["writer"],
        "image": record["image"],
        "relative_path": record["relative_path"],
        "path": Path(record["path"]).as_posix(),
        "target_text": record["target_text"],
        "pred_text": pred_text,
        "norm_target": norm_target,
        "norm_pred": norm_pred,
        "cer": cer,
        "wer": wer,
        "exact_match": exact_match,
        "valid_ocr": valid_ocr,
        "empty_pred": empty_pred,
    }


def summarize_rows(rows, method_name: str, num_missing: int):
    return {
        "method": method_name,
        "num_images": len(rows),
        "num_writers": len({row["writer"] for row in rows}),
        "num_missing": num_missing,
        "cer_mean": reporting.mean(row["cer"] for row in rows),
        "cer_median": reporting.median(row["cer"] for row in rows),
        "wer_mean": reporting.mean(row["wer"] for row in rows),
        "wer_median": reporting.median(row["wer"] for row in rows),
        "exact_match_rate": reporting.mean(row["exact_match"] for row in rows),
        "valid_ocr_rate": reporting.mean(row["valid_ocr"] for row in rows),
        "empty_pred_rate": reporting.mean(row["empty_pred"] for row in rows),
    }


def summarize_by_writer(rows, method_name: str):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["writer"]].append(row)
    writer_rows = []
    for writer, writer_images in sorted(grouped.items(), key=lambda item: item[0]):
        writer_rows.append(
            {
                "method": method_name,
                "writer": writer,
                "num_images": len(writer_images),
                "cer_mean": reporting.mean(row["cer"] for row in writer_images),
                "cer_median": reporting.median(row["cer"] for row in writer_images),
                "wer_mean": reporting.mean(row["wer"] for row in writer_images),
                "wer_median": reporting.median(row["wer"] for row in writer_images),
                "exact_match_rate": reporting.mean(row["exact_match"] for row in writer_images),
                "valid_ocr_rate": reporting.mean(row["valid_ocr"] for row in writer_images),
                "empty_pred_rate": reporting.mean(row["empty_pred"] for row in writer_images),
            }
        )
    return writer_rows


def write_config(path: Path, args, num_records: int, num_missing: int):
    config = vars(args).copy()
    config["num_records"] = num_records
    config["num_missing"] = num_missing
    path.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run(args) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    records = load_records(args)
    existing = []
    missing = []
    for record in records:
        if Path(record["path"]).is_file():
            existing.append(record)
        else:
            missing.append(
                {
                    "method": args.method_name,
                    "writer": record["writer"],
                    "image": record["image"],
                    "relative_path": record["relative_path"],
                    "path": Path(record["path"]).as_posix(),
                    "target_text": record["target_text"],
                }
            )

    if getattr(args, "strict", False):
        if missing:
            raise ValueError(f"Missing OCR image {missing[0]['path']} ({len(missing)} missing)")
        keys = {(record["writer"], record["relative_path"]) for record in existing}
        if len(keys) != len(existing):
            raise ValueError("Duplicate OCR image keys")
        for record in existing:
            image_io.require_decodable(record["path"])

    backend = build_backend(args)
    rows = []
    batch_size = max(1, args.batch_size)
    for start in range(0, len(existing), batch_size):
        batch = existing[start : start + batch_size]
        preds = backend.predict(batch)
        if len(preds) != len(batch):
            raise ValueError(f"OCR returned {len(preds)} predictions for {len(batch)} images")
        for record, pred in zip(batch, preds):
            rows.append(evaluate_record(record, pred, args))
        if args.progress_every and len(rows) % args.progress_every < batch_size:
            print(f"[wmpe content] {len(rows)}/{len(existing)}")

    per_writer = summarize_by_writer(rows, args.method_name)
    summary = summarize_rows(rows, args.method_name, len(missing))

    reporting.write_csv(output_dir / "per_image_content.csv", rows, PER_IMAGE_FIELDS)
    reporting.write_csv(output_dir / "per_writer_content.csv", per_writer, PER_WRITER_FIELDS)
    reporting.write_csv(output_dir / "summary.csv", [summary], SUMMARY_FIELDS)
    reporting.write_summary(output_dir / "summary.txt", summary)
    reporting.write_csv(
        output_dir / "missing.csv",
        missing,
        ["method", "writer", "image", "relative_path", "path", "target_text"],
    )
    write_config(output_dir / "config.json", args, len(records), len(missing))

    print(f"Wrote WMPE content evaluation to {output_dir}")
