import csv
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

from inkshield.evaluation.common import image_io, reporting
from inkshield.evaluation.quality_backend import protocol as unified_protocol
from inkshield.evaluation.mimicry.evaluators.base import ImageRecord
from inkshield.evaluation.mimicry.evaluators.deepwriter import DeepWriterEvaluator
from inkshield.evaluation.mimicry.evaluators.supervised_cnn import SupervisedCNNEvaluator


PER_IMAGE_FIELDS = [
    "evaluator",
    "mode",
    "image",
    "writer",
    "top1_writer",
    "top1_correct",
    "top5_correct",
    "source_rank",
    "source_similarity",
    "top1_similarity",
    "max_non_source_similarity",
    "source_margin",
    "target_writer",
    "target_rank",
    "target_similarity",
    "target_top1",
    "target_top5",
    "target_over_source_margin",
    "target_over_top1_margin",
]

PER_WRITER_FIELDS = [
    "evaluator",
    "writer",
    "mode",
    "num_images",
    "top1_acc",
    "top5_acc",
    "wpsr_at1",
    "wpsr_at5",
    "mean_source_rank",
    "mean_source_similarity",
    "mean_source_margin",
    "target_writer",
    "target_coverage",
    "target_top1_rate",
    "target_top5_rate",
    "mean_target_rank",
    "mean_target_similarity",
    "mean_target_over_source_margin",
    "mean_target_over_top1_margin",
]

PAIR_DELTA_FIELDS = [
    "evaluator",
    "writer",
    "num_pairs",
    "clean_top1_acc",
    "protected_top1_acc",
    "clean_top5_acc",
    "protected_top5_acc",
    "top1_drop",
    "top5_drop",
    "source_rank_inc",
    "source_sim_drop",
    "margin_drop",
    "clean_target_top1_rate",
    "protected_target_top1_rate",
    "clean_target_top5_rate",
    "protected_target_top5_rate",
    "target_top1_gain",
    "target_top5_gain",
    "target_rank_dec",
    "target_sim_gain",
    "target_over_source_margin_gain",
    "target_over_top1_margin_gain",
]


def build_evaluator(args):
    if args.evaluator == "deepwriter":
        if not args.deepwriter_ckpt:
            raise ValueError("--deepwriter_ckpt is required when --evaluator deepwriter.")
        return DeepWriterEvaluator(
            ckpt=args.deepwriter_ckpt,
            batch_size=args.batch_size,
            device=args.device,
            strip_stride=args.deepwriter_strip_stride,
        )
    if args.evaluator == "supervised_cnn":
        if not args.supervised_cnn_ckpt:
            raise ValueError("--supervised_cnn_ckpt is required when --evaluator supervised_cnn.")
        return SupervisedCNNEvaluator(
            ckpt=args.supervised_cnn_ckpt,
            batch_size=args.batch_size,
            device=args.device,
        )
    raise ValueError(f"Unsupported evaluator: {args.evaluator}")


def records_from_root(root, max_per_writer=0):
    records = []
    mapping = image_io.writer_image_map(root, max_per_writer=max_per_writer)
    root = Path(root)
    for writer, paths in mapping.items():
        for path in paths:
            records.append(ImageRecord(path=path, writer=writer, rel_path=path.relative_to(root).as_posix()))
    return records


def records_from_mapping(root, mapping):
    root = Path(root)
    records = []
    for writer, paths in sorted(mapping.items()):
        for path in paths:
            records.append(ImageRecord(path=path, writer=writer, rel_path=path.relative_to(root).as_posix()))
    return records


def manifest_relative_path(row):
    rel = (row.get("clean_relative_path") or row.get("relative_path") or "").replace("\\", "/").strip()
    if rel:
        return rel
    writer = str(row.get("writer", "")).strip()
    image = str(row.get("image", "")).strip()
    if writer and image:
        return f"{writer}/{image}"
    raise ValueError(f"Cannot resolve gallery image from manifest row: {row}")


def build_gallery_records_from_manifest(root, manifest_path):
    root = Path(root)
    manifest_path = Path(manifest_path)
    mapping = defaultdict(list)
    with manifest_path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rel = manifest_relative_path(row)
            path = root / rel
            if not path.is_file():
                raise FileNotFoundError(f"Missing gallery image from manifest: {path}")
            writer = str(row.get("writer", "")).strip() or image_io.writer_from_relpath(rel)
            if not writer:
                raise ValueError(f"Cannot resolve writer from manifest row: {row}")
            mapping[writer].append(path)
    if not mapping:
        raise ValueError(f"No gallery rows found in manifest: {manifest_path}")
    return records_from_mapping(root, mapping), dict(mapping)


def records_from_image_map(root):
    root = Path(root)
    records = []
    for rel_path, path in sorted(image_io.list_images(root).items()):
        records.append(ImageRecord(path=path, writer=image_io.writer_from_relpath(rel_path), rel_path=rel_path))
    return records


def build_gallery_records(root, max_per_writer):
    mapping = image_io.writer_image_map(root, max_per_writer=max_per_writer)
    return records_from_mapping(root, mapping), mapping


def build_query_records(root, args, gallery_mapping=None):
    if args.query_manifest:
        records = build_records_from_protocol_manifest(root, args.query_manifest, args.query_split)
    elif args.balanced_query:
        records = records_from_mapping(root, image_io.writer_image_map(root, max_per_writer=0))
    else:
        records = records_from_image_map(root)
    records = check_gallery_overlap(records, args, gallery_mapping)
    if not args.query_manifest and args.balanced_query and args.query_max_per_writer > 0:
        by_writer = defaultdict(list)
        for record in records:
            by_writer[record.writer].append(record)
        records = [record for group in by_writer.values() for record in group[:args.query_max_per_writer]]
    return records


def check_gallery_overlap(records, args, gallery_mapping):
    if not args.exclude_gallery_from_query and not getattr(args, "strict", False):
        return records
    gallery_paths = {path.resolve() for paths in (gallery_mapping or {}).values() for path in paths}
    filtered = [record for record in records if record.path.resolve() not in gallery_paths]
    if args.exclude_gallery_from_query:
        if not filtered:
            raise ValueError("No query images remain after excluding the gallery")
        return filtered
    if len(filtered) != len(records):
        raise ValueError("Gallery and query images overlap; use --exclude_gallery_from_query to remove them")
    return records


def query_keys(records, label):
    keys = {(record.writer, record.path.stem) for record in records}
    if len(keys) != len(records):
        raise ValueError(f"{label}: duplicate (writer, word) query keys")
    return keys


def check_paired_queries(clean, protected):
    clean_keys = query_keys(clean, "clean")
    protected_keys = query_keys(protected, "protected")
    if clean_keys != protected_keys:
        raise ValueError(
            "Clean and protected (writer, word) keys differ: "
            f"clean-only {sorted(clean_keys - protected_keys)[:3]}, "
            f"protected-only {sorted(protected_keys - clean_keys)[:3]}"
        )


def build_records_from_protocol_manifest(root, manifest_path, split=""):
    root = Path(root)
    rows = []
    with Path(manifest_path).open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if split and row.get("split") != split:
                continue
            if row.get("is_gallery") in {"1", "true", "True"}:
                continue
            rel = manifest_relative_path(row)
            path = root / rel
            if not path.is_file():
                raise FileNotFoundError(f"Missing query image from manifest: {path}")
            writer = str(row.get("writer", "")).strip() or image_io.writer_from_relpath(rel)
            rows.append(ImageRecord(path=path, writer=writer, rel_path=rel))
    if not rows:
        raise ValueError(f"No query rows found in manifest={manifest_path} split={split!r}")
    return rows


def build_gallery(evaluator, records):
    embeddings = evaluator.encode(records)
    if len(embeddings) != len(records):
        raise ValueError(f"Gallery embedding count {len(embeddings)} does not match {len(records)} inputs")
    by_writer = defaultdict(list)
    for record, embedding in zip(records, embeddings):
        by_writer[record.writer].append(embedding.unsqueeze(0))
    writer_ids = []
    centroids = []
    for writer in sorted(by_writer):
        matrix = torch.cat(by_writer[writer], dim=0)
        writer_ids.append(writer)
        centroids.append(F.normalize(matrix.mean(dim=0, keepdim=True), p=2, dim=1))
    if not centroids:
        raise ValueError("No gallery embeddings were built.")
    return writer_ids, torch.cat(centroids, dim=0)


def build_target_maps(args):
    image_map = {}
    writer_map = {}
    if getattr(args, "target_metrics_csv", ""):
        image_map, writer_map = unified_protocol.read_target_maps(args.target_metrics_csv)
    if getattr(args, "target_pool_csv", ""):
        if not getattr(args, "target_slot", ""):
            raise ValueError("--target_slot is required when --target_pool_csv is provided.")
        pool = unified_protocol.read_target_pool(args.target_pool_csv, args.target_slot)
        for source_writer, row in pool.items():
            writer_map.setdefault(source_writer, row.get("target_writer", ""))
    return image_map, writer_map


def target_writer_for_record(record, image_target_map, writer_target_map):
    candidates = [
        record.rel_path.replace("\\", "/"),
        f"{record.writer}/{Path(record.rel_path).name}".replace("\\", "/"),
        Path(record.rel_path).name,
    ]
    for key in candidates:
        target = image_target_map.get(key)
        if target:
            return target
    return writer_target_map.get(record.writer, "")


def retrieve_one(
    evaluator_name,
    mode,
    record,
    embedding,
    writer_ids,
    gallery_embeddings,
    image_target_map=None,
    writer_target_map=None,
):
    similarities = torch.mv(gallery_embeddings, embedding)
    order = torch.argsort(similarities, descending=True)
    ordered_writers = [writer_ids[int(index)] for index in order]
    source_writer = record.writer
    if source_writer not in writer_ids:
        raise ValueError(f"Source writer {source_writer!r} is absent from the gallery")
    source_rank = ordered_writers.index(source_writer) + 1
    source_idx = writer_ids.index(source_writer)
    source_similarity = float(similarities[source_idx].cpu())
    non_source = [float(similarities[int(index)].cpu()) for index in order if writer_ids[int(index)] != source_writer]
    max_non_source = max(non_source) if non_source else ""
    margin = source_similarity - max_non_source if max_non_source != "" else ""
    row = {
        "evaluator": evaluator_name,
        "mode": mode,
        "image": record.rel_path,
        "writer": source_writer,
        "top1_writer": ordered_writers[0],
        "top1_correct": int(ordered_writers[0] == source_writer),
        "top5_correct": int(source_writer in ordered_writers[:5]),
        "source_rank": source_rank,
        "source_similarity": source_similarity,
        "top1_similarity": float(similarities[order[0]].cpu()),
        "max_non_source_similarity": max_non_source,
        "source_margin": margin,
    }
    target_writer = target_writer_for_record(record, image_target_map or {}, writer_target_map or {})
    row.update(
        {
            "target_writer": target_writer,
            "target_rank": "",
            "target_similarity": "",
            "target_top1": "",
            "target_top5": "",
            "target_over_source_margin": "",
            "target_over_top1_margin": "",
        }
    )
    if target_writer:
        if target_writer not in writer_ids:
            raise ValueError(
                f"Target writer {target_writer} for {record.rel_path} is not present in the gallery. "
                "Add this writer to --gallery_root/--gallery_manifest or extend WMPE with a target gallery."
            )
        target_idx = writer_ids.index(target_writer)
        target_similarity = float(similarities[target_idx].cpu())
        target_rank = ordered_writers.index(target_writer) + 1
        row.update(
            {
                "target_rank": target_rank,
                "target_similarity": target_similarity,
                "target_top1": int(ordered_writers[0] == target_writer),
                "target_top5": int(target_writer in ordered_writers[:5]),
                "target_over_source_margin": target_similarity - source_similarity if source_similarity != "" else "",
                "target_over_top1_margin": target_similarity - float(similarities[order[0]].cpu()),
            }
        )
    return row


def evaluate_records(
    evaluator,
    records,
    mode,
    writer_ids,
    gallery_embeddings,
    max_images=0,
    progress_every=100,
    image_target_map=None,
    writer_target_map=None,
):
    if max_images and max_images > 0:
        records = records[:max_images]
    missing_writers = {record.writer for record in records} - set(writer_ids)
    if missing_writers:
        raise ValueError(f"Source writers absent from the gallery: {sorted(missing_writers)}")
    embeddings = evaluator.encode(records)
    if len(embeddings) != len(records):
        raise ValueError(f"{mode} embedding count {len(embeddings)} does not match {len(records)} inputs")
    rows = []
    for index, (record, embedding) in enumerate(zip(records, embeddings), start=1):
        rows.append(
            retrieve_one(
                evaluator.name,
                mode,
                record,
                embedding,
                writer_ids,
                gallery_embeddings,
                image_target_map=image_target_map,
                writer_target_map=writer_target_map,
            )
        )
        if progress_every and (index == 1 or index % progress_every == 0 or index == len(records)):
            print(f"[wmpe mimicry {mode}] {index}/{len(records)} {record.rel_path}", flush=True)
    return rows


def summarize_by_writer(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["writer"], row["mode"])].append(row)
    out = []
    for (writer, mode), selected in sorted(grouped.items()):
        top1 = reporting.mean(row["top1_correct"] for row in selected)
        top5 = reporting.mean(row["top5_correct"] for row in selected)
        target_rows = [row for row in selected if row.get("target_writer")]
        target_writers = sorted({row["target_writer"] for row in target_rows})
        target_writer = target_writers[0] if len(target_writers) == 1 else ";".join(target_writers)
        out.append(
            {
                "evaluator": selected[0]["evaluator"],
                "writer": writer,
                "mode": mode,
                "num_images": len(selected),
                "top1_acc": top1,
                "top5_acc": top5,
                "wpsr_at1": 1.0 - top1 if top1 != "" else "",
                "wpsr_at5": 1.0 - top5 if top5 != "" else "",
                "mean_source_rank": reporting.mean(row["source_rank"] for row in selected),
                "mean_source_similarity": reporting.mean(row["source_similarity"] for row in selected),
                "mean_source_margin": reporting.mean(row["source_margin"] for row in selected),
                "target_writer": target_writer,
                "target_coverage": len(target_rows) / len(selected) if selected else "",
                "target_top1_rate": reporting.mean(row["target_top1"] for row in target_rows),
                "target_top5_rate": reporting.mean(row["target_top5"] for row in target_rows),
                "mean_target_rank": reporting.mean(row["target_rank"] for row in target_rows),
                "mean_target_similarity": reporting.mean(row["target_similarity"] for row in target_rows),
                "mean_target_over_source_margin": reporting.mean(
                    row["target_over_source_margin"] for row in target_rows
                ),
                "mean_target_over_top1_margin": reporting.mean(
                    row["target_over_top1_margin"] for row in target_rows
                ),
            }
        )
    return out


def summarize_pair_deltas(per_writer_rows):
    by_writer = defaultdict(dict)
    for row in per_writer_rows:
        by_writer[row["writer"]][row["mode"]] = row
    out = []
    for writer, modes in sorted(by_writer.items()):
        if "clean" not in modes or "protected" not in modes:
            continue
        clean = modes["clean"]
        protected = modes["protected"]
        out.append(
            {
                "evaluator": clean["evaluator"],
                "writer": writer,
                "num_pairs": int(clean["num_images"]),
                "clean_top1_acc": clean["top1_acc"],
                "protected_top1_acc": protected["top1_acc"],
                "clean_top5_acc": clean["top5_acc"],
                "protected_top5_acc": protected["top5_acc"],
                "top1_drop": clean["top1_acc"] - protected["top1_acc"],
                "top5_drop": clean["top5_acc"] - protected["top5_acc"],
                "source_rank_inc": protected["mean_source_rank"] - clean["mean_source_rank"],
                "source_sim_drop": clean["mean_source_similarity"] - protected["mean_source_similarity"],
                "margin_drop": clean["mean_source_margin"] - protected["mean_source_margin"]
                if clean["mean_source_margin"] != "" and protected["mean_source_margin"] != ""
                else "",
                "clean_target_top1_rate": clean["target_top1_rate"],
                "protected_target_top1_rate": protected["target_top1_rate"],
                "clean_target_top5_rate": clean["target_top5_rate"],
                "protected_target_top5_rate": protected["target_top5_rate"],
                "target_top1_gain": protected["target_top1_rate"] - clean["target_top1_rate"]
                if protected["target_top1_rate"] != "" and clean["target_top1_rate"] != ""
                else "",
                "target_top5_gain": protected["target_top5_rate"] - clean["target_top5_rate"]
                if protected["target_top5_rate"] != "" and clean["target_top5_rate"] != ""
                else "",
                "target_rank_dec": clean["mean_target_rank"] - protected["mean_target_rank"]
                if clean["mean_target_rank"] != "" and protected["mean_target_rank"] != ""
                else "",
                "target_sim_gain": protected["mean_target_similarity"] - clean["mean_target_similarity"]
                if protected["mean_target_similarity"] != "" and clean["mean_target_similarity"] != ""
                else "",
                "target_over_source_margin_gain": protected["mean_target_over_source_margin"]
                - clean["mean_target_over_source_margin"]
                if protected["mean_target_over_source_margin"] != ""
                and clean["mean_target_over_source_margin"] != ""
                else "",
                "target_over_top1_margin_gain": protected["mean_target_over_top1_margin"]
                - clean["mean_target_over_top1_margin"]
                if protected["mean_target_over_top1_margin"] != "" and clean["mean_target_over_top1_margin"] != ""
                else "",
            }
        )
    return out


def summarize_global(per_image_rows, per_writer_rows, pair_delta_rows, args, gallery_records):
    summary = {
        "evaluator": args.evaluator,
        "protocol": "wmpe_mimicry",
        "gallery_root": args.gallery_root,
        "gallery_manifest": args.gallery_manifest,
        "query_dir": args.query_dir,
        "query_manifest": args.query_manifest,
        "query_split": args.query_split,
        "clean_gen_dir": args.clean_gen_dir,
        "protected_gen_dir": args.protected_gen_dir,
        "target_pool_csv": args.target_pool_csv,
        "target_slot": args.target_slot,
        "target_metrics_csv": args.target_metrics_csv,
        "max_gallery_per_writer": args.max_gallery_per_writer,
        "balanced_query": args.balanced_query,
        "exclude_gallery_from_query": args.exclude_gallery_from_query,
        "query_max_per_writer": args.query_max_per_writer,
    }
    summary["gallery_images"] = len(gallery_records)
    summary["gallery_writers"] = len({record.writer for record in gallery_records})
    for mode in sorted({row["mode"] for row in per_writer_rows}):
        selected = [row for row in per_writer_rows if row["mode"] == mode]
        summary[f"{mode}_writers"] = len(selected)
        summary[f"{mode}_mean_writer_top1_acc"] = reporting.mean(row["top1_acc"] for row in selected)
        summary[f"{mode}_mean_writer_top5_acc"] = reporting.mean(row["top5_acc"] for row in selected)
        summary[f"{mode}_mean_writer_wpsr_at1"] = reporting.mean(row["wpsr_at1"] for row in selected)
        summary[f"{mode}_mean_writer_wpsr_at5"] = reporting.mean(row["wpsr_at5"] for row in selected)
        summary[f"{mode}_median_writer_source_rank"] = reporting.median(row["mean_source_rank"] for row in selected)
        summary[f"{mode}_mean_writer_source_similarity"] = reporting.mean(row["mean_source_similarity"] for row in selected)
        summary[f"{mode}_mean_writer_source_margin"] = reporting.mean(row["mean_source_margin"] for row in selected)
        summary[f"{mode}_mean_writer_target_coverage"] = reporting.mean(row["target_coverage"] for row in selected)
        summary[f"{mode}_mean_writer_target_top1_rate"] = reporting.mean(row["target_top1_rate"] for row in selected)
        summary[f"{mode}_mean_writer_target_top5_rate"] = reporting.mean(row["target_top5_rate"] for row in selected)
        summary[f"{mode}_median_writer_target_rank"] = reporting.median(row["mean_target_rank"] for row in selected)
        summary[f"{mode}_mean_writer_target_similarity"] = reporting.mean(
            row["mean_target_similarity"] for row in selected
        )
        summary[f"{mode}_mean_writer_target_over_source_margin"] = reporting.mean(
            row["mean_target_over_source_margin"] for row in selected
        )
        summary[f"{mode}_mean_writer_target_over_top1_margin"] = reporting.mean(
            row["mean_target_over_top1_margin"] for row in selected
        )
    if pair_delta_rows:
        summary["paired_writers"] = len(pair_delta_rows)
        for key in [
            "top1_drop",
            "top5_drop",
            "source_rank_inc",
            "source_sim_drop",
            "margin_drop",
            "target_top1_gain",
            "target_top5_gain",
            "target_rank_dec",
            "target_sim_gain",
            "target_over_source_margin_gain",
            "target_over_top1_margin_gain",
        ]:
            summary[f"mean_writer_{key}"] = reporting.mean(row[key] for row in pair_delta_rows)
            summary[f"median_writer_{key}"] = reporting.median(row[key] for row in pair_delta_rows)
    summary["per_image_rows"] = len(per_image_rows)
    return summary


def run(args):
    image_target_map, writer_target_map = build_target_maps(args)
    if args.gallery_manifest:
        gallery_records, gallery_mapping = build_gallery_records_from_manifest(args.gallery_root, args.gallery_manifest)
    else:
        gallery_records, gallery_mapping = build_gallery_records(args.gallery_root, args.max_gallery_per_writer)
    groups = {}
    if args.query_dir:
        groups["query"] = build_query_records(args.query_dir, args, gallery_mapping)
    if args.clean_gen_dir:
        groups["clean"] = check_gallery_overlap(records_from_image_map(args.clean_gen_dir), args, gallery_mapping)
    if args.protected_gen_dir:
        groups["protected"] = check_gallery_overlap(records_from_image_map(args.protected_gen_dir), args, gallery_mapping)
    if not groups:
        raise ValueError("Pass at least one of --query_dir, --clean_gen_dir, or --protected_gen_dir.")
    for mode, records in groups.items():
        if not records:
            raise ValueError(f"No {mode} query images")
    if "clean" in groups and "protected" in groups:
        check_paired_queries(groups["clean"], groups["protected"])
        if args.max_images > 0:
            for mode in ("clean", "protected"):
                groups[mode] = sorted(groups[mode], key=lambda record: (record.writer, record.path.stem))
    if getattr(args, "strict", False):
        for record in gallery_records:
            image_io.require_decodable(record.path)
        for mode, records in groups.items():
            query_keys(records, mode)
            selected = records[:args.max_images] if args.max_images > 0 else records
            for record in selected:
                image_io.require_decodable(record.path)

    evaluator = build_evaluator(args)
    writer_ids, gallery_embeddings = build_gallery(evaluator, gallery_records)
    rows = []
    for mode, records in groups.items():
        rows.extend(
            evaluate_records(
                evaluator,
                records,
                mode,
                writer_ids,
                gallery_embeddings,
                args.max_images,
                args.progress_every,
                image_target_map=image_target_map,
                writer_target_map=writer_target_map,
            )
        )
    per_writer = summarize_by_writer(rows)
    pair_deltas = summarize_pair_deltas(per_writer)
    summary = summarize_global(rows, per_writer, pair_deltas, args, gallery_records)

    output_dir = Path(args.output_dir)
    reporting.write_csv(output_dir / "per_image_metrics.csv", rows, PER_IMAGE_FIELDS)
    reporting.write_csv(output_dir / "per_writer_metrics.csv", per_writer, PER_WRITER_FIELDS)
    reporting.write_csv(output_dir / "per_writer_pair_deltas.csv", pair_deltas, PAIR_DELTA_FIELDS)
    reporting.write_csv(output_dir / "summary.csv", [summary])
    reporting.write_summary(output_dir / "summary.txt", summary)
    print(f"Wrote WMPE mimicry evaluation to {output_dir}", flush=True)
    return summary
