"""Check the released Table 1 protocol and produce the two paper rows."""

import argparse
import csv
import math
import re
import sys
from collections import Counter
from pathlib import Path, PurePosixPath


REPO = Path(__file__).resolve().parents[1]
REFERENCE = "canonical_one_reference_161.csv"
GALLERY = "gallery_five_reference_161.csv"
TARGETS = "target_pool_far_p95.csv"
WORDS = "oovu_words.txt"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def check_relative_images(rows, writer_key, path_key, label):
    paths = []
    for row in rows:
        path = row[path_key]
        parts = PurePosixPath(path).parts
        if (
            not row[writer_key].isdigit()
            or len(parts) != 2
            or parts[0] != row[writer_key]
            or not re.fullmatch(r"[A-Za-z0-9_.-]+\.png", parts[1])
            or path != "/".join(parts)
        ):
            raise ValueError(f"{label}: invalid image path {path!r}")
        paths.append(path)
    if len(set(paths)) != len(paths):
        raise ValueError(f"{label}: duplicate image paths")
    return set(paths)


def check_required_paths(root, paths, label):
    missing = sorted(p for p in paths if not (root / p).is_file())
    if missing:
        raise ValueError(f"{label}: {len(missing)} missing files under {root}: {', '.join(missing[:4])}")


def protocol(manifests, data_root=None, clean_laplace_root=None):
    refs = read_csv(manifests / REFERENCE)
    gallery = read_csv(manifests / GALLERY)
    targets = read_csv(manifests / TARGETS)
    words = (manifests / WORDS).read_text(encoding="utf-8-sig").splitlines()
    ref_paths = check_relative_images(refs, "writer", "relative_path", "references")
    gallery_paths = check_relative_images(gallery, "writer", "relative_path", "gallery")
    writer_counts = Counter(row["writer"] for row in refs)
    gallery_counts = Counter(row["writer"] for row in gallery)
    if len(writer_counts) != 161 or set(writer_counts.values()) != {1}:
        raise ValueError("expected exactly one reference for each of 161 writers")
    if set(writer_counts) != set(gallery_counts) or set(gallery_counts.values()) != {5}:
        raise ValueError("expected the same 161 writers, with five gallery images each")
    if any(row["image"] != PurePosixPath(row["relative_path"]).name for row in refs + gallery):
        raise ValueError("image column must agree with relative_path")
    gallery_slots = {(row["writer"], int(row["ref_slot"])) for row in gallery}
    if len(gallery_slots) != 805 or len({slot for _, slot in gallery_slots}) != 5:
        raise ValueError("gallery slots must identify the five references for each writer")
    source_counts = Counter(row["source_writer"] for row in targets)
    if source_counts != writer_counts:
        raise ValueError("expected one P95 target record per reference writer")
    for row in targets:
        writer = row["target_writer"]
        path = row["target_image"]
        check_relative_images([row], "target_writer", "target_image", "P95 target")
        if (
            writer not in writer_counts
            or row["source_writer"] == writer
            or row["target_slot"] != "far_p95"
            or float(row["target_percentile"]) != 0.95
        ):
            raise ValueError(f"invalid P95 record for {row['source_writer']}: {path}")
    if len(words) != 80 or len(set(words)) != 80 or any(
        not re.fullmatch(r"[A-Za-z0-9]+", word) for word in words
    ):
        raise ValueError("expected 80 distinct, nonempty OOV-U words in historical order")
    if data_root is not None:
        target_paths = {row["target_image"] for row in targets}
        check_required_paths(data_root / "test", ref_paths | gallery_paths | target_paths, "IAM64-new")
    if clean_laplace_root is not None:
        check_required_paths(clean_laplace_root, ref_paths, "canonical clean Laplace inputs")
    return refs, gallery, targets, words


def use_subset(refs, gallery, targets, words, writers_limit, words_limit, output):
    refs = refs[:writers_limit]
    if not refs or not words[:words_limit]:
        raise ValueError("writer and word counts must be positive")
    words = words[:words_limit]
    writers = {row["writer"] for row in refs}
    targets = [row for row in targets if row["source_writer"] in writers]
    # Keep the full gallery so every requested writer and every decoy can be ranked.
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / REFERENCE, refs)
    write_csv(output / GALLERY, gallery)
    write_csv(output / TARGETS, targets)
    (output / WORDS).write_text("\n".join(words) + "\n", encoding="utf-8")


def check_images(root, refs, words, writer_limit, word_limit, decode=False):
    expected = {f"{r['writer']}/{word}.png" for r in refs[:writer_limit] for word in words[:word_limit]}
    present = {path.relative_to(root).as_posix() for path in root.rglob("*.png") if path.is_file()}
    missing, excess = sorted(expected - present), sorted(present - expected)
    if missing or excess:
        raise ValueError(
            f"{root}: expected {len(expected)} query images; "
            f"{len(missing)} missing ({', '.join(missing[:3])}), "
            f"{len(excess)} unexpected ({', '.join(excess[:3])})"
        )
    if decode:
        from inkshield.evaluation.common.image_io import require_decodable

        for relative in sorted(expected):
            require_decodable(root / relative)
    unit = "decoded query images" if decode else "query paths"
    print(f"{root}: {len(expected)} {unit} passed")


def check_coverage_keys(rows, expected, label, path_key="relative_path"):
    keys = set()
    for row in rows:
        path = row[path_key]
        parts = PurePosixPath(path).parts
        if not parts or row["writer"] != parts[0]:
            raise ValueError(f"{label}: writer mismatch for {path}")
        if path in keys:
            raise ValueError(f"{label}: duplicate evaluated image {path}")
        keys.add(path)
    if keys != expected:
        raise ValueError(
            f"{label}: wrong evaluated image keys; "
            f"missing {sorted(expected - keys)[:3]}, unexpected {sorted(keys - expected)[:3]}"
        )


def check_evaluation_coverage(evaluation, refs, words):
    writers = {row["writer"] for row in refs}
    queries = {f"{writer}/{word}.png" for writer in writers for word in words}
    references = {row["relative_path"] for row in refs}
    stealth = evaluation / "stealth/inkshield"
    check_coverage_keys(read_csv(stealth / "per_image_stealth.csv"), references, "stealth")
    stealth_summary = read_csv(stealth / "summary.csv")[0]
    if int(stealth_summary["num_images"]) != len(references) or int(stealth_summary["num_writers"]) != len(writers):
        raise ValueError("stealth: incomplete summary coverage")
    for name in ("supervised_cnn", "deepwriter"):
        folder = evaluation / "mimicry" / name
        rows = read_csv(folder / "per_image_metrics.csv")
        summary = read_csv(folder / "summary.csv")[0]
        for mode in ("clean", "protected"):
            check_coverage_keys([r for r in rows if r["mode"] == mode], queries, f"{name}/{mode}", "image")
            if int(summary[f"{mode}_writers"]) != len(writers):
                raise ValueError(f"{name}/{mode}: incomplete summary coverage")
        if len(rows) != 2 * len(queries) or int(summary["per_image_rows"]) != len(rows):
            raise ValueError(f"{name}: unexpected retrieval row count")
    real_references = {}
    for folder in ("clean", "inkshield"):
        content = evaluation / "content" / folder
        check_coverage_keys(read_csv(content / "per_image_content.csv"), queries, f"OCR/{folder}")
        content_summary = read_csv(content / "summary.csv")[0]
        if (int(content_summary["num_images"]) != len(queries)
                or int(content_summary["num_writers"]) != len(writers)
                or int(content_summary["num_missing"]) != 0):
            raise ValueError(f"OCR/{folder}: incomplete summary coverage")

        quality = evaluation / "quality" / folder
        check_coverage_keys(read_csv(quality / "per_image_shape.csv"), queries, f"quality/{folder}")
        rows = read_csv(quality / "per_writer_quality.csv")
        if len(rows) != len(writers) or {row["writer"] for row in rows} != writers:
            raise ValueError(f"quality/{folder}: wrong evaluated writer keys")
        for row in rows:
            if (row["status"] != "ok" or int(row["num_gen"]) != len(words) or int(row["num_real"]) < 2
                    or not re.fullmatch(r"[0-9a-f]{64}", row["real_sha256"])):
                raise ValueError(f"quality/{folder}: incomplete coverage for writer {row['writer']}")
            metric(row, "writer_hwd", 3)
            metric(row, "writer_fid_crop64", 2)
        quality_summary = read_csv(quality / "summary.csv")[0]
        if (int(quality_summary["num_writers"]) != len(writers)
                or int(quality_summary["valid_writers"]) != len(writers)
                or int(quality_summary["fid_writers"]) != len(writers)
                or int(quality_summary["total_gen"]) != len(queries)
                or int(quality_summary["total_real"]) != sum(int(row["num_real"]) for row in rows)):
            raise ValueError(f"quality/{folder}: incomplete summary coverage")
        real_references[folder] = {row["writer"]: (row["num_real"], row["real_sha256"]) for row in rows}
    if real_references["clean"] != real_references["inkshield"]:
        raise ValueError("Clean and InkShield quality evaluations used different real reference images")


def metric(summary, key, decimals, scale=1):
    value = float(summary[key])
    if not math.isfinite(value):
        raise ValueError(f"non-finite result for {key}")
    return f"{value * scale:.{decimals}f}"


def table_rows(evaluation):
    def summary(stage):
        path = evaluation / stage / "summary.csv"
        rows = read_csv(path)
        if len(rows) != 1:
            raise ValueError(f"expected one aggregate row in {path}")
        return rows[0]

    resnet = summary("mimicry/supervised_cnn")
    deepwriter = summary("mimicry/deepwriter")
    stealth = summary("stealth/inkshield")
    for name, mode, folder in [("Clean", "clean", "clean"), ("InkShield", "protected", "inkshield")]:
        content = summary(f"content/{folder}")
        quality = summary(f"quality/{folder}")
        yield {
            "method": name,
            "resnet_top1_pct": metric(resnet, f"{mode}_mean_writer_top1_acc", 2, 100),
            "resnet_top5_pct": metric(resnet, f"{mode}_mean_writer_top5_acc", 2, 100),
            "deepwriter_top1_pct": metric(deepwriter, f"{mode}_mean_writer_top1_acc", 2, 100),
            "deepwriter_top5_pct": metric(deepwriter, f"{mode}_mean_writer_top5_acc", 2, 100),
            "lpips": "" if mode == "clean" else metric(stealth, "attack_lpips", 4),
            "psnr_db": "" if mode == "clean" else metric(stealth, "attack_psnr", 2),
            "ssim": "" if mode == "clean" else metric(stealth, "attack_ssim", 4),
            "bg_abs": "" if mode == "clean" else metric(stealth, "bg_abs", 4),
            "bg_energy_pct": "" if mode == "clean" else metric(stealth, "bg_energy_ratio", 2, 100),
            "cer_pct": metric(content, "cer_mean", 2, 100),
            "hwd": metric(quality, "mean_writer_hwd", 3),
            "fid": metric(quality, "mean_writer_fid_crop64", 2),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifests", type=Path, default=REPO / "manifests")
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate")
    validate.add_argument("--data-root", type=Path)
    validate.add_argument("--clean-laplace-root", type=Path)
    subset = commands.add_parser("subset")
    subset.add_argument("--output", type=Path, required=True)
    images = commands.add_parser("check-images")
    images.add_argument("--generated", type=Path, required=True)
    images.add_argument("--decode", action="store_true", help="Fully decode each expected image")
    summarize = commands.add_parser("summarize")
    for command in [subset, images, summarize]:
        command.add_argument("--limit-writers", type=int, choices=range(1, 162), default=161, metavar="1–161")
        command.add_argument("--limit-words", type=int, choices=range(1, 81), default=80, metavar="1–80")
    summarize.add_argument("--evaluation", type=Path, required=True)
    summarize.add_argument("--strict-coverage", action="store_true", help="Validate the per-image and per-writer evidence of a new evaluation")
    summarize.add_argument("--check-paper", action="store_true", help="Compare the Clean and InkShield rows with the frozen published values")
    args = parser.parse_args()

    if args.command == "summarize":
        if args.strict_coverage:
            refs, _, _, words = protocol(args.manifests)
            check_evaluation_coverage(args.evaluation, refs[:args.limit_writers], words[:args.limit_words])
        rows = list(table_rows(args.evaluation))
        writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        if args.check_paper:
            expected = read_csv(REPO / "expected" / "paper_table1.csv")
            if len(expected) != 2:
                raise ValueError("expected two published rows")
            differences = [
                f"{got['method']} {key}: got {got[key]}, paper {reference[key]}"
                for got, reference in zip(rows, expected)
                for key in got
                if got[key] != reference[key]
            ]
            if differences:
                raise ValueError("differences after paper rounding:\n" + "\n".join(differences))
        return
    refs, gallery, targets, words = protocol(
        args.manifests, getattr(args, "data_root", None), getattr(args, "clean_laplace_root", None)
    )
    if args.command == "validate":
        print(f"{len(refs)} writers, {len(gallery)} gallery images, {len(words)} words, {len(refs) * len(words)} queries")
    elif args.command == "subset":
        use_subset(refs, gallery, targets, words, args.limit_writers, args.limit_words, args.output)
    else:
        check_images(args.generated, refs, words, args.limit_writers, args.limit_words, args.decode)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(str(exc))
