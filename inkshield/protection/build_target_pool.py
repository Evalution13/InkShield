import argparse
import csv
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from inkshield.protection import surrogate as core

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
DEFAULT_TARGET_SLOTS = [
    ("near_p10", 0.10),
    ("near_p20", 0.20),
    ("near_p30", 0.30),
    ("far_p70", 0.70),
    ("far_p80", 0.80),
    ("far_p90", 0.90),
]

EXTREME_TARGET_SLOTS = [
    ("near_p01", 0.01),
    ("near_p03", 0.03),
    ("near_p05", 0.05),
    ("far_p95", 0.95),
    ("far_p97", 0.97),
    ("far_p99", 0.99),
]

CSV_FIELDS = [
    "source_writer",
    "target_slot",
    "target_percentile",
    "target_rank",
    "target_writer",
    "target_image",
    "distance",
    "low_distance",
    "high_distance",
    "source_num_images",
    "target_num_images",
    "source_intra_low",
    "source_intra_high",
    "target_intra_low",
    "target_intra_high",
    "target_medoid_distance",
]


def effective_split_root(root, split):
    root = Path(root).resolve()
    if split:
        root = root / split
    if not root.is_dir():
        raise FileNotFoundError(f"Missing root: {root}")
    return root


def list_writer_images(root):
    writer_to_images = {}
    for writer_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        images = sorted(
            path
            for path in writer_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if images:
            writer_to_images[writer_dir.name] = images
    if not writer_to_images:
        raise ValueError(f"No writer images found under {root}")
    return writer_to_images


def cosine_distance(a, b):
    return float((1.0 - F.cosine_similarity(a, b, dim=1).mean()).detach().cpu())


def normalize_mean(embeddings):
    stacked = torch.cat(embeddings, dim=0)
    return F.normalize(stacked.mean(dim=0, keepdim=True), p=2, dim=1)


def mean_distance_to_proto(embeddings, proto):
    if not embeddings:
        return 0.0
    values = [cosine_distance(emb, proto) for emb in embeddings]
    return sum(values) / len(values)


def choose_index(num_candidates, percentile, used_indices):
    if num_candidates <= 0:
        raise ValueError("No candidates are available")
    raw = int(round(percentile * (num_candidates - 1)))
    raw = min(max(raw, 0), num_candidates - 1)
    if raw not in used_indices:
        used_indices.add(raw)
        return raw

    for radius in range(1, num_candidates):
        for idx in (raw - radius, raw + radius):
            if 0 <= idx < num_candidates and idx not in used_indices:
                used_indices.add(idx)
                return idx
    return raw


def build_model(opt, device):
    model_opt = SimpleNamespace(
        cfg_file=str(Path(opt.cfg).resolve()),
        one_dm=str(Path(opt.one_dm).resolve()),
        diffusion_weight=0.0,
    )
    return core.build_model(model_opt, device)


def compute_writer_features(model, writer_to_images, root, opt, device):
    mix_net = model.mix_net
    result = {}
    with torch.no_grad():
        for writer, images in writer_to_images.items():
            low_embeddings = []
            high_embeddings = []
            image_rows = []
            for index, image_path in enumerate(images, start=1):
                clean = core.load_grayscale_image(image_path, device, opt.resize_height)
                laplace = core.laplace_tensor(clean)
                low = core.low_style_embedding(mix_net, clean)
                high = core.high_style_embedding(mix_net, laplace)
                low = low.detach().cpu()
                high = high.detach().cpu()
                low_embeddings.append(low)
                high_embeddings.append(high)
                image_rows.append(
                    {
                        "path": image_path,
                        "rel": image_path.relative_to(root).as_posix(),
                        "low": low.detach(),
                        "high": high.detach(),
                    }
                )
                if opt.log_every > 0 and index % opt.log_every == 0:
                    print(f"[{writer}] embedded {index}/{len(images)} images", flush=True)

            low_proto = normalize_mean(low_embeddings)
            high_proto = normalize_mean(high_embeddings)
            for row in image_rows:
                row["medoid_distance"] = (
                    opt.low_weight * cosine_distance(row["low"], low_proto)
                    + opt.high_weight * cosine_distance(row["high"], high_proto)
                )
            medoid = min(image_rows, key=lambda row: row["medoid_distance"])
            result[writer] = {
                "low_proto": low_proto,
                "high_proto": high_proto,
                "images": image_rows,
                "num_images": len(image_rows),
                "intra_low": mean_distance_to_proto(low_embeddings, low_proto),
                "intra_high": mean_distance_to_proto(high_embeddings, high_proto),
                "medoid": medoid,
            }
            print(f"Built prototype for writer {writer} from {len(image_rows)} images", flush=True)
    return result


def parse_target_slots(slot_set):
    if slot_set == "default":
        return DEFAULT_TARGET_SLOTS
    if slot_set == "extreme":
        return EXTREME_TARGET_SLOTS
    if slot_set == "default,extreme":
        return DEFAULT_TARGET_SLOTS + EXTREME_TARGET_SLOTS
    if slot_set == "extreme,default":
        return EXTREME_TARGET_SLOTS + DEFAULT_TARGET_SLOTS

    slots = []
    for item in slot_set.split(","):
        item = item.strip()
        if not item:
            continue
        name, value = item.split(":", 1)
        slots.append((name.strip(), float(value)))
    if not slots:
        raise ValueError("No target slots were provided")
    return slots


def build_rows(features, opt):
    rows = []
    writer_ids = sorted(features.keys())
    target_slots = parse_target_slots(opt.target_slots)
    for source in writer_ids:
        source_feat = features[source]
        candidates = []
        for target in writer_ids:
            if target == source:
                continue
            target_feat = features[target]
            if target_feat["num_images"] < opt.min_target_images:
                continue
            low_distance = cosine_distance(source_feat["low_proto"], target_feat["low_proto"])
            high_distance = cosine_distance(source_feat["high_proto"], target_feat["high_proto"])
            distance = opt.low_weight * low_distance + opt.high_weight * high_distance
            candidates.append(
                {
                    "target": target,
                    "distance": distance,
                    "low_distance": low_distance,
                    "high_distance": high_distance,
                }
            )
        candidates.sort(key=lambda row: row["distance"])
        if len(candidates) < len(target_slots):
            raise ValueError(f"Writer {source} has only {len(candidates)} target candidates")

        used_indices = set()
        for slot, percentile in target_slots:
            target_index = choose_index(len(candidates), percentile, used_indices)
            selected = candidates[target_index]
            target_feat = features[selected["target"]]
            medoid = target_feat["medoid"]
            rows.append(
                {
                    "source_writer": source,
                    "target_slot": slot,
                    "target_percentile": percentile,
                    "target_rank": target_index + 1,
                    "target_writer": selected["target"],
                    "target_image": medoid["rel"],
                    "distance": selected["distance"],
                    "low_distance": selected["low_distance"],
                    "high_distance": selected["high_distance"],
                    "source_num_images": source_feat["num_images"],
                    "target_num_images": target_feat["num_images"],
                    "source_intra_low": source_feat["intra_low"],
                    "source_intra_high": source_feat["intra_high"],
                    "target_intra_low": target_feat["intra_low"],
                    "target_intra_high": target_feat["intra_high"],
                    "target_medoid_distance": medoid["medoid_distance"],
                }
            )
    return rows


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def partition_mapping(mapping, rank, world_size):
    return {
        writer: images
        for index, (writer, images) in enumerate(sorted(mapping.items()))
        if index % world_size == rank
    }


def gather_feature_maps(local_features, world_size):
    if world_size == 1:
        return local_features
    gathered = [None for _ in range(world_size)]
    dist.all_gather_object(gathered, local_features)
    merged = {}
    for feature_map in gathered:
        merged.update(feature_map)
    return merged


def parse_args():
    parser = argparse.ArgumentParser(description="Build One-DM distance-stratified target pools.")
    parser.add_argument("--style_root", default="/path/to/IAM64-new")
    parser.add_argument("--laplace_root", default="/path/to/IAM64_laplace", help="Reserved for symmetry; Laplace is recomputed from style images.")
    parser.add_argument("--split", default="test")
    parser.add_argument("--one_dm", required=True)
    parser.add_argument("--cfg", default="/path/to/onedm/configs/IAM64.yml")
    parser.add_argument("--output_csv", default="outputs/target_pool/target_pool_onedm.csv")
    parser.add_argument(
        "--target_slots",
        default="default",
        help=(
            "Target slot set. Use default, extreme, default,extreme, "
            "or a comma-separated custom list like near_p01:0.01,far_p99:0.99."
        ),
    )
    parser.add_argument("--low_weight", type=float, default=2.0)
    parser.add_argument("--high_weight", type=float, default=1.0)
    parser.add_argument("--min_target_images", type=int, default=1)
    parser.add_argument("--resize_height", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dist_backend", choices=["auto", "nccl", "gloo"], default="auto")
    parser.add_argument("--log_every", type=int, default=0)
    return parser.parse_args()


def main():
    opt = parse_args()
    rank, local_rank, world_size, device = core.setup_distributed(opt)
    try:
        style_root = effective_split_root(opt.style_root, opt.split)
        writer_to_images = list_writer_images(style_root)
        if rank == 0:
            print(f"Found {len(writer_to_images)} writers under {style_root}", flush=True)

        local_writer_to_images = partition_mapping(writer_to_images, rank, world_size)
        print(
            f"Rank {rank} local_rank {local_rank} handles {len(local_writer_to_images)} writers on {device}.",
            flush=True,
        )
        model = build_model(opt, device)
        local_features = compute_writer_features(model, local_writer_to_images, style_root, opt, device)
        features = gather_feature_maps(local_features, world_size)

        if rank == 0:
            rows = build_rows(features, opt)
            write_csv(opt.output_csv, rows)
            print(f"Wrote {len(rows)} target rows to {opt.output_csv}", flush=True)
        core.distributed_barrier(opt)
    finally:
        core.cleanup_distributed()


if __name__ == "__main__":
    main()
