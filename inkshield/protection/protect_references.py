from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from inkshield.protection import surrogate as base
from inkshield.protection.masks import MASK_MODES, build_masks
from inkshield.protection.reference_metrics import (
    build_lpips_model,
    lpips_loss,
    lpips_value,
    perturbation_stats,
    total_variation,
)
from inkshield.protection.ops import (
    apply_post_step_smoothing,
    build_edge_stroke_attack_mask,
    build_soft_edge_stroke_attack_mask,
    ssim_tensor,
)


VARIANT_MASK_MODES = tuple(MASK_MODES) + ("edge_stroke_mix", "soft_edge_stroke_mix")


METRIC_FIELDS = [
    "image",
    "attack_mode",
    "target_selection",
    "target_slot",
    "mask_mode",
    "mask_threshold",
    "edge_threshold",
    "edge_width",
    "soft_width",
    "stroke_eps_scale",
    "post_smooth",
    "post_smooth_sigma",
    "post_smooth_every",
    "tv_weight",
    "lpips_weight",
    "lpips_tau",
    "ssim_weight",
    "ssim_tau",
    "target_writer",
    "target_image",
    "target_rank",
    "target_percentile",
    "target_distance",
    "target_low_distance",
    "target_high_distance",
    "target_writer_offset",
    "steps",
    "eps",
    "alpha",
    "style_distance",
    "highfreq_distance",
    "target_low_similarity",
    "target_high_similarity",
    "clean_low_similarity",
    "clean_high_similarity",
    "diffusion_loss",
    "lpips",
    "lpips_masked",
    "linf",
    "l2",
    "psnr",
    "ssim",
    "foreground_abs",
    "background_abs",
    "edge_abs",
    "stroke_abs",
    "foreground_energy_ratio",
    "background_energy_ratio",
    "edge_energy_ratio",
    "stroke_energy_ratio",
    "mask_coverage",
]


def read_target_pool(path, slot):
    pool = {}
    with Path(path).open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["target_slot"] != slot:
                continue
            source = row["source_writer"]
            if source in pool:
                raise ValueError(f"Duplicate target row for source {source} and slot {slot}")
            pool[source] = row
    if not pool:
        raise ValueError(f"No target rows found for slot {slot} in {path}")
    return pool


def effective_split_root(root, split):
    root = Path(root).resolve()
    if split:
        root = root / split
    if not root.is_dir():
        raise FileNotFoundError(f"Missing root: {root}")
    return root


def resolve_target_style_root(target_style_root, input_root, split):
    if not target_style_root:
        root = Path(input_root).resolve()
    else:
        root = Path(target_style_root).resolve()
        if split and root.name != split:
            root = root / split
    if not root.is_dir():
        raise FileNotFoundError(f"Missing target style root: {root}")
    return root


def collect_writer_images(root):
    root = Path(root)
    writer_to_images = {}
    for writer_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        images = sorted(
            path
            for path in writer_dir.iterdir()
            if path.is_file() and path.suffix.lower() in base.IMAGE_EXTENSIONS
        )
        if images:
            writer_to_images[writer_dir.name] = images
    if not writer_to_images:
        raise ValueError(f"No target style images found under {root}")
    return writer_to_images


def choose_target_image_by_offset(image_path, input_root, opt, context):
    source_writer = base.writer_from_path(image_path, input_root)
    writer_ids = context["target_writer_ids"]
    if source_writer in writer_ids:
        source_index = writer_ids.index(source_writer)
        target_index = (source_index + opt.target_writer_offset) % len(writer_ids)
        if writer_ids[target_index] == source_writer:
            target_index = (target_index + 1) % len(writer_ids)
    else:
        target_index = sum(ord(ch) for ch in source_writer) % len(writer_ids)
    target_writer = writer_ids[target_index]
    candidates = context["target_writer_images"][target_writer]
    image_seed = opt.sample_seed + sum(ord(ch) for ch in str(image_path.relative_to(input_root)))
    target_image = candidates[image_seed % len(candidates)]
    return target_writer, target_image


def choose_target_image_from_pool(image_path, input_root, opt, context):
    source_writer = base.writer_from_path(image_path, input_root)
    target_row = context["target_pool"].get(source_writer)
    if target_row is None:
        raise KeyError(f"Missing target pool row for source writer {source_writer}")
    target_image = context["target_style_root"] / target_row["target_image"]
    if not target_image.is_file():
        raise FileNotFoundError(f"Missing target image: {target_image}")
    return target_row["target_writer"], target_image


def output_split_dir(output_dir, name, split):
    path = Path(output_dir) / name
    if split:
        path = path / split
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_reference_manifest_paths(path, input_root, max_images=0):
    input_root = Path(input_root)
    rows = []
    with Path(path).open("r", newline="") as f:
        for row in csv.DictReader(f):
            writer = row.get("writer", "").strip()
            image = row.get("image", "").strip()
            relative_path = row.get("relative_path", "").strip() or f"{writer}/{image}"
            image_path = input_root / relative_path
            if not image_path.is_file() and writer and image:
                image_path = input_root / writer / image
            if not image_path.is_file():
                raise FileNotFoundError(f"Manifest image is missing under input root: {image_path}")
            rows.append(image_path)
            if max_images > 0 and len(rows) >= max_images:
                break
    if not rows:
        raise ValueError(f"No images found in reference manifest: {path}")
    return rows


def _target_for_image(image_path, input_root, opt, context):
    if opt.target_selection == "offset":
        return choose_target_image_by_offset(image_path, input_root, opt, context)
    return choose_target_image_from_pool(image_path, input_root, opt, context)


def _project_delta(clean, adv, attack_mask, eps):
    max_delta = attack_mask * eps
    delta = torch.minimum(torch.maximum(adv - clean, -max_delta), max_delta)
    return (clean + delta).clamp(0.0, 1.0).detach()


def attack_one_image(model, clean, opt, image_path=None, input_root=None, context=None):
    mix_net = model.mix_net
    clean = clean.detach()
    if opt.mask_mode == "edge_stroke_mix":
        mask_build_mode = "edge"
    elif opt.mask_mode == "soft_edge_stroke_mix":
        mask_build_mode = "soft_edge"
    else:
        mask_build_mode = opt.mask_mode
    masks = build_masks(
        clean,
        mode=mask_build_mode,
        threshold=opt.mask_threshold,
        edge_threshold=opt.edge_threshold,
        edge_width=opt.edge_width,
        soft_width=opt.soft_width,
        foreground_dilation=opt.foreground_dilation,
    )
    attack_mask = masks.attack.to(clean.device)
    if opt.mask_mode == "edge_stroke_mix":
        attack_mask = build_edge_stroke_attack_mask(
            masks.edge.to(clean.device),
            masks.stroke.to(clean.device),
            opt.stroke_eps_scale,
        )
        masks = replace(masks, attack=attack_mask.detach())
    elif opt.mask_mode == "soft_edge_stroke_mix":
        attack_mask = build_soft_edge_stroke_attack_mask(
            masks.attack.to(clean.device),
            masks.stroke.to(clean.device),
            opt.stroke_eps_scale,
        )
        masks = replace(masks, attack=attack_mask.detach())

    with torch.no_grad():
        clean_laplace = base.laplace_tensor(clean)
        clean_low = base.low_style_embedding(mix_net, clean)
        clean_high = base.high_style_embedding(mix_net, clean_laplace)
        target_writer, target_image = _target_for_image(image_path, input_root, opt, context)
        target = base.load_grayscale_image(target_image, clean.device, opt.resize_height)
        target_laplace = base.laplace_tensor(target)
        target_low = base.low_style_embedding(mix_net, target)
        target_high = base.high_style_embedding(mix_net, target_laplace)

    if opt.random_start:
        delta = torch.empty_like(clean).uniform_(-opt.eps, opt.eps) * attack_mask
        adv = (clean + delta).clamp(0.0, 1.0).detach()
    else:
        adv = clean.clone().detach()

    last_style_distance = 0.0
    last_high_distance = 0.0
    last_diffusion_loss = 0.0
    last_target_low_similarity = 0.0
    last_target_high_similarity = 0.0
    last_clean_low_similarity = 0.0
    last_clean_high_similarity = 0.0
    lpips_model = None if context is None else context.get("lpips_model")
    lpips_mask = attack_mask if opt.lpips_on_mask else None

    for step_index in range(opt.steps):
        if opt.diffusion_weight != 0:
            model.zero_grad(set_to_none=True)

        adv.requires_grad_(True)
        adv_laplace = base.laplace_tensor(adv)

        objective = adv.new_tensor(0.0)
        adv_low = base.low_style_embedding(mix_net, adv)
        adv_high = base.high_style_embedding(mix_net, adv_laplace)

        clean_low_similarity = F.cosine_similarity(adv_low, clean_low, dim=1).mean()
        clean_high_similarity = F.cosine_similarity(adv_high, clean_high, dim=1).mean()
        target_low_similarity = F.cosine_similarity(adv_low, target_low, dim=1).mean()
        target_high_similarity = F.cosine_similarity(adv_high, target_high, dim=1).mean()

        clean_low_distance = 1.0 - clean_low_similarity
        clean_high_distance = 1.0 - clean_high_similarity

        objective = objective + opt.target_low_weight * target_low_similarity
        objective = objective + opt.target_high_weight * target_high_similarity
        objective = objective + opt.source_low_repel_weight * clean_low_distance
        objective = objective + opt.source_high_repel_weight * clean_high_distance

        last_style_distance = float(clean_low_distance.detach().cpu())
        last_high_distance = float(clean_high_distance.detach().cpu())
        last_target_low_similarity = float(target_low_similarity.detach().cpu())
        last_target_high_similarity = float(target_high_similarity.detach().cpu())
        last_clean_low_similarity = float(clean_low_similarity.detach().cpu())
        last_clean_high_similarity = float(clean_high_similarity.detach().cpu())

        if opt.diffusion_weight != 0:
            diffusion_loss = base.fsmg_diffusion_loss(model, clean, adv, image_path, input_root, opt, context)
            objective = objective + opt.diffusion_weight * diffusion_loss
            last_diffusion_loss = float(diffusion_loss.detach().cpu())

        if opt.lpips_weight != 0:
            perceptual = lpips_loss(clean, adv, lpips_model, lpips_mask)
            objective = objective - opt.lpips_weight * torch.relu(perceptual - opt.lpips_tau)

        if opt.ssim_weight != 0:
            ssim_value = ssim_tensor(clean, adv)
            objective = objective - opt.ssim_weight * torch.relu(opt.ssim_tau - ssim_value)

        if opt.tv_weight != 0:
            objective = objective - opt.tv_weight * total_variation((adv - clean) * attack_mask)

        if opt.background_weight != 0:
            objective = objective - opt.background_weight * ((adv - clean).abs() * masks.background).mean()

        objective.backward()
        with torch.no_grad():
            step = opt.alpha * adv.grad.sign() * attack_mask
            candidate = adv + step
            if (
                opt.post_smooth == "gaussian"
                and opt.post_smooth_sigma > 0
                and opt.post_smooth_every > 0
                and (step_index + 1) % opt.post_smooth_every == 0
            ):
                adv = apply_post_step_smoothing(
                    clean,
                    candidate,
                    attack_mask,
                    opt.eps,
                    opt.post_smooth_sigma,
                )
            else:
                adv = _project_delta(clean, candidate, attack_mask, opt.eps)
        if opt.diffusion_weight != 0:
            model.zero_grad(set_to_none=True)

    return {
        "adv": adv,
        "masks": masks,
        "target_writer": target_writer,
        "target_image": str(target_image),
        "style_distance": last_style_distance,
        "highfreq_distance": last_high_distance,
        "target_low_similarity": last_target_low_similarity,
        "target_high_similarity": last_target_high_similarity,
        "clean_low_similarity": last_clean_low_similarity,
        "clean_high_similarity": last_clean_high_similarity,
        "diffusion_loss": last_diffusion_loss,
    }


def validate_reference_image(path):
    if path.suffix.lower() != ".png":
        raise ValueError(f"Protection requires a lossless PNG reference: {path}")
    with Image.open(path) as image:
        if image.format != "PNG":
            raise ValueError(f"Protection requires a lossless PNG reference: {path}")
        base.reference_dimensions(*image.size, str(path))


@torch.no_grad()
def save_reference_outputs(clean, adv, masks, lpips_model, protected_path, laplace_path, delta_path):
    base.save_grayscale_tensor(adv, protected_path)
    protected = base.load_grayscale_image(protected_path, clean.device)
    base.save_laplace_tensor(base.laplace_tensor(protected), laplace_path)
    base.save_delta_visual(protected - clean, delta_path)
    return {
        **perturbation_stats(clean, protected, masks),
        "lpips": lpips_value(clean, protected, lpips_model),
        "lpips_masked": lpips_value(clean, protected, lpips_model, masks.attack),
    }


def write_metrics(path, rows):
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=METRIC_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def merge_rank_metrics(output_dir, world_size):
    merged_rows = []
    for rank in range(world_size):
        rank_path = Path(output_dir) / f"metrics.rank{rank}.csv"
        if not rank_path.exists():
            continue
        with rank_path.open("r", newline="") as f:
            reader = csv.DictReader(f)
            merged_rows.extend(reader)
    merged_rows.sort(key=lambda row: row["image"])
    write_metrics(Path(output_dir) / "metrics.csv", merged_rows)


def main(opt):
    rank, local_rank, world_size, device = base.setup_distributed(opt)
    try:
        opt.device = device

        if not opt.stable_dif_path:
            raise ValueError("--stable_dif_path is required for targeted+FSMG attack")
        if opt.diffusion_weight <= 0 and not opt.allow_zero_diffusion_weight:
            raise ValueError("--diffusion_weight must be > 0 for targeted+FSMG attack")
        if not opt.fsmg_pseudo_dir:
            raise ValueError("--fsmg_pseudo_dir is required for targeted+FSMG attack")
        if opt.lpips_weight != 0 and opt.lpips_tau < 0:
            raise ValueError("--lpips_tau must be non-negative")

        if opt.reference_manifest:
            input_root = base.resolve_input_dir(opt)
            image_paths = read_reference_manifest_paths(opt.reference_manifest, input_root, opt.max_images)
        else:
            input_root, image_paths = base.sample_images(opt)
        if not image_paths:
            raise ValueError(f"No images found under {input_root}")
        if opt.resize_height not in (0, base.iam_height):
            raise ValueError(f"Protection requires IAM reference height {base.iam_height}")
        for image_path in image_paths:
            validate_reference_image(image_path)
        local_image_paths = image_paths[rank::world_size]

        target_style_root = resolve_target_style_root(opt.target_style_root, input_root, opt.split)
        target_writer_images = collect_writer_images(target_style_root)
        target_pool = {}
        if opt.target_selection == "pool":
            target_pool = read_target_pool(opt.target_pool_csv, opt.target_slot)

        output_dir = Path(opt.output_dir)
        adv_dir = output_split_dir(output_dir, "adv_root", opt.split)
        laplace_dir = output_split_dir(output_dir, "laplace_root", opt.split)
        delta_dir = output_split_dir(output_dir, "delta_visual", opt.split)
        metrics_path = output_dir / f"metrics.rank{rank}.csv"
        output_dir.mkdir(parents=True, exist_ok=True)

        if base.is_main_process(rank):
            print(
                f"Found {len(image_paths)} target-level images under {input_root}. "
                f"Target selection: {opt.target_selection}. Target slot: {opt.target_slot or '-'}. "
                f"Mask mode: {opt.mask_mode}. Processes: {world_size}.",
                flush=True,
            )
        print(f"Rank {rank} local_rank {local_rank} handles {len(local_image_paths)} images on {device}.", flush=True)

        model = base.build_model(opt, device)
        context = {
            "target_pool": target_pool,
            "target_style_root": target_style_root,
            "target_writer_images": target_writer_images,
            "target_writer_ids": sorted(target_writer_images.keys()),
            "vae": base.build_vae(opt, device),
            "diffusion": base.Diffusion(device=device, noise_offset=opt.noise_offset),
            "content_loader": base.ContentData(),
            "attack_words": base.read_attack_words(opt.fsmg_words_path, opt.fsmg_num_words),
            "pseudo_targets": base.collect_pseudo_targets(opt.fsmg_pseudo_dir),
            "lpips_model": build_lpips_model(opt.lpips_weight != 0 or opt.report_lpips, opt.lpips_net, device),
        }

        if base.is_main_process(rank):
            pseudo_count = sum(len(paths) for paths in context["pseudo_targets"].values())
            print(f"InkShield generation-aware pseudo targets: {pseudo_count}", flush=True)
            print(f"Target writer candidates: {len(context['target_writer_ids'])}", flush=True)
            if opt.target_selection == "pool":
                print(f"Target pool rows for slot {opt.target_slot}: {len(target_pool)}", flush=True)

        rows = []
        for index, image_path in enumerate(local_image_paths, start=1):
            clean = base.load_grayscale_image(image_path, device)
            result = attack_one_image(model, clean, opt, image_path=image_path, input_root=input_root, context=context)

            rel_path = image_path.relative_to(input_root)
            source_writer = base.writer_from_path(image_path, input_root)
            target_row = target_pool.get(source_writer, {})
            result.update(save_reference_outputs(
                clean, result["adv"], result["masks"], context["lpips_model"],
                adv_dir / rel_path, laplace_dir / rel_path, delta_dir / rel_path,
            ))

            rows.append(
                {
                    "image": str(rel_path).replace("\\", "/"),
                    "attack_mode": opt.attack_mode,
                    "target_selection": opt.target_selection,
                    "target_slot": opt.target_slot,
                    "mask_mode": opt.mask_mode,
                    "mask_threshold": opt.mask_threshold,
                    "edge_threshold": opt.edge_threshold,
                    "edge_width": opt.edge_width,
                    "soft_width": opt.soft_width,
                    "stroke_eps_scale": opt.stroke_eps_scale,
                    "post_smooth": opt.post_smooth,
                    "post_smooth_sigma": opt.post_smooth_sigma,
                    "post_smooth_every": opt.post_smooth_every,
                    "tv_weight": opt.tv_weight,
                    "lpips_weight": opt.lpips_weight,
                    "lpips_tau": opt.lpips_tau,
                    "ssim_weight": opt.ssim_weight,
                    "ssim_tau": opt.ssim_tau,
                    "target_writer": result["target_writer"],
                    "target_image": str(Path(result["target_image"]).name),
                    "target_rank": target_row.get("target_rank", ""),
                    "target_percentile": target_row.get("target_percentile", ""),
                    "target_distance": target_row.get("distance", ""),
                    "target_low_distance": target_row.get("low_distance", ""),
                    "target_high_distance": target_row.get("high_distance", ""),
                    "target_writer_offset": opt.target_writer_offset,
                    "steps": opt.steps,
                    "eps": opt.eps,
                    "alpha": opt.alpha,
                    "style_distance": result["style_distance"],
                    "highfreq_distance": result["highfreq_distance"],
                    "target_low_similarity": result["target_low_similarity"],
                    "target_high_similarity": result["target_high_similarity"],
                    "clean_low_similarity": result["clean_low_similarity"],
                    "clean_high_similarity": result["clean_high_similarity"],
                    "diffusion_loss": result["diffusion_loss"],
                    "lpips": result["lpips"],
                    "lpips_masked": result["lpips_masked"],
                    "linf": result["linf"],
                    "l2": result["l2"],
                    "psnr": result["psnr"],
                    "ssim": result["ssim"],
                    "foreground_abs": result["foreground_abs"],
                    "background_abs": result["background_abs"],
                    "edge_abs": result["edge_abs"],
                    "stroke_abs": result["stroke_abs"],
                    "foreground_energy_ratio": result["foreground_energy_ratio"],
                    "background_energy_ratio": result["background_energy_ratio"],
                    "edge_energy_ratio": result["edge_energy_ratio"],
                    "stroke_energy_ratio": result["stroke_energy_ratio"],
                    "mask_coverage": result["mask_coverage"],
                }
            )
            print(f"[rank {rank} {index}/{len(local_image_paths)}] saved {rel_path}", flush=True)

        write_metrics(metrics_path, rows)
        print(f"Rank {rank} saved metrics to {metrics_path}", flush=True)

        base.distributed_barrier(opt)

        if base.is_main_process(rank):
            merge_rank_metrics(output_dir, world_size)
            print(f"Saved adversarial images to {adv_dir}", flush=True)
            print(f"Saved adversarial Laplace images to {laplace_dir}", flush=True)
            print(f"Saved metrics to {output_dir / 'metrics.csv'}", flush=True)
    finally:
        base.cleanup_distributed()


def parse_args():
    parser = argparse.ArgumentParser(description="Generate stealth-constrained target-level InkShield perturbations.")
    parser.add_argument("--input_dir", required=True, help="Directory containing clean style images, usually ./generation/onedm/data/IAM64-new.")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--one_dm", required=True)
    parser.add_argument("--cfg", dest="cfg_file", default="./generation/onedm/configs/IAM64.yml")
    parser.add_argument("--split", choices=["train", "test"], default="test")
    parser.add_argument("--images_per_writer", type=int, default=0)
    parser.add_argument("--max_images", type=int, default=0)
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--sample_seed", type=int, default=1001)
    parser.add_argument("--attack_mode", choices=["sap_targeted_fsmg_stealth"], default="sap_targeted_fsmg_stealth")
    parser.add_argument("--target_selection", choices=["offset", "pool"], required=True)
    parser.add_argument("--target_pool_csv", default="")
    parser.add_argument(
        "--target_slot",
        default="",
        choices=[
            "",
            "near_p01",
            "near_p03",
            "near_p05",
            "near_p10",
            "near_p20",
            "near_p30",
            "far_p70",
            "far_p80",
            "far_p90",
            "far_p95",
            "far_p97",
            "far_p99",
        ],
    )
    parser.add_argument("--target_style_root", default="", help="Clean style root used for target images.")
    parser.add_argument("--target_writer_offset", type=int, default=37)
    parser.add_argument("--reference_manifest", default="", help="Optional manifest. If set, attack only the listed reference images.")
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--eps", type=float, default=16 / 255)
    parser.add_argument("--alpha", type=float, default=2 / 255)
    parser.add_argument("--target_low_weight", type=float, default=2.0)
    parser.add_argument("--target_high_weight", type=float, default=1.0)
    parser.add_argument("--source_low_repel_weight", type=float, default=0.5)
    parser.add_argument("--source_high_repel_weight", type=float, default=0.5)
    parser.add_argument("--diffusion_weight", type=float, default=3.0)
    parser.add_argument(
        "--allow_zero_diffusion_weight",
        action="store_true",
        help="Allow --diffusion_weight 0 for component ablations that remove FSMG.",
    )
    parser.add_argument("--stable_dif_path", type=str, required=True)
    parser.add_argument("--fsmg_pseudo_dir", type=str, required=True)
    parser.add_argument("--fsmg_words_path", type=str, default="data/oov.common_words")
    parser.add_argument("--fsmg_num_words", type=int, default=4)
    parser.add_argument("--fsmg_timestep_samples", type=int, default=1)
    parser.add_argument("--noise_offset", default=0, type=float)
    parser.add_argument("--resize_height", type=int, default=64)
    parser.add_argument("--random_start", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dist_backend", choices=["auto", "nccl", "gloo"], default="auto")

    parser.add_argument("--mask_mode", choices=VARIANT_MASK_MODES, default="edge")
    parser.add_argument("--mask_threshold", type=float, default=0.92, help="Pixels darker than this are treated as handwriting foreground.")
    parser.add_argument("--foreground_dilation", type=int, default=0)
    parser.add_argument("--edge_threshold", type=float, default=0.12)
    parser.add_argument("--edge_width", type=int, default=1)
    parser.add_argument("--soft_width", type=int, default=3)
    parser.add_argument("--stroke_eps_scale", type=float, default=0.25, help="A4: budget scale for stroke interiors when --mask_mode edge_stroke_mix.")
    parser.add_argument("--post_smooth", choices=["none", "gaussian"], default="none", help="A2: smooth the perturbation after PGD steps.")
    parser.add_argument("--post_smooth_sigma", type=float, default=0.0)
    parser.add_argument("--post_smooth_every", type=int, default=1)
    parser.add_argument("--background_weight", type=float, default=0.0, help="Extra penalty for background perturbation.")
    parser.add_argument("--tv_weight", type=float, default=0.0, help="Penalty for noisy isolated perturbation.")
    parser.add_argument("--lpips_weight", type=float, default=0.0, help="Hinge penalty weight for LPIPS above --lpips_tau.")
    parser.add_argument("--lpips_tau", type=float, default=0.02)
    parser.add_argument("--lpips_net", choices=["alex", "vgg", "squeeze"], default="alex")
    parser.add_argument("--lpips_on_mask", action="store_true", help="Compute the LPIPS penalty on a white-background masked image.")
    parser.add_argument("--report_lpips", action="store_true", help="Compute LPIPS in metrics even when --lpips_weight is 0.")
    parser.add_argument("--ssim_weight", type=float, default=0.0, help="A5: hinge penalty weight for SSIM below --ssim_tau.")
    parser.add_argument("--ssim_tau", type=float, default=0.985)
    args = parser.parse_args()
    if args.target_selection == "pool":
        if not args.target_pool_csv:
            parser.error("--target_pool_csv is required for --target_selection pool")
        if not args.target_slot:
            parser.error("--target_slot is required for --target_selection pool")
    return args


if __name__ == "__main__":
    main(parse_args())
