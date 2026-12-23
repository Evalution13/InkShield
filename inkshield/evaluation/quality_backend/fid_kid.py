import math
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy import linalg
from torch.nn.functional import adaptive_avg_pool2d

from . import core


def import_inception(inception_root):
    if not inception_root:
        from inkshield.evaluation.legacy_metrics.inception import InceptionV3

        return InceptionV3
    root = Path(inception_root or core.repo_root() / "generation" / "onedm").resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from inception import InceptionV3

    return InceptionV3


def build_model(dims, device, inception_root):
    inception = import_inception(inception_root)
    block_idx = inception.BLOCK_INDEX_BY_DIM[dims]
    model = inception([block_idx]).to(device)
    model.eval()
    return model


def preprocess_image(image, mode):
    if mode == "crop64":
        image = image[:, :64]
    elif mode != "full_resize":
        raise ValueError(f"Unknown FID/KID preprocess: {mode}")
    return cv2.resize(image, (64, 64), interpolation=cv2.INTER_AREA)


def activations(files, model, batch_size, dims, device, preprocess):
    if not files:
        raise RuntimeError("No images found for FID/KID.")
    pred_arr = np.empty((len(files), dims), dtype=np.float32)
    valid_total = 0
    batch_size = min(batch_size, len(files))
    for start in range(0, len(files), batch_size):
        batch_files = files[start : start + batch_size]
        images = []
        for path in batch_files:
            image = cv2.imread(str(path))
            if image is None:
                print(f"Warning: failed to read {path}", flush=True)
                continue
            images.append(preprocess_image(image.astype(np.float32), preprocess))
        if not images:
            continue
        images = np.asarray(images, dtype=np.float32).transpose((0, 3, 1, 2)) / 255.0
        batch = torch.from_numpy(images).float().to(device)
        with torch.no_grad():
            pred = model(batch)[0]
        if pred.size(2) != 1 or pred.size(3) != 1:
            pred = adaptive_avg_pool2d(pred, output_size=(1, 1))
        pred_np = pred.detach().cpu().numpy().reshape(pred.size(0), -1)
        pred_arr[valid_total : valid_total + pred_np.shape[0]] = pred_np
        valid_total += pred_np.shape[0]
    pred_arr = pred_arr[:valid_total]
    if valid_total == 0:
        raise RuntimeError("All images failed to read for FID/KID.")
    return pred_arr


class InsufficientFIDFeatures(ValueError):
    pass


def fid_from_centered_features(act_a, act_b):
    """Evaluate the covariance term from the singular values of the cross-product."""
    a = np.asarray(act_a, dtype=np.float64)
    b = np.asarray(act_b, dtype=np.float64)
    mean_a = a.mean(axis=0)
    mean_b = b.mean(axis=0)
    a = (a - mean_a) / np.sqrt(len(a) - 1)
    b = (b - mean_b) / np.sqrt(len(b) - 1)
    delta = mean_a - mean_b
    cross_trace = linalg.svdvals(a @ b.T).sum()
    return float(delta.dot(delta) + np.sum(a * a) + np.sum(b * b) - 2 * cross_trace)


def fid(act_a, act_b, eps=1e-6):
    if min(len(act_a), len(act_b)) < 2:
        raise InsufficientFIDFeatures(f"FID requires at least two valid features per set, got {len(act_a)} and {len(act_b)}")
    # With fewer observations than features, the centered covariance is singular.
    # The equivalent feature-space SVD avoids forming a large, singular product.
    if min(len(act_a), len(act_b)) < act_a.shape[1] + 1:
        return fid_from_centered_features(act_a, act_b)

    mu_a = np.atleast_1d(np.mean(act_a, axis=0))
    mu_b = np.atleast_1d(np.mean(act_b, axis=0))
    sigma_a = np.atleast_2d(np.cov(act_a, rowvar=False))
    sigma_b = np.atleast_2d(np.cov(act_b, rowvar=False))
    diff = mu_a - mu_b
    covmean, _ = linalg.sqrtm(sigma_a.dot(sigma_b), disp=False)
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma_a.shape[0]) * eps
        covmean = linalg.sqrtm((sigma_a + offset).dot(sigma_b + offset))
    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            print("FID covariance sqrtm returned a non-negligible imaginary component; "
                  "using the equivalent centered-feature SVD.", file=sys.stderr, flush=True)
            return fid_from_centered_features(act_a, act_b)
        covmean = covmean.real
    return float(diff.dot(diff) + np.trace(sigma_a) + np.trace(sigma_b) - 2 * np.trace(covmean))


def polynomial_mmd2_unbiased(x, y):
    dim = x.shape[1]
    k_xx = (x.dot(x.T) / dim + 1.0) ** 3
    k_yy = (y.dot(y.T) / dim + 1.0) ** 3
    k_xy = (x.dot(y.T) / dim + 1.0) ** 3
    m = x.shape[0]
    n = y.shape[0]
    if m < 2 or n < 2:
        return float("nan")
    return float((k_xx.sum() - np.trace(k_xx)) / (m * (m - 1)) + (k_yy.sum() - np.trace(k_yy)) / (n * (n - 1)) - 2.0 * k_xy.mean())


def kid(act_a, act_b, subsets, subset_size, seed):
    if act_a.shape[0] < 2 or act_b.shape[0] < 2:
        return float("nan"), 0.0, 0
    rng = np.random.default_rng(seed)
    size = min(subset_size, act_a.shape[0], act_b.shape[0])
    if size < 2:
        return float("nan"), 0.0, 0
    values = []
    if size == act_a.shape[0] and size == act_b.shape[0]:
        values.append(polynomial_mmd2_unbiased(act_a, act_b))
    else:
        for _ in range(max(1, subsets)):
            idx_a = rng.choice(act_a.shape[0], size=size, replace=False)
            idx_b = rng.choice(act_b.shape[0], size=size, replace=False)
            values.append(polynomial_mmd2_unbiased(act_a[idx_a], act_b[idx_b]))
    values = np.asarray([value for value in values if not math.isnan(value)], dtype=np.float64)
    if values.size == 0:
        return float("nan"), 0.0, 0
    return float(values.mean()), float(values.std(ddof=1)) if values.size > 1 else 0.0, int(values.size)


def evaluate_once(args, device, preprocess):
    model = build_model(args.fid_dims, device, args.inception_root)
    gen_files = core.collect_images(args.fid_gen_dir or args.sap_dir)
    real_files = core.collect_images(args.fid_real_dir or args.gallery_root or args.clean_dir)
    print(f"[fid_kid {preprocess}] gen={len(gen_files)} real={len(real_files)}", flush=True)
    gen_act = activations(gen_files, model, args.fid_batch_size, args.fid_dims, device, preprocess)
    real_act = activations(real_files, model, args.fid_batch_size, args.fid_dims, device, preprocess)
    kid_mean, kid_std, kid_count = kid(real_act, gen_act, args.kid_subsets, args.kid_subset_size, args.kid_seed)
    return {
        f"fid_{preprocess}": fid(real_act, gen_act),
        f"kid_{preprocess}": kid_mean,
        f"kid_std_{preprocess}": kid_std,
        f"kid_subsets_used_{preprocess}": kid_count,
        f"fid_kid_gen_images_{preprocess}": gen_act.shape[0],
        f"fid_kid_real_images_{preprocess}": real_act.shape[0],
    }


def writer_dirs(root):
    root = Path(root)
    return sorted(path for path in root.iterdir() if path.is_dir())


def evaluate_per_writer_once(args, device, preprocess):
    model = build_model(args.fid_dims, device, args.inception_root)
    gen_root = Path(args.fid_gen_dir or args.sap_dir)
    real_root = Path(args.fid_real_dir or args.gallery_root or args.clean_dir)
    rows = []
    for gen_writer_dir in writer_dirs(gen_root):
        writer_id = gen_writer_dir.name
        real_writer_dir = real_root / writer_id
        row = {
            "method": args.method,
            "preprocess": preprocess,
            "writer_id": writer_id,
            "fid": "",
            "kid": "",
            "kid_std": "",
            "kid_subsets_used": "",
            "gen_num": "",
            "real_num": "",
            "status": "ok",
        }
        if not real_writer_dir.is_dir():
            row["status"] = "real folder not found"
            rows.append(row)
            continue
        gen_files = core.collect_images(gen_writer_dir)
        real_files = core.collect_images(real_writer_dir)
        row["gen_num"] = len(gen_files)
        row["real_num"] = len(real_files)
        if not gen_files:
            row["status"] = "no generated images"
            rows.append(row)
            continue
        if not real_files:
            row["status"] = "no real images"
            rows.append(row)
            continue
        print(f"[fid_kid {preprocess}] writer={writer_id} gen={len(gen_files)} real={len(real_files)}", flush=True)
        try:
            gen_act = activations(gen_files, model, args.fid_batch_size, args.fid_dims, device, preprocess)
            real_act = activations(real_files, model, args.fid_batch_size, args.fid_dims, device, preprocess)
            kid_mean, kid_std, kid_count = kid(real_act, gen_act, args.kid_subsets, args.kid_subset_size, args.kid_seed)
            row.update(
                {
                    "fid": fid(real_act, gen_act),
                    "kid": kid_mean,
                    "kid_std": kid_std,
                    "kid_subsets_used": kid_count,
                    "gen_num": gen_act.shape[0],
                    "real_num": real_act.shape[0],
                    "status": "ok",
                }
            )
        except Exception as exc:
            row["status"] = f"error: {exc}"
        rows.append(row)
    return rows


def summarize_per_writer(rows, preprocess):
    selected = [row for row in rows if row["preprocess"] == preprocess and row.get("status") == "ok"]
    all_rows = [row for row in rows if row["preprocess"] == preprocess]
    return {
        f"average_writer_fid_{preprocess}": core.mean_value(selected, "fid"),
        f"average_writer_kid_{preprocess}": core.mean_value(selected, "kid"),
        f"average_writer_kid_std_{preprocess}": core.mean_value(selected, "kid_std"),
        f"valid_writers_{preprocess}": len(selected),
        f"total_writer_folders_{preprocess}": len(all_rows),
    }


def evaluate_per_writer(args, device, output_name="fid_kid"):
    modes = ["crop64", "full_resize"] if args.fid_preprocess == "both" else [args.fid_preprocess]
    all_rows = []
    summary = {"method": args.method}
    for mode in modes:
        rows = evaluate_per_writer_once(args, device, mode)
        all_rows.extend(rows)
        summary.update(summarize_per_writer(rows, mode))
    out_dir = Path(args.output_dir) / output_name
    core.write_csv(
        out_dir / "per_writer_fid_kid.csv",
        all_rows,
        ["method", "preprocess", "writer_id", "fid", "kid", "kid_std", "kid_subsets_used", "gen_num", "real_num", "status"],
    )
    core.write_summary(out_dir / "summary.txt", summary)
    core.write_csv(out_dir / "summary.csv", [summary])
    return summary


def evaluate_global(args, device, output_name="fid_kid"):
    modes = ["crop64", "full_resize"] if args.fid_preprocess == "both" else [args.fid_preprocess]
    summary = {"method": args.method}
    for mode in modes:
        summary.update(evaluate_once(args, device, mode))
    out_dir = Path(args.output_dir) / output_name
    core.write_summary(out_dir / "summary.txt", summary)
    core.write_csv(out_dir / "summary.csv", [summary])
    return summary


def prefix_summary(summary, prefix):
    return {f"{prefix}_{key}": value for key, value in summary.items() if key != "method"}


def evaluate(args, device):
    scope = getattr(args, "fid_scope", "")
    if not scope:
        scope = "per_writer" if getattr(args, "fid_per_writer", True) else "global"
    if scope == "per_writer":
        return evaluate_per_writer(args, device)
    if scope == "global":
        return evaluate_global(args, device)
    if scope != "both":
        raise ValueError(f"Unsupported fid_scope: {scope}")

    per_writer_summary = evaluate_per_writer(args, device, output_name="fid_kid/per_writer")
    global_summary = evaluate_global(args, device, output_name="fid_kid/global")
    summary = {"method": args.method, "fid_scope": "both"}
    summary.update(prefix_summary(per_writer_summary, "per_writer"))
    summary.update(prefix_summary(global_summary, "global"))
    out_dir = Path(args.output_dir) / "fid_kid"
    core.write_summary(out_dir / "summary.txt", summary)
    core.write_csv(out_dir / "summary.csv", [summary])
    return summary
