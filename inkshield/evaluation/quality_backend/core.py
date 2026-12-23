import csv
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

from inkshield.checkpoint_io import load_checkpoint

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def repo_root():
    return Path(__file__).resolve().parents[2]


def add_import_root(path):
    if not path:
        return
    path = Path(path).resolve()
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def list_images(root):
    root = Path(root)
    return {
        path.relative_to(root).as_posix(): path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    }


def collect_images(root):
    root = Path(root)
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def read_csv_rows(path):
    with Path(path).open("r", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fieldnames=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if fieldnames is None:
        fieldnames = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_summary(path, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(f"{key}: {value}" for key, value in values.items()) + "\n")


def read_summary(path):
    path = Path(path)
    if not path.is_file():
        return {}
    values = {}
    for line in path.read_text().splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        values[key.strip()] = value.strip()
    return values


def parse_float(value):
    if value in ("", None):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def mean_value(rows, key):
    values = [parse_float(row.get(key)) for row in rows]
    values = [value for value in values if value is not None and not math.isnan(value)]
    return sum(values) / len(values) if values else ""


def load_grayscale(path, device=None, resize_height=64):
    image = Image.open(path).convert("L")
    if resize_height and image.height != resize_height:
        width = max(1, round(image.width * resize_height / image.height))
        image = image.resize((width, resize_height), Image.BILINEAR)
    byte_tensor = torch.ByteTensor(torch.ByteStorage.from_buffer(image.tobytes()))
    tensor = byte_tensor.float().view(image.height, image.width).div(255.0)
    tensor = tensor.unsqueeze(0).unsqueeze(0)
    return tensor.to(device) if device is not None else tensor


def laplace_tensor(image):
    kernel = image.new_tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])
    kernel = kernel.view(1, 1, 3, 3)
    laplace = F.conv2d(image, kernel, padding=1).abs()
    max_value = laplace.amax(dim=(2, 3), keepdim=True).clamp_min(1e-6)
    return laplace / max_value


def build_onedm_model(one_dm, cfg_file, device, code_root=None):
    add_import_root(code_root or repo_root() / "generation" / "onedm")
    from models.unet import UNetModel
    from parse_config import assert_and_infer_cfg, cfg, cfg_from_file

    cfg_from_file(str(cfg_file))
    assert_and_infer_cfg()
    model = UNetModel(
        in_channels=cfg.MODEL.IN_CHANNELS,
        model_channels=cfg.MODEL.EMB_DIM,
        out_channels=cfg.MODEL.OUT_CHANNELS,
        num_res_blocks=cfg.MODEL.NUM_RES_BLOCKS,
        attention_resolutions=(1, 1),
        channel_mult=(1, 1),
        num_heads=cfg.MODEL.NUM_HEADS,
        context_dim=cfg.MODEL.EMB_DIM,
    ).to(device)

    state_dict = load_checkpoint(one_dm)
    if any(key.startswith("module.") for key in state_dict):
        state_dict = {key.removeprefix("module."): value for key, value in state_dict.items()}
    model.load_state_dict(state_dict)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def low_style_embedding(mix_net, image):
    feature = mix_net.get_low_style_feature(image)
    mask = mix_net.low_feature_filter(feature)
    feature = feature * mask
    embedding = mix_net.low_pro_mlp(feature).mean(dim=0)
    return F.normalize(embedding, p=2, dim=1)


def high_style_embedding(mix_net, image):
    laplace = laplace_tensor(image)
    feature = mix_net.get_high_style_feature(laplace)
    embedding = mix_net.high_pro_mlp(feature).mean(dim=0)
    return F.normalize(embedding, p=2, dim=1)


def combined_embedding(mix_net, image, mode):
    if mode == "low":
        return low_style_embedding(mix_net, image)
    if mode == "high":
        return high_style_embedding(mix_net, image)
    if mode == "concat":
        low = low_style_embedding(mix_net, image)
        high = high_style_embedding(mix_net, image)
        return F.normalize(torch.cat([low, high], dim=1), p=2, dim=1)
    raise ValueError(f"Unknown embedding mode: {mode}")


def cosine(a, b):
    return float(F.cosine_similarity(a, b, dim=1).mean().detach().cpu())


def tensor_l2(tensor):
    return float(tensor.flatten(1).norm(p=2, dim=1).mean().detach().cpu())


def tensor_psnr(a, b):
    mse = F.mse_loss(a, b).clamp_min(1e-12)
    return float((10.0 * torch.log10(1.0 / mse)).detach().cpu())


def build_lpips(enabled, net, device):
    if not enabled:
        return None
    try:
        import lpips
    except ImportError as exc:
        raise ImportError("LPIPS requested but package 'lpips' is not installed. Install it or disable LPIPS.") from exc
    model = lpips.LPIPS(net=net).to(device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def lpips_metric(clean, sap, lpips_model):
    if lpips_model is None:
        return ""
    if clean.shape != sap.shape:
        sap = F.interpolate(sap, size=clean.shape[-2:], mode="bilinear", align_corners=False)
    clean_rgb = clean.repeat(1, 3, 1, 1).mul(2.0).sub(1.0)
    sap_rgb = sap.repeat(1, 3, 1, 1).mul(2.0).sub(1.0)
    with torch.no_grad():
        return float(lpips_model(clean_rgb, sap_rgb).mean().detach().cpu())


def image_pair_metrics(clean, sap, lpips_model=None):
    if clean.shape != sap.shape:
        sap = F.interpolate(sap, size=clean.shape[-2:], mode="bilinear", align_corners=False)
    diff = clean - sap
    mse = float(diff.pow(2).mean().detach().cpu())
    mae = float(diff.abs().mean().detach().cpu())
    psnr = 99.0 if mse <= 1e-12 else 10.0 * math.log10(1.0 / mse)
    return mse, mae, psnr, ssim_metric(clean, sap), lpips_metric(clean, sap, lpips_model)


def ssim_metric(clean, sap, window_size=11):
    if clean.shape != sap.shape:
        sap = F.interpolate(sap, size=clean.shape[-2:], mode="bilinear", align_corners=False)
    _, channels, height, width = clean.shape
    window_size = min(window_size, height, width)
    if window_size % 2 == 0:
        window_size -= 1
    if window_size < 3:
        return 1.0 if torch.allclose(clean, sap) else 0.0
    padding = window_size // 2
    window = clean.new_ones((channels, 1, window_size, window_size)) / (window_size * window_size)
    mu1 = F.conv2d(clean, window, padding=padding, groups=channels)
    mu2 = F.conv2d(sap, window, padding=padding, groups=channels)
    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2
    sigma1_sq = F.conv2d(clean * clean, window, padding=padding, groups=channels) - mu1_sq
    sigma2_sq = F.conv2d(sap * sap, window, padding=padding, groups=channels) - mu2_sq
    sigma12 = F.conv2d(clean * sap, window, padding=padding, groups=channels) - mu1_mu2
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )
    return float(ssim_map.mean().detach().cpu())
