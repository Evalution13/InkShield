import argparse
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision.models.inception import InceptionA as TorchInceptionA
from torchvision.models.inception import InceptionC as TorchInceptionC
from torchvision.models.inception import InceptionE as TorchInceptionE

from inkshield.checkpoint_io import load_checkpoint

from . import core, fid_kid


VGG16_10400_URL = "https://github.com/aimagelab/font_square/releases/download/VGG-16/VGG16_class_10400.pth"
INCEPTION_URL = "https://github.com/mseitzer/pytorch-fid/releases/download/fid_weights/pt_inception-2015-12-05-6726825d.pth"

FIELDS = [
    "method",
    "writer_id",
    "local_hwd",
    "official_hwd",
    "abs_diff_hwd",
    "local_bfid",
    "official_bfid",
    "abs_diff_bfid",
    "gen_num",
    "real_num",
    "local_status",
    "official_status",
]


class AdjustDims(torch.nn.Module):
    def forward(self, x):
        batch, channels, height, width = x.shape
        x = x.swapaxes(1, 3)
        return x.reshape(batch, height * width, channels)


class HWDInceptionV3(nn.Module):
    DEFAULT_BLOCK_INDEX = 3
    BLOCK_INDEX_BY_DIM = {
        64: 0,
        192: 1,
        768: 2,
        2048: 3,
    }

    def __init__(self, url=INCEPTION_URL, output_blocks=None, resize_input=True, normalize_input=True, requires_grad=False):
        super().__init__()
        if output_blocks is None:
            output_blocks = [self.DEFAULT_BLOCK_INDEX]
        self.resize_input = resize_input
        self.normalize_input = normalize_input
        self.output_blocks = sorted(output_blocks)
        self.last_needed_block = max(output_blocks)
        if self.last_needed_block > 3:
            raise ValueError("Last possible output block index is 3")
        self.blocks = nn.ModuleList()
        inception = hwd_fid_inception_v3(url)

        block0 = [
            inception.Conv2d_1a_3x3,
            inception.Conv2d_2a_3x3,
            inception.Conv2d_2b_3x3,
            nn.MaxPool2d(kernel_size=3, stride=2),
        ]
        self.blocks.append(nn.Sequential(*block0))
        if self.last_needed_block >= 1:
            block1 = [
                inception.Conv2d_3b_1x1,
                inception.Conv2d_4a_3x3,
                nn.MaxPool2d(kernel_size=3, stride=2),
            ]
            self.blocks.append(nn.Sequential(*block1))
        if self.last_needed_block >= 2:
            block2 = [
                inception.Mixed_5b,
                inception.Mixed_5c,
                inception.Mixed_5d,
                inception.Mixed_6a,
                inception.Mixed_6b,
                inception.Mixed_6c,
                inception.Mixed_6d,
                inception.Mixed_6e,
            ]
            self.blocks.append(nn.Sequential(*block2))
        if self.last_needed_block >= 3:
            block3 = [
                inception.Mixed_7a,
                inception.Mixed_7b,
                inception.Mixed_7c,
                nn.AdaptiveAvgPool2d(output_size=(1, 1)),
            ]
            self.blocks.append(nn.Sequential(*block3))
        for parameter in self.parameters():
            parameter.requires_grad = requires_grad

    def forward(self, inp):
        outp = []
        x = inp
        if self.resize_input:
            x = F.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False)
        if self.normalize_input:
            x = 2 * x - 1
        for idx, block in enumerate(self.blocks):
            x = block(x)
            if idx in self.output_blocks:
                outp.append(x)
            if idx == self.last_needed_block:
                break
        return outp


def hwd_fid_inception_v3(url):
    try:
        from torchvision import models
    except ImportError as exc:
        raise ImportError("Local BFID requires torchvision. Install torchvision or use --backend official.") from exc
    inception = models.inception_v3(num_classes=1008, aux_logits=False, weights=None, init_weights=True)
    inception.Mixed_5b = HWDInceptionA(192, pool_features=32)
    inception.Mixed_5c = HWDInceptionA(256, pool_features=64)
    inception.Mixed_5d = HWDInceptionA(288, pool_features=64)
    inception.Mixed_6b = HWDInceptionC(768, channels_7x7=128)
    inception.Mixed_6c = HWDInceptionC(768, channels_7x7=160)
    inception.Mixed_6d = HWDInceptionC(768, channels_7x7=160)
    inception.Mixed_6e = HWDInceptionC(768, channels_7x7=192)
    inception.Mixed_7b = HWDInceptionE1(1280)
    inception.Mixed_7c = HWDInceptionE2(2048)
    inception.dropout = nn.Identity()
    inception.fc = nn.Identity()
    if url is not None:
        state_dict = load_state_dict_from_path_or_url(url, map_location="cpu")
        inception.load_state_dict(state_dict, strict=False)
    return inception


class HWDInceptionA(TorchInceptionA):
    def __init__(self, in_channels, pool_features):
        super().__init__(in_channels, pool_features)
    def forward(self, x):
        branch1x1 = self.branch1x1(x)
        branch5x5 = self.branch5x5_1(x)
        branch5x5 = self.branch5x5_2(branch5x5)
        branch3x3dbl = self.branch3x3dbl_1(x)
        branch3x3dbl = self.branch3x3dbl_2(branch3x3dbl)
        branch3x3dbl = self.branch3x3dbl_3(branch3x3dbl)
        branch_pool = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1, count_include_pad=False)
        branch_pool = self.branch_pool(branch_pool)
        return torch.cat([branch1x1, branch5x5, branch3x3dbl, branch_pool], 1)


class HWDInceptionC(TorchInceptionC):
    def __init__(self, in_channels, channels_7x7):
        super().__init__(in_channels, channels_7x7)
    def forward(self, x):
        branch1x1 = self.branch1x1(x)
        branch7x7 = self.branch7x7_1(x)
        branch7x7 = self.branch7x7_2(branch7x7)
        branch7x7 = self.branch7x7_3(branch7x7)
        branch7x7dbl = self.branch7x7dbl_1(x)
        branch7x7dbl = self.branch7x7dbl_2(branch7x7dbl)
        branch7x7dbl = self.branch7x7dbl_3(branch7x7dbl)
        branch7x7dbl = self.branch7x7dbl_4(branch7x7dbl)
        branch7x7dbl = self.branch7x7dbl_5(branch7x7dbl)
        branch_pool = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1, count_include_pad=False)
        branch_pool = self.branch_pool(branch_pool)
        return torch.cat([branch1x1, branch7x7, branch7x7dbl, branch_pool], 1)


class HWDInceptionE1(TorchInceptionE):
    def __init__(self, in_channels):
        super().__init__(in_channels)
    def forward(self, x):
        branch1x1 = self.branch1x1(x)
        branch3x3 = self.branch3x3_1(x)
        branch3x3 = torch.cat([self.branch3x3_2a(branch3x3), self.branch3x3_2b(branch3x3)], 1)
        branch3x3dbl = self.branch3x3dbl_1(x)
        branch3x3dbl = self.branch3x3dbl_2(branch3x3dbl)
        branch3x3dbl = torch.cat([self.branch3x3dbl_3a(branch3x3dbl), self.branch3x3dbl_3b(branch3x3dbl)], 1)
        branch_pool = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1, count_include_pad=False)
        branch_pool = self.branch_pool(branch_pool)
        return torch.cat([branch1x1, branch3x3, branch3x3dbl, branch_pool], 1)


class HWDInceptionE2(HWDInceptionE1):
    def forward(self, x):
        branch1x1 = self.branch1x1(x)
        branch3x3 = self.branch3x3_1(x)
        branch3x3 = torch.cat([self.branch3x3_2a(branch3x3), self.branch3x3_2b(branch3x3)], 1)
        branch3x3dbl = self.branch3x3dbl_1(x)
        branch3x3dbl = self.branch3x3dbl_2(branch3x3dbl)
        branch3x3dbl = torch.cat([self.branch3x3dbl_3a(branch3x3dbl), self.branch3x3dbl_3b(branch3x3dbl)], 1)
        branch_pool = F.max_pool2d(x, kernel_size=3, stride=1, padding=1)
        branch_pool = self.branch_pool(branch_pool)
        return torch.cat([branch1x1, branch3x3, branch3x3dbl, branch_pool], 1)


def writer_dirs(root, max_writers=0):
    paths = sorted(path for path in Path(root).iterdir() if path.is_dir())
    return paths[:max_writers] if max_writers and max_writers > 0 else paths


def image_files(root):
    return core.collect_images(root)


def finite_float(value):
    if value in ("", None):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def mean_field(rows, key):
    values = [finite_float(row.get(key)) for row in rows]
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else ""


def load_rgb(path):
    return Image.open(path).convert("RGB")


def pil_to_tensor(image):
    array = np.asarray(image, dtype=np.float32)
    if array.ndim == 2:
        array = array[:, :, None]
    array = array.transpose(2, 0, 1) / 255.0
    return torch.from_numpy(array)


def resize_height(image, height):
    width, old_height = image.size
    new_width = max(1, int(height * width / old_height))
    return image.resize((new_width, height), Image.NEAREST)


def padding_square_height(image):
    width, height = image.size
    if width >= height:
        return image
    new_width = height
    padding_left = (new_width - width) // 2
    padding_right = new_width - width - padding_left
    return ImageOps.expand(image, (padding_left, 0, padding_right, 0), fill="white")


def hwd_transform(path, height):
    image = load_rgb(path)
    image = padding_square_height(image)
    image = resize_height(image, height)
    return pil_to_tensor(image)


def otsu_threshold(image_array):
    max_value = np.iinfo(image_array.dtype).max
    x = np.arange(max_value + 1, dtype=np.float64)
    edges = np.arange(-0.5, max_value + 1.5)
    hist = np.histogram(image_array, edges)[0].astype(np.float64)
    w0 = np.cumsum(hist)[:-1]
    w1 = np.cumsum(hist[::-1])[-2::-1]
    w0 = np.maximum(w0, 1e-30)
    w1 = np.maximum(w1, 1e-30)
    mu0 = np.cumsum(hist * x)[:-1] / w0
    mu1 = np.cumsum((hist * x)[::-1])[-2::-1] / w1
    score = w0 * w1 * (mu0 - mu1) ** 2
    candidates = x[:-1][score == np.max(score)]
    return float(np.mean(candidates))


def otsu_binarize(image):
    array = np.asarray(image)
    if array.ndim == 3:
        gray = np.amax(array[..., :3], axis=-1)
    else:
        gray = array
    level = otsu_threshold(gray)
    return Image.fromarray(gray > level).convert("RGB")


def resize_square(image, size):
    return image.resize((size, size), Image.NEAREST)


def crop_start_square(image):
    width, height = image.size
    if width < height:
        return ImageOps.expand(image, (0, 0, height - width, 0), fill="white")
    return image.crop((0, 0, height, height))


def bfid_transform(path, height):
    image = load_rgb(path)
    image = otsu_binarize(image)
    image = crop_start_square(image)
    image = resize_square(image, height)
    return pil_to_tensor(image)


def pad_batch(images):
    max_width = max(image.size(2) for image in images)
    return torch.stack([F.pad(image, (0, max_width - image.size(2))) for image in images], dim=0)


def load_state_dict_from_path_or_url(path_or_url, map_location="cpu"):
    path = Path(path_or_url)
    if path_or_url and path.is_file():
        return load_checkpoint(path, map_location=map_location)
    return torch.hub.load_state_dict_from_url(
        path_or_url, progress=True, map_location=map_location, weights_only=True, check_hash=True,
    )


def build_local_hwd_model(device, hwd_weights):
    try:
        from torchvision import models
    except ImportError as exc:
        raise ImportError("Local HWD requires torchvision. Install torchvision or use --backend official.") from exc
    model = models.vgg16(num_classes=10400)
    state_dict = load_state_dict_from_path_or_url(hwd_weights or VGG16_10400_URL, map_location="cpu")
    model.load_state_dict(state_dict)
    modules = list(model.features.children())
    modules.append(AdjustDims())
    model = torch.nn.Sequential(*modules).to(device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def local_hwd_features(files, model, batch_size, height, device):
    all_features = []
    batch_size = max(1, batch_size)
    with torch.inference_mode():
        for start in range(0, len(files), batch_size):
            batch_files = files[start : start + batch_size]
            images = [hwd_transform(path, height) for path in batch_files]
            widths = torch.tensor([image.size(2) for image in images])
            batch = pad_batch(images).to(device)
            feature_counts = (widths / 32).floor().int() * int(batch.size(2) / 32)
            feature_mask = torch.arange(int(feature_counts.max())).unsqueeze(0).repeat(batch.size(0), 1)
            feature_mask = feature_mask < feature_counts.unsqueeze(1)
            preds = model(batch)[feature_mask.to(device)]
            all_features.append(preds.cpu())
    if not all_features:
        raise RuntimeError("No images found for HWD.")
    return torch.cat(all_features, dim=0)


def local_hwd(gen_files, real_files, model, batch_size, height, device):
    gen_features = local_hwd_features(gen_files, model, batch_size, height, device)
    real_features = local_hwd_features(real_files, model, batch_size, height, device)
    gen_mean = gen_features.mean(dim=0).unsqueeze(0)
    real_mean = real_features.mean(dim=0).unsqueeze(0)
    return float(torch.cdist(gen_mean, real_mean).item())


def patch_inception_weights(inception_weights):
    if not inception_weights:
        return
    weights_path = Path(inception_weights)
    if not weights_path.is_file():
        raise FileNotFoundError(f"Missing local Inception weights: {weights_path}")
    import inkshield.evaluation.legacy_metrics.inception as inception_module

    def load_local_state_dict(_url, progress=True):
        return load_checkpoint(weights_path)

    inception_module.FID_WEIGHTS_URL = str(weights_path)
    inception_module.load_state_dict_from_url = load_local_state_dict


def build_hwd_inception_model(dims, device, inception_weights):
    block_idx = HWDInceptionV3.BLOCK_INDEX_BY_DIM[dims]
    model = HWDInceptionV3(url=inception_weights or INCEPTION_URL, output_blocks=[block_idx]).to(device)
    model.eval()
    return model


def bfid_activations(files, model, batch_size, height, dims, device):
    if not files:
        raise RuntimeError("No images found for BFID.")
    rows = []
    batch_size = max(1, min(batch_size, len(files)))
    with torch.inference_mode():
        for start in range(0, len(files), batch_size):
            images = [bfid_transform(path, height) for path in files[start : start + batch_size]]
            batch = torch.stack(images, dim=0).to(device)
            pred = model(batch)[0]
            if pred.size(2) != 1 or pred.size(3) != 1:
                pred = F.adaptive_avg_pool2d(pred, output_size=(1, 1))
            rows.append(pred.detach().cpu().numpy().reshape(pred.size(0), dims))
    return np.concatenate(rows, axis=0)


def local_bfid(gen_files, real_files, model, batch_size, height, dims, device):
    gen_act = bfid_activations(gen_files, model, batch_size, height, dims, device)
    real_act = bfid_activations(real_files, model, batch_size, height, dims, device)
    return fid_kid.fid(real_act, gen_act)


class LocalEvaluator:
    def __init__(self, args, device):
        self.args = args
        self.device = device
        self.hwd_model = build_local_hwd_model(device, args.hwd_weights)
        if args.local_bfid_backend == "hwd_inception":
            self.bfid_model = build_hwd_inception_model(args.fid_dims, device, args.inception_weights)
        else:
            patch_inception_weights(args.inception_weights)
            self.bfid_model = fid_kid.build_model(args.fid_dims, device, args.inception_root)

    def evaluate_writer(self, gen_files, real_files):
        return {
            "local_hwd": local_hwd(gen_files, real_files, self.hwd_model, self.args.batch_size, self.args.height, self.device),
            "local_bfid": local_bfid(
                gen_files,
                real_files,
                self.bfid_model,
                self.args.batch_size,
                self.args.height,
                self.args.fid_dims,
                self.device,
            ),
        }


class OfficialEvaluator:
    def __init__(self, args, device):
        try:
            from hwd.datasets import FolderDataset
            from hwd.scores import BFIDScore, HWDScore
        except ImportError as exc:
            raise ImportError(
                "Official HWD backend requires the HWD package. Install it with: "
                "pip install git+https://github.com/aimagelab/HWD.git"
            ) from exc
        if args.hwd_weights or args.inception_weights:
            raise ValueError("The official HWD backend does not support local weight path overrides through this wrapper.")
        self.FolderDataset = FolderDataset
        self.hwd = HWDScore(height=args.height)
        self.bfid = BFIDScore(height=args.height, batch_size=args.batch_size)
        self.hwd.to(device)
        self.bfid.to(device)

    def evaluate_writer(self, gen_dir, real_dir):
        fakes = self.FolderDataset(gen_dir)
        reals = self.FolderDataset(real_dir)
        return {
            "official_hwd": float(self.hwd(fakes, reals)),
            "official_bfid": float(self.bfid(fakes, reals)),
        }


def evaluate(args):
    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")
    local_eval = None
    official_eval = None
    if args.backend in {"local", "both"}:
        local_eval = LocalEvaluator(args, device)
    if args.backend in {"official", "both"}:
        try:
            official_eval = OfficialEvaluator(args, device)
        except Exception:
            if args.backend == "official":
                raise
            official_eval = None
            print(
                "Warning: official HWD backend unavailable. Install with "
                "pip install git+https://github.com/aimagelab/HWD.git",
                flush=True,
            )

    rows = []
    for gen_writer_dir in writer_dirs(args.gen_dir, args.max_writers):
        writer_id = gen_writer_dir.name
        real_writer_dir = Path(args.real_dir) / writer_id
        row = {
            "method": args.method,
            "writer_id": writer_id,
            "local_hwd": "",
            "official_hwd": "",
            "abs_diff_hwd": "",
            "local_bfid": "",
            "official_bfid": "",
            "abs_diff_bfid": "",
            "gen_num": "",
            "real_num": "",
            "local_status": "",
            "official_status": "",
        }
        if not real_writer_dir.is_dir():
            row["local_status"] = "real folder not found"
            row["official_status"] = "real folder not found"
            rows.append(row)
            continue
        gen_files = image_files(gen_writer_dir)
        real_files = image_files(real_writer_dir)
        row["gen_num"] = len(gen_files)
        row["real_num"] = len(real_files)
        if not gen_files or not real_files:
            status = "no generated images" if not gen_files else "no real images"
            row["local_status"] = status
            row["official_status"] = status
            rows.append(row)
            continue

        print(f"[hwd_bfid] writer={writer_id} gen={len(gen_files)} real={len(real_files)}", flush=True)
        if local_eval is not None:
            try:
                row.update(local_eval.evaluate_writer(gen_files, real_files))
                row["local_status"] = "ok"
            except Exception as exc:
                row["local_status"] = f"error: {exc}"
        if args.backend in {"official", "both"}:
            if official_eval is None:
                row["official_status"] = "official backend unavailable"
            else:
                try:
                    row.update(official_eval.evaluate_writer(gen_writer_dir, real_writer_dir))
                    row["official_status"] = "ok"
                except Exception as exc:
                    row["official_status"] = f"error: {exc}"
        for metric in ("hwd", "bfid"):
            local_value = finite_float(row.get(f"local_{metric}"))
            official_value = finite_float(row.get(f"official_{metric}"))
            if local_value is not None and official_value is not None:
                row[f"abs_diff_{metric}"] = abs(local_value - official_value)
        rows.append(row)

    summary = {
        "method": args.method,
        "backend": args.backend,
        "height": args.height,
        "batch_size": args.batch_size,
        "local_bfid_backend": args.local_bfid_backend,
        "average_writer_local_hwd": mean_field(rows, "local_hwd"),
        "average_writer_official_hwd": mean_field(rows, "official_hwd"),
        "average_writer_local_bfid": mean_field(rows, "local_bfid"),
        "average_writer_official_bfid": mean_field(rows, "official_bfid"),
        "mean_abs_diff_hwd": mean_field(rows, "abs_diff_hwd"),
        "mean_abs_diff_bfid": mean_field(rows, "abs_diff_bfid"),
        "valid_writers_local_hwd_bfid": sum(1 for row in rows if row.get("local_status") == "ok"),
        "valid_writers_official_hwd_bfid": sum(1 for row in rows if row.get("official_status") == "ok"),
        "total_writer_folders_hwd_bfid": len(rows),
    }
    out_dir = Path(args.output_dir)
    core.write_csv(out_dir / "per_writer_hwd_bfid.csv", rows, FIELDS)
    core.write_summary(out_dir / "summary.txt", summary)
    core.write_csv(out_dir / "summary.csv", [summary])
    print(f"Wrote HWD/BFID evaluation to {out_dir}", flush=True)
    return summary


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate HWD/BFID with local and/or official HWD backends.")
    parser.add_argument("--method", default="hwd_bfid")
    parser.add_argument("--backend", choices=["local", "official", "both"], default="both")
    parser.add_argument("--gen_dir", required=True)
    parser.add_argument("--real_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--height", type=int, default=32)
    parser.add_argument("--max_writers", type=int, default=0)
    parser.add_argument("--hwd_weights", default="")
    parser.add_argument("--inception_weights", default="")
    parser.add_argument("--inception_root", default="")
    parser.add_argument("--fid_dims", type=int, default=2048)
    parser.add_argument("--local_bfid_backend", choices=["hwd_inception", "current_fid"], default="hwd_inception")
    return parser.parse_args()


def main():
    evaluate(parse_args())


if __name__ == "__main__":
    main()
