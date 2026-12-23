import csv
import os
import random
import sys
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from PIL import Image

from inkshield.checkpoint_io import load_checkpoint


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
LOCAL_ONEDM_DIR = Path(
    os.environ.get("INKSHIELD_ONEDM_ROOT", Path(__file__).resolve().parents[2] / "third_party" / "One-DM")
).expanduser().resolve()
if str(LOCAL_ONEDM_DIR) not in sys.path:
    sys.path.insert(0, str(LOCAL_ONEDM_DIR))

from data_loader.loader import ContentData, iam_height, reference_dimensions
from models.diffusion import Diffusion
from models.unet import UNetModel
from parse_config import assert_and_infer_cfg, cfg, cfg_from_file
from utils.util import fix_seed


def setup_distributed(opt):
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if world_size > 1:
        backend = opt.dist_backend
        if backend == "auto":
            backend = "nccl" if torch.cuda.is_available() and dist.is_nccl_available() and opt.device.startswith("cuda") else "gloo"
        dist.init_process_group(backend=backend)
        opt.active_dist_backend = backend
    else:
        opt.active_dist_backend = "none"

    if torch.cuda.is_available() and opt.device.startswith("cuda"):
        if world_size > 1:
            device = torch.device("cuda", local_rank)
        else:
            device = torch.device(opt.device)
            if device.index is None:
                device = torch.device("cuda", 0)
        torch.cuda.set_device(device.index)
    else:
        device = torch.device("cpu" if opt.device.startswith("cuda") else opt.device)

    return rank, local_rank, world_size, device


def cleanup_distributed():
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def distributed_barrier(opt):
    if not (dist.is_available() and dist.is_initialized()):
        return
    if opt.active_dist_backend == "nccl" and torch.cuda.is_available():
        dist.barrier(device_ids=[torch.cuda.current_device()])
    else:
        dist.barrier()


def is_main_process(rank):
    return rank == 0


def list_images(input_dir):
    input_dir = Path(input_dir)
    return sorted(
        path
        for path in input_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def resolve_input_dir(opt):
    input_dir = Path(opt.input_dir).resolve()
    if opt.split:
        split_dir = input_dir / opt.split
        if not split_dir.is_dir():
            raise ValueError(f"Split directory does not exist: {split_dir}")
        return split_dir
    return input_dir


def sample_images(opt):
    input_dir = resolve_input_dir(opt)

    if opt.images_per_writer > 0:
        rng = random.Random(opt.sample_seed)
        image_paths = []
        writer_dirs = sorted(path for path in input_dir.iterdir() if path.is_dir())
        for writer_dir in writer_dirs:
            writer_images = sorted(
                path
                for path in writer_dir.iterdir()
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            )
            if opt.shuffle:
                rng.shuffle(writer_images)
            image_paths.extend(writer_images[: opt.images_per_writer])
    else:
        image_paths = list_images(input_dir)
        if opt.shuffle:
            rng = random.Random(opt.sample_seed)
            rng.shuffle(image_paths)

    if opt.max_images > 0:
        image_paths = image_paths[: opt.max_images]

    return input_dir, image_paths


def load_grayscale_image(path, device, resize_height=None):
    image = Image.open(path).convert("L")
    if resize_height and image.height != resize_height:
        width = max(1, round(image.width * resize_height / image.height))
        image = image.resize((width, resize_height), Image.BILINEAR)

    byte_tensor = torch.ByteTensor(torch.ByteStorage.from_buffer(image.tobytes()))
    tensor = byte_tensor.float().view(image.height, image.width).div(255.0)
    return tensor.unsqueeze(0).unsqueeze(0).to(device)


def load_rgb_image(path, device, resize_height=None):
    image = Image.open(path).convert("RGB")
    if resize_height and image.height != resize_height:
        width = max(1, round(image.width * resize_height / image.height))
        image = image.resize((width, resize_height), Image.BILINEAR)

    byte_tensor = torch.ByteTensor(torch.ByteStorage.from_buffer(image.tobytes()))
    tensor = byte_tensor.float().view(image.height, image.width, 3).permute(2, 0, 1).div(255.0)
    tensor = tensor.mul(2.0).sub(1.0)
    return tensor.unsqueeze(0).to(device)


def resize_tensor_height(tensor, resize_height=None):
    if not resize_height or tensor.shape[-2] == resize_height:
        return tensor
    width = max(1, round(tensor.shape[-1] * resize_height / tensor.shape[-2]))
    return F.interpolate(tensor, size=(resize_height, width), mode="bilinear", align_corners=False)


def save_grayscale_tensor(tensor, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tensor = tensor.detach().clamp(0.0, 1.0).squeeze(0).squeeze(0).mul(255.0).round().byte().cpu()
    image = Image.frombytes("L", (tensor.shape[1], tensor.shape[0]), tensor.numpy().tobytes())
    image.save(path)


def save_delta_visual(delta, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    visual = delta.detach().squeeze(0).squeeze(0).abs()
    if visual.max() > 0:
        visual = visual / visual.max()
    visual = visual.mul(255.0).round().byte().cpu()
    image = Image.frombytes("L", (visual.shape[1], visual.shape[0]), visual.numpy().tobytes())
    image.save(path)


def save_laplace_tensor(tensor, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    visual = tensor.detach().clamp(0.0, 1.0).squeeze(0).squeeze(0).mul(255.0).round().byte().cpu()
    image = Image.frombytes("L", (visual.shape[1], visual.shape[0]), visual.numpy().tobytes())
    image.save(path)


def laplace_tensor(image):
    kernel = image.new_tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])
    kernel = kernel.view(1, 1, 3, 3)
    laplace = F.conv2d(image, kernel, padding=1).abs()
    max_value = laplace.amax(dim=(2, 3), keepdim=True).clamp_min(1e-6)
    return laplace / max_value


def build_model(opt, device):
    cfg_from_file(str(Path(opt.cfg_file).resolve()))
    assert_and_infer_cfg()
    fix_seed(cfg.TRAIN.SEED)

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

    state_dict = load_checkpoint(Path(opt.one_dm).resolve())
    if any(key.startswith("module.") for key in state_dict):
        state_dict = {key.removeprefix("module."): value for key, value in state_dict.items()}
    model.load_state_dict(state_dict)
    model.eval()
    freeze_model = opt.diffusion_weight == 0
    for parameter in model.parameters():
        parameter.requires_grad_(not freeze_model)
    return model


def build_vae(opt, device):
    if not opt.stable_dif_path:
        raise ValueError("--stable_dif_path is required when diffusion loss is enabled")
    from diffusers import AutoencoderKL

    stable_path = Path(opt.stable_dif_path)
    if stable_path.is_dir() and (stable_path / "config.json").is_file():
        vae = AutoencoderKL.from_pretrained(str(stable_path), local_files_only=True)
    elif stable_path.is_dir() and (stable_path / "vae" / "config.json").is_file():
        vae = AutoencoderKL.from_pretrained(str(stable_path), subfolder="vae", local_files_only=True)
    else:
        vae = AutoencoderKL.from_pretrained(opt.stable_dif_path, subfolder="vae")
    vae.requires_grad_(False)
    vae = vae.to(device)
    vae.eval()
    return vae


def low_style_embedding(mix_net, style):
    feature = mix_net.get_low_style_feature(style)
    mask = mix_net.low_feature_filter(feature)
    feature = feature * mask
    embedding = mix_net.low_pro_mlp(feature).mean(dim=0)
    return F.normalize(embedding, p=2, dim=1)


def high_style_embedding(mix_net, laplace):
    feature = mix_net.get_high_style_feature(laplace)
    embedding = mix_net.high_pro_mlp(feature).mean(dim=0)
    return F.normalize(embedding, p=2, dim=1)


def cosine_distance(a, b):
    return 1.0 - F.cosine_similarity(a, b, dim=1).mean()


def read_attack_words(path, limit):
    if not path:
        words = ["the", "and", "hand", "style"]
    else:
        word_path = Path(path)
        if not word_path.is_absolute() and not word_path.exists():
            local_candidate = LOCAL_ONEDM_DIR / word_path
            word_path = local_candidate if local_candidate.exists() else word_path
        with Path(word_path).open("r") as f:
            words = f.read().split()
    words = [word for word in words if word]
    if limit > 0:
        words = words[:limit]
    if not words:
        raise ValueError("No pseudo-generation words are available for InkShield")
    return words


def writer_from_path(image_path, input_root):
    rel = image_path.relative_to(input_root)
    return rel.parts[0] if len(rel.parts) > 1 else image_path.parent.name


def collect_pseudo_targets(pseudo_dir):
    if not pseudo_dir:
        return {}
    pseudo_root = Path(pseudo_dir)
    if not pseudo_root.is_dir():
        raise ValueError(f"Pseudo target directory does not exist: {pseudo_root}")
    writer_to_paths = {}
    for path in sorted(pseudo_root.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            rel = path.relative_to(pseudo_root)
            if len(rel.parts) >= 2:
                writer_to_paths.setdefault(rel.parts[0], []).append(path)
    return writer_to_paths


def pseudo_targets_for_image(image_path, input_root, opt, context):
    rel = image_path.relative_to(input_root)
    writer = rel.parts[0] if len(rel.parts) > 1 else image_path.parent.name
    candidates = context["pseudo_targets"].get(writer, [])
    if candidates:
        rng = random.Random(opt.sample_seed + sum(ord(ch) for ch in str(rel)))
        candidates = candidates[:]
        rng.shuffle(candidates)
        return candidates[: opt.fsmg_num_words]
    return []


def content_from_word(content_loader, word, device):
    try:
        return content_loader.get_content(word).to(device)
    except KeyError:
        filtered = "".join(ch for ch in word if ch in content_loader.letter2index)
        if not filtered:
            filtered = "the"
        return content_loader.get_content(filtered).to(device)


def fsmg_diffusion_loss(model, clean, adv, image_path, input_root, opt, context):
    vae = context["vae"]
    diffusion = context["diffusion"]
    content_loader = context["content_loader"]
    device = clean.device
    model_resize_height = getattr(opt, "model_resize_height", opt.resize_height)
    clean_model = resize_tensor_height(clean, model_resize_height)
    adv_model = resize_tensor_height(adv, model_resize_height)
    adv_laplace_model = laplace_tensor(adv_model)

    pseudo_paths = pseudo_targets_for_image(image_path, input_root, opt, context)
    losses = []

    if pseudo_paths:
        for pseudo_path in pseudo_paths:
            target = load_rgb_image(pseudo_path, device, model_resize_height)
            word = pseudo_path.stem
            content = content_from_word(content_loader, word, device)
            content = content.repeat(target.shape[0], 1, 1, 1)
            losses.append(single_fsmg_loss(model, vae, diffusion, target, adv_model, adv_laplace_model, content, opt))
    else:
        target = clean_model.repeat(1, 3, 1, 1).mul(2.0).sub(1.0)
        for word in context["attack_words"][: opt.fsmg_num_words]:
            content = content_from_word(content_loader, word, device)
            content = content.repeat(target.shape[0], 1, 1, 1)
            losses.append(single_fsmg_loss(model, vae, diffusion, target, adv_model, adv_laplace_model, content, opt))

    return torch.stack(losses).mean()


def single_fsmg_loss(model, vae, diffusion, target, style, laplace, content, opt):
    latents = vae.encode(target).latent_dist.sample()
    latents = latents * 0.18215

    total_loss = latents.new_tensor(0.0)
    for _ in range(opt.fsmg_timestep_samples):
        t = diffusion.sample_timesteps(latents.shape[0]).to(latents.device)
        x_t, noise = diffusion.noise_images(latents, t)
        predicted_noise = model(x_t, t, style, laplace, content, tag="test")
        total_loss = total_loss + F.mse_loss(predicted_noise, noise)
    return total_loss / opt.fsmg_timestep_samples


def attack_one_image(model, clean, opt, image_path=None, input_root=None, context=None):
    mix_net = model.mix_net
    clean = clean.detach()

    with torch.no_grad():
        clean_laplace = laplace_tensor(clean)
        clean_low = low_style_embedding(mix_net, clean)
        clean_high = high_style_embedding(mix_net, clean_laplace)
        target_writer, target_image = context["choose_target_image"](image_path, input_root, opt, context)
        target = load_grayscale_image(target_image, clean.device, opt.resize_height)
        target_laplace = laplace_tensor(target)
        target_low = low_style_embedding(mix_net, target)
        target_high = high_style_embedding(mix_net, target_laplace)

    if opt.random_start:
        delta = torch.empty_like(clean).uniform_(-opt.eps, opt.eps)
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
    for _ in range(opt.steps):
        if opt.diffusion_weight != 0:
            model.zero_grad(set_to_none=True)

        adv.requires_grad_(True)
        adv_laplace = laplace_tensor(adv)

        objective = adv.new_tensor(0.0)
        adv_low = low_style_embedding(mix_net, adv)
        adv_high = high_style_embedding(mix_net, adv_laplace)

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
            diffusion_loss = fsmg_diffusion_loss(model, clean, adv, image_path, input_root, opt, context)
            objective = objective + opt.diffusion_weight * diffusion_loss
            last_diffusion_loss = float(diffusion_loss.detach().cpu())

        objective.backward()
        with torch.no_grad():
            adv = adv + opt.alpha * adv.grad.sign()
            delta = (adv - clean).clamp(-opt.eps, opt.eps)
            adv = (clean + delta).clamp(0.0, 1.0).detach()
        if opt.diffusion_weight != 0:
            model.zero_grad(set_to_none=True)

    with torch.no_grad():
        delta = adv - clean
        adv_laplace = laplace_tensor(adv)
        linf = float(delta.abs().max().cpu())
        l2 = float(delta.flatten(1).norm(p=2, dim=1).mean().cpu())
        mse = F.mse_loss(adv, clean).clamp_min(1e-12)
        psnr = float((10.0 * torch.log10(1.0 / mse)).cpu())

    return {
        "adv": adv,
        "delta": delta,
        "laplace": adv_laplace,
        "target_writer": target_writer,
        "target_image": str(target_image),
        "style_distance": last_style_distance,
        "highfreq_distance": last_high_distance,
        "target_low_similarity": last_target_low_similarity,
        "target_high_similarity": last_target_high_similarity,
        "clean_low_similarity": last_clean_low_similarity,
        "clean_high_similarity": last_clean_high_similarity,
        "diffusion_loss": last_diffusion_loss,
        "linf": linf,
        "l2": l2,
        "psnr": psnr,
    }


def write_csv(path, fieldnames, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
