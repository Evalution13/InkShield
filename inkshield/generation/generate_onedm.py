import argparse
import csv
import os
import re
import sys
from pathlib import Path

import torch
import torch.distributed as dist
import torchvision
from tqdm import tqdm


LOCAL_ONEDM_DIR = Path(
    os.environ.get("INKSHIELD_ONEDM_ROOT", Path(__file__).resolve().parents[2] / "third_party" / "One-DM")
).expanduser().resolve()
if str(LOCAL_ONEDM_DIR) not in sys.path:
    sys.path.insert(0, str(LOCAL_ONEDM_DIR))

from PIL import Image

from data_loader.loader import Random_StyleIAMDataset, ContentData, generate_type, reference_dimensions, style_len
from models.diffusion import Diffusion
from models.unet import UNetModel
from parse_config import cfg, cfg_from_file, assert_and_infer_cfg
from utils.util import fix_seed

from inkshield.checkpoint_io import load_checkpoint
from inkshield.generation.reference_resume import check_condition_run, condition_fingerprint


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def read_reference_manifest(path):
    if not path:
        return None
    manifest_path = Path(path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing reference manifest: {manifest_path}")

    rows = []
    seen_writers = set()
    with manifest_path.open("r", newline="") as f:
        for row in csv.DictReader(f):
            writer = row.get("writer", "").strip()
            image = row.get("image", "").strip()
            relative_path = row.get("relative_path", "").strip()
            if not writer:
                raise ValueError(f"Manifest row is missing writer: {row}")
            if not image and not relative_path:
                raise ValueError(f"Manifest row is missing image/relative_path: {row}")
            if writer in seen_writers:
                raise ValueError(f"Duplicate writer in manifest: {writer}")
            seen_writers.add(writer)
            rows.append({"writer": writer, "image": image, "relative_path": relative_path})
    if not rows:
        raise ValueError(f"Reference manifest is empty: {manifest_path}")
    return rows


def read_pair_manifest(path):
    if not path:
        return None
    manifest_path = Path(path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing pair manifest: {manifest_path}")
    rows = []
    with manifest_path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            writer = row.get("writer", "").strip()
            gen_text = row.get("gen_text", "")
            relative_path = row.get("relative_path", "").replace("\\", "/").strip()
            if not writer or not gen_text or not relative_path:
                raise ValueError(f"Pair manifest row must contain writer/gen_text/relative_path: {row}")
            rows.append({"writer": writer, "gen_text": gen_text, "relative_path": relative_path})
    if not rows:
        raise ValueError(f"Pair manifest is empty: {manifest_path}")
    return rows


def safe_filename(text):
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._")
    return name or "sample"


class ManifestStyleDataset(torch.utils.data.Dataset):
    def __init__(self, style_path, laplace_path, manifest_rows, ref_num, *, warn_crop=True):
        self.style_path = Path(style_path)
        self.laplace_path = Path(laplace_path)
        self.manifest_rows = list(manifest_rows)
        self.ref_num = ref_num
        self.style_len = style_len
        self.warn_crop = warn_crop

    def __len__(self):
        return self.ref_num

    def reference_key(self, row):
        writer = row["writer"]
        image = row.get("image") or ""
        key = Path(row["relative_path"] or f"{writer}/{image}")
        if (key.is_absolute() or len(key.parts) < 2 or ".." in key.parts
                or key.parts[0] != writer or (image and key.name != image)):
            raise ValueError(f"Manifest author or file key mismatch: {row}")
        if key.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image extension in manifest: {key}")
        for root in (self.style_path, self.laplace_path):
            if not (root / key).is_file():
                raise FileNotFoundError(f"Missing manifest image: {root / key}")
        return key.as_posix()

    @staticmethod
    def _load_gray(path):
        with Image.open(path) as source:
            image = source.convert("L")
        byte_tensor = torch.ByteTensor(torch.ByteStorage.from_buffer(image.tobytes()))
        return byte_tensor.float().view(image.height, image.width).div(255.0).unsqueeze(0)

    def __getitem__(self, _):
        batch = []
        for row in self.manifest_rows:
            key = self.reference_key(row)
            style = self._load_gray(self.style_path / key)
            laplace = self._load_gray(self.laplace_path / key)
            if style.shape != laplace.shape:
                raise ValueError(f"{key}: style and Laplace sizes differ: {tuple(style.shape)} vs {tuple(laplace.shape)}")
            reference_dimensions(style.shape[2], style.shape[1], key, warn_crop=self.warn_crop)
            batch.append(
                {
                    "style": style,
                    "laplace": laplace,
                    "wid": row["writer"],
                }
            )

        max_width = max(item["style"].shape[2] for item in batch)
        max_width = min(max_width, self.style_len)
        style_ref = torch.ones([len(batch), 1, batch[0]["style"].shape[1], max_width], dtype=torch.float32)
        laplace_ref = torch.zeros([len(batch), 1, batch[0]["laplace"].shape[1], max_width], dtype=torch.float32)
        wid_list = []

        for index, item in enumerate(batch):
            width = min(item["style"].shape[2], max_width)
            style_ref[index, :, :, :width] = item["style"][:, :, :width]
            laplace_ref[index, :, :, :width] = item["laplace"][:, :, :width]
            wid_list.append(item["wid"])

        return {"style": style_ref, "laplace": laplace_ref, "wid": wid_list}


def validate_condition_run(output, style_root, laplace_root, rows, rank, world_size):
    error = [None]
    if rank == 0:
        try:
            if rows is None:
                keys = sorted(path.relative_to(style_root).as_posix()
                              for path in style_root.glob("*/*")
                              if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
                selection = ["random", style_len]
            else:
                dataset = ManifestStyleDataset(style_root, laplace_root, rows, 1)
                keys = [dataset.reference_key(row) for row in rows]
                for key in sorted(set(keys)):
                    with Image.open(style_root / key) as style, Image.open(laplace_root / key) as laplace:
                        if style.size != laplace.size:
                            raise ValueError(f"{key}: style and Laplace sizes differ: {style.size} vs {laplace.size}")
                        reference_dimensions(*style.size, key)
                selection = ["manifest", style_len, [
                    [row["writer"], row.get("gen_text"), key] for row, key in zip(rows, keys)
                ]]
            if not keys:
                raise ValueError(f"No reference images under {style_root}")
            check_condition_run(output, condition_fingerprint(style_root, laplace_root, keys, selection))
        except (OSError, ValueError) as exc:
            error[0] = str(exc)
    if world_size > 1:
        dist.broadcast_object_list(error, src=0)
    if error[0] is not None:
        raise ValueError(error[0])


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


def validate_reference_roots(style_root, laplace_root, style_path, laplace_path, generate_type_name):
    missing = [str(path) for path in (style_root, laplace_root) if not Path(path).is_dir()]
    if not missing:
        return
    message = [
        "Missing One-DM reference root(s):",
        *[f"  {path}" for path in missing],
        f"style_path={style_path}",
        f"laplace_path={laplace_path}",
        f"generate_type={generate_type_name}",
        "For InkShield outputs, style_path/laplace_path should usually point to the method-level adv_root/laplace_root, "
        "for example outputs/protection/<run_id>/<method>/adv_root.",
    ]
    raise FileNotFoundError("\n".join(message))


def writer_id(value):
    if isinstance(value, (list, tuple)):
        return str(value[0])
    return str(value)


def word_outputs_exist(target_dir, x_text, wid):
    for index in range(len(wid)):
        out_file = target_dir / writer_id(wid[index]) / f"{x_text}.png"
        if not out_file.is_file():
            return False
    return True


def pair_outputs_exist(target_dir, rows):
    for row in rows:
        if not (target_dir / row["writer"] / f"{safe_filename(row['gen_text'])}.png").is_file():
            return False
    return True


def build_model(opt, device):
    cfg_from_file(str(Path(opt.cfg_file).resolve()))
    if opt.style_path:
        cfg.DATA_LOADER.STYLE_PATH = opt.style_path
    if opt.laplace_path:
        cfg.DATA_LOADER.LAPLACE_PATH = opt.laplace_path
    if opt.seed is not None:
        cfg.TRAIN.SEED = opt.seed
    assert_and_infer_cfg()
    fix_seed(cfg.TRAIN.SEED)

    unet = UNetModel(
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
    unet.load_state_dict(state_dict)
    unet.eval()
    for parameter in unet.parameters():
        parameter.requires_grad_(False)
    return unet


def build_vae(stable_dif_path, device):
    from diffusers import AutoencoderKL

    stable_path = Path(stable_dif_path)
    if stable_path.is_dir() and (stable_path / "config.json").is_file():
        vae = AutoencoderKL.from_pretrained(str(stable_path), local_files_only=True)
    elif stable_path.is_dir() and (stable_path / "vae" / "config.json").is_file():
        vae = AutoencoderKL.from_pretrained(str(stable_path), subfolder="vae", local_files_only=True)
    else:
        vae = AutoencoderKL.from_pretrained(stable_dif_path, subfolder="vae")
    vae = vae.to(device)
    vae.requires_grad_(False)
    vae.eval()
    return vae


def main(opt):
    rank, local_rank, world_size, device = setup_distributed(opt)
    try:
        opt.device = device
        load_content = ContentData()

        pair_rows = read_pair_manifest(opt.pair_manifest)
        if pair_rows is not None:
            texts = sorted({row["gen_text"] for row in pair_rows}, key=safe_filename)
        elif opt.words:
            texts = list(opt.words)
        else:
            text_corpus = generate_type[opt.generate_type][1]
            with open(text_corpus, "r") as f:
                texts = f.read().split()
        if opt.start_index < 0:
            raise ValueError(f"--start_index must be >= 0, got {opt.start_index}")
        if opt.start_index > 0:
            texts = texts[opt.start_index :]
        if opt.max_texts > 0:
            texts = texts[: opt.max_texts]

        each_process = len(texts) // world_size
        if len(texts) % world_size == 0:
            temp_texts = texts[rank * each_process : (rank + 1) * each_process]
        else:
            each_process += 1
            temp_texts = texts[rank * each_process : (rank + 1) * each_process]

        unet = build_model(opt, device)
        manifest_rows = read_reference_manifest(opt.reference_manifest)
        if pair_rows is not None:
            style_root = Path(cfg.DATA_LOADER.STYLE_PATH)
            laplace_root = Path(cfg.DATA_LOADER.LAPLACE_PATH)
        elif manifest_rows is None:
            style_root = Path(cfg.DATA_LOADER.STYLE_PATH) / generate_type[opt.generate_type][0]
            laplace_root = Path(cfg.DATA_LOADER.LAPLACE_PATH) / generate_type[opt.generate_type][0]
        else:
            style_root = Path(cfg.DATA_LOADER.STYLE_PATH)
            laplace_root = Path(cfg.DATA_LOADER.LAPLACE_PATH)
        validate_reference_roots(
            style_root,
            laplace_root,
            cfg.DATA_LOADER.STYLE_PATH,
            cfg.DATA_LOADER.LAPLACE_PATH,
            opt.generate_type,
        )
        if pair_rows is not None:
            style_dataset = None
            style_loader = None
            manifest_message = f"HWD pair manifest from {opt.pair_manifest}"
        elif manifest_rows is None:
            style_dataset = Random_StyleIAMDataset(str(style_root), str(laplace_root), len(temp_texts))
            manifest_message = "random width>128 reference selection"
        else:
            style_dataset = ManifestStyleDataset(
                style_root, laplace_root, manifest_rows, len(temp_texts), warn_crop=False,
            )
            manifest_message = f"manifest reference selection from {opt.reference_manifest}"
        if style_dataset is not None:
            style_loader = torch.utils.data.DataLoader(
                style_dataset,
                batch_size=1,
                shuffle=manifest_rows is None,
                drop_last=False,
                num_workers=opt.num_workers,
                pin_memory=True,
            )

        target_dir = Path(opt.save_dir) / opt.generate_type
        validate_condition_run(
            target_dir, style_root, laplace_root,
            pair_rows if pair_rows is not None else manifest_rows, rank, world_size,
        )

        diffusion = Diffusion(device=device, noise_offset=opt.noise_offset)
        vae = build_vae(opt.stable_dif_path, device)

        if rank == 0:
            print(f"Generating {len(texts)} words with {world_size} process(es). Output: {target_dir}", flush=True)
            if opt.start_index > 0:
                print(f"Start index: {opt.start_index}", flush=True)
            if opt.skip_existing:
                print("Skipping words whose writer outputs already exist.", flush=True)
            print(f"STYLE_PATH={cfg.DATA_LOADER.STYLE_PATH}", flush=True)
            print(f"LAPLACE_PATH={cfg.DATA_LOADER.LAPLACE_PATH}", flush=True)
            print(f"Reference selection: {manifest_message}", flush=True)

        if pair_rows is not None:
            rows_by_text = {}
            for row in pair_rows:
                rows_by_text.setdefault(row["gen_text"], []).append(row)
            for x_text in tqdm(temp_texts, position=0, desc=f"rank{rank}"):
                text_rows = rows_by_text.get(x_text, [])
                if not text_rows:
                    continue
                if opt.skip_existing and pair_outputs_exist(target_dir, text_rows):
                    continue
                style_dataset = ManifestStyleDataset(style_root, laplace_root, text_rows, 1, warn_crop=False)
                data = style_dataset[0]
                data_val, laplace, wid = data["style"], data["laplace"], data["wid"]
                chunks = []
                if len(data_val) > 224:
                    chunks.append((data_val[:224], laplace[:224], wid[:224]))
                    chunks.append((data_val[224:], laplace[224:], wid[224:]))
                else:
                    chunks.append((data_val, laplace, wid))

                for data_val, laplace, wid in chunks:
                    style_input = data_val.to(device)
                    laplace = laplace.to(device)
                    text_ref = load_content.get_content(x_text).to(device).repeat(style_input.shape[0], 1, 1, 1)
                    x = torch.randn((text_ref.shape[0], 4, style_input.shape[2] // 8, (text_ref.shape[1] * 32) // 8), device=device)

                    if opt.sample_method == "ddim":
                        images = diffusion.ddim_sample(
                            unet,
                            vae,
                            style_input.shape[0],
                            x,
                            style_input,
                            laplace,
                            text_ref,
                            opt.sampling_timesteps,
                            opt.eta,
                        )
                    elif opt.sample_method == "ddpm":
                        images = diffusion.ddpm_sample(unet, vae, style_input.shape[0], x, style_input, laplace, text_ref)
                    else:
                        raise ValueError(f"Unsupported sample method: {opt.sample_method}")

                    for index in range(len(images)):
                        im = torchvision.transforms.ToPILImage()(images[index])
                        image = im.convert("L")
                        out_path = target_dir / writer_id(wid[index])
                        out_path.mkdir(parents=True, exist_ok=True)
                        image.save(out_path / f"{safe_filename(x_text)}.png")
            return

        loader_iter = iter(style_loader)
        for x_text in tqdm(temp_texts, position=0, desc=f"rank{rank}"):
            data = next(loader_iter)
            data_val, laplace, wid = data["style"][0], data["laplace"][0], data["wid"]
            if opt.skip_existing and word_outputs_exist(target_dir, x_text, wid):
                continue

            chunks = []
            if len(data_val) > 224:
                chunks.append((data_val[:224], laplace[:224], wid[:224]))
                chunks.append((data_val[224:], laplace[224:], wid[224:]))
            else:
                chunks.append((data_val, laplace, wid))

            for data_val, laplace, wid in chunks:
                style_input = data_val.to(device)
                laplace = laplace.to(device)
                text_ref = load_content.get_content(x_text).to(device).repeat(style_input.shape[0], 1, 1, 1)
                x = torch.randn((text_ref.shape[0], 4, style_input.shape[2] // 8, (text_ref.shape[1] * 32) // 8), device=device)

                if opt.sample_method == "ddim":
                    images = diffusion.ddim_sample(
                        unet,
                        vae,
                        style_input.shape[0],
                        x,
                        style_input,
                        laplace,
                        text_ref,
                        opt.sampling_timesteps,
                        opt.eta,
                    )
                elif opt.sample_method == "ddpm":
                    images = diffusion.ddpm_sample(unet, vae, style_input.shape[0], x, style_input, laplace, text_ref)
                else:
                    raise ValueError(f"Unsupported sample method: {opt.sample_method}")

                for index in range(len(images)):
                    im = torchvision.transforms.ToPILImage()(images[index])
                    image = im.convert("L")
                    out_path = target_dir / writer_id(wid[index])
                    out_path.mkdir(parents=True, exist_ok=True)
                    image.save(out_path / f"{x_text}.png")
    finally:
        cleanup_distributed()


def parse_args():
    parser = argparse.ArgumentParser(description="Local One-DM generation entry for InkShield all-word experiments.")
    parser.add_argument("--cfg", dest="cfg_file", default="/path/to/onedm/configs/IAM64.yml")
    parser.add_argument("--dir", dest="save_dir", default="outputs/generation/Generated")
    parser.add_argument("--one_dm", required=True)
    parser.add_argument("--generate_type", required=True, choices=list(generate_type.keys()))
    parser.add_argument("--max_texts", type=int, default=0, help="If > 0, generate only the first N words from the corpus.")
    parser.add_argument("--start_index", type=int, default=0, help="Skip the first N words in the corpus before generation.")
    parser.add_argument("--words", nargs="+", default=None, help="Explicit word list to generate instead of the generate_type corpus.")
    parser.add_argument("--seed", type=int, default=None, help="Override cfg TRAIN.SEED for deterministic transfer runs.")
    parser.add_argument("--skip_existing", action="store_true", help="Skip a word when all expected writer outputs already exist.")
    parser.add_argument("--style_path", default="", help="Override cfg DATA_LOADER.STYLE_PATH.")
    parser.add_argument("--laplace_path", default="", help="Override cfg DATA_LOADER.LAPLACE_PATH.")
    parser.add_argument("--reference_manifest", default="", help="CSV with writer,image/relative_path for fixed protection references.")
    parser.add_argument("--pair_manifest", default="", help="CSV with writer,gen_text,relative_path for exact HWD pair generation.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--stable_dif_path", type=str, default="/path/to/stable-diffusion-v1-5")
    parser.add_argument("--sampling_timesteps", type=int, default=50)
    parser.add_argument("--sample_method", choices=["ddim", "ddpm"], default="ddim")
    parser.add_argument("--eta", type=float, default=0.0)
    parser.add_argument("--noise_offset", type=float, default=0.0)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--dist_backend", choices=["auto", "nccl", "gloo"], default="auto")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
