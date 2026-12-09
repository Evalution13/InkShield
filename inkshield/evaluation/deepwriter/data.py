import csv
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch.utils.data import Dataset

from inkshield.evaluation.common import image_io


def read_csv_rows(path):
    with Path(path).open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fieldnames):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def manifest_rel_path(row):
    rel = (row.get("clean_relative_path") or row.get("relative_path") or "").replace("\\", "/").strip()
    if rel:
        return rel
    writer = str(row.get("writer", "")).strip()
    image = str(row.get("image", "")).strip()
    if writer and image:
        return f"{writer}/{image}"
    raise ValueError(f"Cannot resolve manifest row path: {row}")


def manifest_writers(path):
    return sorted({str(row.get("writer", "")).strip() for row in read_csv_rows(path) if row.get("writer", "").strip()})


def manifest_rel_set(path):
    if not path:
        return set()
    rels = set()
    for row in read_csv_rows(path):
        rel = manifest_rel_path(row)
        writer = str(row.get("writer", "")).strip() or image_io.writer_from_relpath(rel)
        rels.add(rel)
        rels.add(f"{writer}/{Path(rel).name}")
    return rels


def default_split_csv(output_dir):
    output_dir = Path(output_dir)
    parts = output_dir.parts
    if "baseline" in parts:
        idx = parts.index("baseline")
        if len(parts) > idx + 4 and parts[idx + 1 : idx + 4] == ("models", "wmpe", parts[idx + 3]):
            name = parts[idx + 3]
            filename = "iam161_deepwriter_split.csv" if name == "deepwriter_iam161" else f"{name}_split.csv"
            return Path(*parts[: idx + 1]) / "eval" / "wmpe" / name / "splits" / filename
    return output_dir / "splits" / "deepwriter_split.csv"


def split_counts(num_images):
    if num_images <= 0:
        return 0, 0, 0
    if num_images == 1:
        return 1, 0, 0
    if num_images == 2:
        return 1, 0, 1
    dev = max(1, round(num_images * 0.10))
    test = max(1, round(num_images * 0.20))
    train = num_images - dev - test
    if train < 1:
        train = 1
        if dev > 1:
            dev -= 1
        else:
            test -= 1
    return train, dev, test


def data_root_writers(data_root):
    data_root = Path(data_root)
    return sorted(path.name for path in data_root.iterdir() if path.is_dir())


def build_or_load_split(data_root, writer_scope_manifest, gallery_manifest, split_csv, seed=20260609, writer_scope="manifest"):
    split_csv = Path(split_csv)
    if split_csv.is_file():
        return read_csv_rows(split_csv)

    data_root = Path(data_root)
    if writer_scope == "all_dirs":
        writers = data_root_writers(data_root)
    elif writer_scope == "manifest":
        if not writer_scope_manifest:
            raise ValueError("--writer_scope_manifest is required when --writer_scope manifest.")
        writers = manifest_writers(writer_scope_manifest)
    else:
        raise ValueError(f"Unsupported writer scope: {writer_scope}")
    gallery_rels = manifest_rel_set(gallery_manifest)
    rows = []
    rng = random.Random(seed)
    image_map = image_io.writer_image_map(data_root, max_per_writer=0)

    for writer in writers:
        paths = sorted(image_map.get(writer, []))
        if not paths:
            raise FileNotFoundError(f"No images found for writer {writer} under {data_root}")

        gallery = []
        candidates = []
        for path in paths:
            rel = path.relative_to(data_root).as_posix()
            row = {"writer": writer, "image": path.name, "relative_path": rel}
            if rel in gallery_rels or f"{writer}/{path.name}" in gallery_rels:
                gallery.append({**row, "split": "gallery", "is_gallery": "1"})
            else:
                candidates.append(row)

        shuffled = list(candidates)
        rng.shuffle(shuffled)
        train_n, dev_n, _ = split_counts(len(shuffled))
        train_set = {r["relative_path"] for r in shuffled[:train_n]}
        dev_set = {r["relative_path"] for r in shuffled[train_n : train_n + dev_n]}

        rows.extend(sorted(gallery, key=lambda r: r["relative_path"]))
        for row in sorted(candidates, key=lambda r: r["relative_path"]):
            rel = row["relative_path"]
            if rel in train_set:
                split = "train"
            elif rel in dev_set:
                split = "dev"
            else:
                split = "test"
            rows.append({**row, "split": split, "is_gallery": "0"})

    write_csv(split_csv, rows, ["writer", "image", "relative_path", "split", "is_gallery"])
    return rows


def rows_for_split(split_csv, split):
    rows = read_csv_rows(split_csv)
    return [row for row in rows if row.get("split") == split]


def load_deepwriter_image(path, input_height=113):
    image = Image.open(path).convert("L")
    image = ImageOps.invert(image)
    width, height = image.size
    new_width = max(1, int(round(input_height * width / height)))
    image = image.resize((new_width, input_height), Image.BILINEAR)
    data = torch.from_numpy(np.array(image, dtype=np.uint8)).float().div(255.0)
    return data.unsqueeze(0)


def strip_at(image, left, strip_width):
    _, height, width = image.shape
    left = max(0, min(left, max(width - 1, 0)))
    strip = image[:, :, left : left + strip_width]
    if strip.size(2) < strip_width:
        strip = F.pad(strip, (0, strip_width - strip.size(2), 0, 0), value=0.0)
    return strip


def random_strip(image, strip_width):
    width = image.size(2)
    max_left = max(width - 1, 0)
    if width > strip_width:
        max_left = width - max(1, strip_width // 3)
    left = random.randint(0, max(0, max_left))
    return strip_at(image, left, strip_width)


def deterministic_strips(image, strip_width, stride=None):
    width = image.size(2)
    stride = stride or max(1, strip_width // 2)
    if width <= strip_width:
        return strip_at(image, 0, strip_width).unsqueeze(0)
    positions = list(range(0, max(width - strip_width + 1, 1), stride))
    last = width - strip_width
    if positions[-1] != last:
        positions.append(last)
    return torch.stack([strip_at(image, left, strip_width) for left in positions], dim=0)


class DeepWriterTrainDataset(Dataset):
    def __init__(self, rows, data_root, label_to_index, architecture, input_height=113, strip_width=113):
        self.rows = list(rows)
        self.data_root = Path(data_root)
        self.label_to_index = label_to_index
        self.architecture = architecture
        self.input_height = input_height
        self.strip_width = strip_width

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image = load_deepwriter_image(self.data_root / row["relative_path"], self.input_height)
        label = torch.tensor(self.label_to_index[row["writer"]], dtype=torch.long)
        if self.architecture == "deepwriter":
            return (random_strip(image, self.strip_width), random_strip(image, self.strip_width)), label
        return random_strip(image, self.strip_width), label


class DeepWriterEvalDataset(Dataset):
    def __init__(self, rows, data_root, label_to_index, input_height=113):
        self.rows = list(rows)
        self.data_root = Path(data_root)
        self.label_to_index = label_to_index
        self.input_height = input_height

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image = load_deepwriter_image(self.data_root / row["relative_path"], self.input_height)
        label = torch.tensor(self.label_to_index[row["writer"]], dtype=torch.long)
        return image, label, row["writer"], row["relative_path"]
