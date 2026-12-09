import csv
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms


def read_csv_rows(path):
    with Path(path).open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def image_transform(image_size=224):
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
        ]
    )


def pad_square(image, fill=0):
    width, height = image.size
    size = max(width, height)
    canvas = Image.new("RGB", (size, size), (fill, fill, fill))
    canvas.paste(image, ((size - width) // 2, (size - height) // 2))
    return canvas


def load_image(path, transform):
    image = Image.open(path).convert("L")
    image = ImageOps.invert(image).convert("RGB")
    image = pad_square(image, fill=0)
    return transform(image)


class SupervisedCNNTrainDataset(Dataset):
    def __init__(self, rows, data_root, label_to_index, image_size=224):
        self.rows = list(rows)
        self.data_root = Path(data_root)
        self.label_to_index = label_to_index
        self.transform = image_transform(image_size)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image = load_image(self.data_root / row["relative_path"], self.transform)
        label = torch.tensor(self.label_to_index[row["writer"]], dtype=torch.long)
        return image, label

