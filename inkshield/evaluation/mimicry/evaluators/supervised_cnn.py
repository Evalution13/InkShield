from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from inkshield.checkpoint_io import load_checkpoint
from inkshield.evaluation.mimicry.evaluators.base import WriterEvaluator
from inkshield.evaluation.supervised_cnn.data import image_transform, load_image
from inkshield.evaluation.supervised_cnn.models import build_model


class RecordDataset(Dataset):
    def __init__(self, records, image_size=224):
        self.records = list(records)
        self.transform = image_transform(image_size)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        return load_image(self.records[index].path, self.transform)


class SupervisedCNNEvaluator(WriterEvaluator):
    name = "supervised_cnn"

    def __init__(self, ckpt, batch_size=64, device="cuda"):
        self.ckpt = Path(ckpt)
        if not self.ckpt.is_file():
            raise FileNotFoundError(f"Missing supervised CNN checkpoint: {self.ckpt}")
        if device.startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
        self.device = torch.device(device)
        payload = load_checkpoint(self.ckpt)
        self.config = payload["config"]
        self.batch_size = batch_size
        self.model = build_model(
            self.config["architecture"],
            num_classes=int(self.config["num_classes"]),
            weights=None,
        )
        self.model.load_state_dict(payload["state_dict"])
        self.model.to(self.device)
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    @torch.inference_mode()
    def encode(self, records):
        records = list(records)
        if not records:
            return torch.empty(0, 0)
        dataset = RecordDataset(records, image_size=int(self.config.get("image_size", 224)))
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False, num_workers=0)
        embeddings = []
        for images in loader:
            images = images.to(self.device)
            embeddings.append(F.normalize(self.model.embed(images).detach().cpu(), p=2, dim=1))
        return torch.cat(embeddings, dim=0)
