import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from inkshield.checkpoint_io import load_checkpoint
from inkshield.evaluation.deepwriter import data as deepwriter_data
from inkshield.evaluation.deepwriter.models import build_model, embed_deterministic_strips
from inkshield.evaluation.mimicry.evaluators.base import WriterEvaluator


class RecordDataset(Dataset):
    def __init__(self, records, input_height=113):
        self.records = list(records)
        self.input_height = input_height

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        return deepwriter_data.load_deepwriter_image(record.path, self.input_height), index


class DeepWriterEvaluator(WriterEvaluator):
    name = "deepwriter"

    def __init__(self, ckpt, batch_size=32, device="cuda", strip_stride=56):
        self.ckpt = Path(ckpt)
        if not self.ckpt.is_file():
            raise FileNotFoundError(f"Missing DeepWriter checkpoint: {self.ckpt}")
        if device.startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
        self.device = torch.device(device)
        payload = load_checkpoint(self.ckpt)
        config = payload.get("config") or self.read_sidecar_config()
        self.config = config
        self.architecture = config["architecture"]
        self.batch_size = batch_size
        self.input_height = int(config.get("input_height", 113))
        self.strip_width = int(config.get("strip_width", 113))
        self.strip_stride = int(strip_stride or max(1, self.strip_width // 2))
        self.model = build_model(
            self.architecture,
            num_classes=int(config["num_classes"]),
            input_height=self.input_height,
            strip_width=self.strip_width,
            frac=float(config.get("frac", 1.0)),
            embedding_dim=int(config.get("embedding_dim", 1024)),
        )
        self.model.load_state_dict(payload["state_dict"])
        self.model.to(self.device)
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    def read_sidecar_config(self):
        config_path = self.ckpt.with_name("config.json")
        if not config_path.is_file():
            raise FileNotFoundError(f"DeepWriter checkpoint has no embedded config and no sidecar config: {config_path}")
        return json.loads(config_path.read_text(encoding="utf-8"))

    @torch.inference_mode()
    def encode(self, records):
        records = list(records)
        if not records:
            return torch.empty(0, 0)
        dataset = RecordDataset(records, input_height=self.input_height)
        loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
        image_embeddings = []
        for image, _ in loader:
            image = image.squeeze(0)
            strips = deepwriter_data.deterministic_strips(image, self.strip_width, self.strip_stride).to(self.device)
            embedding = embed_deterministic_strips(self.model, self.architecture, strips, self.batch_size)
            image_embeddings.append(F.normalize(embedding.cpu(), p=2, dim=1))
        return torch.cat(image_embeddings, dim=0)
