import torch
from torch import nn


class DeepWriterBranch(nn.Module):
    def __init__(self, input_height=113, strip_width=113, frac=1.0, embedding_dim=1024):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, int(96 * frac), kernel_size=5, stride=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2),
            nn.Conv2d(int(96 * frac), int(256 * frac), kernel_size=3),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2),
            nn.Conv2d(int(256 * frac), int(384 * frac), kernel_size=3),
            nn.ReLU(inplace=True),
            nn.Conv2d(int(384 * frac), int(384 * frac), kernel_size=3),
            nn.ReLU(inplace=True),
            nn.Conv2d(int(384 * frac), int(256 * frac), kernel_size=3),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, 1, input_height, strip_width)
            flat_dim = self.features(dummy).flatten(1).size(1)
        self.fc = nn.Sequential(
            nn.Linear(flat_dim, embedding_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(embedding_dim, embedding_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
        )

    def forward(self, x):
        return self.fc(self.features(x).flatten(1))


class HalfDeepWriter(nn.Module):
    def __init__(self, num_classes, input_height=113, strip_width=113, frac=1.0, embedding_dim=1024):
        super().__init__()
        self.branch = DeepWriterBranch(input_height, strip_width, frac, embedding_dim)
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def embed(self, x):
        return self.branch(x)

    def forward(self, x):
        embedding = self.embed(x)
        return self.classifier(embedding)


class DeepWriter(nn.Module):
    def __init__(self, num_classes, input_height=113, strip_width=113, frac=1.0, embedding_dim=1024):
        super().__init__()
        self.branch = DeepWriterBranch(input_height, strip_width, frac, embedding_dim)
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def embed(self, x):
        if isinstance(x, (list, tuple)):
            return self.branch(x[0]) + self.branch(x[1])
        return self.branch(x)

    def forward(self, x):
        embedding = self.embed(x)
        return self.classifier(embedding)


def build_model(architecture, num_classes, input_height=113, strip_width=113, frac=1.0, embedding_dim=1024):
    if architecture == "halfdeepwriter":
        return HalfDeepWriter(num_classes, input_height, strip_width, frac, embedding_dim)
    if architecture == "deepwriter":
        return DeepWriter(num_classes, input_height, strip_width, frac, embedding_dim)
    raise ValueError(f"Unsupported DeepWriter architecture: {architecture}")


def embed_deterministic_strips(model, architecture, strips, batch_size=32):
    """Aggregate deterministic strips into one image embedding.

    HalfDeepWriter averages single-stream strip embeddings. Full DeepWriter
    evaluates deterministic strip pairs through the same two-stream path used
    during training, then averages pair embeddings.
    """

    embeddings = []
    if architecture == "deepwriter":
        paired = torch.roll(strips, shifts=-1, dims=0) if strips.size(0) > 1 else strips
        for start in range(0, strips.size(0), batch_size):
            end = start + batch_size
            embeddings.append(model.embed((strips[start:end], paired[start:end])))
    else:
        for start in range(0, strips.size(0), batch_size):
            embeddings.append(model.embed(strips[start : start + batch_size]))
    return torch.cat(embeddings, dim=0).mean(dim=0, keepdim=True)
