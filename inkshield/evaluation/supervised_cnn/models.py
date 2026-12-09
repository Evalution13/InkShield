import torch
from torch import nn
from torchvision import models


def resolve_weights(architecture, pretrained):
    if pretrained in ("", "none", None):
        return None
    if architecture == "resnet50" and pretrained in ("imagenet", "default"):
        return models.ResNet50_Weights.DEFAULT
    raise ValueError(f"Unsupported pretrained setting for {architecture}: {pretrained}")


class ResNetWriter(nn.Module):
    def __init__(self, architecture="resnet50", num_classes=161, weights=None):
        super().__init__()
        if architecture != "resnet50":
            raise ValueError(f"Unsupported supervised CNN architecture: {architecture}")
        self.backbone = models.resnet50(weights=weights)
        embedding_dim = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.classifier = nn.Linear(embedding_dim, num_classes)
        self.embedding_dim = embedding_dim

    def embed(self, x):
        return self.backbone(x)

    def forward(self, x):
        return self.classifier(self.embed(x))


def build_model(architecture, num_classes, weights=None):
    return ResNetWriter(architecture=architecture, num_classes=num_classes, weights=weights)
