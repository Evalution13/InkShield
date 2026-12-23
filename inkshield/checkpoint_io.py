"""Load tensor checkpoints without falling back to object deserialization."""

import pickle

import torch


def load_checkpoint(path, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except (pickle.UnpicklingError, RuntimeError, TypeError) as exc:
        raise ValueError(
            f"Cannot load checkpoint {path} in weights-only mode. Verify its source and SHA-256, "
            "then use a supported PyTorch version and a tensor state-dict checkpoint."
        ) from exc
