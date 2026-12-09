"""Style and generation-aware objective helpers."""

from inkshield.protection.surrogate import (
    fsmg_diffusion_loss,
    high_style_embedding,
    low_style_embedding,
    single_fsmg_loss,
)

__all__ = [
    "fsmg_diffusion_loss",
    "single_fsmg_loss",
    "low_style_embedding",
    "high_style_embedding",
]
