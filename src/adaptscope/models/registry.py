"""Lazy model registry for supported vision foundation backbones."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import torch


@dataclass
class ModelOutput:
    embedding: torch.Tensor
    layers: list[torch.Tensor]
    logits: Optional[torch.Tensor] = None


class VisionBackbone(torch.nn.Module):
    """Common interface for feature extraction backbones."""

    model_name: str
    num_layers: int

    def encode_images(self, images, device: torch.device) -> ModelOutput:
        raise NotImplementedError

    def get_lora_target_modules(self) -> list[str]:
        return ["q_proj", "v_proj"]


def _hf_clip_vit_b16() -> VisionBackbone:
    from adaptscope.models.transformers_backbone import HFVisionBackbone

    return HFVisionBackbone(
        model_name="clip_vit_b16",
        hf_id="openai/clip-vit-base-patch16",
        family="clip",
    )


def _hf_dinov2_vitb14() -> VisionBackbone:
    from adaptscope.models.transformers_backbone import HFVisionBackbone

    return HFVisionBackbone(
        model_name="dinov2_vitb14",
        hf_id="facebook/dinov2-base",
        family="auto",
    )


def _hf_vit_b16() -> VisionBackbone:
    from adaptscope.models.transformers_backbone import HFVisionBackbone

    return HFVisionBackbone(
        model_name="vit_b16",
        hf_id="google/vit-base-patch16-224",
        family="auto",
    )


_REGISTRY: dict[str, Callable[[], VisionBackbone]] = {
    "clip_vit_b16": _hf_clip_vit_b16,
    "dinov2_vitb14": _hf_dinov2_vitb14,
    "vit_b16": _hf_vit_b16,
}


def list_models() -> list[str]:
    return sorted(_REGISTRY)


def create_model(name: str) -> VisionBackbone:
    try:
        return _REGISTRY[name]()
    except KeyError as exc:
        raise ValueError(f"Unknown model '{name}'. Available models: {list_models()}") from exc
