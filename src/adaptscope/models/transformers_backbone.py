"""Hugging Face model wrappers."""

from __future__ import annotations

from typing import Literal

import torch

from adaptscope.models.registry import ModelOutput, VisionBackbone


class HFVisionBackbone(VisionBackbone):
    """Wrap Hugging Face vision backbones behind the AdaptScope interface."""

    def __init__(self, model_name: str, hf_id: str, family: Literal["auto", "clip"]) -> None:
        super().__init__()
        self.model_name = model_name
        self.hf_id = hf_id
        self.family = family
        self.processor = None
        self.model = None
        self.num_layers = 0

    def _load(self):
        if self.model is not None:
            return
        if self.family == "clip":
            from transformers import CLIPModel, CLIPProcessor

            self.processor = CLIPProcessor.from_pretrained(self.hf_id)
            self.model = CLIPModel.from_pretrained(self.hf_id)
            self.num_layers = int(self.model.config.vision_config.num_hidden_layers)
        else:
            from transformers import AutoImageProcessor, AutoModel

            self.processor = AutoImageProcessor.from_pretrained(self.hf_id)
            self.model = AutoModel.from_pretrained(self.hf_id)
            self.num_layers = int(getattr(self.model.config, "num_hidden_layers", 0))

    def encode_images(self, images, device: torch.device) -> ModelOutput:
        self._load()
        self.model.to(device)
        self.model.eval()
        inputs = self.processor(images=images, return_tensors="pt")
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.no_grad():
            if self.family == "clip":
                outputs = self.model.vision_model(**inputs, output_hidden_states=True)
                pooled = outputs.pooler_output
            else:
                outputs = self.model(**inputs, output_hidden_states=True)
                pooled = getattr(outputs, "pooler_output", None)
                if pooled is None:
                    pooled = outputs.last_hidden_state[:, 0]
        hidden_states = list(outputs.hidden_states[1:]) if outputs.hidden_states is not None else []
        layer_embeddings = [state[:, 0].detach().cpu() for state in hidden_states]
        return ModelOutput(embedding=pooled.detach().cpu(), layers=layer_embeddings, logits=None)

    def get_lora_target_modules(self) -> list[str]:
        if self.family == "clip":
            return ["q_proj", "v_proj"]
        return ["query", "value"]
