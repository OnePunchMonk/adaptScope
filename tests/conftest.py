from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from adaptscope.models import ModelOutput, VisionBackbone


class FakeBackbone(VisionBackbone):
    model_name = "fake"
    num_layers = 4

    def encode_images(self, images, device: torch.device) -> ModelOutput:
        bases = []
        for image in images:
            arr = np.asarray(image, dtype=np.float32) / 255.0
            mean = arr.mean(axis=(0, 1))
            bases.append(mean)
        base = torch.tensor(np.stack(bases), dtype=torch.float32)
        layers = []
        for i in range(self.num_layers):
            scale = float(i + 1)
            layer = torch.cat([base * scale, base[:, :1] * (scale + 0.5)], dim=1)
            layers.append(layer)
        embedding = layers[-1]
        return ModelOutput(embedding=embedding, layers=layers)


@pytest.fixture()
def tiny_image_dataset(tmp_path: Path):
    rows = ["image,label"]
    colors = {
        "red": [(220, 20, 20), (200, 30, 25), (230, 10, 35), (210, 40, 20)],
        "green": [(20, 220, 20), (30, 200, 25), (10, 230, 35), (40, 210, 20)],
    }
    for label, values in colors.items():
        folder = tmp_path / label
        folder.mkdir()
        for i, color in enumerate(values):
            path = folder / f"{i}.png"
            Image.new("RGB", (16, 16), color=color).save(path)
            rows.append(f"{label}/{i}.png,{label}")
    (tmp_path / "labels.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return tmp_path


@pytest.fixture()
def fake_backbone():
    return FakeBackbone()
