"""Layer-wise feature extraction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from adaptscope.models import VisionBackbone
from adaptscope.utils import ensure_dir


@dataclass
class FeatureBundle:
    embeddings: np.ndarray
    layers: list[np.ndarray]
    labels: np.ndarray
    paths: list[str]
    label_names: list[str]

    def save(self, path: Path) -> None:
        payload = {
            "embeddings": self.embeddings,
            "labels": self.labels,
            "paths": np.asarray(self.paths),
            "label_names": np.asarray(self.label_names),
        }
        for i, layer in enumerate(self.layers):
            payload[f"layer_{i}"] = layer
        ensure_dir(path.parent)
        np.savez_compressed(path, **payload)

    @classmethod
    def load(cls, path: Path) -> "FeatureBundle":
        data = np.load(path, allow_pickle=True)
        layer_keys = sorted(
            [key for key in data.files if key.startswith("layer_")],
            key=lambda key: int(key.split("_")[1]),
        )
        return cls(
            embeddings=data["embeddings"],
            layers=[data[key] for key in layer_keys],
            labels=data["labels"],
            paths=[str(item) for item in data["paths"].tolist()],
            label_names=[str(item) for item in data["label_names"].tolist()],
        )


def _collate(batch):
    return {
        "images": [item["image"] for item in batch],
        "labels": torch.tensor([item["label"] for item in batch], dtype=torch.long),
        "paths": [item["path"] for item in batch],
        "label_names": [item["label_name"] for item in batch],
    }


def _select_layers(layers: list[np.ndarray], selected: Optional[Sequence[int]]) -> list[np.ndarray]:
    if selected is None:
        return layers
    selected_set = set(selected)
    return [layer for i, layer in enumerate(layers) if i in selected_set]


def extract_layer_features(
    model: VisionBackbone,
    dataset,
    device: torch.device,
    batch_size: int = 8,
    layers: Optional[Sequence[int]] = None,
    cache_path: Optional[Path] = None,
) -> FeatureBundle:
    """Extract final and layer-wise embeddings for a dataset."""

    if cache_path is not None and cache_path.exists():
        bundle = FeatureBundle.load(cache_path)
        if layers is not None:
            bundle.layers = _select_layers(bundle.layers, layers)
        return bundle

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=_collate)
    embeddings, labels, paths, label_names = [], [], [], []
    layer_chunks: list[list[np.ndarray]] = []

    for batch in loader:
        output = model.encode_images(batch["images"], device=device)
        embeddings.append(output.embedding.numpy())
        labels.append(batch["labels"].numpy())
        paths.extend(batch["paths"])
        label_names.extend(batch["label_names"])

        if not layer_chunks:
            layer_chunks = [[] for _ in output.layers]
        for i, layer in enumerate(output.layers):
            layer_chunks[i].append(layer.numpy())

    all_layers = [np.concatenate(chunks, axis=0) for chunks in layer_chunks]
    bundle = FeatureBundle(
        embeddings=np.concatenate(embeddings, axis=0),
        layers=_select_layers(all_layers, layers),
        labels=np.concatenate(labels, axis=0),
        paths=paths,
        label_names=label_names,
    )
    if cache_path is not None:
        bundle.save(cache_path)
    return bundle
