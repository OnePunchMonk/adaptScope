"""Representation diagnostic metrics."""

from __future__ import annotations

from typing import Optional

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.neighbors import NearestCentroid, NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def linear_probe_accuracy(
    features: np.ndarray,
    labels: np.ndarray,
    train_indices: list[int],
    val_indices: list[int],
) -> float:
    if len(set(labels[train_indices].tolist())) < 2 or not val_indices:
        return float("nan")
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=13),
    )
    model.fit(features[train_indices], labels[train_indices])
    preds = model.predict(features[val_indices])
    return float(accuracy_score(labels[val_indices], preds))


def nearest_centroid_accuracy(
    features: np.ndarray,
    labels: np.ndarray,
    train_indices: list[int],
    val_indices: list[int],
) -> float:
    if len(set(labels[train_indices].tolist())) < 2 or not val_indices:
        return float("nan")
    model = NearestCentroid()
    model.fit(features[train_indices], labels[train_indices])
    preds = model.predict(features[val_indices])
    return float(accuracy_score(labels[val_indices], preds))


def nearest_neighbor_consistency(features: np.ndarray, labels: np.ndarray, k: int = 5) -> float:
    if len(features) <= 1:
        return float("nan")
    n_neighbors = min(k + 1, len(features))
    normalized = _safe_l2_normalize(features)
    nn = NearestNeighbors(n_neighbors=n_neighbors, metric="cosine")
    nn.fit(normalized)
    _, indices = nn.kneighbors(normalized)
    neighbor_indices = indices[:, 1:]
    matches = labels[neighbor_indices] == labels[:, None]
    return float(matches.mean())


def augmentation_consistency(
    clean_features: np.ndarray,
    augmented_features: Optional[np.ndarray] = None,
) -> float:
    if augmented_features is None:
        return float("nan")
    clean = _safe_l2_normalize(clean_features)
    aug = _safe_l2_normalize(augmented_features)
    return float((clean * aug).sum(axis=1).mean())


def effective_rank_score(features: np.ndarray) -> float:
    if len(features) < 2:
        return float("nan")
    centered = features - features.mean(axis=0, keepdims=True)
    singular_values = np.linalg.svd(centered, compute_uv=False)
    singular_values = singular_values[singular_values > 1e-12]
    if len(singular_values) == 0:
        return 0.0
    probs = singular_values / singular_values.sum()
    entropy = -(probs * np.log(probs + 1e-12)).sum()
    effective_rank = np.exp(entropy)
    return float(effective_rank / min(features.shape))


def layer_need_score(metrics: dict[str, float]) -> float:
    """Convert quality metrics into a 0..1 adaptation-need score."""

    quality_keys = [
        "linear_probe_accuracy",
        "nearest_centroid_accuracy",
        "nearest_neighbor_consistency",
        "augmentation_consistency",
        "effective_rank",
    ]
    deficits = []
    for key in quality_keys:
        value = metrics.get(key)
        if value is None or np.isnan(value):
            continue
        clipped = float(np.clip(value, 0.0, 1.0))
        deficits.append(1.0 - clipped)
    if not deficits:
        return 0.5
    return float(np.clip(np.mean(deficits), 0.0, 1.0))


def _safe_l2_normalize(features: np.ndarray) -> np.ndarray:
    denom = np.linalg.norm(features, axis=1, keepdims=True)
    return features / np.maximum(denom, 1e-12)
