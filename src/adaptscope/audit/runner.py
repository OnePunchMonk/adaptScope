"""Audit orchestration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

from adaptscope.audit.metrics import (
    augmentation_consistency,
    effective_rank_score,
    layer_need_score,
    linear_probe_accuracy,
    nearest_centroid_accuracy,
    nearest_neighbor_consistency,
)
from adaptscope.audit.report import write_audit_report
from adaptscope.config import AuditConfig, DataConfig, FewShotConfig, OutputConfig, PeftConfig
from adaptscope.data import ImageCsvDataset, make_few_shot_split
from adaptscope.models import VisionBackbone, create_model
from adaptscope.peft import build_reg_peft_plan
from adaptscope.representations import FeatureBundle, extract_layer_features
from adaptscope.utils import ensure_dir, resolve_device, seed_everything


@dataclass
class AuditResult:
    report: dict[str, Any]
    features: FeatureBundle


def run_audit(
    model_name: str,
    data: DataConfig,
    few_shot: Optional[FewShotConfig] = None,
    audit: Optional[AuditConfig] = None,
    peft: Optional[PeftConfig] = None,
    output: Optional[OutputConfig] = None,
    train_device: str = "auto",
    batch_size: int = 8,
    model: Optional[VisionBackbone] = None,
) -> AuditResult:
    few_shot = few_shot or FewShotConfig()
    audit = audit or AuditConfig()
    peft = peft or PeftConfig()
    output = output or OutputConfig()
    seed_everything(few_shot.seed)

    run_dir = ensure_dir(output.run_dir)
    dataset = ImageCsvDataset(
        root=data.root,
        labels_csv=data.labels_csv,
        image_col=data.image_col,
        label_col=data.label_col,
        validate_images=True,
    )
    split = make_few_shot_split(
        dataset.labels,
        k_per_class=few_shot.k_per_class,
        val_fraction=few_shot.val_fraction,
        test_fraction=few_shot.test_fraction,
        seed=few_shot.seed,
    )

    selected_layers = None if audit.layers == "all" else list(audit.layers)
    cache_path = run_dir / "features.npz" if audit.cache_features else None
    backbone = model or create_model(model_name)
    features = extract_layer_features(
        backbone,
        dataset,
        device=resolve_device(train_device),
        batch_size=batch_size,
        layers=selected_layers,
        cache_path=cache_path,
    )

    layer_rows = _score_layers(features, split.train, split.val)
    recommendation = build_reg_peft_plan(
        layer_rows,
        total_layers=len(features.layers),
        target_modules=peft.target_modules,
        rank_choices=peft.rank_choices,
        default_rank=peft.default_rank,
        fallback_last_n_layers=peft.fallback_last_n_layers,
    )
    warnings = _warnings(dataset, split, layer_rows)
    report = {
        "model": model_name,
        "dataset": {
            "num_samples": len(dataset),
            "num_classes": len(dataset.classes),
            "classes": dataset.classes,
            "train_samples": len(split.train),
            "val_samples": len(split.val),
            "test_samples": len(split.test),
        },
        "layers": layer_rows,
        "recommendation": recommendation,
        "warnings": warnings,
    }
    write_audit_report(run_dir, report)
    return AuditResult(report=report, features=features)


def _score_layers(features: FeatureBundle, train_indices: list[int], val_indices: list[int]):
    rows = []
    labels = features.labels
    for i, layer_features in enumerate(features.layers):
        metrics = {
            "layer": i,
            "linear_probe_accuracy": linear_probe_accuracy(
                layer_features, labels, train_indices, val_indices
            ),
            "nearest_centroid_accuracy": nearest_centroid_accuracy(
                layer_features, labels, train_indices, val_indices
            ),
            "nearest_neighbor_consistency": nearest_neighbor_consistency(layer_features, labels),
            "augmentation_consistency": augmentation_consistency(layer_features, None),
            "effective_rank": effective_rank_score(layer_features),
        }
        metrics["reg_peft_need_score"] = layer_need_score(metrics)
        rows.append(_json_safe(metrics))
    return rows


def _warnings(dataset: ImageCsvDataset, split, layer_rows: list[dict[str, Any]]) -> list[str]:
    warnings = []
    if len(split.train) < len(dataset.classes) * 5:
        warnings.append("Very small training split; layer diagnostics may be unstable.")
    scores = [row["reg_peft_need_score"] for row in layer_rows]
    if scores and np.nanmax(scores) - np.nanmin(scores) < 0.05:
        warnings.append("Layer need scores are nearly flat; fixed LoRA may be as reliable as ReG-PEFT.")
    return warnings


def _json_safe(row: dict[str, Any]) -> dict[str, Any]:
    safe = {}
    for key, value in row.items():
        if isinstance(value, float) and np.isnan(value):
            safe[key] = None
        else:
            safe[key] = value
    return safe
