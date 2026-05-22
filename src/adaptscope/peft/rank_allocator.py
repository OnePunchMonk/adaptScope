"""ReG-PEFT layer and rank allocation."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np


def build_reg_peft_plan(
    layer_scores: Optional[list[dict[str, Any]]] = None,
    total_layers: Optional[int] = None,
    target_modules: Optional[list[str]] = None,
    rank_choices: Optional[list[int]] = None,
    default_rank: int = 4,
    fallback_last_n_layers: int = 4,
    max_trainable_fraction: float = 0.01,
) -> dict[str, Any]:
    """Allocate LoRA layers and ranks from representation need scores."""

    target_modules = target_modules or ["q_proj", "v_proj"]
    rank_choices = sorted(rank_choices or [2, 4, 8, 16])
    if not layer_scores:
        total = total_layers or fallback_last_n_layers
        layers = list(range(max(0, total - fallback_last_n_layers), total))
        return {
            "method": "reg_peft_lora",
            "target_layers": layers,
            "ranks": {str(layer): default_rank for layer in layers},
            "target_modules": target_modules,
            "max_trainable_fraction": max_trainable_fraction,
            "fallback_used": True,
        }

    rows = [
        row
        for row in layer_scores
        if row.get("reg_peft_need_score") is not None and not np.isnan(row["reg_peft_need_score"])
    ]
    if not rows:
        return build_reg_peft_plan(
            None,
            total_layers=total_layers or len(layer_scores),
            target_modules=target_modules,
            rank_choices=rank_choices,
            default_rank=default_rank,
            fallback_last_n_layers=fallback_last_n_layers,
            max_trainable_fraction=max_trainable_fraction,
        )

    scores = np.asarray([row["reg_peft_need_score"] for row in rows], dtype=float)
    threshold = max(float(np.quantile(scores, 0.65)), float(scores.mean()))
    selected = [row for row in rows if row["reg_peft_need_score"] >= threshold]
    if not selected:
        selected = [max(rows, key=lambda row: row["reg_peft_need_score"])]

    selected_layers = _largest_contiguous_region([int(row["layer"]) for row in selected])
    score_by_layer = {int(row["layer"]): float(row["reg_peft_need_score"]) for row in rows}
    selected_scores = np.asarray([score_by_layer[layer] for layer in selected_layers], dtype=float)
    ranks = _scores_to_ranks(selected_scores, rank_choices)
    ranks = _smooth_close_scores(selected_layers, ranks, score_by_layer)

    return {
        "method": "reg_peft_lora",
        "target_layers": selected_layers,
        "ranks": {str(layer): rank for layer, rank in zip(selected_layers, ranks)},
        "target_modules": target_modules,
        "max_trainable_fraction": max_trainable_fraction,
        "fallback_used": False,
    }


def fixed_lora_plan(
    total_layers: int,
    last_n_layers: int = 4,
    rank: int = 4,
    target_modules: Optional[list[str]] = None,
) -> dict[str, Any]:
    layers = list(range(max(0, total_layers - last_n_layers), total_layers))
    return {
        "method": "fixed_lora",
        "target_layers": layers,
        "ranks": {str(layer): rank for layer in layers},
        "target_modules": target_modules or ["q_proj", "v_proj"],
        "fallback_used": False,
    }


def _largest_contiguous_region(layers: list[int]) -> list[int]:
    if not layers:
        return []
    layers = sorted(set(layers))
    regions = [[layers[0]]]
    for layer in layers[1:]:
        if layer == regions[-1][-1] + 1:
            regions[-1].append(layer)
        else:
            regions.append([layer])
    return max(regions, key=lambda region: (len(region), max(region)))


def _scores_to_ranks(scores: np.ndarray, rank_choices: list[int]) -> list[int]:
    if len(scores) == 1 or float(scores.max() - scores.min()) < 1e-8:
        return [rank_choices[min(1, len(rank_choices) - 1)] for _ in scores]
    normalized = (scores - scores.min()) / (scores.max() - scores.min())
    bins = np.linspace(0, 1, len(rank_choices) + 1)
    ranks = []
    for score in normalized:
        idx = min(len(rank_choices) - 1, int(np.searchsorted(bins, score, side="right") - 1))
        ranks.append(rank_choices[idx])
    return ranks


def _smooth_close_scores(
    layers: list[int],
    ranks: list[int],
    score_by_layer: dict[int, float],
    tolerance: float = 0.03,
) -> list[int]:
    if len(ranks) <= 1:
        return ranks
    smoothed = ranks[:]
    for i in range(1, len(layers)):
        prev_layer = layers[i - 1]
        layer = layers[i]
        if abs(score_by_layer[layer] - score_by_layer[prev_layer]) <= tolerance:
            smoothed[i] = max(smoothed[i], smoothed[i - 1])
    return smoothed
