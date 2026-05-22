"""Audit report writers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd

from adaptscope.utils import ensure_dir, write_json


def write_audit_report(run_dir: Path, report: dict[str, Any]) -> None:
    ensure_dir(run_dir)
    write_json(run_dir / "report.json", report)
    _write_markdown(run_dir / "report.md", report)
    _write_layer_scores(run_dir / "layer_scores.csv", report)
    _write_heatmap(run_dir / "layer_heatmap.png", report)


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    recommendation = report.get("recommendation", {})
    dataset = report.get("dataset", {})
    lines = [
        "# AdaptScope-CV Audit Report",
        "",
        f"Model: `{report.get('model')}`",
        "",
        "## Dataset",
        "",
        f"- Samples: {dataset.get('num_samples')}",
        f"- Classes: {dataset.get('num_classes')}",
        f"- Train / val / test: {dataset.get('train_samples')} / "
        f"{dataset.get('val_samples')} / {dataset.get('test_samples')}",
        "",
        "## Recommendation",
        "",
        f"- Method: `{recommendation.get('method')}`",
        f"- Target layers: `{recommendation.get('target_layers')}`",
        f"- Ranks: `{recommendation.get('ranks')}`",
        f"- Target modules: `{recommendation.get('target_modules')}`",
        "",
        "## Layer Diagnostics",
        "",
        "| Layer | Linear probe | Centroid | NN consistency | Effective rank | Need score |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report.get("layers", []):
        lines.append(
            f"| {row['layer']} | {_fmt(row.get('linear_probe_accuracy'))} | "
            f"{_fmt(row.get('nearest_centroid_accuracy'))} | "
            f"{_fmt(row.get('nearest_neighbor_consistency'))} | "
            f"{_fmt(row.get('effective_rank'))} | "
            f"{_fmt(row.get('reg_peft_need_score'))} |"
        )
    warnings = report.get("warnings") or []
    if warnings:
        lines.extend(["", "## Warnings", ""])
        lines.extend([f"- {warning}" for warning in warnings])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_layer_scores(path: Path, report: dict[str, Any]) -> None:
    rows = report.get("layers", [])
    pd.DataFrame(rows).to_csv(path, index=False)


def _write_heatmap(path: Path, report: dict[str, Any]) -> None:
    rows = report.get("layers", [])
    if not rows:
        return
    df = pd.DataFrame(rows).set_index("layer")
    columns = [
        col
        for col in [
            "linear_probe_accuracy",
            "nearest_centroid_accuracy",
            "nearest_neighbor_consistency",
            "effective_rank",
            "reg_peft_need_score",
        ]
        if col in df.columns
    ]
    if not columns:
        return
    fig, ax = plt.subplots(figsize=(max(6, len(columns) * 1.4), max(3, len(df) * 0.35)))
    image = ax.imshow(df[columns].fillna(0).to_numpy(), aspect="auto", vmin=0, vmax=1)
    ax.set_yticks(range(len(df.index)), labels=df.index)
    ax.set_xticks(range(len(columns)), labels=columns, rotation=35, ha="right")
    ax.set_ylabel("Layer")
    fig.colorbar(image, ax=ax, fraction=0.03, pad=0.02)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _fmt(value) -> str:
    if value is None:
        return "n/a"
    try:
        if pd.isna(value):
            return "n/a"
    except TypeError:
        pass
    return f"{float(value):.3f}"
