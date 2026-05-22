"""Configuration models and loading helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Optional, Union

import yaml
from pydantic import BaseModel, Field


class ModelConfig(BaseModel):
    name: str = "dinov2_vitb14"


class DataConfig(BaseModel):
    root: Path
    labels_csv: Path
    image_col: str = "image"
    label_col: str = "label"
    split_col: Optional[str] = None


class FewShotConfig(BaseModel):
    k_per_class: Optional[int] = None
    val_fraction: float = 0.2
    test_fraction: float = 0.0
    seed: int = 13


class AuditConfig(BaseModel):
    layers: Union[list[int], Literal["all"]] = "all"
    metrics: list[str] = Field(
        default_factory=lambda: [
            "linear_probe_accuracy",
            "nearest_centroid_accuracy",
            "nearest_neighbor_consistency",
            "augmentation_consistency",
            "effective_rank",
        ]
    )
    cache_features: bool = True


class PeftConfig(BaseModel):
    method: Literal["linear_probe", "fixed_lora", "reg_peft_lora"] = "reg_peft_lora"
    target_modules: list[str] = Field(default_factory=lambda: ["q_proj", "v_proj"])
    rank_choices: list[int] = Field(default_factory=lambda: [2, 4, 8, 16])
    default_rank: int = 4
    max_trainable_fraction: float = 0.01
    fallback_last_n_layers: int = 4


class TrainConfig(BaseModel):
    batch_size: int = 8
    epochs: int = 10
    lr: float = 1e-3
    weight_decay: float = 0.0
    device: str = "auto"


class OutputConfig(BaseModel):
    run_dir: Path = Path("runs/default")


class ExperimentConfig(BaseModel):
    model: ModelConfig = Field(default_factory=ModelConfig)
    data: DataConfig
    few_shot: FewShotConfig = Field(default_factory=FewShotConfig)
    audit: AuditConfig = Field(default_factory=AuditConfig)
    peft: PeftConfig = Field(default_factory=PeftConfig)
    train: TrainConfig = Field(default_factory=TrainConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)


def load_config(path: Union[str, Path]) -> ExperimentConfig:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}
    return ExperimentConfig.model_validate(raw)


def dump_config(config: ExperimentConfig) -> dict[str, Any]:
    return config.model_dump(mode="json")
