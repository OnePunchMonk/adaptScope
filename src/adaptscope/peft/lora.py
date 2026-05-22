"""LoRA helpers."""

from __future__ import annotations

from typing import Any


def make_lora_config(plan: dict[str, Any], alpha_multiplier: int = 2):
    """Create a PEFT LoRA config from an AdaptScope plan.

    V0 PEFT uses a single rank when calling Hugging Face PEFT because upstream
    heterogeneous rank support varies by model. The chosen rank is the max
    allocated rank, while the original per-layer allocation remains in reports.
    """

    from peft import LoraConfig, TaskType

    ranks = [int(rank) for rank in plan.get("ranks", {}).values()] or [4]
    rank = max(ranks)
    return LoraConfig(
        r=rank,
        lora_alpha=rank * alpha_multiplier,
        target_modules=plan.get("target_modules", ["q_proj", "v_proj"]),
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.FEATURE_EXTRACTION,
    )
