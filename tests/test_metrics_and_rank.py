import numpy as np

from adaptscope.audit.metrics import (
    effective_rank_score,
    layer_need_score,
    nearest_neighbor_consistency,
)
from adaptscope.peft.rank_allocator import build_reg_peft_plan


def test_metrics_detect_separable_features():
    features = np.array(
        [[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]],
        dtype=np.float32,
    )
    labels = np.array([0, 0, 1, 1])

    assert nearest_neighbor_consistency(features, labels, k=1) == 1.0
    assert effective_rank_score(features) > 0.5


def test_need_score_prefers_bad_metrics():
    good = layer_need_score({"linear_probe_accuracy": 0.9, "effective_rank": 0.9})
    bad = layer_need_score({"linear_probe_accuracy": 0.2, "effective_rank": 0.2})

    assert bad > good


def test_rank_allocator_selects_high_need_layers():
    rows = [
        {"layer": 0, "reg_peft_need_score": 0.1},
        {"layer": 1, "reg_peft_need_score": 0.2},
        {"layer": 2, "reg_peft_need_score": 0.8},
        {"layer": 3, "reg_peft_need_score": 0.85},
    ]

    plan = build_reg_peft_plan(rows, total_layers=4, rank_choices=[2, 4, 8])

    assert plan["target_layers"] == [2, 3]
    assert set(plan["ranks"]) == {"2", "3"}
    assert max(plan["ranks"].values()) <= 8
