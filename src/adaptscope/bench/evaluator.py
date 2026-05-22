"""Small benchmark harness for V0 classification experiments."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Union

from adaptscope.config import ExperimentConfig, load_config
from adaptscope.train import train_peft
from adaptscope.utils import ensure_dir, write_json


DEFAULT_METHODS = ["linear_probe", "fixed_lora", "reg_peft_lora"]


def run_benchmark(
    config: Union[str, Path, ExperimentConfig],
    methods: list[str] = None,
) -> dict[str, Any]:
    if not isinstance(config, ExperimentConfig):
        config = load_config(config)
    methods = methods or DEFAULT_METHODS
    base_run_dir = ensure_dir(config.output.run_dir)
    results = []
    for method in methods:
        run_config = deepcopy(config)
        run_config.peft.method = method
        run_config.output.run_dir = base_run_dir / method
        metrics = train_peft(run_config)
        results.append({"method": method, "metrics": metrics})
    summary = {"methods": methods, "results": results}
    write_json(base_run_dir / "benchmark.json", summary)
    return summary
