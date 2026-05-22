"""Command line interface."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console

from adaptscope.audit import run_audit
from adaptscope.bench import run_benchmark
from adaptscope.config import (
    AuditConfig,
    DataConfig,
    FewShotConfig,
    OutputConfig,
    PeftConfig,
    load_config,
)
from adaptscope.models import list_models
from adaptscope.train import train_peft

app = typer.Typer(help="AdaptScope-CV representation-guided PEFT tools.")
console = Console()


@app.command()
def models() -> None:
    """List supported V0 model registry names."""

    for name in list_models():
        console.print(name)


@app.command()
def audit(
    model: str = typer.Option(..., "--model", help="Model registry name."),
    data: Path = typer.Option(..., "--data", help="Dataset root directory."),
    labels: Path = typer.Option(..., "--labels", help="CSV labels path."),
    task: str = typer.Option("classification", "--task", help="Only classification is supported in V0."),
    image_col: str = typer.Option("image", "--image-col"),
    label_col: str = typer.Option("label", "--label-col"),
    k_per_class: Optional[int] = typer.Option(None, "--k-per-class"),
    batch_size: int = typer.Option(8, "--batch-size"),
    device: str = typer.Option("auto", "--device"),
    run_dir: Path = typer.Option(Path("runs/audit"), "--run-dir"),
) -> None:
    """Audit a labeled image dataset and produce representation reports."""

    if task != "classification":
        raise typer.BadParameter("AdaptScope-CV V0 only supports classification.")
    result = run_audit(
        model_name=model,
        data=DataConfig(root=data, labels_csv=labels, image_col=image_col, label_col=label_col),
        few_shot=FewShotConfig(k_per_class=k_per_class),
        audit=AuditConfig(),
        peft=PeftConfig(),
        output=OutputConfig(run_dir=run_dir),
        train_device=device,
        batch_size=batch_size,
    )
    console.print(f"Wrote audit report to [bold]{run_dir}[/bold]")
    console.print(result.report["recommendation"])


@app.command()
def train(config: Path = typer.Option(..., "--config", help="YAML experiment config.")) -> None:
    """Train linear probe, fixed LoRA, or ReG-PEFT LoRA from a config."""

    metrics = train_peft(load_config(config))
    console.print(metrics)


@app.command()
def bench(config: Path = typer.Option(..., "--config", help="YAML experiment config.")) -> None:
    """Run the small V0 classification benchmark harness."""

    summary = run_benchmark(load_config(config))
    console.print(f"Benchmark completed for methods: {summary['methods']}")


@app.command()
def report(run: Path = typer.Option(..., "--run", help="Existing run directory.")) -> None:
    """Print the Markdown report for a run."""

    report_path = run / "report.md"
    if not report_path.exists():
        raise typer.BadParameter(f"No report.md found at {report_path}")
    console.print(report_path.read_text(encoding="utf-8"))
