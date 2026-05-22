from adaptscope.audit import run_audit
from adaptscope.config import DataConfig, OutputConfig


def test_audit_writes_reports(tiny_image_dataset, tmp_path, fake_backbone):
    run_dir = tmp_path / "run"
    result = run_audit(
        "fake",
        data=DataConfig(root=tiny_image_dataset, labels_csv="labels.csv"),
        output=OutputConfig(run_dir=run_dir),
        model=fake_backbone,
        batch_size=4,
    )

    assert result.report["dataset"]["num_samples"] == 8
    assert len(result.report["layers"]) == 4
    assert (run_dir / "report.json").exists()
    assert (run_dir / "report.md").exists()
    assert (run_dir / "layer_scores.csv").exists()
