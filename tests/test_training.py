from adaptscope.config import DataConfig, ExperimentConfig, ModelConfig, OutputConfig, PeftConfig
from adaptscope.train import train_peft


def test_linear_probe_training_with_fake_backbone(
    monkeypatch, tiny_image_dataset, tmp_path, fake_backbone
):
    import adaptscope.train.trainer as trainer

    monkeypatch.setattr(trainer, "create_model", lambda name: fake_backbone)
    config = ExperimentConfig(
        model=ModelConfig(name="fake"),
        data=DataConfig(root=tiny_image_dataset, labels_csv="labels.csv"),
        peft=PeftConfig(method="linear_probe"),
        output=OutputConfig(run_dir=tmp_path / "train"),
    )

    metrics = train_peft(config)

    assert metrics["method"] == "linear_probe"
    assert "accuracy" in metrics["val"]
    assert (tmp_path / "train" / "linear_probe.pt").exists()
