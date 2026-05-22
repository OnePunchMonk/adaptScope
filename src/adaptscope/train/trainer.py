"""Training routines for linear probes and PEFT baselines."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, Subset

from adaptscope.audit import run_audit
from adaptscope.config import ExperimentConfig, dump_config, load_config
from adaptscope.data import ImageCsvDataset, make_few_shot_split
from adaptscope.models import create_model
from adaptscope.peft.lora import make_lora_config
from adaptscope.peft.rank_allocator import fixed_lora_plan
from adaptscope.representations import extract_layer_features
from adaptscope.utils import ensure_dir, resolve_device, seed_everything, write_json


def train_peft(config: Union[str, Path, ExperimentConfig]) -> dict[str, Any]:
    """Train a V0 adaptation method from a config object or YAML path."""

    if not isinstance(config, ExperimentConfig):
        config = load_config(config)
    seed_everything(config.few_shot.seed)
    run_dir = ensure_dir(config.output.run_dir)

    if config.peft.method == "linear_probe":
        metrics = _train_linear_probe(config)
    elif config.peft.method in {"fixed_lora", "reg_peft_lora"}:
        metrics = _train_lora(config)
    else:
        raise ValueError(f"Unsupported PEFT method: {config.peft.method}")

    write_json(run_dir / "train_metrics.json", metrics)
    write_json(run_dir / "config.json", dump_config(config))
    return metrics


def _train_linear_probe(config: ExperimentConfig) -> dict[str, Any]:
    run_dir = ensure_dir(config.output.run_dir)
    dataset = ImageCsvDataset(
        config.data.root,
        config.data.labels_csv,
        image_col=config.data.image_col,
        label_col=config.data.label_col,
    )
    split = make_few_shot_split(
        dataset.labels,
        k_per_class=config.few_shot.k_per_class,
        val_fraction=config.few_shot.val_fraction,
        test_fraction=config.few_shot.test_fraction,
        seed=config.few_shot.seed,
    )
    backbone = create_model(config.model.name)
    features = extract_layer_features(
        backbone,
        dataset,
        device=resolve_device(config.train.device),
        batch_size=config.train.batch_size,
        layers=None if config.audit.layers == "all" else list(config.audit.layers),
        cache_path=run_dir / "features.npz" if config.audit.cache_features else None,
    )
    X = torch.tensor(features.embeddings, dtype=torch.float32)
    y = torch.tensor(features.labels, dtype=torch.long)
    return _fit_linear_head(
        X,
        y,
        split.train,
        split.val,
        split.test,
        num_classes=len(dataset.classes),
        config=config,
        checkpoint_path=run_dir / "linear_probe.pt",
    )


def _fit_linear_head(
    X: torch.Tensor,
    y: torch.Tensor,
    train_indices: list[int],
    val_indices: list[int],
    test_indices: list[int],
    num_classes: int,
    config: ExperimentConfig,
    checkpoint_path: Path,
) -> dict[str, Any]:
    device = resolve_device(config.train.device)
    model = nn.Linear(X.shape[1], num_classes).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.train.lr, weight_decay=config.train.weight_decay
    )
    loss_fn = nn.CrossEntropyLoss()
    batch_size = config.train.batch_size
    start = time.time()

    train_tensor = torch.utils.data.TensorDataset(X[train_indices], y[train_indices])
    loader = DataLoader(train_tensor, batch_size=batch_size, shuffle=True)
    best_state = None
    best_val = -1.0
    for _ in range(config.train.epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
        val_acc = _eval_linear_head(model, X, y, val_indices, device)["accuracy"]
        if val_acc >= best_val:
            best_val = val_acc
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save({"state_dict": model.state_dict(), "num_classes": num_classes}, checkpoint_path)
    val = _eval_linear_head(model, X, y, val_indices, device)
    test = _eval_linear_head(model, X, y, test_indices, device) if test_indices else {}
    return {
        "method": "linear_probe",
        "trainable_parameters": sum(p.numel() for p in model.parameters()),
        "epochs": config.train.epochs,
        "training_time_seconds": time.time() - start,
        "val": val,
        "test": test,
    }


def _eval_linear_head(
    model: nn.Module,
    X: torch.Tensor,
    y: torch.Tensor,
    indices: list[int],
    device: torch.device,
) -> dict[str, float]:
    if not indices:
        return {"accuracy": float("nan"), "macro_f1": float("nan")}
    model.eval()
    with torch.no_grad():
        logits = model(X[indices].to(device)).detach().cpu()
    preds = logits.argmax(dim=1).numpy()
    labels = y[indices].numpy()
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
    }


def _train_lora(config: ExperimentConfig) -> dict[str, Any]:
    run_dir = ensure_dir(config.output.run_dir)
    audit_result = run_audit(
        config.model.name,
        data=config.data,
        few_shot=config.few_shot,
        audit=config.audit,
        peft=config.peft,
        output=config.output,
        train_device=config.train.device,
        batch_size=config.train.batch_size,
    )
    if config.peft.method == "fixed_lora":
        plan = fixed_lora_plan(
            total_layers=len(audit_result.features.layers),
            rank=config.peft.default_rank,
            target_modules=config.peft.target_modules,
        )
    else:
        plan = audit_result.report["recommendation"]
    write_json(run_dir / "peft_plan.json", plan)

    dataset = ImageCsvDataset(
        config.data.root,
        config.data.labels_csv,
        image_col=config.data.image_col,
        label_col=config.data.label_col,
    )
    split = make_few_shot_split(
        dataset.labels,
        k_per_class=config.few_shot.k_per_class,
        val_fraction=config.few_shot.val_fraction,
        test_fraction=config.few_shot.test_fraction,
        seed=config.few_shot.seed,
    )
    try:
        return _fit_hf_lora_classifier(config, dataset, split, plan)
    except Exception as exc:
        fallback = _train_linear_probe(config)
        fallback.update(
            {
                "method": config.peft.method,
                "peft_plan": plan,
                "lora_status": "failed_fell_back_to_linear_probe",
                "lora_error": str(exc),
            }
        )
        return fallback


def _fit_hf_lora_classifier(config: ExperimentConfig, dataset, split, plan) -> dict[str, Any]:
    from peft import get_peft_model

    backbone = create_model(config.model.name)
    backbone._load()
    device = resolve_device(config.train.device)
    processor = backbone.processor
    base_model = backbone.model.vision_model if backbone.family == "clip" else backbone.model
    lora_config = make_lora_config(plan)
    peft_model = get_peft_model(base_model, lora_config)
    _freeze_unselected_lora_layers(peft_model, [int(layer) for layer in plan["target_layers"]])
    peft_model.to(device)
    peft_model.train()

    hidden_size = int(getattr(base_model.config, "hidden_size", 0) or base_model.config.hidden_sizes[-1])
    head = nn.Linear(hidden_size, len(dataset.classes)).to(device)
    params = [p for p in peft_model.parameters() if p.requires_grad] + list(head.parameters())
    optimizer = torch.optim.AdamW(params, lr=config.train.lr, weight_decay=config.train.weight_decay)
    loss_fn = nn.CrossEntropyLoss()

    train_loader = DataLoader(
        Subset(dataset, split.train),
        batch_size=config.train.batch_size,
        shuffle=True,
        collate_fn=_pil_collate,
    )
    start = time.time()
    for _ in range(config.train.epochs):
        peft_model.train()
        head.train()
        for batch in train_loader:
            inputs = processor(images=batch["images"], return_tensors="pt")
            inputs = {key: value.to(device) for key, value in inputs.items()}
            labels = batch["labels"].to(device)
            optimizer.zero_grad(set_to_none=True)
            outputs = peft_model(**inputs, output_hidden_states=False)
            pooled = getattr(outputs, "pooler_output", None)
            if pooled is None:
                pooled = outputs.last_hidden_state[:, 0]
            loss = loss_fn(head(pooled), labels)
            loss.backward()
            optimizer.step()

    val = _eval_hf_lora(peft_model, head, processor, dataset, split.val, config, device)
    test = _eval_hf_lora(peft_model, head, processor, dataset, split.test, config, device)
    peft_model.save_pretrained(config.output.run_dir / "adapter")
    torch.save({"state_dict": head.state_dict(), "classes": dataset.classes}, config.output.run_dir / "head.pt")
    return {
        "method": config.peft.method,
        "peft_plan": plan,
        "trainable_parameters": sum(p.numel() for p in params),
        "epochs": config.train.epochs,
        "training_time_seconds": time.time() - start,
        "val": val,
        "test": test,
        "lora_status": "trained",
    }


def _eval_hf_lora(peft_model, head, processor, dataset, indices, config, device) -> dict[str, float]:
    if not indices:
        return {}
    loader = DataLoader(
        Subset(dataset, indices),
        batch_size=config.train.batch_size,
        shuffle=False,
        collate_fn=_pil_collate,
    )
    preds, labels = [], []
    peft_model.eval()
    head.eval()
    with torch.no_grad():
        for batch in loader:
            inputs = processor(images=batch["images"], return_tensors="pt")
            inputs = {key: value.to(device) for key, value in inputs.items()}
            outputs = peft_model(**inputs)
            pooled = getattr(outputs, "pooler_output", None)
            if pooled is None:
                pooled = outputs.last_hidden_state[:, 0]
            logits = head(pooled)
            preds.extend(logits.argmax(dim=1).detach().cpu().tolist())
            labels.extend(batch["labels"].tolist())
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
    }


def _pil_collate(batch):
    return {
        "images": [item["image"] for item in batch],
        "labels": torch.tensor([item["label"] for item in batch], dtype=torch.long),
    }


def _freeze_unselected_lora_layers(model: nn.Module, selected_layers: list[int]) -> None:
    if not selected_layers:
        return
    layer_tokens = []
    for layer in selected_layers:
        layer_tokens.extend(
            [
                f".layer.{layer}.",
                f".layers.{layer}.",
                f".blocks.{layer}.",
                f".encoder.layer.{layer}.",
                f".encoder.layers.{layer}.",
            ]
        )
    for name, param in model.named_parameters():
        if "lora_" in name and not any(token in name for token in layer_tokens):
            param.requires_grad = False
