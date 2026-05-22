# AdaptScope-CV

AdaptScope-CV is a research-style Python package for representation-guided
parameter-efficient adaptation of vision foundation models under domain shift.

V0 focuses on a narrow, useful workflow:

1. Audit a low-label image classification dataset.
2. Score layer-wise representation quality.
3. Recommend where LoRA should be applied and how much rank each layer needs.
4. Train linear probe, fixed LoRA, or ReG-PEFT LoRA baselines.
5. Export compact reports for comparison and reproducibility.

The package is designed to be friendly to Apple M-series machines. Feature
extraction is cached, defaults are small, and the device resolver prefers MPS
when available.

## Install

```bash
pip install -e ".[dev]"
```

## Quickstart

Create a CSV with image paths and labels:

```csv
image,label
cats/0001.jpg,cat
dogs/0001.jpg,dog
```

Run an audit:

```bash
adaptscope audit \
  --model dinov2_vitb14 \
  --data ./data \
  --labels labels.csv \
  --task classification \
  --run-dir runs/dinov2_audit
```

Train from a config:

```bash
adaptscope train --config configs/reg_peft_dinov2.yaml
```

Render an existing run report:

```bash
adaptscope report --run runs/dinov2_audit
```

## V0 Model Names

- `clip_vit_b16`
- `dinov2_vit_b14`
- `vit_b16`

These wrappers use Hugging Face models lazily. Importing AdaptScope-CV does not
download model weights.

## ReG-PEFT V0

ReG-PEFT computes layer-wise diagnostic scores from frozen representations, then
allocates LoRA ranks to the layers whose representations appear least suited to
the target domain. V0 supports LoRA on attention query/value projections for
classification backbones.

## Outputs

An audit run writes:

- `report.json`
- `report.md`
- `layer_scores.csv`
- `layer_heatmap.png`
- `features.npz`

Training runs write metrics and checkpoints under the configured run directory.
