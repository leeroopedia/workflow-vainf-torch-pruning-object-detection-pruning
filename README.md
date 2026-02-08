# YOLO Object Detection Pruning

> Iterative structural pruning and fine-tuning pipeline for compressing YOLO detection models while preserving accuracy.

## Overview

### What is this?

This project provides an end-to-end pipeline for making YOLO object detection models smaller and faster through **structural pruning**. It iteratively removes the least important channels from the model's convolutional layers, then recovers detection quality with brief fine-tuning, repeating until the target compression is reached.

### Why use this?

Deploying object detection models on edge devices, mobile platforms, or real-time systems often requires models that are smaller and faster than the original. Manual architecture redesign is expensive and error-prone. This pipeline automates the compression process: you provide a trained YOLO model and a target pruning rate, and it produces a compressed model that balances size reduction against accuracy loss.

### When to use this?

Use this workflow when you have a trained YOLOv8 model that is too large or slow for your deployment target. It is the right choice when:

- You need to reduce inference latency for real-time applications.
- You are deploying to hardware with limited compute (edge, mobile, embedded).
- You want to explore the accuracy-efficiency tradeoff systematically.

**Example use cases:**

- Compress YOLOv8m from ~26M parameters to ~13M for edge deployment.
- Reduce MACs by 50% for a drone-mounted detection system with power constraints.
- Generate an ONNX model optimized for TensorRT inference on NVIDIA Jetson.

---

## Quick Start

### Prerequisites

- Python 3.10+
- PyTorch >= 1.12 (CUDA recommended for training)
- A pretrained YOLO model file (e.g., `yolov8m.pt` from Ultralytics)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-vainf-torch-pruning-object-detection-pruning.git
cd workflow-vainf-torch-pruning-object-detection-pruning
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run iterative pruning with default settings (50% pruning, 16 steps)
python scripts/prune_yolo.py --model yolov8m.pt --cfg config/default.yaml

# Lighter pruning with fewer iterations
python scripts/prune_yolo.py --model yolov8s.pt --target-prune-rate 0.3 --iterative-steps 10

# Evaluate a pruned model
python scripts/evaluate.py --model runs/step_15_finetune/best.pt --data coco128.yaml

# Export to ONNX
python scripts/export_model.py --model runs/best.pt --format onnx
```

---

## Project Structure

```
workflow-vainf-torch-pruning-object-detection-pruning/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Ultralytics training/pruning config
├── src/
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── c2f_v2.py             # Pruning-compatible C2f replacement
│   │   └── loader.py             # YOLO loading + architecture prep
│   ├── pruning/
│   │   ├── __init__.py
│   │   ├── ratio.py              # Per-step ratio computation
│   │   └── pruner.py             # Pruner creation and execution
│   ├── training/
│   │   ├── __init__.py
│   │   └── finetune.py           # Modified YOLO training for pruning
│   ├── utils/
│   │   ├── __init__.py
│   │   └── metrics.py            # Baseline and validation measurement
│   └── visualization/
│       ├── __init__.py
│       └── graphs.py             # mAP/MACs performance charts
├── scripts/
│   ├── prune_yolo.py             # Main pruning pipeline entry point
│   ├── evaluate.py               # Standalone evaluation
│   └── export_model.py           # Model format export
└── tests/
    ├── __init__.py
    └── test_ratio.py             # Unit tests for ratio computation
```

**Why this structure?** Object detection pruning combines model adaptation, iterative compression, training, and visualization. Separating these concerns into `models/`, `pruning/`, `training/`, `utils/`, and `visualization/` packages makes each component independently understandable and testable, while the `scripts/` directory provides clear entry points for the three main user actions: prune, evaluate, and export.

---

## Configuration

The pipeline uses Ultralytics-format YAML configuration files. The default config is at `config/default.yaml`.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--model` | Path to pretrained YOLO model (.pt) | `yolov8m.pt` |
| `--cfg` | Ultralytics config YAML | `default.yaml` |
| `--iterative-steps` | Number of prune-finetune cycles | `16` |
| `--target-prune-rate` | Overall fraction of channels to remove | `0.5` |
| `--max-map-drop` | Max allowed mAP drop (triggers early stop) | `0.2` |
| `--output-dir` | Directory for output artifacts | `outputs` |

### Config File Options

| Field | Description | Default |
|-------|-------------|---------|
| `data` | Dataset YAML (e.g., `coco128.yaml`, `coco.yaml`) | `coco128.yaml` |
| `epochs` | Fine-tuning epochs per pruning iteration | `10` |
| `batch` | Training batch size | `16` |
| `imgsz` | Input image size | `640` |
| `optimizer` | Optimizer type | `SGD` |
| `lr0` | Initial learning rate | `0.01` |

---

## Detailed Usage

### Step-by-Step Guide

The pipeline follows five stages:

1. **Load and Prepare Model** -- Loads a pretrained YOLO checkpoint and replaces C2f modules with pruning-compatible C2f_v2 variants that use separate convolutions instead of chunk operations.

2. **Establish Baseline** -- Runs validation to record the original mAP, MACs, and parameter count as reference points.

3. **Compute Per-Step Ratio** -- Calculates how much to prune each iteration using the formula `ratio = 1 - (1 - target)^(1/steps)`, ensuring the total pruning matches the target after all iterations.

4. **Iterative Prune-Finetune Loop** -- For each iteration:
   - Creates a `GroupNormPruner` using L2-norm importance scoring.
   - Removes the least important channels (structural pruning).
   - Validates mAP on the pruned (not yet fine-tuned) model.
   - Fine-tunes for the configured number of epochs.
   - Validates mAP after fine-tuning.
   - Generates a performance chart.
   - Checks early stopping condition.

5. **Export** -- Exports the final pruned model to ONNX format.

### Advanced Options

**Custom dataset:** Edit `config/default.yaml` and set `data: your_dataset.yaml` or pass it through the config.

**Adjusting aggressiveness:** Lower `--target-prune-rate` (e.g., 0.3) for less compression with better accuracy, or increase it (e.g., 0.7) for more aggressive compression.

**More fine-tuning:** Increase `epochs` in the config file for better mAP recovery per iteration (at the cost of longer runtime).

**Early stopping sensitivity:** Decrease `--max-map-drop` (e.g., 0.1) to stop sooner if accuracy degrades.

---

## How It Works

### The C2f Problem

YOLOv8's C2f module uses a `chunk` operation to split a single convolution output into two halves. This creates an implicit dependency that structural pruning tools cannot cleanly handle. The C2f_v2 module replaces the single convolution + chunk with two independent convolutions (`cv0` and `cv1`), making each branch independently prunable.

### Why Iterative Pruning?

Single-shot pruning (removing all target channels at once) causes severe accuracy loss in detection models. Iterative pruning removes a small fraction each time, then recovers accuracy with fine-tuning. The geometric ratio formula ensures equal proportional compression at each step.

### GroupNorm Pruning

The pipeline uses `GroupNormPruner` from Torch-Pruning, which scores channels by their L2-norm across coupled layer groups (identified by the DepGraph dependency analysis). This ensures that when a channel is removed from one layer, all dependent layers are adjusted consistently.

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Code Style

The project follows standard Python conventions with type hints on public function signatures and docstrings on all modules and public functions.

---

## References

- [Torch-Pruning](https://github.com/VainF/Torch-Pruning) -- The structural pruning library powering this pipeline.
- [DepGraph: Towards Any Structural Pruning](https://arxiv.org/abs/2301.12900) -- The paper describing the dependency graph approach.
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) -- The YOLO framework used for model loading, training, and export.
- [Original YOLOv8 pruning example](https://github.com/VainF/Torch-Pruning/tree/master/examples/yolov8) -- The reference implementation this workflow is based on.

---

## License

MIT License. See the [Torch-Pruning](https://github.com/VainF/Torch-Pruning) and [Ultralytics](https://github.com/ultralytics/ultralytics) repositories for their respective licenses.
