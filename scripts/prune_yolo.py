#!/usr/bin/env python3
"""Iterative pruning and fine-tuning pipeline for YOLO object detection models.

This script progressively compresses a YOLO model through repeated cycles of
structural pruning and short fine-tuning. Each iteration removes a fraction of
the least important channels (measured by L2 group norm), then recovers accuracy
with a brief training period.

Usage:
    python scripts/prune_yolo.py --model yolov8m.pt --cfg config/default.yaml
    python scripts/prune_yolo.py --model yolov8s.pt --target-prune-rate 0.3 --iterative-steps 10
    python scripts/prune_yolo.py --help
"""

import argparse
import logging
import sys
from copy import deepcopy
from pathlib import Path

import torch
from ultralytics import YOLO
from ultralytics.yolo.utils.checks import check_yaml
from ultralytics.yolo.utils import yaml_load

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models import load_yolo_model
from src.pruning import compute_per_step_ratio, create_pruner, execute_pruning_step
from src.training.finetune import train_v2
from src.utils.metrics import establish_baseline, validate_model
from src.visualization import save_pruning_performance_graph

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model",
        default="yolov8m.pt",
        help="Path to pretrained YOLO model file (default: yolov8m.pt)",
    )
    parser.add_argument(
        "--cfg",
        default="default.yaml",
        help=(
            "Pruning/training config file in Ultralytics format "
            "(default: default.yaml)"
        ),
    )
    parser.add_argument(
        "--iterative-steps",
        default=16,
        type=int,
        help="Number of prune-finetune iterations (default: 16)",
    )
    parser.add_argument(
        "--target-prune-rate",
        default=0.5,
        type=float,
        help="Overall target channel pruning rate, in (0, 1) (default: 0.5)",
    )
    parser.add_argument(
        "--max-map-drop",
        default=0.2,
        type=float,
        help="Maximum mAP drop before early stopping (default: 0.2)",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Directory for output artifacts (default: outputs)",
    )
    return parser.parse_args()


def main() -> None:
    """Run the iterative prune-finetune pipeline."""
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Step 1: Load and prepare model ────────────────────────────────
    logger.info("Step 1: Loading YOLO model and preparing architecture")
    model = load_yolo_model(args.model)
    model.__setattr__("train_v2", train_v2.__get__(model))

    pruning_cfg = yaml_load(check_yaml(args.cfg))
    batch_size = pruning_cfg["batch"]

    # Override for sample usage (short fine-tuning per iteration)
    pruning_cfg["data"] = pruning_cfg.get("data", "coco128.yaml")
    pruning_cfg["epochs"] = pruning_cfg.get("epochs", 10)

    image_size = pruning_cfg["imgsz"]

    # ── Step 2: Establish baseline ────────────────────────────────────
    logger.info("Step 2: Establishing baseline metrics")
    init_map, base_macs, base_nparams = establish_baseline(
        model, pruning_cfg, image_size
    )

    macs_list = [base_macs]
    nparams_list = [100.0]
    map_list = [init_map]
    pruned_map_list = [init_map]

    # ── Step 3: Compute per-iteration ratio ───────────────────────────
    pruning_ratio = compute_per_step_ratio(
        args.target_prune_rate, args.iterative_steps
    )
    logger.info(
        "Step 3: Per-step pruning ratio = %.6f "
        "(target=%.2f over %d steps)",
        pruning_ratio,
        args.target_prune_rate,
        args.iterative_steps,
    )

    # ── Step 4: Iterative prune-finetune loop ─────────────────────────
    logger.info("Step 4: Starting iterative prune-finetune loop")
    example_inputs = torch.randn(1, 3, image_size, image_size).to(model.device)

    for i in range(args.iterative_steps):
        logger.info("━━━ Iteration %d / %d ━━━", i + 1, args.iterative_steps)

        # Enable gradients
        model.model.train()
        for _, param in model.model.named_parameters():
            param.requires_grad = True

        # Create pruner and prune
        example_inputs = example_inputs.to(model.device)
        pruner = create_pruner(
            model.model, example_inputs, pruning_ratio
        )
        pruned_macs, pruned_nparams = execute_pruning_step(
            pruner, model.model, example_inputs.to(model.device)
        )

        speed_up = float(macs_list[0]) / pruned_macs
        logger.info(
            "After pruning iter %d: MACs=%.4f G, Params=%.4f M, speedup=%.2fx",
            i + 1,
            pruned_macs / 1e9,
            pruned_nparams / 1e6,
            speed_up,
        )

        # Pre fine-tuning validation
        validation_model = deepcopy(model)
        pruned_map = validate_model(
            validation_model, pruning_cfg, f"step_{i}_pre_val"
        )

        # Fine-tune
        for _, param in model.model.named_parameters():
            param.requires_grad = True
        pruning_cfg["name"] = f"step_{i}_finetune"
        pruning_cfg["batch"] = batch_size
        model.train_v2(pruning=True, **pruning_cfg)

        # Post fine-tuning validation
        validation_model = YOLO(model.trainer.best)
        current_map = validate_model(
            validation_model, pruning_cfg, f"step_{i}_post_val"
        )
        logger.info("After fine-tuning: mAP=%.5f", current_map)

        # Track metrics
        macs_list.append(pruned_macs)
        nparams_list.append(pruned_nparams / base_nparams * 100)
        pruned_map_list.append(pruned_map)
        map_list.append(current_map)

        del pruner

        # Save performance graph after each iteration
        graph_path = str(output_dir / "pruning_perf_change.png")
        save_pruning_performance_graph(
            nparams_list, map_list, macs_list, pruned_map_list,
            output_path=graph_path,
        )

        # Early stopping check
        if init_map - current_map > args.max_map_drop:
            logger.warning(
                "mAP dropped by %.4f (> max_map_drop=%.4f). Early stopping.",
                init_map - current_map,
                args.max_map_drop,
            )
            break

    # ── Step 5: Export ────────────────────────────────────────────────
    logger.info("Step 5: Exporting pruned model to ONNX")
    model.export(format="onnx")
    logger.info("Pipeline complete. Results saved to %s", output_dir)


if __name__ == "__main__":
    main()
