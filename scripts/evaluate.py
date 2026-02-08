#!/usr/bin/env python3
"""Evaluate a pruned YOLO model on a dataset.

Usage:
    python scripts/evaluate.py --model runs/step_15_finetune/best.pt --data coco128.yaml
    python scripts/evaluate.py --help
"""

import argparse
import logging

import torch
import torch_pruning as tp
from ultralytics import YOLO

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Path to YOLO model checkpoint (.pt)",
    )
    parser.add_argument(
        "--data",
        default="coco128.yaml",
        help="Dataset config YAML (default: coco128.yaml)",
    )
    parser.add_argument(
        "--imgsz",
        default=640,
        type=int,
        help="Input image size (default: 640)",
    )
    parser.add_argument(
        "--batch",
        default=1,
        type=int,
        help="Batch size for validation (default: 1)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    logger.info("Loading model: %s", args.model)
    model = YOLO(args.model)

    # Count MACs and parameters
    example_inputs = torch.randn(1, 3, args.imgsz, args.imgsz).to(model.device)
    macs, nparams = tp.utils.count_ops_and_params(model.model, example_inputs)
    logger.info("Model stats: MACs=%.4f G, Params=%.4f M", macs / 1e9, nparams / 1e6)

    # Run validation
    logger.info("Running validation on %s", args.data)
    metrics = model.val(data=args.data, imgsz=args.imgsz, batch=args.batch)

    logger.info("Results:")
    logger.info("  mAP@0.5     = %.5f", metrics.box.map50)
    logger.info("  mAP@0.5:0.95 = %.5f", metrics.box.map)
    logger.info("  MACs         = %.4f G", macs / 1e9)
    logger.info("  Parameters   = %.4f M", nparams / 1e6)


if __name__ == "__main__":
    main()
