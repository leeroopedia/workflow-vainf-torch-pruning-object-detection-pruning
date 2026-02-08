#!/usr/bin/env python3
"""Export a pruned YOLO model to deployment formats (ONNX, TorchScript, etc.).

Usage:
    python scripts/export_model.py --model runs/best.pt --format onnx
    python scripts/export_model.py --model runs/best.pt --format torchscript
    python scripts/export_model.py --help
"""

import argparse
import logging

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
        "--format",
        default="onnx",
        choices=["onnx", "torchscript", "openvino", "engine", "coreml"],
        help="Export format (default: onnx)",
    )
    parser.add_argument(
        "--imgsz",
        default=640,
        type=int,
        help="Input image size for export (default: 640)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    logger.info("Loading model: %s", args.model)
    model = YOLO(args.model)

    logger.info("Exporting to %s format (imgsz=%d)", args.format, args.imgsz)
    export_path = model.export(format=args.format, imgsz=args.imgsz)
    logger.info("Model exported: %s", export_path)


if __name__ == "__main__":
    main()
