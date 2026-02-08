"""YOLO model loading with architecture preparation for pruning."""

import logging

import torch
from ultralytics import YOLO
from ultralytics.yolo.utils.torch_utils import initialize_weights

from .c2f_v2 import replace_c2f_with_c2f_v2

logger = logging.getLogger(__name__)


def load_yolo_model(model_path: str) -> YOLO:
    """Load a YOLO model and prepare it for iterative pruning.

    Performs three key steps:
    1. Loads the pretrained YOLO checkpoint.
    2. Replaces all C2f modules with pruning-compatible C2f_v2 variants.
    3. Re-initializes batch normalization and enables gradients.

    Args:
        model_path: Path to a YOLO model file (e.g., ``"yolov8m.pt"``).

    Returns:
        A YOLO model instance ready for pruning, with C2f_v2 modules and
        all parameters set to ``requires_grad=True``.
    """
    logger.info("Loading YOLO model from %s", model_path)
    model = YOLO(model_path)

    model.model.train()
    replace_c2f_with_c2f_v2(model.model)
    initialize_weights(model.model)

    for _, param in model.model.named_parameters():
        param.requires_grad = True

    logger.info("Model loaded and prepared for pruning (C2f -> C2f_v2)")
    return model
