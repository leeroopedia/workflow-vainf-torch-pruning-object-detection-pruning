"""Baseline measurement and model validation utilities."""

import logging
from copy import deepcopy
from typing import Dict, Tuple

import torch
import torch_pruning as tp
from ultralytics import YOLO

logger = logging.getLogger(__name__)


def establish_baseline(
    model: YOLO,
    pruning_cfg: Dict,
    image_size: int,
) -> Tuple[float, float, int]:
    """Measure baseline metrics before any pruning.

    Runs validation on the full model and counts MACs/parameters to serve
    as reference points for compression tracking.

    Args:
        model: The prepared YOLO model (with C2f_v2 replacements).
        pruning_cfg: Ultralytics validation config dict.
        image_size: Input image size (e.g., 640).

    Returns:
        A tuple of ``(init_map, base_macs, base_nparams)`` where:
        - ``init_map`` is the baseline mAP on the validation set.
        - ``base_macs`` is the baseline FLOPs count.
        - ``base_nparams`` is the baseline parameter count.
    """
    example_inputs = torch.randn(1, 3, image_size, image_size).to(model.device)
    base_macs, base_nparams = tp.utils.count_ops_and_params(
        model.model, example_inputs
    )

    cfg = pruning_cfg.copy()
    cfg["name"] = "baseline_val"
    cfg["batch"] = 1
    validation_model = deepcopy(model)
    metric = validation_model.val(**cfg)
    init_map = metric.box.map

    logger.info(
        "Baseline: MACs=%.5f G, Params=%.5f M, mAP=%.5f",
        base_macs / 1e9,
        base_nparams / 1e6,
        init_map,
    )
    return init_map, base_macs, base_nparams


def validate_model(
    model: YOLO,
    pruning_cfg: Dict,
    step_name: str,
) -> float:
    """Run validation and return mAP.

    Args:
        model: A YOLO model (or deep copy) to validate.
        pruning_cfg: Ultralytics validation config dict.
        step_name: A label for this validation run (used in output naming).

    Returns:
        The box mAP score.
    """
    cfg = pruning_cfg.copy()
    cfg["name"] = step_name
    cfg["batch"] = 1
    metric = model.val(**cfg)
    current_map = metric.box.map
    logger.info("Validation [%s]: mAP=%.5f", step_name, current_map)
    return current_map
