"""Pruner construction and single-step execution for YOLO models."""

import logging
from typing import List, Tuple

import torch
import torch.nn as nn
import torch_pruning as tp
from ultralytics.nn.modules import Detect

logger = logging.getLogger(__name__)


def create_pruner(
    model: nn.Module,
    example_inputs: torch.Tensor,
    pruning_ratio: float,
    ignored_layers: List[nn.Module] | None = None,
) -> tp.pruner.GroupNormPruner:
    """Create a GroupNormPruner configured for a single pruning step.

    The pruner uses L2-norm (GroupMagnitudeImportance) to rank channels and
    removes the least important ones according to ``pruning_ratio``.

    Args:
        model: The YOLO inner model (``yolo.model``).
        example_inputs: Dummy input tensor for dependency graph tracing.
        pruning_ratio: Fraction of channels to remove in this step.
        ignored_layers: Modules to skip during pruning (e.g., Detect heads).

    Returns:
        A configured GroupNormPruner ready to call ``.step()``.
    """
    if ignored_layers is None:
        ignored_layers = []
        for m in model.modules():
            if isinstance(m, Detect):
                ignored_layers.append(m)

    pruner = tp.pruner.GroupNormPruner(
        model,
        example_inputs,
        importance=tp.importance.GroupMagnitudeImportance(),
        iterative_steps=1,
        pruning_ratio=pruning_ratio,
        ignored_layers=ignored_layers,
    )
    return pruner


def execute_pruning_step(
    pruner: tp.pruner.GroupNormPruner,
    model: nn.Module,
    example_inputs: torch.Tensor,
) -> Tuple[float, int]:
    """Execute a single pruning step and return post-pruning stats.

    Logs the before/after architecture diff via ``tp.utils.print_tool`` and
    computes the new MACs and parameter count.

    Args:
        pruner: A configured pruner instance.
        model: The YOLO inner model.
        example_inputs: Dummy input for FLOPs counting.

    Returns:
        A tuple of ``(macs, num_params)`` after pruning.
    """
    tp.utils.print_tool.before_pruning(model)
    pruner.step()
    tp.utils.print_tool.after_pruning(model, do_print=True)

    pruned_macs, pruned_nparams = tp.utils.count_ops_and_params(
        model, example_inputs
    )
    logger.info(
        "Post-pruning: MACs=%.4f G, Params=%.4f M",
        pruned_macs / 1e9,
        pruned_nparams / 1e6,
    )
    return pruned_macs, pruned_nparams
