"""Per-iteration pruning ratio computation.

The key insight: if we want to remove a target fraction of channels overall
across N iterative steps, each step should prune the same *proportional*
amount from whatever remains. The geometric formula ensures that after N
applications of ``(1 - ratio_per_step)``, the cumulative effect equals
``(1 - target_rate)``.
"""

import math


def compute_per_step_ratio(target_prune_rate: float, iterative_steps: int) -> float:
    """Compute the pruning ratio to apply at each iterative step.

    Uses the formula::

        ratio_per_step = 1 - (1 - target_prune_rate) ^ (1 / iterative_steps)

    This ensures that after ``iterative_steps`` rounds of pruning, the total
    proportion of channels removed equals ``target_prune_rate``.

    Args:
        target_prune_rate: Overall target fraction of channels to remove (0, 1).
        iterative_steps: Number of prune-finetune iterations.

    Returns:
        The per-step pruning ratio.

    Raises:
        ValueError: If ``target_prune_rate`` is not in (0, 1) or
            ``iterative_steps`` is less than 1.

    Example:
        >>> compute_per_step_ratio(0.5, 16)
        0.04236...
    """
    if not (0.0 < target_prune_rate < 1.0):
        raise ValueError(
            f"target_prune_rate must be in (0, 1), got {target_prune_rate}"
        )
    if iterative_steps < 1:
        raise ValueError(
            f"iterative_steps must be >= 1, got {iterative_steps}"
        )
    return 1 - math.pow((1 - target_prune_rate), 1 / iterative_steps)
