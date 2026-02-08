"""Generate performance graphs tracking pruning progress across iterations."""

import logging
from pathlib import Path
from typing import List

import numpy as np
from matplotlib import pyplot as plt

logger = logging.getLogger(__name__)


def save_pruning_performance_graph(
    x: List[float],
    y1: List[float],
    y2: List[float],
    y3: List[float],
    output_path: str = "pruning_perf_change.png",
) -> None:
    """Plot mAP and MACs across pruning iterations.

    Creates a dual-axis chart showing:
    - Recovered mAP (after fine-tuning) vs. pruning ratio.
    - Pruned mAP (before fine-tuning) vs. pruning ratio.
    - MACs ratio vs. pruning ratio (secondary y-axis).

    Args:
        x: Parameter percentage at each step (100 = original).
        y1: mAP after fine-tuning at each step.
        y2: MACs at each step (absolute values).
        y3: mAP after pruning (before fine-tuning) at each step.
        output_path: Where to save the PNG chart.
    """
    try:
        plt.style.use("ggplot")
    except Exception:
        pass

    x_arr = np.array(x)
    y1_arr = np.array(y1)
    y2_arr = np.array(y2)
    y3_arr = np.array(y3)
    y2_ratio = y2_arr / y2_arr[0]

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.set_xlabel("Pruning Ratio")
    ax.set_ylabel("mAP")
    ax.plot(x_arr, y1_arr, label="recovered mAP")
    ax.scatter(x_arr, y1_arr)
    ax.plot(x_arr, y3_arr, color="tab:gray", label="pruned mAP")
    ax.scatter(x_arr, y3_arr, color="tab:gray")

    ax2 = ax.twinx()
    ax2.set_ylabel("MACs")
    ax2.plot(x_arr, y2_ratio, color="tab:orange", label="MACs")
    ax2.scatter(x_arr, y2_ratio, color="tab:orange")

    lines, labels = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax2.legend(lines + lines2, labels + labels2, loc="best")

    ax.set_xlim(105, -5)
    ax.set_ylim(0, max(y1_arr) + 0.05)
    ax2.set_ylim(0.05, 1.05)

    # Annotate extremes
    max_y1_idx = np.argmax(y1_arr)
    min_y1_idx = np.argmin(y1_arr)
    max_y2_idx = np.argmax(y2_arr)
    min_y2_idx = np.argmin(y2_arr)

    ax.text(
        x_arr[max_y1_idx],
        y1_arr[max_y1_idx] - 0.05,
        f"max mAP = {y1_arr[max_y1_idx]:.2f}",
        fontsize=10,
    )
    ax.text(
        x_arr[min_y1_idx],
        y1_arr[min_y1_idx] + 0.02,
        f"min mAP = {y1_arr[min_y1_idx]:.2f}",
        fontsize=10,
    )
    ax2.text(
        x_arr[max_y2_idx],
        y2_ratio[max_y2_idx] - 0.05,
        f"max MACs = {y2_ratio[max_y2_idx] * y2_arr[0] / 1e9:.2f}G",
        fontsize=10,
    )
    ax2.text(
        x_arr[min_y2_idx],
        y2_ratio[min_y2_idx] + 0.02,
        f"min MACs = {y2_ratio[min_y2_idx] * y2_arr[0] / 1e9:.2f}G",
        fontsize=10,
    )

    plt.title("Comparison of mAP and MACs with Pruning Ratio")
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Performance graph saved to %s", output_path)
