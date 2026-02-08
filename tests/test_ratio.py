"""Tests for the per-step pruning ratio computation."""

import math

import pytest

from src.pruning.ratio import compute_per_step_ratio


def test_basic_ratio():
    """50% pruning over 16 steps should give a small per-step ratio."""
    ratio = compute_per_step_ratio(0.5, 16)
    # After 16 steps: (1 - ratio)^16 should ≈ 0.5
    remaining = math.pow(1 - ratio, 16)
    assert abs(remaining - 0.5) < 1e-10


def test_single_step():
    """With 1 step, per-step ratio should equal the target rate."""
    ratio = compute_per_step_ratio(0.3, 1)
    assert abs(ratio - 0.3) < 1e-10


def test_high_prune_rate():
    """90% pruning over 10 steps."""
    ratio = compute_per_step_ratio(0.9, 10)
    remaining = math.pow(1 - ratio, 10)
    assert abs(remaining - 0.1) < 1e-10


def test_invalid_rate_zero():
    with pytest.raises(ValueError, match="target_prune_rate"):
        compute_per_step_ratio(0.0, 10)


def test_invalid_rate_one():
    with pytest.raises(ValueError, match="target_prune_rate"):
        compute_per_step_ratio(1.0, 10)


def test_invalid_steps():
    with pytest.raises(ValueError, match="iterative_steps"):
        compute_per_step_ratio(0.5, 0)
