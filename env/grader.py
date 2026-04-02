"""
env/grader.py
=============
Converts raw execution results into a structured PGOReward.

Reward decomposition (total ≤ 1.0):
  ┌──────────────────────┬──────────┬──────────────────────────────────────────┐
  │ Component            │ Max      │ Criteria                                 │
  ├──────────────────────┼──────────┼──────────────────────────────────────────┤
  │ compilation_score    │ 0.15     │ Code compiles without errors             │
  │ correctness_score    │ 0.30     │ All functional tests pass                │
  │ performance_score    │ 0.40     │ Speedup, capped at target_speedup        │
  │ diagnostic_score     │ 0.10     │ Correct bottleneck type identified       │
  │ prediction_score     │ 0.05     │ Predicted speedup within ±30% of actual  │
  └──────────────────────┴──────────┴──────────────────────────────────────────┘

Why correctness before performance?
  A broken-but-fast implementation scores ≤ 0.25 (compile + partial predict).
  A correct-but-unoptimised implementation scores ≤ 0.55 (compile + correct + diag).
  This mirrors production reality: a wrong answer is worthless regardless of speed.

Why log-scale for performance?
  Speedup is a multiplicative metric. Going from 1×→2× takes the same effort
  as going from 2×→4×. Log-normalising makes the reward linear in effort.
  We use: perf_score = min(1.0, log(speedup) / log(target_speedup))
  This gives 0.5 for half the log-distance to target, which feels natural.
"""

from __future__ import annotations

import math
from typing import List, Optional

from .models import BottleneckType, PGOReward


# ---------------------------------------------------------------------------
# Main grader entry-point
# ---------------------------------------------------------------------------

def compute_reward(
    *,
    # Analysis results
    identified_bottleneck: Optional[BottleneckType],
    ground_truth_bottleneck: BottleneckType,
    # Compilation
    compiled: bool,
    compile_error: Optional[str],
    # Functional tests
    tests_passed: bool,
    test_failures: List[str],
    # Performance
    baseline_time_ms: float,
    optimized_time_ms: Optional[float],
    target_speedup: float,
    # Prediction accuracy
    predicted_speedup: Optional[float],
) -> PGOReward:
    """
    Compute the full PGOReward from raw execution outcomes.

    All parameters are keyword-only to prevent ordering bugs.
    """

    # ---- 1. Compilation score (0–0.15) -----------------------------------
    compilation_score = 0.15 if compiled else 0.0

    # ---- 2. Correctness score (0–0.30) -----------------------------------
    # Partial credit: each test seed is worth 0.10
    if compiled and tests_passed:
        correctness_score = 0.30
        test_failures = []
    elif compiled:
        # Count how many seeds failed
        n_seeds = 3  # must match executor.VERIFY_SEEDS
        n_failed = len(test_failures)
        n_passed = max(0, n_seeds - n_failed)
        correctness_score = (n_passed / n_seeds) * 0.30
    else:
        correctness_score = 0.0

    # ---- 3. Performance score (0–0.40) -----------------------------------
    speedup_achieved: Optional[float] = None
    performance_score = 0.0

    if compiled and tests_passed and optimized_time_ms and optimized_time_ms > 0:
        speedup_achieved = baseline_time_ms / optimized_time_ms

        if speedup_achieved < 1.0:
            # Code got slower — zero performance score (correctness still counts)
            performance_score = 0.0
        elif target_speedup <= 1.0:
            # Degenerate target; give full score
            performance_score = 0.40
        else:
            # Log-normalised score: linear in "effort" (log-space)
            log_achieved = math.log(speedup_achieved)
            log_target   = math.log(target_speedup)
            perf_ratio   = min(1.0, log_achieved / log_target)
            performance_score = round(perf_ratio * 0.40, 4)

    # ---- 4. Diagnostic score (0–0.10) ------------------------------------
    # Only awarded if the agent correctly identified the primary bottleneck
    if identified_bottleneck is not None:
        diagnostic_score = 0.10 if identified_bottleneck == ground_truth_bottleneck else 0.0
    else:
        diagnostic_score = 0.0

    # ---- 5. Prediction accuracy score (0–0.05) ---------------------------
    prediction_score = 0.0
    if (
        predicted_speedup is not None
        and speedup_achieved is not None
        and speedup_achieved > 0
        and predicted_speedup > 0
    ):
        # Relative error in log-space (symmetric, handles both over/under estimation)
        log_err = abs(math.log(predicted_speedup) - math.log(speedup_achieved))
        if log_err < math.log(1.30):   # within ±30%
            prediction_score = 0.05
        elif log_err < math.log(2.0):  # within 2×
            prediction_score = 0.025

    # ---- Total -----------------------------------------------------------
    total = round(
        compilation_score + correctness_score + performance_score
        + diagnostic_score + prediction_score,
        4,
    )
    total = min(1.0, total)

    return PGOReward(
        total=total,
        compilation_score=compilation_score,
        correctness_score=correctness_score,
        performance_score=performance_score,
        diagnostic_score=diagnostic_score,
        prediction_score=prediction_score,
        speedup_achieved=speedup_achieved,
        target_speedup=target_speedup,
        compile_error=compile_error,
        test_failures=test_failures or None,
        details={
            "baseline_time_ms":   baseline_time_ms,
            "optimized_time_ms":  optimized_time_ms,
            "predicted_speedup":  predicted_speedup,
        },
    )


# ---------------------------------------------------------------------------
# Intermediate reward for the analysis step
# ---------------------------------------------------------------------------

def compute_analysis_reward(
    identified_bottleneck: BottleneckType,
    ground_truth_bottleneck: BottleneckType,
) -> float:
    """
    Partial reward (0 or 0.10) given immediately after the analysis step.

    This provides the 'signal over the full trajectory' required by the spec.
    Even if the agent's code is terrible, it gets credit for a correct diagnosis.
    """
    return 0.10 if identified_bottleneck == ground_truth_bottleneck else 0.0


# ---------------------------------------------------------------------------
# Refinement bonus
# ---------------------------------------------------------------------------

def compute_refinement_bonus(
    step1_speedup: float,
    step2_speedup: float,
    target_speedup: float,
) -> float:
    """
    Bonus reward (0–0.05) for improving performance in the refinement step.

    The bonus is proportional to the improvement as a fraction of the
    remaining gap to the target.
    """
    if step1_speedup >= target_speedup:
        return 0.0  # Already solved

    remaining_gap = math.log(target_speedup) - math.log(max(step1_speedup, 1.0))
    improvement   = math.log(max(step2_speedup, 1.0)) - math.log(max(step1_speedup, 1.0))
    improvement   = max(0.0, improvement)

    if remaining_gap <= 0:
        return 0.0

    fraction = min(1.0, improvement / remaining_gap)
    return round(fraction * 0.05, 4)
