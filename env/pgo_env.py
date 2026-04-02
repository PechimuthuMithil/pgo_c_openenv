"""
env/pgo_env.py  — Main PGO environment class
"""
from __future__ import annotations

import math
import shutil
from typing import Any, Dict, Optional, Tuple

from .executor import CExecutor
from .grader import compute_analysis_reward, compute_refinement_bonus, compute_reward
from .models import (
    AnalysisAction, EpisodeState, HardwareCounters, HotFunction,
    LatencyDistribution, OptimizationAction, PGOAction,
    PGOObservation, PGOReward, ProfileReport, RefinementAction,
)
from .profiler import (
    ProfileReport as ProfReport,   # profiler's dataclass
    build_profile, get_system_info,
)
from .tasks import Task, get_task, load_source


def _convert_profile(p: ProfReport) -> ProfileReport:
    """Convert profiler dataclass → Pydantic model."""
    lat = p.latency
    ctr = p.counters
    return ProfileReport(
        baseline_time_ms=lat.mean_ms,
        latency=LatencyDistribution(
            p50_ms=lat.p50_ms, p75_ms=lat.p75_ms,
            p90_ms=lat.p90_ms, p99_ms=lat.p99_ms,
            min_ms=lat.min_ms, max_ms=lat.max_ms,
            mean_ms=lat.mean_ms, std_ms=lat.std_ms,
            n_runs=lat.n_runs,
            p99_p50_ratio=round(lat.p99_ms / max(lat.p50_ms, 0.001), 3),
        ),
        counters=HardwareCounters(
            ipc=ctr.ipc,
            instructions=ctr.instructions, cycles=ctr.cycles,
            stall_cycles_pct=ctr.stall_cycles_pct,
            l1_miss_rate_pct=ctr.l1_miss_rate_pct,
            llc_miss_rate_pct=ctr.llc_miss_rate_pct,
            llc_misses=ctr.llc_misses,
            cache_references=ctr.cache_references,
            memory_bandwidth_est_mbs=ctr.memory_bandwidth_est_mbs,
            branch_miss_rate_pct=ctr.branch_miss_rate_pct,
            branch_misses=ctr.branch_misses,
            branches=ctr.branches,
            source=ctr.source,
        ),
        hot_functions=[
            HotFunction(name=h.name, time_pct=h.time_pct,
                        call_count=h.call_count, self_time_ms=h.self_time_ms)
            for h in p.hot_functions
        ],
        flamegraph_ascii=p.flamegraph_ascii,
        profiling_method=p.profiling_method,
        profiling_notes=p.profiling_notes or "",
    )


class PGOEnv:
    """
    Profile-Guided Optimization environment — OpenEnv compliant.

    Episode lifecycle (3 steps, each returning reward signal):
      reset()                → observation (source + profile)
      step(AnalysisAction)   → reward 0–0.10 (diagnosis quality)
      step(OptimizationAction) → reward 0–0.90 (compile+correct+speedup)
      step(RefinementAction) → reward bonus 0–0.05 (improvement over step 2)
    """
    MAX_STEPS = 3

    def __init__(self, work_dir: Optional[str] = None):
        self._work_dir = work_dir
        self._task:          Optional[Task]        = None
        self._source_code:   Optional[str]         = None
        self._profile_dc:    Optional[ProfReport]  = None  # raw dataclass
        self._profile_model: Optional[ProfileReport] = None  # pydantic
        self._executor:      Optional[CExecutor]   = None
        self._system_info:   Dict[str, str]        = {}
        self._step:          int   = 0
        self._done:          bool  = True
        self._cumulative_reward: float = 0.0
        self._best_speedup:  float = 1.0
        self._analysis:      Optional[AnalysisAction] = None
        self._step1_speedup: Optional[float] = None
        self._analysis_feedback: Optional[str] = None
        self._last_exec_result:  Optional[Dict[str, Any]] = None

    # ------------------------------------------------------------------
    # OpenEnv interface
    # ------------------------------------------------------------------

    def reset(self, task_id: str = "cache_thrash") -> PGOObservation:
        if self._executor:
            self._executor.cleanup()

        self._task        = get_task(task_id)
        self._source_code = load_source(self._task)
        self._executor    = CExecutor(workdir=self._work_dir)
        self._system_info = get_system_info()

        self._step = 0
        self._done = False
        self._cumulative_reward = 0.0
        self._best_speedup = 1.0
        self._analysis = None
        self._step1_speedup = None
        self._analysis_feedback = None
        self._last_exec_result = None

        # Compile baseline binary
        ok, _ = self._executor.compile(self._source_code, "baseline")
        baseline_bin = str(self._executor.workdir / "baseline") if ok else None

        # Save copy for test comparisons
        if ok:
            shutil.copy2(
                self._executor.workdir / "baseline",
                self._executor.workdir / "baseline_baseline",
            )

        # Build profile (real or synthetic)
        self._profile_dc    = build_profile(task_id, binary_path=baseline_bin)
        self._profile_model = _convert_profile(self._profile_dc)

        return self._make_obs()

    def step(self, action: PGOAction) -> Tuple[PGOObservation, PGOReward, bool, Dict]:
        if self._done:
            raise RuntimeError("Episode done. Call reset() first.")
        if isinstance(action, AnalysisAction):
            return self._handle_analysis(action)
        elif isinstance(action, OptimizationAction):
            return self._handle_optimization(action)
        elif isinstance(action, RefinementAction):
            return self._handle_refinement(action)
        else:
            raise ValueError(f"Unknown action: {type(action)}")

    def state(self) -> EpisodeState:
        return EpisodeState(
            task_id=self._task.task_id if self._task else "none",
            episode_step=self._step,
            max_steps=self.MAX_STEPS,
            done=self._done,
            baseline_time_ms=self._profile_model.baseline_time_ms if self._profile_model else 0.0,
            best_speedup_so_far=self._best_speedup,
            cumulative_reward=round(self._cumulative_reward, 4),
            analysis_submitted=self._analysis is not None,
            optimization_submitted=self._step1_speedup is not None,
            last_action_type=(
                "refinement" if self._step >= 3
                else "optimization" if self._step >= 2
                else "analysis" if self._step >= 1
                else None
            ),
        )

    # ------------------------------------------------------------------
    # Step handlers
    # ------------------------------------------------------------------

    def _handle_analysis(self, action: AnalysisAction):
        self._step += 1
        self._analysis = action

        correct = action.bottleneck_type == self._task.ground_truth_bottleneck
        diag = 0.10 if correct else 0.0

        self._analysis_feedback = (
            f"✓ Correct! The primary bottleneck is {self._task.ground_truth_bottleneck.value}. "
            f"Proceed with your optimization strategy."
            if correct else
            f"✗ '{action.bottleneck_type.value}' is not the primary bottleneck. "
            f"Re-examine the latency p99/p50 ratio, IPC, and LLC miss rate in the profile."
        )

        reward = PGOReward(
            total=diag, compilation_score=0, correctness_score=0,
            performance_score=0, diagnostic_score=diag, prediction_score=0,
            details={"phase": "analysis", "correct": correct},
        )
        self._cumulative_reward += diag
        return self._make_obs(), reward, False, {"phase": "analysis", "correct": correct}

    def _handle_optimization(self, action: OptimizationAction):
        self._step += 1
        ok_compile, compile_err = self._executor.compile(action.optimized_code, "optimized")

        tests_passed, test_failures = False, ["Did not compile"]
        opt_time_ms = None

        if ok_compile:
            ref = self._executor.workdir / "baseline_baseline"
            if not ref.exists():
                src = self._executor.workdir / "baseline"
                if src.exists():
                    shutil.copy2(src, ref)
            tests_passed, test_failures = self._executor.run_test(
                "optimized", expected_output_key=self._task.output_key
            )

        if ok_compile and tests_passed:
            ok_run, _, opt_time_ms = self._executor.run_timed("optimized")
            if not ok_run:
                opt_time_ms = None

        if opt_time_ms and opt_time_ms > 0:
            speedup = self._profile_dc.latency.mean_ms / opt_time_ms
            self._best_speedup = max(self._best_speedup, speedup)
            self._step1_speedup = speedup

        reward = compute_reward(
            identified_bottleneck=self._analysis.bottleneck_type if self._analysis else None,
            ground_truth_bottleneck=self._task.ground_truth_bottleneck,
            compiled=ok_compile, compile_error=compile_err,
            tests_passed=tests_passed, test_failures=test_failures,
            baseline_time_ms=self._profile_dc.latency.mean_ms,
            optimized_time_ms=opt_time_ms,
            target_speedup=self._task.target_speedup,
            predicted_speedup=action.predicted_speedup,
        )

        # Don't double-count diagnostic score
        if self._analysis is not None:
            reward = PGOReward(
                total=max(0.0, round(reward.total - reward.diagnostic_score, 4)),
                compilation_score=reward.compilation_score,
                correctness_score=reward.correctness_score,
                performance_score=reward.performance_score,
                diagnostic_score=0.0,
                prediction_score=reward.prediction_score,
                speedup_achieved=reward.speedup_achieved,
                target_speedup=reward.target_speedup,
                compile_error=reward.compile_error,
                test_failures=reward.test_failures,
                details={**reward.details, "phase": "optimization"},
            )

        self._cumulative_reward += reward.total

        self._last_exec_result = {
            "compiled": ok_compile,
            "compile_error": compile_err,
            "tests_passed": tests_passed,
            "test_failures": test_failures,
            "optimized_time_ms": opt_time_ms,
            "speedup_achieved": reward.speedup_achieved,
            "target_speedup": self._task.target_speedup,
            "baseline_p99_ms": self._profile_dc.latency.p99_ms,
        }

        log_target   = math.log(max(self._task.target_speedup, 1.001))
        log_achieved = math.log(max(self._best_speedup, 1.001))
        perf_frac = log_achieved / log_target if log_target > 0 else 1.0
        done = perf_frac >= 0.50 or self._step >= self.MAX_STEPS - 1
        if done:
            self._done = True

        return self._make_obs(), reward, done, {
            "phase": "optimization",
            "speedup": reward.speedup_achieved,
            "pct_of_target": round(perf_frac * 100, 1),
        }

    def _handle_refinement(self, action: RefinementAction):
        self._step += 1
        ok_compile, compile_err = self._executor.compile(action.optimized_code, "refined")

        tests_passed, _ = False, []
        ref_time_ms = None

        if ok_compile:
            ref = self._executor.workdir / "baseline_baseline"
            src = self._executor.workdir / "baseline"
            if not ref.exists() and src.exists():
                shutil.copy2(src, ref)
            tests_passed, _ = self._executor.run_test(
                "refined", expected_output_key=self._task.output_key
            )

        if ok_compile and tests_passed:
            ok_run, _, ref_time_ms = self._executor.run_timed("refined")
            if not ok_run:
                ref_time_ms = None

        new_speedup = (self._profile_dc.latency.mean_ms / ref_time_ms
                       if ref_time_ms and ref_time_ms > 0 else 1.0)
        if ok_compile and tests_passed:
            self._best_speedup = max(self._best_speedup, new_speedup)

        bonus = compute_refinement_bonus(
            step1_speedup=self._step1_speedup or 1.0,
            step2_speedup=new_speedup if (ok_compile and tests_passed) else 1.0,
            target_speedup=self._task.target_speedup,
        )

        reward = PGOReward(
            total=bonus, compilation_score=0, correctness_score=0,
            performance_score=bonus, diagnostic_score=0, prediction_score=0,
            speedup_achieved=new_speedup if ok_compile and tests_passed else None,
            target_speedup=self._task.target_speedup,
            compile_error=compile_err,
            details={"phase": "refinement"},
        )
        self._cumulative_reward += bonus
        self._done = True
        return self._make_obs(), reward, True, {
            "phase": "refinement",
            "final_speedup": self._best_speedup,
            "total_reward": round(self._cumulative_reward, 4),
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _make_obs(self) -> PGOObservation:
        return PGOObservation(
            task_id=self._task.task_id,
            task_difficulty=self._task.difficulty,
            task_description=(
                self._task.description
                + f"\n\nTarget: ≥{self._task.target_speedup}× speedup over baseline."
                + f"\nHint: {self._task.hint}"
            ),
            source_code=self._source_code,
            profile_report=self._profile_model,
            episode_step=self._step,
            max_steps=self.MAX_STEPS,
            analysis_feedback=self._analysis_feedback,
            execution_result=self._last_exec_result,
            system_info=self._system_info,
        )
