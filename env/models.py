"""
env/models.py  — All Pydantic v2 models for PGO-OpenEnv
"""
from __future__ import annotations
from enum import Enum
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class BottleneckType(str, Enum):
    CACHE_MISS        = "cache_miss"
    MEMORY_ALLOC      = "memory_alloc"
    ALGORITHMIC       = "algorithmic_complexity"
    BRANCH_MISPREDICT = "branch_misprediction"
    IO_BOUND          = "io_bound"
    FALSE_SHARING     = "false_sharing"
    UNKNOWN           = "unknown"


class TaskDifficulty(str, Enum):
    EASY   = "easy"
    MEDIUM = "medium"
    HARD   = "hard"


class LatencyDistribution(BaseModel):
    """
    Latency percentiles from N timed executions.
    DeathStarBench key insight: p99 is the SLO metric, not mean.
    """
    p50_ms:        float
    p75_ms:        float
    p90_ms:        float
    p99_ms:        float = Field(description="Tail latency — the production SLO metric")
    min_ms:        float
    max_ms:        float
    mean_ms:       float
    std_ms:        float
    n_runs:        int
    p99_p50_ratio: float = Field(description=">1.3 suggests lock contention or scheduler jitter")


class HardwareCounters(BaseModel):
    """
    Hardware performance counters.
    Source: perf stat (best) > valgrind cachegrind > synthetic estimate.

    IPC guide:
      <1.0 = stall-dominated (cache/memory)
      1-2  = moderate scalar
      2-4  = good (vectorised)
      >4   = SIMD/superscalar
    """
    ipc:                      float  = Field(description="Instructions per cycle")
    instructions:             int
    cycles:                   int
    stall_cycles_pct:         float  = Field(description="Estimated % of cycles that are stall cycles")
    l1_miss_rate_pct:         float  = Field(description="L1d cache miss rate (%)")
    llc_miss_rate_pct:        float  = Field(description="LLC miss rate — % of accesses going to DRAM")
    llc_misses:               int    = Field(description="Absolute LLC miss count")
    cache_references:         int
    memory_bandwidth_est_mbs: float  = Field(description="Estimated DRAM bandwidth (MB/s)")
    branch_miss_rate_pct:     float  = Field(description="Branch misprediction rate (%)")
    branch_misses:            int
    branches:                 int
    source:                   str    = Field(description="perf | valgrind | synthetic")


class HotFunction(BaseModel):
    name:         str
    time_pct:     float
    call_count:   int
    self_time_ms: float


class ProfileReport(BaseModel):
    """
    Complete performance profile shown to the agent.
    Includes DeathStarBench-style metrics: p99 latency, IPC, LLC miss rate,
    branch misprediction rate, memory bandwidth.
    """
    baseline_time_ms:  float          = Field(description="Mean execution time (ms)")
    latency:           LatencyDistribution
    counters:          HardwareCounters
    hot_functions:     List[HotFunction]
    flamegraph_ascii:  str
    profiling_method:  str
    profiling_notes:   Optional[str]  = None


class PGOObservation(BaseModel):
    task_id:           str
    task_difficulty:   TaskDifficulty
    task_description:  str
    source_code:       str
    profile_report:    ProfileReport
    episode_step:      int  = Field(ge=0)
    max_steps:         int  = Field(gt=0)
    analysis_feedback: Optional[str]            = None
    execution_result:  Optional[Dict[str, Any]] = None
    system_info:       Dict[str, str]           = Field(default_factory=dict)


class AnalysisAction(BaseModel):
    action_type:           Literal["analysis"] = "analysis"
    hot_functions:         List[str]
    bottleneck_type:       BottleneckType
    root_cause:            str = Field(min_length=20)
    optimization_strategy: str = Field(min_length=20)


class OptimizationAction(BaseModel):
    action_type:       Literal["optimization"] = "optimization"
    optimized_code:    str   = Field(min_length=50)
    predicted_speedup: float = Field(ge=0.1, le=200.0)
    explanation:       str   = Field(min_length=20)


class RefinementAction(BaseModel):
    action_type:    Literal["refinement"] = "refinement"
    optimized_code: str = Field(min_length=50)
    changes_made:   str = Field(min_length=20)


PGOAction = AnalysisAction | OptimizationAction | RefinementAction


class PGOReward(BaseModel):
    total:             float = Field(ge=0.0, le=1.0)
    compilation_score: float = Field(ge=0.0, le=0.15)
    correctness_score: float = Field(ge=0.0, le=0.30)
    performance_score: float = Field(ge=0.0, le=0.40)
    diagnostic_score:  float = Field(ge=0.0, le=0.10)
    prediction_score:  float = Field(ge=0.0, le=0.05)
    speedup_achieved:  Optional[float]      = None
    target_speedup:    Optional[float]      = None
    compile_error:     Optional[str]        = None
    test_failures:     Optional[List[str]]  = None
    details:           Dict[str, Any]       = Field(default_factory=dict)


class EpisodeState(BaseModel):
    task_id:                str
    episode_step:           int
    max_steps:              int
    done:                   bool
    baseline_time_ms:       float
    best_speedup_so_far:    float
    cumulative_reward:      float
    analysis_submitted:     bool
    optimization_submitted: bool
    last_action_type:       Optional[str] = None
