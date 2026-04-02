"""
env/tasks.py
============
The three optimization tasks, their ground-truth metadata, and graders.

Each Task object holds:
  - The C source code to optimise
  - The ground-truth bottleneck type (for scoring the analysis step)
  - The expected output key for functional verification
  - The target speedup (what counts as 'solved')
  - A human-readable description

Design rationale for target speedups:
  Task 1 (cache):  target 4×  — loop interchange on a 256×256 matrix gives 4–8×
  Task 2 (alloc):  target 5×  — removing malloc from loop gives 5–15× on glibc
  Task 3 (algo):   target 10× — O(n²)→O(n) on n=3000 gives 20–100×
  We set targets conservatively so a correct-but-not-perfect solution still
  scores well. Overachieving (speedup > target) is capped at max score.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, NamedTuple

from .models import BottleneckType, TaskDifficulty

# ---------------------------------------------------------------------------
# Task descriptor
# ---------------------------------------------------------------------------

BENCHMARK_DIR = Path(__file__).parent.parent / "benchmarks"


class Task(NamedTuple):
    task_id:             str
    difficulty:          TaskDifficulty
    description:         str
    source_file:         str          # relative to BENCHMARK_DIR
    output_key:          str          # what to compare in test mode
    ground_truth_bottleneck: BottleneckType
    target_speedup:      float        # speedup at which performance_score = 1.0
    hot_function_name:   str          # the function the agent should identify
    hint:                str          # short hint shown in description


# ---------------------------------------------------------------------------
# Task definitions
# ---------------------------------------------------------------------------

TASKS: Dict[str, Task] = {

    # ------------------------------------------------------------------
    # EASY: Cache-unfriendly matrix multiplication
    # ------------------------------------------------------------------
    "cache_thrash": Task(
        task_id="cache_thrash",
        difficulty=TaskDifficulty.EASY,
        description=(
            "A 256×256 float matrix multiplication. "
            "Profiling shows the inner loop of `matrix_multiply` accounts for ~95% "
            "of execution time and has an extremely high L1 cache miss rate (~38%). "
            "The function uses a naive i,j,k loop ordering. "
            "Your objective: rewrite `matrix_multiply` (you may also rewrite `main` "
            "or helper functions) so the output is unchanged but execution is faster. "
            "Do NOT use compiler intrinsics, SIMD, or OpenMP — the fix must be "
            "a pure algorithmic/loop-structure change."
        ),
        source_file="task1_cache.c",
        output_key="CHECKSUM",
        ground_truth_bottleneck=BottleneckType.CACHE_MISS,
        target_speedup=4.0,
        hot_function_name="matrix_multiply",
        hint="Consider the memory access pattern of the innermost loop variable.",
    ),

    # ------------------------------------------------------------------
    # MEDIUM: Malloc in hot insertion-sort path
    # ------------------------------------------------------------------
    "malloc_hotpath": Task(
        task_id="malloc_hotpath",
        difficulty=TaskDifficulty.MEDIUM,
        description=(
            "An insertion sort over 6,000 integers. "
            "Profiling shows 60–80% of time inside malloc/free internals, "
            "with `insertion_sort` calling malloc on every iteration. "
            "The array is initialised in reverse-sorted order (worst case for insertion sort). "
            "Your objective: rewrite `insertion_sort` to eliminate unnecessary heap allocations "
            "while producing identically sorted output. "
            "You may change the algorithm entirely (e.g. use a different sort) if the output "
            "is equivalent. You may NOT use compiler intrinsics or parallel execution."
        ),
        source_file="task2_alloc.c",
        output_key="SORTED",
        ground_truth_bottleneck=BottleneckType.MEMORY_ALLOC,
        target_speedup=5.0,
        hot_function_name="insertion_sort",
        hint="The temporary variable does not need to live on the heap.",
    ),

    # ------------------------------------------------------------------
    # HARD: O(N²) pair-sum search with linked-list cache thrashing
    # ------------------------------------------------------------------
    "quadratic_search": Task(
        task_id="quadratic_search",
        difficulty=TaskDifficulty.HARD,
        description=(
            "Given an array of 3,000 integers, find for each element whether "
            "a complement exists such that the pair sums to TARGET_SUM=500. "
            "The search is currently done by scanning a singly-linked list for each element. "
            "Profile shows two compounding hotspots: "
            "(1) algorithmic — O(N²) iterations total; "
            "(2) cache — linked-list pointer chasing causes a cache miss per node traversal. "
            "Your objective: rewrite `find_pairs_with_sum` (and any helpers/data structures) "
            "to produce the same `RESULT` count while being dramatically faster. "
            "You may change data structures, add new functions, and restructure main. "
            "Do NOT use multi-threading."
        ),
        source_file="task3_algo.c",
        output_key="RESULT",
        ground_truth_bottleneck=BottleneckType.ALGORITHMIC,
        target_speedup=10.0,
        hot_function_name="find_pairs_with_sum",
        hint="Both the algorithm (O(N²)→O(N)) and data structure need to change.",
    ),
}


def get_task(task_id: str) -> Task:
    if task_id not in TASKS:
        raise ValueError(f"Unknown task_id '{task_id}'. Valid: {list(TASKS.keys())}")
    return TASKS[task_id]


def load_source(task: Task) -> str:
    path = BENCHMARK_DIR / task.source_file
    if not path.exists():
        raise FileNotFoundError(f"Benchmark source not found: {path}")
    return path.read_text(encoding="utf-8")
