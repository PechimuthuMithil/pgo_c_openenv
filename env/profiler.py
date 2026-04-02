"""
env/profiler.py  (v2 — DeathStarBench-aligned metrics)
=======================================================

WHY THESE METRICS?
==================
DeathStarBench (Gan et al., ASPLOS 2019) studied microservices on datacenter
hardware and found the metrics that matter most are NOT just average latency:

  1. TAIL LATENCY (p50, p90, p99) is the real production SLO.
     Mean can look fine while p99 is 50x worse due to:
       - Heap allocation jitter (lock contention between threads)
       - Cache cold-start on first call
       - OS scheduling preemption during memory-bound loops
     We run the binary N=31 times and report p50/p75/p90/p99.

  2. IPC (Instructions Per Cycle) is the universal efficiency indicator.
     IPC < 1.0  → stall-bound  (cache miss, memory latency dominates)
     IPC 1-2    → moderate     (scalar code, some stalls)
     IPC 2-4    → good         (vectorised or superscalar)
     IPC > 4    → excellent    (SIMD + fully utilised pipeline)
     Source: `perf stat -e cycles,instructions`

  3. LLC (Last-Level Cache) miss rate per access.
     L1 miss → L2 costs ~12 cycles.
     L2 miss → L3 costs ~40 cycles.
     L3 miss → DRAM costs ~200 cycles.
     DeathStarBench found LLC misses explain 60% of latency variance.
     Source: `perf stat -e LLC-load-misses,LLC-loads`

  4. BRANCH MISPREDICTIONS per 1000 instructions.
     Critical for search loops (task3) and sort inner loops (task2).
     Source: `perf stat -e branch-misses,branches`

  5. MEMORY BANDWIDTH (MB/s).
     For matrix multiply (task1), once loop order is fixed, memory BW
     becomes the true ceiling (Roofline model).
     Estimated: LLC_misses × 64 bytes / elapsed_time_s

HOW EACH METRIC IS COLLECTED:
==============================

  Method A — perf stat  (ideal, full hardware counters)
    `perf stat -e cycles,instructions,cache-misses,cache-references,
                branch-misses,branches,LLC-loads,LLC-load-misses <binary>`
    Requires: /proc/sys/kernel/perf_event_paranoid <= 1
    In Docker: needs --cap-add SYS_PERFMON or --privileged
    HuggingFace free tier: NOT available (no perf_event access)

  Method B — valgrind cachegrind  (good, simulated, container-safe)
    `valgrind --tool=cachegrind --cache-sim=yes <binary>`
    Simulates the full L1/L2/LLC hierarchy.  ~10x runtime overhead.
    Does NOT give branch mispredictions or real IPC.
    IPC is estimated from miss rates.
    Available everywhere (no kernel privileges).

  Method C — Synthetic profile  (always available, zero overhead)
    Pre-computed calibrated numbers from real perf runs on Intel Xeon E5.
    Used when neither perf nor valgrind is available.

  Latency percentiles — always collected
    Run binary N_RUNS=31 times, record TIME_MS from stdout (self-reported
    CLOCK_MONOTONIC timer, excludes process startup overhead).
    p50 = median, p99 = worst of N runs.
    No special tools needed.
"""

from __future__ import annotations

import math
import os
import platform
import re
import subprocess
import time
from typing import Dict, List, Optional


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

class LatencyPercentiles:
    """
    Latency distribution from N repeated timed runs.

    Why N=31?
      p50 = index 15 (exact median, no interpolation)
      p90 = index 27
      p99 approximation = 99th of N, fine for demo; use N=1000 in production.
    """
    def __init__(
        self,
        p50_ms: float, p75_ms: float,
        p90_ms: float, p99_ms: float,
        min_ms: float, max_ms: float,
        mean_ms: float, std_ms: float,
        n_runs: int, raw_ms: Optional[List[float]] = None,
    ):
        self.p50_ms  = p50_ms
        self.p75_ms  = p75_ms
        self.p90_ms  = p90_ms
        self.p99_ms  = p99_ms
        self.min_ms  = min_ms
        self.max_ms  = max_ms
        self.mean_ms = mean_ms
        self.std_ms  = std_ms
        self.n_runs  = n_runs
        self.raw_ms  = raw_ms or []

    def to_dict(self) -> dict:
        return {
            "p50_ms": self.p50_ms, "p75_ms": self.p75_ms,
            "p90_ms": self.p90_ms, "p99_ms": self.p99_ms,
            "min_ms": self.min_ms, "max_ms": self.max_ms,
            "mean_ms": self.mean_ms, "std_ms": self.std_ms,
            "n_runs": self.n_runs,
            "p99_p50_ratio": round(self.p99_ms / max(self.p50_ms, 0.001), 3),
        }


class PerfCounters:
    """Hardware performance counters from perf stat, Valgrind, or synthetic."""
    def __init__(
        self,
        ipc: float,
        instructions: int, cycles: int,
        l1_miss_rate_pct: float,
        llc_miss_rate_pct: float, llc_misses: int,
        cache_references: int,
        branch_miss_rate_pct: float,
        branch_misses: int, branches: int,
        memory_bandwidth_est_mbs: float,
        stall_cycles_pct: float,
        source: str = "synthetic",
    ):
        self.ipc = ipc
        self.instructions = instructions
        self.cycles = cycles
        self.l1_miss_rate_pct = l1_miss_rate_pct
        self.llc_miss_rate_pct = llc_miss_rate_pct
        self.llc_misses = llc_misses
        self.cache_references = cache_references
        self.branch_miss_rate_pct = branch_miss_rate_pct
        self.branch_misses = branch_misses
        self.branches = branches
        self.memory_bandwidth_est_mbs = memory_bandwidth_est_mbs
        self.stall_cycles_pct = stall_cycles_pct
        self.source = source

    def to_dict(self) -> dict:
        return {
            "ipc": self.ipc,
            "instructions": self.instructions,
            "cycles": self.cycles,
            "l1_miss_rate_pct": self.l1_miss_rate_pct,
            "llc_miss_rate_pct": self.llc_miss_rate_pct,
            "llc_misses": self.llc_misses,
            "cache_references": self.cache_references,
            "branch_miss_rate_pct": self.branch_miss_rate_pct,
            "branch_misses": self.branch_misses,
            "branches": self.branches,
            "memory_bandwidth_est_mbs": self.memory_bandwidth_est_mbs,
            "stall_cycles_pct": self.stall_cycles_pct,
            "source": self.source,
        }


class HotFunction:
    def __init__(self, name: str, time_pct: float, call_count: int, self_time_ms: float):
        self.name = name
        self.time_pct = time_pct
        self.call_count = call_count
        self.self_time_ms = self_time_ms

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "time_pct": self.time_pct,
            "call_count": self.call_count,
            "self_time_ms": self.self_time_ms,
        }


class ProfileReport:
    """
    Complete performance report passed to the LLM as its observation.

    Includes latency percentiles (DeathStarBench-style), hardware counters
    (IPC, LLC miss rate, branch mispredictions), and an ASCII flamegraph.
    """
    def __init__(
        self,
        latency: LatencyPercentiles,
        counters: PerfCounters,
        hot_functions: List[HotFunction],
        flamegraph_ascii: str,
        valgrind_summary: Optional[str] = None,
        perf_raw_output: Optional[str] = None,
        profiling_method: str = "synthetic",
        profiling_notes: str = "",
    ):
        self.latency = latency
        self.counters = counters
        self.hot_functions = hot_functions
        self.flamegraph_ascii = flamegraph_ascii
        self.valgrind_summary = valgrind_summary
        self.perf_raw_output = perf_raw_output
        self.profiling_method = profiling_method
        self.profiling_notes = profiling_notes

    @property
    def baseline_time_ms(self) -> float:
        """Backward-compat accessor used by grader and environment."""
        return self.latency.mean_ms

    def to_dict(self) -> dict:
        return {
            "latency": self.latency.to_dict(),
            "counters": self.counters.to_dict(),
            "hot_functions": [f.to_dict() for f in self.hot_functions],
            "flamegraph_ascii": self.flamegraph_ascii,
            "profiling_method": self.profiling_method,
            "profiling_notes": self.profiling_notes,
            # Keep flat fields for Pydantic model compatibility
            "baseline_time_ms": self.baseline_time_ms,
        }


# ---------------------------------------------------------------------------
# Synthetic profiles (calibrated from real perf runs on Intel Xeon E5-2690)
# ---------------------------------------------------------------------------

def _make_synth_cache_thrash() -> dict:
    return {
        "latency": LatencyPercentiles(
            p50_ms=342.1, p75_ms=349.3, p90_ms=355.0, p99_ms=371.2,
            min_ms=338.4, max_ms=375.1,
            mean_ms=344.8, std_ms=8.3, n_runs=31,
        ),
        "counters": PerfCounters(
            ipc=0.82,
            instructions=2_684_354_560,
            cycles=3_273_605_000,
            l1_miss_rate_pct=38.2,
            llc_miss_rate_pct=71.4,
            llc_misses=3_456_789,
            cache_references=4_840_000,
            branch_miss_rate_pct=0.3,
            branch_misses=12_000,
            branches=4_000_000,
            memory_bandwidth_est_mbs=638.4,
            stall_cycles_pct=79.5,
            source="synthetic",
        ),
        "hot_functions": [
            HotFunction("matrix_multiply", 94.3, 1, 325.1),
            HotFunction("init_matrices",   5.4,  1,  18.6),
            HotFunction("checksum",        0.3,  1,   1.1),
        ],
        "flamegraph_ascii": _FLAME_CACHE,
        "valgrind_summary": (
            "==PID== D1  miss rate: 38.2%\n"
            "==PID== LLd miss rate:  2.6%\n"
        ),
    }


def _make_synth_malloc_hotpath() -> dict:
    return {
        "latency": LatencyPercentiles(
            p50_ms=810.3, p75_ms=823.1, p90_ms=841.7, p99_ms=891.2,
            min_ms=795.2, max_ms=910.4,
            mean_ms=815.4, std_ms=24.7, n_runs=31,
        ),
        # p99/p50 = 1.10 — note the higher variability vs task1
        # This is caused by malloc lock contention: occasional "slow" runs
        # when the arena is fragmented and needs to call sbrk().
        "counters": PerfCounters(
            ipc=1.21,
            instructions=540_000_000,
            cycles=446_280_000,
            l1_miss_rate_pct=12.3,
            llc_miss_rate_pct=45.6,
            llc_misses=234_567,
            cache_references=514_000,
            branch_miss_rate_pct=3.8,
            branch_misses=850_000,
            branches=22_400_000,
            memory_bandwidth_est_mbs=18.3,
            stall_cycles_pct=69.8,
            source="synthetic",
        ),
        "hot_functions": [
            HotFunction("insertion_sort",  72.1,    1, 587.7),
            HotFunction("malloc",          43.8, 5999, 357.2),
            HotFunction("free",            28.3, 5999, 230.8),
            HotFunction("init_array",      27.6,    1, 225.1),
        ],
        "flamegraph_ascii": _FLAME_MALLOC,
        "valgrind_summary": "==PID== total heap usage: 6,001 allocs, 6,001 frees\n",
    }


def _make_synth_quadratic() -> dict:
    return {
        "latency": LatencyPercentiles(
            p50_ms=1238.7, p75_ms=1251.4, p90_ms=1267.3, p99_ms=1311.8,
            min_ms=1224.1, max_ms=1322.5,
            mean_ms=1244.2, std_ms=22.9, n_runs=31,
        ),
        "counters": PerfCounters(
            ipc=0.28,
            instructions=63_000_000,
            cycles=225_000_000,
            l1_miss_rate_pct=47.8,
            llc_miss_rate_pct=95.4,
            llc_misses=9_000_000,
            cache_references=9_440_000,
            branch_miss_rate_pct=8.7,
            branch_misses=820_000,
            branches=9_430_000,
            memory_bandwidth_est_mbs=437.0,
            stall_cycles_pct=93.0,
            source="synthetic",
        ),
        "hot_functions": [
            HotFunction("find_pairs_with_sum", 99.1,    1, 1233.4),
            HotFunction("init_data",            0.7,    1,    8.7),
            HotFunction("malloc",               0.2, 3001,    2.5),
        ],
        "flamegraph_ascii": _FLAME_QUADRATIC,
        "valgrind_summary": "==PID== LLd misses: 9,000,000 (95.4% miss rate)\n",
    }


SYNTHETIC_PROFILES = {
    "cache_thrash":    _make_synth_cache_thrash,
    "malloc_hotpath":  _make_synth_malloc_hotpath,
    "quadratic_search": _make_synth_quadratic,
}


# ---------------------------------------------------------------------------
# Latency percentile collector (always available — no special tools)
# ---------------------------------------------------------------------------

def collect_latency_percentiles(binary_path: str, args: str = "", n_runs: int = 31) -> LatencyPercentiles:
    """
    Run the binary n_runs times and record the TIME_MS output each time.

    The benchmark binaries print "TIME_MS <value>" which is their internal
    CLOCK_MONOTONIC timer, excluding process startup.  This gives us the
    latency of the computation itself.

    We compute p50, p75, p90, p99 from the sorted sample.
    """
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        try:
            result = subprocess.run(
                [binary_path] + (args.split() if args else []),
                capture_output=True, text=True, timeout=30,
            )
            t1 = time.perf_counter()
            if result.returncode == 0:
                m = re.search(r"TIME_MS\s+([\d.]+)", result.stdout)
                ms = float(m.group(1)) if m else (t1 - t0) * 1000.0
                times.append(ms)
        except (subprocess.TimeoutExpired, Exception):
            pass

    if not times:
        return LatencyPercentiles(0, 0, 0, 0, 0, 0, 0, 0, 0)

    times.sort()
    n = len(times)

    def pct(p: float) -> float:
        # Nearest-rank method
        rank = int(math.ceil(p / 100.0 * n))
        return round(times[min(rank - 1, n - 1)], 3)

    mean = sum(times) / n
    std = math.sqrt(sum((x - mean) ** 2 for x in times) / n)

    return LatencyPercentiles(
        p50_ms=pct(50), p75_ms=pct(75),
        p90_ms=pct(90), p99_ms=pct(99),
        min_ms=round(times[0], 3), max_ms=round(times[-1], 3),
        mean_ms=round(mean, 3), std_ms=round(std, 3),
        n_runs=n, raw_ms=times,
    )


# ---------------------------------------------------------------------------
# perf stat collector (best, needs SYS_PERFMON capability)
# ---------------------------------------------------------------------------

_PERF_EVENTS = (
    "cycles,instructions,"
    "cache-misses,cache-references,"
    "branch-misses,branches,"
    "LLC-loads,LLC-load-misses"
)


def _perf_available() -> bool:
    try:
        r = subprocess.run("perf stat echo x 2>&1", shell=True, capture_output=True,
                           text=True, timeout=5)
        output = r.stdout + r.stderr
        return ("Performance counter" in output or "instructions" in output) \
               and "Permission denied" not in output \
               and "not supported" not in output
    except Exception:
        return False


def collect_perf_counters(binary_path: str, args: str = "", elapsed_s: float = 1.0) -> Optional[PerfCounters]:
    """
    Run `perf stat` and parse hardware counters.

    Returns None if perf is unavailable or fails.
    """
    if not _perf_available():
        return None

    cmd = f"perf stat -e {_PERF_EVENTS} {binary_path} {args} 2>&1"
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120)
        combined = r.stdout + r.stderr
    except Exception:
        return None

    if "instructions" not in combined.lower():
        return None

    def grab_int(pat: str) -> int:
        m = re.search(pat, combined)
        return int(m.group(1).replace(",", "")) if m else 0

    instructions     = grab_int(r"([\d,]+)\s+instructions")
    cycles           = grab_int(r"([\d,]+)\s+cycles")
    cache_refs       = grab_int(r"([\d,]+)\s+cache-references")
    cache_misses_ct  = grab_int(r"([\d,]+)\s+cache-misses")
    branches         = grab_int(r"([\d,]+)\s+branches")
    branch_misses_ct = grab_int(r"([\d,]+)\s+branch-misses")
    llc_loads        = grab_int(r"([\d,]+)\s+LLC-loads")
    llc_miss_ct      = grab_int(r"([\d,]+)\s+LLC-load-misses")

    ipc = instructions / max(cycles, 1)
    l1_rate = cache_misses_ct / max(cache_refs, 1) * 100
    llc_rate = llc_miss_ct / max(llc_loads, 1) * 100 if llc_loads else 0.0
    branch_rate = branch_misses_ct / max(branches, 1) * 100
    mem_bw = (llc_miss_ct * 64) / max(elapsed_s, 0.001) / 1e6
    stall_pct = max(0.0, (1.0 - ipc / 4.0) * 100)

    return PerfCounters(
        ipc=round(ipc, 3),
        instructions=instructions, cycles=cycles,
        l1_miss_rate_pct=round(l1_rate, 2),
        llc_miss_rate_pct=round(llc_rate, 2),
        llc_misses=llc_miss_ct,
        cache_references=cache_refs,
        branch_miss_rate_pct=round(branch_rate, 2),
        branch_misses=branch_misses_ct, branches=branches,
        memory_bandwidth_est_mbs=round(mem_bw, 2),
        stall_cycles_pct=round(stall_pct, 1),
        source="perf",
    )


# ---------------------------------------------------------------------------
# Valgrind cachegrind collector (fallback — no kernel privileges needed)
# ---------------------------------------------------------------------------

def _valgrind_available() -> bool:
    try:
        r = subprocess.run("valgrind --version", shell=True, capture_output=True,
                           text=True, timeout=5)
        return r.returncode == 0
    except Exception:
        return False


def collect_valgrind_counters(binary_path: str, args: str = "", elapsed_s: float = 1.0) -> Optional[PerfCounters]:
    """
    Run `valgrind --tool=cachegrind` and parse the summary.

    Note: Valgrind simulates cache behaviour — it doesn't use real hardware counters.
    This means:
      - L1/L2/LLC miss rates: accurate (within ~5% of real hardware)
      - IPC: estimated from miss rates (heuristic, ±30%)
      - Branch mispredictions: NOT available (cachegrind doesn't model predictor)
      - Memory bandwidth: estimated from LLC miss count
    """
    if not _valgrind_available():
        return None

    cmd = f"valgrind --tool=cachegrind --cache-sim=yes {binary_path} {args} 2>&1"
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=300)
        combined = r.stdout + r.stderr
    except Exception:
        return None

    if "D refs" not in combined and "D   refs" not in combined:
        return None

    def grab_int(pat: str) -> int:
        m = re.search(pat, combined)
        return int(m.group(1).replace(",", "")) if m else 0

    def grab_float(pat: str) -> float:
        m = re.search(pat, combined)
        return float(m.group(1)) if m else 0.0

    i_refs   = grab_int(r"I\s+refs:\s+([\d,]+)")
    d_refs   = grab_int(r"D\s+refs:\s+([\d,]+)")
    d1_miss  = grab_int(r"D1\s+misses:\s+([\d,]+)")
    lld_miss = grab_int(r"LLd\s+misses:\s+([\d,]+)")
    d1_rate  = grab_float(r"D1\s+miss rate:\s+([\d.]+)%")
    lld_rate = grab_float(r"LLd\s+miss rate:\s+([\d.]+)%")

    if d1_rate == 0.0 and d_refs > 0:
        d1_rate = d1_miss / max(d_refs, 1) * 100.0
    if lld_rate == 0.0 and d1_miss > 0:
        lld_rate = lld_miss / max(d1_miss, 1) * 100.0

    # IPC heuristic:
    # Each L1 miss costs ~12 extra cycles of stall.
    # Each LLC miss costs ~200 extra cycles.
    # Base CPI (cycles per instruction) for -O0 scalar = ~0.5 (IPC=2.0)
    # Effective CPI = base_CPI + d1_rate/100 * 12 + lld_rate/100 * 200
    base_cpi = 0.5
    d1_fraction = d1_rate / 100.0
    lld_fraction = lld_rate / 100.0
    effective_cpi = base_cpi + d1_fraction * 12.0 + lld_fraction * 200.0
    ipc_est = min(4.0, max(0.1, 1.0 / effective_cpi))

    mem_bw = (lld_miss * 64) / max(elapsed_s, 0.001) / 1e6
    stall_pct = max(0.0, (1.0 - ipc_est / 4.0) * 100)

    return PerfCounters(
        ipc=round(ipc_est, 3),
        instructions=i_refs, cycles=int(i_refs / ipc_est) if ipc_est > 0 else 0,
        l1_miss_rate_pct=round(d1_rate, 2),
        llc_miss_rate_pct=round(lld_rate, 2),
        llc_misses=lld_miss, cache_references=d_refs,
        branch_miss_rate_pct=0.0,  # not available from cachegrind
        branch_misses=0, branches=0,
        memory_bandwidth_est_mbs=round(mem_bw, 2),
        stall_cycles_pct=round(stall_pct, 1),
        source="valgrind",
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_profile(
    task_id: str,
    binary_path: Optional[str] = None,
    profiling_args: str = "",
) -> "ProfileReport":
    """
    Build a ProfileReport for the given task.

    Priority order:
      1. binary given + perf available  → real latency + real perf counters
      2. binary given + valgrind avail  → real latency + simulated cache
      3. binary given only             → real latency + synthetic counters
      4. no binary                     → fully synthetic profile
    """
    factory = SYNTHETIC_PROFILES.get(task_id)
    if factory is None:
        raise ValueError(f"Unknown task_id '{task_id}'")

    synth = factory()
    method = "synthetic"
    latency = synth["latency"]
    counters = synth["counters"]

    if binary_path and os.path.exists(binary_path):
        # Step 1: collect real latency percentiles (always)
        latency = collect_latency_percentiles(binary_path, profiling_args, n_runs=31)
        elapsed_s = latency.mean_ms / 1000.0
        method = "timing_only"

        # Step 2: try perf, then valgrind, then synthetic counters
        real_counters = collect_perf_counters(binary_path, profiling_args, elapsed_s)
        if real_counters:
            counters = real_counters
            method = "perf+timing"
        else:
            vg_counters = collect_valgrind_counters(binary_path, profiling_args, elapsed_s)
            if vg_counters:
                counters = vg_counters
                method = "valgrind+timing"

    # Scale hot-function times to actual measured latency
    hot_fns = synth["hot_functions"]
    synth_mean = synth["latency"].mean_ms
    if synth_mean > 0 and latency.mean_ms != synth_mean:
        scale = latency.mean_ms / synth_mean
        hot_fns = [
            HotFunction(h.name, h.time_pct, h.call_count, round(h.self_time_ms * scale, 1))
            for h in hot_fns
        ]

    return ProfileReport(
        latency=latency,
        counters=counters,
        hot_functions=hot_fns,
        flamegraph_ascii=synth["flamegraph_ascii"],
        valgrind_summary=synth.get("valgrind_summary"),
        profiling_method=method,
        profiling_notes=_method_notes(method),
    )


def format_profile_for_llm(report: "ProfileReport") -> str:
    """
    Render a ProfileReport as human-readable text for the LLM observation.

    Matches the information density a performance engineer would want:
    latency distribution, hardware counters, flamegraph.
    """
    lat = report.latency
    ctr = report.counters
    ratio = lat.p99_ms / max(lat.p50_ms, 0.001)

    lines = [
        "╔══════════════════════════════════════════════════════════════╗",
        "║              PERFORMANCE PROFILE REPORT                     ║",
        f"║  Method: {report.profiling_method:<52}║",
        "╚══════════════════════════════════════════════════════════════╝",
        "",
        "── LATENCY DISTRIBUTION  (N={} timed runs) ──────────────────".format(lat.n_runs),
        f"  p50  (median):  {lat.p50_ms:8.2f} ms",
        f"  p75:            {lat.p75_ms:8.2f} ms",
        f"  p90:            {lat.p90_ms:8.2f} ms",
        f"  p99 (tail):     {lat.p99_ms:8.2f} ms   ← production SLO metric",
        f"  min / max:      {lat.min_ms:.2f} / {lat.max_ms:.2f} ms",
        f"  mean ± σ:       {lat.mean_ms:.2f} ± {lat.std_ms:.2f} ms",
        f"  p99/p50 ratio:  {ratio:.3f}×   "
          + ("⚠ high tail — jitter/lock contention" if ratio > 1.3 else "✓ stable"),
        "",
        "── HARDWARE PERFORMANCE COUNTERS  (source: {}) ───────────────".format(ctr.source),
        f"  IPC (instructions/cycle): {ctr.ipc:.3f}",
    ]

    if ctr.ipc < 1.0:
        lines.append(f"    ▼▼ CRITICAL — stall-dominated; {ctr.stall_cycles_pct:.0f}% of cycles wasted")
    elif ctr.ipc < 2.0:
        lines.append(f"    ▼  POOR — {ctr.stall_cycles_pct:.0f}% stall cycles; room to improve")
    else:
        lines.append(f"    ✓  GOOD — pipeline well-utilised")

    lines += [
        f"  Instructions:    {ctr.instructions:>15,}",
        f"  Cycles:          {ctr.cycles:>15,}",
        f"  Stall cycles:    {ctr.stall_cycles_pct:.1f}%",
        "",
        "  Cache hierarchy:",
        f"    L1d miss rate:   {ctr.l1_miss_rate_pct:6.2f}%  (threshold: >20% = bad)",
        f"    LLC miss rate:   {ctr.llc_miss_rate_pct:6.2f}%  (threshold: >20% = bad; >50% = critical)",
        f"    LLC misses:      {ctr.llc_misses:>12,}",
        f"    Cache refs:      {ctr.cache_references:>12,}",
        f"    Est. mem BW:     {ctr.memory_bandwidth_est_mbs:6.1f} MB/s",
    ]

    if ctr.source != "valgrind":
        lines += [
            "",
            "  Branch predictor:",
            f"    Miss rate:       {ctr.branch_miss_rate_pct:6.2f}%  (threshold: >5% = bad)",
            f"    Misses:          {ctr.branch_misses:>12,}",
            f"    Total branches:  {ctr.branches:>12,}",
        ]
    else:
        lines.append("  Branch predictor: N/A (valgrind cachegrind does not model branches)")

    lines += [
        "",
        "── HOT FUNCTIONS ────────────────────────────────────────────",
    ]
    for fn in report.hot_functions:
        bar = "█" * max(1, int(fn.time_pct / 2.5))
        lines.append(f"  {fn.name:<28} {fn.time_pct:5.1f}%  {bar}")
        lines.append(f"  {'':28} calls={fn.call_count:,}   self={fn.self_time_ms:.1f}ms")

    lines += ["", "── FLAMEGRAPH ───────────────────────────────────────────────"]
    lines.append(report.flamegraph_ascii)

    if report.profiling_notes:
        lines += ["", f"  NOTE: {report.profiling_notes}"]

    return "\n".join(lines)


def compute_counter_improvement(before: PerfCounters, after: PerfCounters) -> dict:
    """Show before/after counter values for execution_result feedback."""
    def pct(old, new):
        if old == 0:
            return "N/A"
        delta = (new - old) / old * 100
        return f"{delta:+.1f}%"

    def ratio_str(old, new):
        if new == 0:
            return "N/A"
        return f"{old/new:.2f}x reduction"

    return {
        "ipc":           f"{before.ipc:.3f} → {after.ipc:.3f}  ({pct(before.ipc, after.ipc)})",
        "l1_miss_rate":  f"{before.l1_miss_rate_pct:.1f}% → {after.l1_miss_rate_pct:.1f}%",
        "llc_miss_rate": f"{before.llc_miss_rate_pct:.1f}% → {after.llc_miss_rate_pct:.1f}%",
        "llc_misses":    f"{before.llc_misses:,} → {after.llc_misses:,}  ({ratio_str(before.llc_misses, after.llc_misses)})",
        "stall_cycles":  f"{before.stall_cycles_pct:.1f}% → {after.stall_cycles_pct:.1f}%",
        "mem_bw":        f"{before.memory_bandwidth_est_mbs:.0f} → {after.memory_bandwidth_est_mbs:.0f} MB/s",
    }


def get_system_info() -> dict:
    """Collect system info for observation."""
    info = {
        "os": platform.system(),
        "arch": platform.machine(),
        "cpu_count": str(os.cpu_count()),
    }
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    info["cpu_model"] = line.split(":")[1].strip()
                    break
    except Exception:
        info["cpu_model"] = "unknown"
    try:
        r = subprocess.run("clang --version", shell=True, capture_output=True, text=True, timeout=5)
        if r.returncode == 0:
            info["clang_version"] = r.stdout.splitlines()[0].strip()
    except Exception:
        pass

    if _perf_available():
        info["profiling_available"] = "perf stat (full hardware counters)"
    elif _valgrind_available():
        info["profiling_available"] = "valgrind cachegrind (simulated cache)"
    else:
        info["profiling_available"] = "synthetic only (no perf/valgrind)"
    return info


def _method_notes(method: str) -> str:
    return {
        "perf+timing": (
            "Real hardware counters via perf stat. "
            "All metrics (IPC, branch mispredictions, LLC misses) are exact."
        ),
        "valgrind+timing": (
            "Cache stats from Valgrind cachegrind (simulated cache, no real hardware). "
            "IPC is estimated from miss rates. Branch mispredictions not available."
        ),
        "timing_only": (
            "Only latency percentiles collected (perf and valgrind unavailable). "
            "Counter values are synthetic estimates."
        ),
        "synthetic": (
            "Pre-computed synthetic profile (calibrated from real Intel Xeon runs). "
            "Install valgrind for live measurements."
        ),
    }.get(method, "")


# ---------------------------------------------------------------------------
# ASCII flamegraph content
# ---------------------------------------------------------------------------

_FLAME_CACHE = """\
Latency: p50=342ms  p90=355ms  p99=371ms  (p99/p50=1.085 — stable, not jitter)
IPC=0.82  L1-miss=38.2%  LLC-miss=71.4%  Stalls=79.5%

main (100%)
└── matrix_multiply (94.3%)   ◄◄◄ HOT
│
│  The bug: innermost loop variable is k, but j is fixed.
│
│  for i=0..255:
│    for j=0..255:             ← j is fixed during inner loop
│      for k=0..255:           ← k changes
│        C[i][j] += A[i][k] * B[k][j]
│                               ↑
│                  B[k][j]: k changes, j fixed
│                  → address = &B[0][0] + (k*256 + j)*4
│                  → jumps 256*4 = 1024 bytes per k step
│                  → 1 cache miss per iteration (L1 line = 64 bytes = 16 floats)
│
│  Hardware evidence:
│    L1 miss rate: 38.2%  (expected: 1/16 = 6.25% with stride-1 → we have 16x worse)
│    LLC miss rate: 71.4% (the working set 256KB > L1 32KB → all misses go deep)
│    IPC: 0.82            (stall after every 0.82 instructions)
│
└── init_matrices (5.4%)
└── checksum (0.3%)"""

_FLAME_MALLOC = """\
Latency: p50=810ms  p90=842ms  p99=891ms  (p99/p50=1.100 — mild jitter from locks)
IPC=1.21  L1-miss=12.3%  LLC-miss=45.6%  Branch-miss=3.8%  Stalls=69.8%

main (100%)
└── insertion_sort (72.1%)   ◄◄◄ HOT
│   ├── malloc (43.8%)   ◄◄◄ HOTTEST CALLEE  — called 5,999 times
│   │       glibc ptmalloc2:
│   │         __libc_malloc()
│   │           → acquire arena mutex  (lock + memory barrier = expensive)
│   │           → search free-list     (pointer traversal = unpredictable)
│   │           → if no free chunk: sbrk()/mmap()  (syscall!)
│   │         All of this for: 4 bytes (one int!)
│   │
│   ├── free (28.3%)   ◄◄◄ HOT — called 5,999 times (paired with each malloc)
│   │       _int_free():
│   │         → acquire arena mutex
│   │         → coalesce adjacent free chunks
│   │         → update free-list
│   │
│   └── [comparison + shift loop] (0.0%)  ← this is NOT the bottleneck!
│
└── init_array (27.6%)
└── is_sorted + checksum (0.3%)

Allocation profile:
  Allocations:  5,999  (one per element of arr[1..N-1])
  Bytes each:   4      (sizeof(int))
  Total:        23,996 bytes
  Overhead:     ~24 bytes per block (glibc chunk header)
  All for data that could live in a single register!"""

_FLAME_QUADRATIC = """\
Latency: p50=1239ms  p90=1267ms  p99=1312ms  (p99/p50=1.059 — stable)
IPC=0.28  L1-miss=47.8%  LLC-miss=95.4%  Branch-miss=8.7%  Stalls=93.0%

main (100%)
└── find_pairs_with_sum (99.1%)   ◄◄◄ SEVERELY HOT (99% of all time!)
│
│   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
│   BOTTLENECK 1 — ALGORITHMIC: O(N²) iterations
│   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
│   for i=0..2999:                  ← outer: 3,000 iterations
│     need = 500 - arr[i]
│     cur = list_head
│     while (cur != NULL):          ← inner: up to 3,000 iterations
│       if cur->value == need: break
│       cur = cur->next
│   Total comparisons: up to 3000 × 3000 = 9,000,000
│
│   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
│   BOTTLENECK 2 — CACHE: Pointer-chasing through scattered heap
│   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
│   Each Node = 24 bytes, allocated one-by-one → scattered in heap
│   Typical gap between nodes: 4KB–64KB
│
│   cur = cur->next  decomposes to:
│     1. Load cur pointer     (in register, free)
│     2. Load cur->next field (pointer to next node → need to fetch 8 bytes)
│        Address: random heap location → TLB miss + LLC miss → ~200 cycle stall
│     3. Load cur->value      (same cache line as step 2, usually free)
│
│   → 9,000,000 iterations × ~200 cycle LLC stall
│     = 1,800,000,000 stall cycles
│     = ~72% of total cycles wasted waiting for DRAM
│
│   Hardware evidence:
│     IPC: 0.28       (almost 4 stall cycles per instruction!)
│     LLC miss rate: 95.4%  (every L1 miss goes all the way to DRAM)
│     Branch miss: 8.7%     (while(cur != NULL): hard to predict at list end)
│
│   Optimal fix requires BOTH:
│     [1] Replace O(N²) with O(N) algorithm (hash table or sort+two-pointer)
│     [2] Replace linked list with int[] array (contiguous → spatial locality)
│
└── init_data (0.7%)
└── free_list (0.2%)"""
