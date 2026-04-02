"""
env/executor.py
===============
Compiles and executes C source code, collects timing and cache statistics.

Design decisions:
  - All compilation happens under -O0 (no compiler optimisation) so that
    the agent's source-level changes are the ONLY source of improvement.
    This is critical: using -O2 would let the compiler undo the agent's work
    AND hide the hotspots.
  - Valgrind cachegrind is used for cache stats because it requires no kernel
    privileges and works in Docker. The downside is ~10x slowdown, so we only
    run valgrind on the BASELINE (once per reset) and on the FINAL submission.
  - All binaries land in a per-episode temp directory that is cleaned up on
    the next reset(), preventing /tmp from filling up.
  - Functional verification uses 3 different random seeds to reduce the chance
    that a broken implementation accidentally produces the right checksum.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _run(cmd: str, timeout: float = 60.0) -> tuple[int, str, str]:
    """Run a shell command. Returns (returncode, stdout, stderr)."""
    try:
        result = subprocess.run(
            cmd, shell=True,
            capture_output=True, text=True,
            timeout=timeout,
        )
        return result.returncode, result.stdout, result.stderr
    except subprocess.TimeoutExpired:
        return -1, "", f"TIMEOUT after {timeout}s"


# ---------------------------------------------------------------------------
# Main executor
# ---------------------------------------------------------------------------

class CExecutor:
    """
    Manages compilation and execution of a single C source file.

    Usage:
        ex = CExecutor()
        ok, err = ex.compile(source_code, "baseline")
        if ok:
            ok2, out, ms = ex.run("baseline")
            stats = ex.profile_cache("baseline")
    """

    # Test seeds for functional verification
    VERIFY_SEEDS = [42, 123, 999]

    def __init__(self, workdir: Optional[str] = None):
        if workdir:
            self.workdir = Path(workdir)
            self.workdir.mkdir(parents=True, exist_ok=True)
            self._managed = False
        else:
            self._tmpdir = tempfile.mkdtemp(prefix="pgo_env_")
            self.workdir = Path(self._tmpdir)
            self._managed = True

        self._has_valgrind: Optional[bool] = None  # lazy-check

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def compile(
        self,
        source_code: str,
        name: str,
        extra_flags: str = "",
    ) -> tuple[bool, str]:
        """
        Write source_code to <name>.c and compile to binary <name>.

        Returns:
            (True, "")           on success
            (False, error_msg)   on compilation failure
        """
        src = self.workdir / f"{name}.c"
        bin_ = self.workdir / name

        src.write_text(source_code, encoding="utf-8")

        # -O0 = no optimisation (we want the agent's changes to matter)
        # -g  = debug info (needed for valgrind symbol resolution)
        # -lm = link math library (some benchmarks use sqrt etc.)
        cmd = f"clang -O0 -g {extra_flags} -o {bin_} {src} -lm 2>&1"
        rc, out, err = _run(cmd, timeout=30)

        if rc != 0:
            return False, (out + err).strip()
        return True, ""

    def run_timed(
        self,
        name: str,
        args: str = "",
        timeout: float = 30.0,
    ) -> tuple[bool, str, float]:
        """
        Run the binary and return (success, stdout, time_ms).

        The binary is expected to print "TIME_MS <value>" to stdout if it
        has its own timer (our benchmarks do). If that line is absent, the
        Python-side wall-clock is used as a fallback.
        """
        bin_ = self.workdir / name
        t0 = time.perf_counter()
        rc, out, err = _run(f"{bin_} {args}", timeout=timeout)
        t1 = time.perf_counter()

        if rc != 0:
            return False, (out + err).strip(), (t1 - t0) * 1000.0

        # Prefer the program's self-reported timer (more accurate, excludes
        # process startup overhead)
        m = re.search(r"TIME_MS\s+([\d.]+)", out)
        ms = float(m.group(1)) if m else (t1 - t0) * 1000.0

        return True, out.strip(), ms

    def run_test(
        self,
        name: str,
        expected_output_key: str,
        seeds: Optional[list] = None,
    ) -> tuple[bool, list[str]]:
        """
        Run functional tests with multiple seeds and compare against baseline.

        We run both the baseline binary (must already exist as "<name>_baseline")
        and the candidate binary, compare the relevant output line.

        Returns:
            (all_passed, list_of_failure_messages)
        """
        if seeds is None:
            seeds = self.VERIFY_SEEDS

        failures = []
        for seed in seeds:
            ok_base, out_base, _ = self.run_timed(
                f"{name}_baseline", args=f"t {seed}", timeout=10.0
            )
            ok_cand, out_cand, _ = self.run_timed(
                name, args=f"t {seed}", timeout=10.0
            )

            if not ok_base:
                failures.append(f"seed={seed}: baseline failed to run")
                continue
            if not ok_cand:
                failures.append(f"seed={seed}: candidate failed to run: {out_cand[:200]}")
                continue

            base_val = self._extract_key(out_base, expected_output_key)
            cand_val = self._extract_key(out_cand, expected_output_key)

            if base_val is None:
                failures.append(f"seed={seed}: baseline output missing '{expected_output_key}'")
                continue
            if cand_val is None:
                failures.append(f"seed={seed}: candidate output missing '{expected_output_key}'")
                continue

            # Allow ±0.5% tolerance for floating-point checksums
            try:
                bv, cv = float(base_val), float(cand_val)
                if abs(bv) < 1e-9:
                    ok = abs(cv) < 1e-6
                else:
                    ok = abs(bv - cv) / abs(bv) < 0.005
            except ValueError:
                ok = base_val.strip() == cand_val.strip()

            if not ok:
                failures.append(
                    f"seed={seed}: {expected_output_key} mismatch "
                    f"(baseline={base_val}, candidate={cand_val})"
                )

        return len(failures) == 0, failures

    def profile_cache(
        self,
        name: str,
        args: str = "",
    ) -> dict:
        """
        Run valgrind cachegrind on the binary and return cache statistics.

        Falls back to zero-filled dict if valgrind is unavailable.
        """
        if not self._check_valgrind():
            return self._empty_cache_stats(note="valgrind not available")

        bin_ = self.workdir / name
        cgout = self.workdir / f"{name}.cachegrind"

        cmd = (
            f"valgrind --tool=cachegrind "
            f"--cache-sim=yes "
            f"--cachegrind-out-file={cgout} "
            f"{bin_} {args}"
        )
        rc, out, err = _run(cmd, timeout=180)  # valgrind is ~10x slower

        return self._parse_valgrind_cachegrind(err)

    def count_allocations(self, name: str, args: str = "") -> int:
        """
        Count malloc calls via valgrind massif (approximate).
        Falls back to 0 if valgrind is unavailable.
        """
        if not self._check_valgrind():
            return 0

        bin_ = self.workdir / name
        msout = self.workdir / f"{name}.massif"

        cmd = (
            f"valgrind --tool=massif "
            f"--pages-as-heap=no "
            f"--massif-out-file={msout} "
            f"{bin_} {args}"
        )
        _run(cmd, timeout=120)

        # ms_print gives human readable output; count "total heap" lines
        rc, out, _ = _run(f"ms_print {msout} 2>/dev/null | head -40")
        m = re.search(r"total heap usage:\s+(\S+)\s+allocs", out)
        if m:
            try:
                return int(m.group(1).replace(",", ""))
            except ValueError:
                pass
        return 0

    def cleanup(self):
        """Remove working directory (called on reset)."""
        if self._managed and hasattr(self, "_tmpdir"):
            shutil.rmtree(self._tmpdir, ignore_errors=True)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _check_valgrind(self) -> bool:
        if self._has_valgrind is None:
            rc, _, _ = _run("valgrind --version", timeout=5)
            self._has_valgrind = rc == 0
        return self._has_valgrind

    @staticmethod
    def _extract_key(output: str, key: str) -> Optional[str]:
        """Extract 'VALUE' from 'KEY VALUE' in multi-line output."""
        for line in output.splitlines():
            parts = line.strip().split()
            if len(parts) >= 2 and parts[0] == key:
                return parts[1]
        return None

    @staticmethod
    def _parse_valgrind_cachegrind(stderr: str) -> dict:
        """
        Parse the summary block that valgrind prints to stderr.

        Example block:
          ==1234== I   refs:      1,234,567
          ==1234== D   refs:        987,654  (654,321 rd + 333,333 wr)
          ==1234== D1  misses:      123,456  ( 98,765 rd + 24,691 wr)
          ==1234== LLd misses:       12,345  ( 11,111 rd + 1,234 wr)
          ==1234== D1  miss rate:       12.5% (   15.1% + 7.4%  )
          ==1234== LLd miss rate:        1.2% (    1.7% + 0.4%  )
        """

        def grab_int(pattern: str) -> int:
            m = re.search(pattern, stderr)
            if m:
                return int(m.group(1).replace(",", ""))
            return 0

        def grab_float(pattern: str) -> float:
            m = re.search(pattern, stderr)
            if m:
                return float(m.group(1).replace(",", ""))
            return 0.0

        i_refs   = grab_int(r"I\s+refs:\s+([\d,]+)")
        d_refs   = grab_int(r"D\s+refs:\s+([\d,]+)")
        d1_miss  = grab_int(r"D1\s+misses:\s+([\d,]+)")
        lld_miss = grab_int(r"LLd\s+misses:\s+([\d,]+)")
        d1_rate  = grab_float(r"D1\s+miss rate:\s+([\d.]+)%")
        lld_rate = grab_float(r"LLd\s+miss rate:\s+([\d.]+)%")

        # If valgrind printed miss-rate directly, prefer that; else compute
        if d1_rate == 0.0 and d_refs > 0:
            d1_rate = d1_miss / d_refs * 100.0
        if lld_rate == 0.0 and d1_miss > 0:
            lld_rate = lld_miss / d1_miss * 100.0

        return {
            "l1_data_miss_rate_pct": round(d1_rate, 2),
            "l2_miss_rate_pct":      round(lld_rate, 2),
            "llc_miss_count":        lld_miss,
            "total_d_refs":          d_refs,
            "total_instructions":    i_refs,
            "note":                  "",
        }

    @staticmethod
    def _empty_cache_stats(note: str = "") -> dict:
        return {
            "l1_data_miss_rate_pct": 0.0,
            "l2_miss_rate_pct":      0.0,
            "llc_miss_count":        0,
            "total_d_refs":          0,
            "total_instructions":    0,
            "note":                  note,
        }
