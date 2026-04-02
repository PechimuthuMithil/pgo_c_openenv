"""
baseline/agent.py
=================
Baseline LLM agent using the OpenAI API.

This script:
  1. Calls GET /tasks to discover available tasks
  2. For each task: runs a full episode (analysis → optimization → refinement)
  3. Prints per-task and aggregate scores to stdout
  4. Writes results to baseline_results.json

Usage:
    export OPENAI_API_KEY=sk-...
    export PGO_ENV_URL=http://localhost:7860   # or HF Space URL
    python baseline/agent.py

    # Run a single task:
    python baseline/agent.py --task cache_thrash

    # Use a specific model:
    python baseline/agent.py --model gpt-4o

The agent uses a multi-turn conversation:
  Turn 1: System + profile observation → analysis action
  Turn 2: Analysis feedback → optimization action
  Turn 3: Execution result  → refinement action (if needed)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid
from typing import Any, Dict, List, Optional

import httpx
from openai import OpenAI

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

ENV_URL   = os.environ.get("PGO_ENV_URL", "http://localhost:7860")
API_KEY   = os.environ.get("OPENAI_API_KEY", "")
MODEL     = os.environ.get("OPENAI_MODEL", "gpt-4o")
TIMEOUT   = 120  # seconds per API call


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are an expert C performance engineer specialising in profile-guided optimisation.

You will be given:
1. The C source code of a function with a performance bottleneck
2. A detailed performance profile including:
   - Wall-clock execution time
   - Flame graph showing which functions are hot
   - CPU cache statistics (L1/L2/LLC miss rates)
   - Memory allocation counts

Your job has three phases, executed in order:

PHASE 1 — ANALYSIS (action_type: "analysis")
  Identify the PRIMARY bottleneck. Be specific: name the hot function,
  describe the exact cause (e.g. "B[k][j] causes a stride-N cache miss
  because the loop iterates k in the inner loop while j is fixed, causing
  column-major access of a row-major array").

PHASE 2 — OPTIMIZATION (action_type: "optimization")
  Submit a complete, compilable C source file that:
  - Implements the same semantic behaviour (identical output for all inputs)
  - Addresses the bottleneck you identified
  - Does NOT use OpenMP, SIMD intrinsics, or compiler builtins (pure C only)
  - Compiles cleanly with: clang -O0 -g source.c -lm

PHASE 3 — REFINEMENT (action_type: "refinement", only if needed)
  If profiling feedback shows your optimisation did not achieve the target,
  analyse the new profile and submit an improved version.

Always respond with a JSON object matching the action type. No prose outside JSON.
"""

ANALYSIS_PROMPT = """\
Here is the task and performance profile. Analyse the bottleneck.

Respond ONLY with this JSON (no markdown, no prose):
{{
  "action_type": "analysis",
  "hot_functions": ["<function name>"],
  "bottleneck_type": "<one of: cache_miss, memory_alloc, algorithmic_complexity, branch_misprediction, io_bound, false_sharing, unknown>",
  "root_cause": "<detailed explanation of why this is slow>",
  "optimization_strategy": "<your proposed fix>"
}}

PROFILE AND SOURCE CODE:
{observation}
"""

OPTIMIZATION_PROMPT = """\
Based on your analysis (feedback: {feedback}), now write the optimized C source code.

Respond ONLY with this JSON (no markdown, no prose):
{{
  "action_type": "optimization",
  "optimized_code": "<complete C source code as a string with \\n for newlines>",
  "predicted_speedup": <float — e.g. 4.5 for 4.5x faster>,
  "explanation": "<what you changed and why>"
}}

IMPORTANT: The optimized_code must be a complete C file, compilable with clang -O0 -g source.c -lm
"""

REFINEMENT_PROMPT = """\
Your previous submission achieved {speedup:.2f}x speedup (target: {target}x).
Execution result: {result}

Analyse what is still slow and write an improved version.

Respond ONLY with this JSON:
{{
  "action_type": "refinement",
  "optimized_code": "<complete improved C source code>",
  "changes_made": "<specific changes vs previous submission>"
}}
"""


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------

def post(path: str, body: dict, session_id: Optional[str] = None) -> dict:
    url = ENV_URL + path
    if session_id:
        url += f"?session_id={session_id}"
    with httpx.Client(timeout=TIMEOUT) as client:
        r = client.post(url, json=body)
        r.raise_for_status()
        return r.json()


def get(path: str, session_id: Optional[str] = None) -> dict:
    url = ENV_URL + path
    if session_id:
        url += f"?session_id={session_id}"
    with httpx.Client(timeout=TIMEOUT) as client:
        r = client.get(url)
        r.raise_for_status()
        return r.json()


# ---------------------------------------------------------------------------
# LLM helper
# ---------------------------------------------------------------------------

def call_llm(client: OpenAI, messages: list, context: str = "") -> str:
    """Call OpenAI and return the text response."""
    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            temperature=0.2,
            max_tokens=4096,
            response_format={"type": "json_object"},
        )
        return resp.choices[0].message.content
    except Exception as e:
        print(f"  [LLM error] {e}", file=sys.stderr)
        return "{}"


def parse_json_response(text: str) -> dict:
    """Parse JSON from LLM response, stripping any markdown fences."""
    # Strip ```json ... ``` fences
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        print(f"  [JSON parse error] {e}\n  Raw: {text[:300]}", file=sys.stderr)
        return {}


# ---------------------------------------------------------------------------
# Observation formatter
# ---------------------------------------------------------------------------

def format_observation(obs: dict) -> str:
    """Convert the observation dict into a readable string for the LLM."""
    prof = obs.get("profile_report", {})
    lines = [
        f"=== TASK: {obs.get('task_id', '?')} ({obs.get('task_difficulty', '?')}) ===",
        "",
        "DESCRIPTION:",
        obs.get("task_description", ""),
        "",
        "SOURCE CODE:",
        "```c",
        obs.get("source_code", ""),
        "```",
        "",
        "PERFORMANCE PROFILE:",
        f"  Baseline execution time: {prof.get('baseline_time_ms', 0):.1f} ms",
        "",
        "  Hot functions:",
    ]

    for fn in prof.get("hot_functions", []):
        lines.append(f"    {fn.get('name', '?')}: {fn.get('time_pct', 0):.1f}% of time, "
                     f"called {fn.get('call_count', 0)} times")

    cs = prof.get("cache_stats", {})
    lines += [
        "",
        "  Cache statistics (Valgrind cachegrind):",
        f"    L1 data miss rate:  {cs.get('l1_data_miss_rate_pct', 0):.1f}%",
        f"    L2 miss rate:       {cs.get('l2_miss_rate_pct', 0):.1f}%",
        f"    LLC miss count:     {cs.get('llc_miss_count', 0):,}",
        f"    Total D-refs:       {cs.get('total_d_refs', 0):,}",
    ]

    ms = prof.get("memory_stats", {})
    lines += [
        "",
        "  Memory statistics:",
        f"    Heap allocations:   {ms.get('total_heap_allocations', 0):,}",
        f"    Bytes allocated:    {ms.get('total_bytes_allocated', 0):,}",
        f"    Allocation hotspot: {ms.get('allocation_hotspot', 'N/A')}",
    ]

    fg = prof.get("flamegraph_ascii", "")
    if fg:
        lines += ["", "  Flamegraph:", fg]

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Episode runner
# ---------------------------------------------------------------------------

def run_episode(client: OpenAI, task_id: str) -> dict:
    """Run a complete episode and return the result dict."""
    print(f"\n{'='*60}")
    print(f"  TASK: {task_id}")
    print(f"{'='*60}")

    session_id = str(uuid.uuid4())
    history: List[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    total_reward = 0.0
    episode_log = {"task_id": task_id, "steps": [], "total_reward": 0.0}

    # ---- Step 0: reset -----------------------------------------------
    print("  [1/3] Resetting environment...")
    reset_resp = post("/reset", {"task_id": task_id}, session_id)
    obs = reset_resp["observation"]

    obs_text = format_observation(obs)
    history.append({"role": "user", "content": ANALYSIS_PROMPT.format(observation=obs_text)})

    # ---- Step 1: analysis --------------------------------------------
    print("  [2/3] Requesting bottleneck analysis from LLM...")
    analysis_text = call_llm(client, history)
    analysis_data = parse_json_response(analysis_text)

    if not analysis_data.get("action_type"):
        analysis_data["action_type"] = "analysis"
    if "bottleneck_type" not in analysis_data:
        analysis_data["bottleneck_type"] = "unknown"
    if "root_cause" not in analysis_data:
        analysis_data["root_cause"] = "Not identified"
    if "optimization_strategy" not in analysis_data:
        analysis_data["optimization_strategy"] = "Not specified"
    if "hot_functions" not in analysis_data:
        analysis_data["hot_functions"] = []

    step1_resp = post("/step", analysis_data, session_id)
    r1 = step1_resp["reward"]
    total_reward += r1["total"]

    print(f"       Identified: {analysis_data.get('bottleneck_type')} "
          f"| Diagnostic score: {r1.get('diagnostic_score', 0):.2f}")

    episode_log["steps"].append({
        "phase": "analysis",
        "bottleneck_type": analysis_data.get("bottleneck_type"),
        "reward": r1["total"],
    })

    history.append({"role": "assistant", "content": analysis_text})
    feedback = step1_resp["observation"].get("analysis_feedback", "")
    history.append({
        "role": "user",
        "content": OPTIMIZATION_PROMPT.format(feedback=feedback),
    })

    # ---- Step 2: optimization ----------------------------------------
    print("  [3/3] Requesting optimized code from LLM...")
    opt_text = call_llm(client, history)
    opt_data = parse_json_response(opt_text)

    if not opt_data.get("action_type"):
        opt_data["action_type"] = "optimization"
    if not opt_data.get("optimized_code"):
        opt_data["optimized_code"] = obs.get("source_code", "")  # fallback: unchanged
    if not opt_data.get("predicted_speedup"):
        opt_data["predicted_speedup"] = 1.0

    step2_resp = post("/step", opt_data, session_id)
    r2 = step2_resp["reward"]
    total_reward += r2["total"]
    done = step2_resp["done"]

    speedup = r2.get("speedup_achieved") or 0.0
    print(f"       Speedup: {speedup:.2f}x | Performance score: {r2.get('performance_score', 0):.2f}")
    print(f"       Compiled: {r2.get('compilation_score', 0) > 0} | "
          f"Tests: {r2.get('correctness_score', 0) > 0}")

    episode_log["steps"].append({
        "phase": "optimization",
        "speedup_achieved": speedup,
        "reward": r2["total"],
        "compiled": r2.get("compilation_score", 0) > 0,
        "tests_passed": r2.get("correctness_score", 0) > 0,
    })

    history.append({"role": "assistant", "content": opt_text})

    # ---- Step 3: refinement (if needed and not done) -----------------
    if not done:
        exec_result = step2_resp["observation"].get("execution_result", {})
        history.append({
            "role": "user",
            "content": REFINEMENT_PROMPT.format(
                speedup=speedup,
                target=obs.get("task_description", "").split("≥")[-1].split("×")[0].strip() or "?",
                result=json.dumps(exec_result, indent=2),
            ),
        })

        print("       Performance below threshold — requesting refinement...")
        ref_text = call_llm(client, history)
        ref_data = parse_json_response(ref_text)

        if not ref_data.get("action_type"):
            ref_data["action_type"] = "refinement"
        if not ref_data.get("optimized_code"):
            ref_data["optimized_code"] = opt_data.get("optimized_code", "")
        if not ref_data.get("changes_made"):
            ref_data["changes_made"] = "Minor improvements"

        step3_resp = post("/step", ref_data, session_id)
        r3 = step3_resp["reward"]
        total_reward += r3["total"]

        new_speedup = r3.get("speedup_achieved") or speedup
        print(f"       Refined speedup: {new_speedup:.2f}x | Bonus: {r3['total']:.3f}")

        episode_log["steps"].append({
            "phase": "refinement",
            "speedup_achieved": new_speedup,
            "reward": r3["total"],
        })

    episode_log["total_reward"] = round(total_reward, 4)
    print(f"\n  ✓ Episode complete. Total reward: {total_reward:.4f} / 1.0")
    return episode_log


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="PGO-OpenEnv baseline agent")
    parser.add_argument("--task",  default=None, help="Single task to run (default: all)")
    parser.add_argument("--model", default=MODEL, help=f"OpenAI model (default: {MODEL})")
    parser.add_argument("--url",   default=ENV_URL, help="Environment URL")
    parser.add_argument("--out",   default="baseline_results.json", help="Output JSON file")
    args = parser.parse_args()

    global MODEL, ENV_URL
    MODEL   = args.model
    ENV_URL = args.url

    if not API_KEY:
        print("ERROR: OPENAI_API_KEY not set.", file=sys.stderr)
        sys.exit(1)

    client = OpenAI(api_key=API_KEY)

    # Check environment is up
    try:
        health = get("/health")
        print(f"Environment healthy: {health}")
    except Exception as e:
        print(f"ERROR: Cannot reach environment at {ENV_URL}: {e}", file=sys.stderr)
        sys.exit(1)

    # Determine which tasks to run
    tasks_resp = get("/tasks")
    all_tasks = list(tasks_resp.keys())

    if args.task:
        if args.task not in all_tasks:
            print(f"ERROR: Unknown task '{args.task}'. Available: {all_tasks}", file=sys.stderr)
            sys.exit(1)
        tasks_to_run = [args.task]
    else:
        tasks_to_run = all_tasks

    # Run all tasks
    results = []
    for task_id in tasks_to_run:
        try:
            result = run_episode(client, task_id)
            results.append(result)
        except Exception as e:
            print(f"  ERROR running task {task_id}: {e}", file=sys.stderr)
            results.append({"task_id": task_id, "error": str(e), "total_reward": 0.0})

    # Aggregate
    total = sum(r.get("total_reward", 0) for r in results)
    avg   = total / len(results) if results else 0.0

    print(f"\n{'='*60}")
    print(f"  BASELINE RESULTS")
    print(f"{'='*60}")
    for r in results:
        print(f"  {r['task_id']:<25} {r.get('total_reward', 0):.4f}")
    print(f"  {'AVERAGE':<25} {avg:.4f}")
    print(f"  {'TOTAL':<25} {total:.4f}")

    output = {
        "model": MODEL,
        "env_url": ENV_URL,
        "results": results,
        "aggregate": {
            "total_reward": round(total, 4),
            "avg_reward":   round(avg, 4),
            "n_tasks":      len(results),
        },
    }

    with open(args.out, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n  Results saved to: {args.out}")


if __name__ == "__main__":
    main()
