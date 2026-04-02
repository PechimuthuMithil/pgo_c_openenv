"""
inference.py
============
Hackathon-compliant inference script for PGO-OpenEnv.

STDOUT FORMAT (mandatory, do not change):
  [START] task=<task_name> env=<benchmark> model=<model_name>
  [STEP]  step=<n> action=<action_str> reward=<0.00> done=<true|false> error=<msg|null>
  [END]   success=<true|false> steps=<n> rewards=<r1,r2,...,rn>

ENVIRONMENT VARIABLES:
  API_BASE_URL   LLM endpoint  (default: https://router.huggingface.co/v1)
  MODEL_NAME     Model ID      (default: Qwen/Qwen2.5-72B-Instruct)
  HF_TOKEN       API key       (required)
  PGO_ENV_URL    Environment URL (default: http://localhost:7860)
  PGO_TASK       Single task to run, or "all" (default: all)

EPISODE STRUCTURE (3 steps):
  Step 1 — AnalysisAction:    Identify the bottleneck type and root cause
  Step 2 — OptimizationAction: Submit optimized C source code
  Step 3 — RefinementAction:  (only if step 2 performance < threshold)
"""

import asyncio
import json
import os
import textwrap
import uuid
from typing import List, Optional

import httpx
from openai import OpenAI

# ---------------------------------------------------------------------------
# Configuration (all from env vars)
# ---------------------------------------------------------------------------

API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME   = os.getenv("MODEL_NAME",   "Qwen/Qwen2.5-72B-Instruct")
HF_TOKEN     = os.getenv("HF_TOKEN")    or os.getenv("OPENAI_API_KEY", "")
PGO_ENV_URL  = os.getenv("PGO_ENV_URL", "http://localhost:7860")
PGO_TASK     = os.getenv("PGO_TASK",    "all")
BENCHMARK    = "pgo-openenv"

# Episode settings
MAX_STEPS          = 3        # analysis + optimization + refinement
TEMPERATURE        = 0.1      # low temp for deterministic code generation
MAX_TOKENS_ANALYSIS = 512
MAX_TOKENS_CODE    = 3000
SUCCESS_THRESHOLD  = 0.5      # total_reward >= 0.5 counts as success

# ---------------------------------------------------------------------------
# Logging helpers — MANDATORY FORMAT
# ---------------------------------------------------------------------------

def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    # Collapse action to single line, max 120 chars
    action_str = action.replace("\n", "\\n").replace("\r", "")[:120]
    error_val  = error.replace("\n", " ")[:80] if error else "null"
    print(
        f"[STEP] step={step} action={action_str!r} "
        f"reward={reward:.2f} done={str(done).lower()} error={error_val}",
        flush=True,
    )


def log_end(success: bool, steps: int, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(
        f"[END] success={str(success).lower()} steps={steps} rewards={rewards_str}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Environment REST client
# ---------------------------------------------------------------------------

class PGOEnvClient:
    """Thin async HTTP client wrapping the PGO-OpenEnv REST API."""

    def __init__(self, base_url: str):
        self.base_url   = base_url.rstrip("/")
        self.session_id: Optional[str] = None

    async def reset(self, task_id: str) -> dict:
        async with httpx.AsyncClient(timeout=120) as client:
            r = await client.post(
                f"{self.base_url}/reset",
                json={"task_id": task_id},
            )
            r.raise_for_status()
            data = r.json()
            self.session_id = data["session_id"]
            return data

    async def step(self, action: dict) -> dict:
        if not self.session_id:
            raise RuntimeError("Call reset() first")
        async with httpx.AsyncClient(timeout=180) as client:
            r = await client.post(
                f"{self.base_url}/step?session_id={self.session_id}",
                json=action,
            )
            r.raise_for_status()
            return r.json()

    async def state(self) -> dict:
        async with httpx.AsyncClient(timeout=30) as client:
            r = await client.get(
                f"{self.base_url}/state?session_id={self.session_id}"
            )
            r.raise_for_status()
            return r.json()

    async def health(self) -> dict:
        async with httpx.AsyncClient(timeout=10) as client:
            r = await client.get(f"{self.base_url}/health")
            r.raise_for_status()
            return r.json()


# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------

def _fmt_profile(obs: dict) -> str:
    """Format the profile report into a concise prompt section."""
    pr = obs.get("profile_report", {})
    lat = pr.get("latency", {})
    ctr = pr.get("counters", {})

    hot = "\n".join(
        f"    {h['name']}: {h['time_pct']:.1f}% of time, called {h['call_count']}×"
        for h in pr.get("hot_functions", [])
    )

    return textwrap.dedent(f"""
        TASK: {obs['task_id']} ({obs['task_difficulty']})
        DESCRIPTION: {obs['task_description']}

        === LATENCY DISTRIBUTION ({lat.get('n_runs','?')} runs) ===
        p50={lat.get('p50_ms',0):.1f}ms  p90={lat.get('p90_ms',0):.1f}ms
        p99={lat.get('p99_ms',0):.1f}ms  mean={lat.get('mean_ms',0):.1f}ms
        p99/p50 ratio: {lat.get('p99_p50_ratio',0):.3f}

        === HARDWARE COUNTERS (source: {ctr.get('source','?')}) ===
        IPC:              {ctr.get('ipc',0):.3f}  (stall%: {ctr.get('stall_cycles_pct',0):.1f}%)
        L1 miss rate:     {ctr.get('l1_miss_rate_pct',0):.1f}%
        LLC miss rate:    {ctr.get('llc_miss_rate_pct',0):.1f}%
        LLC misses:       {ctr.get('llc_misses',0):,}
        Branch miss rate: {ctr.get('branch_miss_rate_pct',0):.1f}%
        Est. mem BW:      {ctr.get('memory_bandwidth_est_mbs',0):.0f} MB/s

        === HOT FUNCTIONS ===
    {hot}

        === FLAMEGRAPH ===
    {pr.get('flamegraph_ascii','')}

        === SOURCE CODE ===
    ```c
    {obs.get('source_code','')}
    ```
    """).strip()


SYSTEM_PROMPT = textwrap.dedent("""
    You are an expert C performance engineer.
    You will analyse performance profiles and write optimized C source code.

    Rules:
    - You receive the source code and profiling data (latency p50/p99, IPC, cache stats, flamegraph)
    - Respond with ONLY a valid JSON object — no prose, no markdown fences
    - Optimized code must compile with: clang -O0 -g source.c -lm
    - Preserve exact output semantics (same checksum/sort result/count)
    - Do NOT use OpenMP, SIMD intrinsics, or compiler builtins
""").strip()


def _analysis_prompt(obs: dict) -> str:
    profile_text = _fmt_profile(obs)
    return textwrap.dedent(f"""
        Analyse the performance profile and identify the primary bottleneck.

        {profile_text}

        Respond with ONLY this JSON (no markdown):
        {{
          "action_type": "analysis",
          "hot_functions": ["<function_name>"],
          "bottleneck_type": "<one of: cache_miss | memory_alloc | algorithmic_complexity | branch_misprediction | io_bound | false_sharing | unknown>",
          "root_cause": "<detailed technical explanation referencing specific metrics>",
          "optimization_strategy": "<concrete plan to fix the bottleneck>"
        }}
    """).strip()


def _optimization_prompt(obs: dict) -> str:
    feedback = obs.get("analysis_feedback", "No feedback available.")
    profile_text = _fmt_profile(obs)
    return textwrap.dedent(f"""
        Analysis feedback: {feedback}

        Now write the complete optimized C source file.

        {profile_text}

        Important:
        - Return the COMPLETE C source file (not a diff or snippet)
        - Must compile with: clang -O0 -g source.c -lm
        - The function signature and output must be identical to the original
        - Estimate your expected speedup realistically

        Respond with ONLY this JSON (no markdown):
        {{
          "action_type": "optimization",
          "optimized_code": "<complete C source as a single string with \\n for newlines>",
          "predicted_speedup": <float, e.g. 4.5>,
          "explanation": "<what specific changes you made and why they help>"
        }}
    """).strip()


def _refinement_prompt(obs: dict) -> str:
    exec_result = obs.get("execution_result", {})
    speedup = exec_result.get("speedup_achieved", 0) or 0
    target  = exec_result.get("target_speedup", 0) or 0
    return textwrap.dedent(f"""
        Your previous submission achieved {speedup:.2f}× speedup (target: {target}×).
        Execution result: {json.dumps(exec_result, indent=2)}

        Profile: {_fmt_profile(obs)}

        Analyse what is still slow and improve the code further.

        Respond with ONLY this JSON (no markdown):
        {{
          "action_type": "refinement",
          "optimized_code": "<improved complete C source>",
          "changes_made": "<specific changes vs previous version>"
        }}
    """).strip()


# ---------------------------------------------------------------------------
# LLM call
# ---------------------------------------------------------------------------

def call_llm(client: OpenAI, user_prompt: str, max_tokens: int) -> dict:
    """
    Call the LLM and parse the JSON response.
    Returns the parsed dict, or a best-effort fallback dict on failure.
    """
    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system",  "content": SYSTEM_PROMPT},
                {"role": "user",    "content": user_prompt},
            ],
            temperature=TEMPERATURE,
            max_tokens=max_tokens,
            stream=False,
        )
        text = (completion.choices[0].message.content or "").strip()
        # Strip accidental markdown fences
        if text.startswith("```"):
            lines = text.splitlines()
            text  = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
        return json.loads(text)
    except json.JSONDecodeError as e:
        print(f"[DEBUG] JSON parse error: {e}", flush=True)
        return {}
    except Exception as e:
        print(f"[DEBUG] LLM error: {e}", flush=True)
        return {}


# ---------------------------------------------------------------------------
# Episode runner (one task)
# ---------------------------------------------------------------------------

async def run_episode(
    llm_client: OpenAI,
    env_client: PGOEnvClient,
    task_id: str,
) -> tuple[float, int, List[float], bool]:
    """
    Run one full episode.
    Returns: (total_reward, steps_taken, reward_list, success)
    """
    log_start(task=task_id, env=BENCHMARK, model=MODEL_NAME)

    rewards:     List[float] = []
    steps_taken: int         = 0
    error_msg:   Optional[str] = None

    try:
        # ---- reset -------------------------------------------------------
        reset_data = await env_client.reset(task_id)
        obs        = reset_data["observation"]

        # ---- step 1: analysis --------------------------------------------
        steps_taken += 1
        analysis_json = call_llm(llm_client, _analysis_prompt(obs), MAX_TOKENS_ANALYSIS)

        # Defensive defaults
        action_1 = {
            "action_type":           analysis_json.get("action_type", "analysis"),
            "hot_functions":         analysis_json.get("hot_functions", []),
            "bottleneck_type":       analysis_json.get("bottleneck_type", "unknown"),
            "root_cause":            analysis_json.get("root_cause", "Not identified"),
            "optimization_strategy": analysis_json.get("optimization_strategy", "Not specified"),
        }
        # Enforce minimum string lengths required by Pydantic
        if len(action_1["root_cause"]) < 20:
            action_1["root_cause"] = "Bottleneck not clearly identified from profile data."
        if len(action_1["optimization_strategy"]) < 20:
            action_1["optimization_strategy"] = "Strategy not determined from profile analysis."

        step1_data = await env_client.step(action_1)
        r1   = step1_data["reward"]["total"]
        done = step1_data["done"]
        obs  = step1_data["observation"]

        rewards.append(r1)
        action_summary_1 = f"analysis:bottleneck={action_1['bottleneck_type']}"
        log_step(steps_taken, action_summary_1, r1, done, None)

        if done:
            raise StopIteration

        # ---- step 2: optimization ----------------------------------------
        steps_taken += 1
        opt_json = call_llm(llm_client, _optimization_prompt(obs), MAX_TOKENS_CODE)

        source_code   = opt_json.get("optimized_code", obs.get("source_code", ""))
        pred_speedup  = float(opt_json.get("predicted_speedup", 1.0))
        explanation   = opt_json.get("explanation", "No explanation provided")

        # Fallback: if LLM returned no code, send original (gets partial credit)
        if not source_code or len(source_code) < 50:
            source_code = obs.get("source_code", "")

        action_2 = {
            "action_type":      "optimization",
            "optimized_code":   source_code,
            "predicted_speedup": pred_speedup,
            "explanation":      explanation if len(explanation) >= 20 else "Code optimized.",
        }

        step2_data = await env_client.step(action_2)
        r2   = step2_data["reward"]["total"]
        done = step2_data["done"]
        obs  = step2_data["observation"]
        exec_r = step2_data["reward"]

        rewards.append(r2)
        speedup_got = exec_r.get("speedup_achieved") or 0.0
        action_summary_2 = f"optimization:predicted={pred_speedup:.1f}x,got={speedup_got:.2f}x"
        log_step(steps_taken, action_summary_2, r2, done, None)

        if done:
            raise StopIteration

        # ---- step 3: refinement (only if not done) -----------------------
        steps_taken += 1
        ref_json = call_llm(llm_client, _refinement_prompt(obs), MAX_TOKENS_CODE)

        ref_code    = ref_json.get("optimized_code", source_code)
        changes     = ref_json.get("changes_made", "Further optimizations applied.")
        if not ref_code or len(ref_code) < 50:
            ref_code = source_code

        action_3 = {
            "action_type":    "refinement",
            "optimized_code": ref_code,
            "changes_made":   changes if len(changes) >= 20 else "Further optimizations applied.",
        }

        step3_data = await env_client.step(action_3)
        r3   = step3_data["reward"]["total"]
        done = step3_data["done"]

        rewards.append(r3)
        log_step(steps_taken, "refinement:improved_code", r3, done, None)

    except StopIteration:
        pass  # episode terminated early — normal
    except Exception as e:
        error_msg = str(e)
        print(f"[DEBUG] Episode error: {error_msg}", flush=True)
        if not rewards:
            rewards.append(0.0)

    total   = round(sum(rewards), 4)
    success = total >= SUCCESS_THRESHOLD
    log_end(success=success, steps=steps_taken, rewards=rewards)
    return total, steps_taken, rewards, success


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def main() -> None:
    if not HF_TOKEN:
        print("[ERROR] Set HF_TOKEN or OPENAI_API_KEY environment variable.", flush=True)
        return

    llm_client = OpenAI(base_url=API_BASE_URL, api_key=HF_TOKEN)
    env_client = PGOEnvClient(PGO_ENV_URL)

    # Health check
    try:
        health = await env_client.health()
        print(f"[DEBUG] Environment healthy: {health}", flush=True)
    except Exception as e:
        print(f"[ERROR] Cannot reach environment at {PGO_ENV_URL}: {e}", flush=True)
        return

    # Discover tasks
    async with httpx.AsyncClient(timeout=10) as client:
        r = await client.get(f"{PGO_ENV_URL}/tasks")
        all_tasks = list(r.json().keys())

    tasks_to_run = all_tasks if PGO_TASK == "all" else [PGO_TASK]

    # Run episodes
    results = []
    for task_id in tasks_to_run:
        total, steps, rewards, success = await run_episode(llm_client, env_client, task_id)
        results.append({
            "task_id": task_id,
            "total_reward": total,
            "steps": steps,
            "success": success,
        })
        print(f"[DEBUG] {task_id}: reward={total:.4f} success={success}", flush=True)

    # Summary
    avg = sum(r["total_reward"] for r in results) / len(results) if results else 0.0
    print(f"[DEBUG] ===== SUMMARY =====", flush=True)
    for r in results:
        print(f"[DEBUG]   {r['task_id']:<25} reward={r['total_reward']:.4f}  success={r['success']}", flush=True)
    print(f"[DEBUG]   {'AVERAGE':<25} reward={avg:.4f}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())