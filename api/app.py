"""
api/app.py
==========
FastAPI server exposing the PGO environment via REST.

Endpoints:
  POST /reset              → start a new episode
  POST /step               → submit an action
  GET  /state              → inspect current episode state
  GET  /tasks              → list available tasks
  GET  /health             → liveness probe
  GET  /                   → Swagger-style landing page (HTML)

Session management:
  Each client session is identified by a session_id (UUID) passed as a
  query parameter. Sessions are stored in-process (dict). For production
  you would use Redis, but for a hackathon demo this is sufficient.

Concurrency:
  The environment uses subprocess to compile/run C code. Each session
  gets its own temp directory, so sessions are isolated.

HuggingFace Spaces:
  Exposes on port 7860 (HF default). The Dockerfile sets PORT=7860.
"""

from __future__ import annotations

import uuid
from typing import Dict, Optional

from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

_PLAYGROUND_HTML = Path(__file__).parent / "playground.html"

# Env imports
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env.models import (
    AnalysisAction,
    EpisodeState,
    OptimizationAction,
    PGOObservation,
    PGOReward,
    RefinementAction,
)
from env.pgo_env import PGOEnv
from env.tasks import TASKS


# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = FastAPI(
    title="PGO-OpenEnv",
    description=(
        "Profile-Guided Optimization environment for LLM agents. "
        "Agents analyze C performance profiles and write optimized source code."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-process session store: session_id → PGOEnv instance
SESSIONS: Dict[str, PGOEnv] = {}
MAX_SESSIONS = 50  # evict oldest after this


def _get_or_create_session(session_id: Optional[str]) -> tuple[str, PGOEnv]:
    if session_id and session_id in SESSIONS:
        return session_id, SESSIONS[session_id]

    new_id = session_id or str(uuid.uuid4())
    if len(SESSIONS) >= MAX_SESSIONS:
        # Evict oldest
        oldest = next(iter(SESSIONS))
        SESSIONS.pop(oldest)
    env = PGOEnv()
    SESSIONS[new_id] = env
    return new_id, env


# ---------------------------------------------------------------------------
# Request/response wrappers
# ---------------------------------------------------------------------------

class ResetRequest(BaseModel):
    task_id: str = "cache_thrash"


class StepRequest(BaseModel):
    """
    A step request contains ONE of the three action types.
    Set action_type to 'analysis', 'optimization', or 'refinement'.

    Example — analysis:
        {
          "action_type": "analysis",
          "hot_functions": ["matrix_multiply"],
          "bottleneck_type": "cache_miss",
          "root_cause": "Column-major B access in row-major layout...",
          "optimization_strategy": "Reorder loops to i,k,j..."
        }

    Example — optimization:
        {
          "action_type": "optimization",
          "optimized_code": "#include <stdio.h>\\n...",
          "predicted_speedup": 5.0,
          "explanation": "Reordered to ikj loop order..."
        }

    Example — refinement:
        {
          "action_type": "refinement",
          "optimized_code": "#include <stdio.h>\\n...",
          "changes_made": "Added loop tiling for better cache blocking..."
        }
    """
    action_type: str
    # Analysis fields
    hot_functions: Optional[list] = None
    bottleneck_type: Optional[str] = None
    root_cause: Optional[str] = None
    optimization_strategy: Optional[str] = None
    # Optimization fields
    optimized_code: Optional[str] = None
    predicted_speedup: Optional[float] = None
    explanation: Optional[str] = None
    # Refinement fields
    changes_made: Optional[str] = None


class StepResponse(BaseModel):
    session_id: str
    observation: PGOObservation
    reward: PGOReward
    done: bool
    info: dict


class ResetResponse(BaseModel):
    session_id: str
    observation: PGOObservation


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/play", response_class=HTMLResponse, include_in_schema=False)
async def playground():
    """Interactive playground — play as the RL agent in your browser."""
    if _PLAYGROUND_HTML.exists():
        return HTMLResponse(_PLAYGROUND_HTML.read_text())
    return HTMLResponse("<h1>Playground not found</h1>")


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def landing():
    return LANDING_HTML


@app.get("/health")
async def health():
    return {"status": "ok", "sessions": len(SESSIONS)}


@app.get("/tasks")
async def list_tasks():
    """List all available tasks with their metadata."""
    return {
        tid: {
            "difficulty": t.difficulty.value,
            "description": t.description[:200] + "...",
            "target_speedup": t.target_speedup,
            "hint": t.hint,
        }
        for tid, t in TASKS.items()
    }


@app.post("/reset", response_model=ResetResponse)
async def reset(
    body: ResetRequest,
    session_id: Optional[str] = Query(None, description="Reuse an existing session"),
):
    """
    Start a new episode.

    Pass task_id = one of:
      - cache_thrash    (easy)
      - malloc_hotpath  (medium)
      - quadratic_search (hard)
    """
    sid, env = _get_or_create_session(session_id)
    try:
        obs = env.reset(task_id=body.task_id)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    return ResetResponse(session_id=sid, observation=obs)


@app.post("/step", response_model=StepResponse)
async def step(
    body: StepRequest,
    session_id: str = Query(..., description="Session ID from /reset"),
):
    """
    Submit an agent action and receive (observation, reward, done, info).

    Actions must be submitted in order:
      1. analysis      → identify the bottleneck
      2. optimization  → submit optimized C source code
      3. refinement    → (optional) refine if performance is poor
    """
    if session_id not in SESSIONS:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found. Call /reset first.")

    env = SESSIONS[session_id]

    # Build the typed action from the request
    try:
        action = _build_action(body)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Invalid action: {e}")

    try:
        obs, reward, done, info = env.step(action)
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Environment error: {e}")

    return StepResponse(
        session_id=session_id,
        observation=obs,
        reward=reward,
        done=done,
        info=info,
    )


@app.get("/state", response_model=EpisodeState)
async def get_state(
    session_id: str = Query(..., description="Session ID from /reset"),
):
    """Return the current internal state of the episode (for debugging)."""
    if session_id not in SESSIONS:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    return SESSIONS[session_id].state()


# ---------------------------------------------------------------------------
# Action builder helper
# ---------------------------------------------------------------------------

def _build_action(body: StepRequest):
    from env.models import BottleneckType

    if body.action_type == "analysis":
        return AnalysisAction(
            action_type="analysis",
            hot_functions=body.hot_functions or [],
            bottleneck_type=BottleneckType(body.bottleneck_type or "unknown"),
            root_cause=body.root_cause or "Not specified",
            optimization_strategy=body.optimization_strategy or "Not specified",
        )
    elif body.action_type == "optimization":
        if not body.optimized_code:
            raise ValueError("optimized_code is required for optimization action")
        return OptimizationAction(
            action_type="optimization",
            optimized_code=body.optimized_code,
            predicted_speedup=body.predicted_speedup or 1.0,
            explanation=body.explanation or "",
        )
    elif body.action_type == "refinement":
        if not body.optimized_code:
            raise ValueError("optimized_code is required for refinement action")
        return RefinementAction(
            action_type="refinement",
            optimized_code=body.optimized_code,
            changes_made=body.changes_made or "No explanation provided",
        )
    else:
        raise ValueError(f"Unknown action_type: '{body.action_type}'. Use: analysis, optimization, refinement")


# ---------------------------------------------------------------------------
# Landing page HTML (shown at GET /)
# ---------------------------------------------------------------------------

LANDING_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>PGO-OpenEnv</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Fraunces:ital,wght@0,300;0,700;1,300&display=swap');

  :root {
    --bg: #0a0e17;
    --surface: #111827;
    --border: #1f2d45;
    --accent: #00d4ff;
    --accent2: #ff6b35;
    --green: #00ff9f;
    --text: #c9d8f0;
    --muted: #4a6080;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: var(--bg);
    color: var(--text);
    font-family: 'JetBrains Mono', monospace;
    line-height: 1.6;
    min-height: 100vh;
    padding: 2rem;
  }
  .header {
    border-bottom: 1px solid var(--border);
    padding-bottom: 2rem;
    margin-bottom: 2rem;
  }
  .title {
    font-family: 'Fraunces', serif;
    font-size: 2.8rem;
    font-weight: 700;
    color: var(--accent);
    letter-spacing: -1px;
  }
  .subtitle {
    font-size: 0.85rem;
    color: var(--muted);
    margin-top: 0.5rem;
  }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 1.5rem; }
  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 1.5rem;
  }
  .card-title {
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 2px;
    color: var(--accent);
    margin-bottom: 1rem;
  }
  .endpoint {
    display: flex;
    align-items: baseline;
    gap: 0.75rem;
    padding: 0.6rem 0;
    border-bottom: 1px solid var(--border);
  }
  .endpoint:last-child { border-bottom: none; }
  .method {
    font-size: 0.7rem;
    padding: 0.15rem 0.5rem;
    border-radius: 3px;
    font-weight: 700;
  }
  .get  { background: #0d3349; color: var(--accent); }
  .post { background: #1a2d1a; color: var(--green); }
  .path { color: var(--text); font-size: 0.85rem; }
  .desc { font-size: 0.75rem; color: var(--muted); margin-left: auto; }
  .task-badge {
    display: inline-block;
    padding: 0.2rem 0.6rem;
    border-radius: 20px;
    font-size: 0.7rem;
    margin: 0.2rem;
  }
  .easy   { background: #0d2e1a; color: var(--green); border: 1px solid var(--green); }
  .medium { background: #2d2200; color: #ffaa00; border: 1px solid #ffaa00; }
  .hard   { background: #2d0d0d; color: var(--accent2); border: 1px solid var(--accent2); }
  .flow {
    font-size: 0.78rem;
    color: var(--muted);
    border-left: 2px solid var(--border);
    padding-left: 1rem;
    margin-top: 0.5rem;
  }
  .flow .step { color: var(--text); margin: 0.3rem 0; }
  .flow .step span { color: var(--green); }
  a { color: var(--accent); text-decoration: none; }
  a:hover { text-decoration: underline; }
  .footer { margin-top: 2rem; font-size: 0.7rem; color: var(--muted); }
</style>
</head>
<body>
<div class="header">
  <div class="title">PGO-OpenEnv</div>
  <div class="subtitle">Profile-Guided Optimization · LLM Agent Evaluation Environment · OpenEnv Compatible</div>
</div>

<div class="grid">
  <div class="card">
    <div class="card-title">API Endpoints</div>
    <div class="endpoint">
      <span class="method post">POST</span>
      <span class="path">/reset</span>
      <span class="desc">Start a new episode</span>
    </div>
    <div class="endpoint">
      <span class="method post">POST</span>
      <span class="path">/step</span>
      <span class="desc">Submit an action</span>
    </div>
    <div class="endpoint">
      <span class="method get">GET</span>
      <span class="path">/state</span>
      <span class="desc">Inspect episode state</span>
    </div>
    <div class="endpoint">
      <span class="method get">GET</span>
      <span class="path">/tasks</span>
      <span class="desc">List tasks</span>
    </div>
    <div class="endpoint">
      <span class="method get">GET</span>
      <span class="path">/play</span>
      <span class="desc">🎮 Human playground</span>
    </div>
    <div class="endpoint">
      <span class="method get">GET</span>
      <span class="path">/docs</span>
      <span class="desc">Interactive Swagger UI</span>
    </div>
  </div>

  <div class="card">
    <div class="card-title">Tasks</div>
    <div style="margin-bottom:0.5rem">
      <span class="task-badge easy">EASY</span>
      <span style="font-size:0.82rem"> cache_thrash — fix cache-unfriendly matrix multiply</span>
    </div>
    <div style="margin-bottom:0.5rem">
      <span class="task-badge medium">MEDIUM</span>
      <span style="font-size:0.82rem"> malloc_hotpath — eliminate malloc from sort loop</span>
    </div>
    <div>
      <span class="task-badge hard">HARD</span>
      <span style="font-size:0.82rem"> quadratic_search — O(n²) + linked-list → O(n)</span>
    </div>
  </div>

  <div class="card">
    <div class="card-title">Episode Flow</div>
    <div class="flow">
      <div class="step">1. <span>POST /reset</span> → receive source code + profile</div>
      <div class="step">2. <span>POST /step</span> (analysis) → diagnose bottleneck → +0.10</div>
      <div class="step">3. <span>POST /step</span> (optimization) → submit C code → +0.90</div>
      <div class="step">4. <span>POST /step</span> (refinement, optional) → improve → +bonus</div>
    </div>
  </div>

  <div class="card">
    <div class="card-title">Quick Start</div>
    <div style="font-size:0.78rem; color: var(--muted)">
      Explore the interactive API at <a href="/docs">/docs</a><br><br>
      Run the baseline agent:<br>
      <span style="color: var(--accent)">python baseline/agent.py --task cache_thrash</span><br><br>
      Validate the environment:<br>
      <span style="color: var(--accent)">openenv validate openenv.yaml</span>
    </div>
  </div>
</div>

<div class="footer">
  PGO-OpenEnv · ScalerxOpenEnv Hackathon · metaxpytorchxsst track
</div>
</body>
</html>
"""