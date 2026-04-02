# ============================================================
#  PGO-OpenEnv Dockerfile
#  Target: HuggingFace Spaces (Docker runtime, port 7860)
# ============================================================
#
# Build stages:
#   1. deps  — install system packages (clang, valgrind)
#   2. app   — install Python deps and copy source
#
# Why clang and not gcc?
#   clang gives better error messages (clearer for the LLM agent to diagnose
#   compilation failures) and is the standard for LLVM-based work.
#
# Why valgrind?
#   We use valgrind --tool=cachegrind to simulate cache behaviour.
#   This requires NO kernel privileges and works inside a container.
#   The downside is ~10x slowdown, acceptable for small benchmarks.
#
# HuggingFace Spaces:
#   - Exposes port 7860 (required by HF)
#   - Runs as non-root user (HF requirement)
#   - Has ~16GB RAM, 2 vCPUs on free tier

FROM python:3.11-slim AS deps

# System packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    # C compiler
    clang \
    # Profiling tool (cache simulation)
    valgrind \
    # Standard build tools
    gcc \
    make \
    # For perf metrics (optional, may not have perf_event in container)
    linux-perf \
    # Process utilities
    procps \
    # For flamegraph generation
    perl \
    # Curl for healthchecks
    curl \
    && rm -rf /var/lib/apt/lists/*

# Verify clang and valgrind are available
RUN clang --version && valgrind --version

# ---- Python layer -------------------------------------------------------
FROM deps AS app

WORKDIR /app

# Install Python dependencies first (better Docker layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application source
COPY env/       ./env/
COPY api/       ./api/
COPY benchmarks/ ./benchmarks/
COPY baseline/  ./baseline/
COPY openenv.yaml .

# Create __init__.py files
RUN touch env/__init__.py api/__init__.py baseline/__init__.py

# Pre-compile benchmark files to catch any C syntax errors at build time
RUN clang -O0 -g -o /tmp/check_task1 benchmarks/task1_cache.c -lm && echo "task1 OK" \
 && clang -O0 -g -o /tmp/check_task2 benchmarks/task2_alloc.c -lm && echo "task2 OK" \
 && clang -O0 -g -o /tmp/check_task3 benchmarks/task3_algo.c  -lm && echo "task3 OK"

# HuggingFace Spaces runs as non-root user (uid 1000)
# Create a user with write access to /tmp (for CExecutor temp dirs)
RUN useradd -m -u 1000 pgouser && chown -R pgouser:pgouser /app
USER pgouser

# Ensure /tmp is writable (it is by default, but explicit is good)
# The CExecutor creates per-episode temp dirs in /tmp/pgo_env_*

EXPOSE 7860

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:7860/health || exit 1

# Launch FastAPI server
CMD ["uvicorn", "api.app:app", \
     "--host", "0.0.0.0", \
     "--port", "7860", \
     "--workers", "1", \
     "--timeout-keep-alive", "120"]
