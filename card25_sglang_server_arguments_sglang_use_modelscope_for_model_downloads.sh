#!/bin/bash
# =============================================================================
# CARD 25 — SGLang Server Arguments: SGLANG_USE_MODELSCOPE for Model Downloads
# Category: Environment Variables - Model Sources
# Skill Level: Beginner
# Reference: https://docs.sglang.io/docs/references/environment_variables
# =============================================================================

# =============================================================================
# SECTION 1 — WHAT IS SGLANG_USE_MODELSCOPE? (ELI5)
# =============================================================================
#
# Imagine you want to borrow a book, and there are two libraries in town.
# Library H (Hugging Face) is the famous one, but the road there is bumpy
# and slow from your neighborhood. Library M (ModelScope) is closer and has
# a copy of the same book. You would rather borrow from Library M.
#
# SGLANG_USE_MODELSCOPE is the switch on the door. When you flip it to
# "true", SGLang walks to Library M (ModelScope) instead of Library H
# (Hugging Face) to fetch the model weights, then loads them the same way
# as always.
#
# So in code, that means you set one environment variable before launching
# the server, and SGLang downloads the model from ModelScope instead of HF.

# =============================================================================
# SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
# =============================================================================
#
# In regions where huggingface.co is slow or unreliable, downloads time out,
# retry storms waste bandwidth, and serving startup takes forever or fails.
# ModelScope mirrors many popular models with better regional throughput.
#
# BEFORE — default source (HF), slow/timeout in restricted regions:

# python -m sglang.launch_server --model-path Qwen/Qwen2.5-0.5B-Instruct
# # Download stalls or times out: "ConnectionError: huggingface.co ..."
# # Retries eat minutes; sometimes the file is only partially downloaded.

# AFTER — switch to ModelScope with one env var:

# export SGLANG_USE_MODELSCOPE=true
# python -m sglang.launch_server --model-path Qwen/Qwen2.5-0.5B-Instruct
# # SGLang resolves the same id from ModelScope; download completes quickly.

# What improved: same model id, faster and more reliable download in regions
# where ModelScope has better connectivity than Hugging Face.

# =============================================================================
# SECTION 3 — CORE MENTAL MODEL
# =============================================================================
#
# - SGLANG_USE_MODELSCOPE is a boolean env var (default false). When true,
#   the model loader routes through the ModelScope hub instead of HF Hub.
# - The model id stays the same for mirrored models (e.g., Qwen/Qwen2.5-*),
#   so switching sources does not require changing your launch command.
# - The variable is read at process start; export it BEFORE launching.
# - It only affects WHERE weights are fetched from, not how they run.
#
# Internal flow:
#
#   export SGLANG_USE_MODELSCOPE=true
#                |
#                v
#   launch_server --model-path Qwen/Qwen2.5-0.5B-Instruct
#                |
#                v
#   [loader checks env]  -> ModelScope hub
#                |
#                v
#   [download weights]  -> local cache  ->  [load into GPU]
#
# Common misconceptions:
# - "SGLANG_USE_MODELSCOPE changes the model." No. Same weights, different
#   download source.
# - "You must use a different model id." No. For mirrored models the id is
#   identical; only the source changes.
# - "It is a server flag like --host." No. It is an environment variable, so
#   you export it in the shell, not pass it after the command.

# =============================================================================
# SECTION 4 — APPLICATION SCENARIOS
# =============================================================================

# ---------------------------------------------------------------------------
# Scenario 4A — Fast dev loop on a regional workstation (data-processing)
# Problem: A data scientist in a region with poor HF connectivity wants to
# iterate on a small Qwen model without 10-minute download stalls.
# Why this fits: ModelScope mirrors Qwen models and serves them with better
# regional throughput, so dev loops stay snappy.
# ---------------------------------------------------------------------------

# Flip the source switch, then launch with the same id you would use on HF.
export SGLANG_USE_MODELSCOPE=true
python -m sglang.launch_server \
  --model-path Qwen/Qwen2.5-0.5B-Instruct \
  --host 127.0.0.1 \
  --port 8000
# Expected output:
# [launch_server] The server is fired up and ready to get rolling.
# (download progress lines come from ModelScope, not huggingface.co)

# ---------------------------------------------------------------------------
# Scenario 4B — Air-gapped enterprise mirror (web/API service)
# Problem: Acme Corp's on-prem cluster cannot reach huggingface.co at all
# (egress allow-list), but ModelScope is reachable via an internal proxy.
# Why this fits: routing downloads through ModelScope satisfies the network
# policy without code changes to the serving stack.
# ---------------------------------------------------------------------------

# Combine the source switch with the enterprise's proxy and a stable port.
export SGLANG_USE_MODELSCOPE=true
export HTTPS_PROXY=http://proxy.acme.internal:3128
python -m sglang.launch_server \
  --model-path Qwen/Qwen2.5-3B-Instruct \
  --host 0.0.0.0 \
  --port 8002 \
  --api-key acme-internal-key-2026
# Expected: server starts, weights downloaded from ModelScope via the proxy.
# curl -s http://0.0.0.0:8002/v1/models -H "Authorization: Bearer acme-internal-key-2026"

# ---------------------------------------------------------------------------
# Scenario 4C — CI runner with cold cache (CLI/automation)
# Problem: CI runners are ephemeral and start with an empty model cache; HF
# downloads from the runner's region are flaky and break the build.
# Why this fits: SGLANG_USE_MODELSCOPE makes the cold-cache download more
# reliable, and a fixed command keeps the pipeline reproducible.
# ---------------------------------------------------------------------------

# Pin the source in the CI script so every run behaves the same.
export SGLANG_USE_MODELSCOPE=true
export SGLANG_MODEL_CACHE_DIR=/cache/sglang  # keep cache off the ephemeral disk
MODEL_ID="Qwen/Qwen2.5-0.5B-Instruct"
python -m sglang.launch_server \
  --model-path "$MODEL_ID" \
  --host 127.0.0.1 \
  --port 9000 &
SERVER_PID=$!

# Health-gate the pipeline on readiness.
for i in $(seq 1 120); do
  curl -fs http://127.0.0.1:9000/health >/dev/null 2>&1 && break
  sleep 1
done
curl -s http://127.0.0.1:9000/v1/models
kill "$SERVER_PID" 2>/dev/null || true
# Expected output:
# [download from ModelScope...] 100%
# {"object":"list","data":[{"id":"Qwen/Qwen2.5-0.5B-Instruct", ...}]}

# ---------------------------------------------------------------------------
# Scenario 4D — Testing/debugging: confirm which source served the download
# Problem: QA wants to PROVE the env var took effect, not just trust it.
# Why this fits: a before/after timing check plus a cache inspection shows
# the source switched from HF to ModelScope.
# ---------------------------------------------------------------------------

# Without the switch: time the download from HF (may be slow/timeout).
unset SGLANG_USE_MODELSCOPE
time python -m sglang.launch_server --model-path Qwen/Qwen2.5-0.5B-Instruct --port 9100 &
PID_A=$!
sleep 5; kill $PID_A 2>/dev/null || true

# With the switch: time the download from ModelScope.
export SGLANG_USE_MODELSCOPE=true
time python -m sglang.launch_server --model-path Qwen/Qwen2.5-0.5B-Instruct --port 9101 &
PID_B=$!
sleep 5; kill $PID_B 2>/dev/null || true

# Inspect the cache directory for ModelScope-style artifacts.
find ~/.cache -maxdepth 3 -iname '*modelscope*' 2>/dev/null | head
# Expected: timing differs, and the cache shows modelscope entries only
# when the env var was true.

# =============================================================================
# SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
# =============================================================================
#
# We build a deploy script for an on-prem Acme service that must pull a Qwen
# model from ModelScope, behind a proxy, with a health gate and cleanup.
#
# STEP 1 — minimal: switch source and launch
# ---------------------------------------------------------------------------

# deploy_acme_modelscope.sh — step 1
export SGLANG_USE_MODELSCOPE=true
python -m sglang.launch_server \
  --model-path Qwen/Qwen2.5-0.5B-Instruct \
  --host 127.0.0.1 \
  --port 8000 &
# What changed: a one-line env var routes downloads through ModelScope.
# Why: baseline that proves the source switch works.
# Run: bash deploy_acme_modelscope.sh
# Expected: server fires up; download lines reference ModelScope.
# Predict: will the model id change? No — same id, different source.

# ---------------------------------------------------------------------------
# STEP 2 — add feature A: proxy and health gate
# ---------------------------------------------------------------------------

# deploy_acme_modelscope.sh — step 2
export SGLANG_USE_MODELSCOPE=true
export HTTPS_PROXY="${ACME_PROXY:-http://proxy.acme.internal:3128}"
HOST="127.0.0.1"
PORT=8000
python -m sglang.launch_server \
  --model-path Qwen/Qwen2.5-0.5B-Instruct \
  --host "$HOST" --port "$PORT" &

for i in $(seq 1 120); do
  curl -fs "http://$HOST:$PORT/health" >/dev/null 2>&1 && {
    echo "Ready at http://$HOST:$PORT"; exit 0; }
  sleep 1
done
echo "Server not ready in 120s" >&2; exit 1
# What changed: added a corporate proxy and a readiness loop.
# Why: on-prem egress is proxy-only; callers must not hit a half-started server.
# Run: bash deploy_acme_modelscope.sh
# Expected: "Ready at http://127.0.0.1:8000"
# Predict: if the proxy is unreachable, where does the error appear? In the
# server's stderr during the ModelScope download, not in the health loop.

# ---------------------------------------------------------------------------
# STEP 3 — add feature B: configurable model id and cache dir
# ---------------------------------------------------------------------------

# deploy_acme_modelscope.sh — step 3
set -euo pipefail
export SGLANG_USE_MODELSCOPE=true
export HTTPS_PROXY="${ACME_PROXY:-http://proxy.acme.internal:3128}"
export SGLANG_MODEL_CACHE_DIR="${ACME_CACHE:-/cache/sglang}"
MODEL_ID="${ACME_MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"
HOST="${ACME_HOST:-127.0.0.1}"
PORT="${ACME_PORT:-8000}"

python -m sglang.launch_server \
  --model-path "$MODEL_ID" \
  --host "$HOST" --port "$PORT" &

for i in $(seq 1 120); do
  curl -fs "http://$HOST:$PORT/health" >/dev/null 2>&1 && {
    echo "Ready at http://$HOST:$PORT (model=$MODEL_ID)"; exit 0; }
  sleep 1
done
echo "Server not ready in 120s" >&2; exit 1
# What changed: model id, cache dir, host, port, proxy all parameterized.
# Why: one script serves dev (defaults) and prod (env overrides).
# Run: ACME_MODEL=Qwen/Qwen2.5-3B-Instruct bash deploy_acme_modelscope.sh
# Expected: "Ready at http://127.0.0.1:8000 (model=Qwen/Qwen2.5-3B-Instruct)"
# Predict: does the cache dir survive across runs? Yes — it is outside the
# ephemeral disk, so the second run skips the download.

# ---------------------------------------------------------------------------
# STEP 4 — harden: validate env, verify source, cleanup trap
# ---------------------------------------------------------------------------

# deploy_acme_modelscope.sh — step 4 (final)
set -euo pipefail

MODEL_ID="${ACME_MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"
HOST="${ACME_HOST:-127.0.0.1}"
PORT="${ACME_PORT:-8000}"

# Validate the source switch is explicitly set (catches accidental unset).
if [ "${SGLANG_USE_MODELSCOPE:-}" != "true" ]; then
  echo "Refusing to start: SGLANG_USE_MODELSCOPE must be 'true' for this deploy." >&2
  exit 2
fi

# Optional proxy for on-prem egress.
export HTTPS_PROXY="${ACME_PROXY:-}"

SERVER_PID=""
cleanup() {
  if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

python -m sglang.launch_server \
  --model-path "$MODEL_ID" \
  --host "$HOST" --port "$PORT" &
SERVER_PID=$!

for i in $(seq 1 120); do
  if curl -fs "http://$HOST:$PORT/health" >/dev/null 2>&1; then
    echo "Ready at http://$HOST:$PORT (model=$MODEL_ID, source=ModelScope)"
    # Verify the loaded model matches what we asked for.
    curl -s "http://$HOST:$PORT/v1/models" | grep -q "$MODEL_ID" \
      || { echo "Model id mismatch on /v1/models" >&2; exit 3; }
    wait "$SERVER_PID"
    exit 0
  fi
  sleep 1
done
echo "Server not ready in 120s" >&2; exit 1
# What changed: explicit validation that the source switch is on, a cleanup
# trap, and a post-readiness check that the loaded model id matches.
# Why: fail fast if someone removed the env var, and catch silent source drift.
# Run: SGLANG_USE_MODELSCOPE=true bash deploy_acme_modelscope.sh
# Expected: "Ready at http://127.0.0.1:8000 (model=..., source=ModelScope)"
# Predict: what happens if SGLANG_USE_MODELSCOPE is unset? The script exits 2
# before launching — a deliberate fail-fast.

# =============================================================================
# SECTION 6 — EXERCISES (EXACTLY 3) + SOLUTIONS
# =============================================================================

# ---------------------------------------------------------------------------
# EXERCISE 1 (EASY) — Switch the download source to ModelScope
# ---------------------------------------------------------------------------
# Title: Launch a Qwen model from ModelScope
# Problem: Start the SGLang server for Qwen/Qwen2.5-0.5B-Instruct downloading
# from ModelScope instead of Hugging Face, on 127.0.0.1:8000.
# Acceptance criteria: /health returns 200 and the server log shows a
# ModelScope download (not huggingface.co).
#
# Starter code:

# # TODO: set the env var that switches the source
# python -m sglang.launch_server \
#   --model-path Qwen/Qwen2.5-0.5B-Instruct \
#   --host 127.0.0.1 --port 8000
# # TODO: curl /health
#
# # <details><summary>Hint</summary>
# # export SGLANG_USE_MODELSCOPE=true BEFORE the python command, in the same
# # shell. Then curl http://127.0.0.1:8000/health.
# # </details>
#
# # <details><summary>Show solution</summary>
# export SGLANG_USE_MODELSCOPE=true
# python -m sglang.launch_server \
#   --model-path Qwen/Qwen2.5-0.5B-Instruct \
#   --host 127.0.0.1 --port 8000 &
# for i in $(seq 1 120); do
#   curl -fs http://127.0.0.1:8000/health >/dev/null 2>&1 && break
#   sleep 1
# done
# curl -s http://127.0.0.1:8000/v1/models
# # Why this works: the env var flips the loader to ModelScope at process
# # start; the model id is unchanged because ModelScope mirrors it. Expected:
# # a JSON model list, downloaded via ModelScope.
# # </details>

# ---------------------------------------------------------------------------
# EXERCISE 2 (MEDIUM) — Behind a corporate proxy with a cache dir
# ---------------------------------------------------------------------------
# Title: Pull from ModelScope through an on-prem proxy
# Problem: Acme's cluster can only reach the internet through
# http://proxy.acme.internal:3128, and the model cache must live in
# /cache/sglang (not the ephemeral disk). Launch Qwen/Qwen2.5-3B-Instruct
# from ModelScope and confirm /v1/models lists it.
# Acceptance criteria: server starts, /v1/models contains the model id, and
# the cache dir holds the downloaded weights.
#
# Starter code:

# # TODO: set SGLANG_USE_MODELSCOPE, HTTPS_PROXY, SGLANG_MODEL_CACHE_DIR
# MODEL="Qwen/Qwen2.5-3B-Instruct"
# # TODO: launch on 0.0.0.0:8002 with --api-key
# # TODO: curl /v1/models with the key
# # TODO: ls the cache dir
#
# # <details><summary>Hint</summary>
# # export all three env vars before launching. Use --host 0.0.0.0 --port 8002
# # --api-key acme-key. Pass the key via Authorization: Bearer.
# # </details>
#
# # <details><summary>Show solution</summary>
# export SGLANG_USE_MODELSCOPE=true
# export HTTPS_PROXY=http://proxy.acme.internal:3128
# export SGLANG_MODEL_CACHE_DIR=/cache/sglang
# MODEL="Qwen/Qwen2.5-3B-Instruct"
# python -m sglang.launch_server --model-path "$MODEL" \
#   --host 0.0.0.0 --port 8002 --api-key acme-key &
# for i in $(seq 1 180); do
#   curl -fs http://0.0.0.0:8002/health >/dev/null 2>&1 && break
#   sleep 1
# done
# curl -s http://0.0.0.0:8002/v1/models -H "Authorization: Bearer acme-key"
# ls -1 /cache/sglang | head
# # Why this works: the three env vars route downloads through ModelScope via
# # the proxy and persist weights outside the ephemeral disk. Expected: model
# # id in /v1/models and files under /cache/sglang.
# # </details>

# ---------------------------------------------------------------------------
# EXERCISE 3 (CHALLENGING) — Source-aware launcher with validation + fallback
# ---------------------------------------------------------------------------
# Title: Fail fast if the source switch is missing, recover on download error
# Problem: Write a launcher that (1) refuses to start unless
# SGLANG_USE_MODELSCOPE=true is set, (2) launches the given model on a given
# port, (3) if the server is not healthy within 120s, retries ONCE with the
# HF source by unsetting the env var, and (4) cleans up the server on exit.
# Edge case: if the retry also fails, exit non-zero with a clear message.
# Acceptance criteria: missing env var exits 2 before launch; a ModelScope
# outage triggers the HF retry; both failing exits non-zero.
#
# Starter code:

# MODEL="${1:-Qwen/Qwen2.5-0.5B-Instruct}"
# PORT="${2:-8000}"
# # TODO: validate SGLANG_USE_MODELSCOPE == true else exit 2
# # TODO: function launch_once(source_on) that exports/unsets and launches
# # TODO: try launch_once(true); if not healthy in 120s, try launch_once(false)
# # TODO: trap cleanup of the current SERVER_PID
#
# # <details><summary>Hint</summary>
# # Use a function that toggles `export SGLANG_USE_MODELSCOPE=true` vs
# # `unset SGLANG_USE_MODELSCOPE`, launches in the background, polls /health,
# # and returns 0/1. Track SERVER_PID globally for the trap.
# # </details>
#
# # <details><summary>Show solution</summary>
# set -uo pipefail
# MODEL="${1:-Qwen/Qwen2.5-0.5B-Instruct}"
# PORT="${2:-8000}"
# if [ "${SGLANG_USE_MODELSCOPE:-}" != "true" ]; then
#   echo "Set SGLANG_USE_MODELSCOPE=true first" >&2; exit 2
# fi
# SERVER_PID=""
# cleanup() { [ -n "$SERVER_PID" ] && kill "$SERVER_PID" 2>/dev/null || true; }
# trap cleanup EXIT INT TERM
# launch_once() {
#   local use_ms="$1"
#   if [ "$use_ms" = "true" ]; then
#     export SGLANG_USE_MODELSCOPE=true
#   else
#     unset SGLANG_USE_MODELSCOPE
#   fi
#   python -m sglang.launch_server --model-path "$MODEL" \
#     --host 127.0.0.1 --port "$PORT" &
#   SERVER_PID=$!
#   for i in $(seq 1 120); do
#     curl -fs "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && return 0
#     sleep 1
#   done
#   kill "$SERVER_PID" 2>/dev/null || true
#   SERVER_PID=""
#   return 1
# }
# if launch_once true; then
#   echo "Ready via ModelScope at http://127.0.0.1:$PORT"
# elif launch_once false; then
#   echo "Ready via Hugging Face fallback at http://127.0.0.1:$PORT"
# else
#   echo "Both sources failed for $MODEL" >&2; exit 3
# fi
# wait "$SERVER_PID" 2>/dev/null || true
# # Why this works: the guard enforces the intended source, the launch_once
# # function isolates a single attempt with its own timeout, and the fallback
# # swaps the source on failure. The trap guarantees cleanup on any exit path.
# # Expected: "Ready via ModelScope ..." on success, or the fallback line, or
# # exit 3 with the clear "Both sources failed" message.
# # </details>

# =============================================================================
# SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
# =============================================================================
#
# PITFALL 1 — Setting the env var AFTER launch
# Symptom: download still goes to Hugging Face.
# Cause: the process already inherited the old environment.
# Fix: export before the python command, in the same shell.
#   export SGLANG_USE_MODELSCOPE=true
#   python -m sglang.launch_server ...
#
# PITFALL 2 — Using a model id ModelScope does not mirror
# Symptom: "model not found" on ModelScope.
# Cause: not every HF model is on ModelScope.
# Fix: check ModelScope for the id, or use a mirrored Qwen/Llama-family id.
#
# PITFALL 3 — Treating it as a CLI flag
# Symptom: "--SGLANG_USE_MODELSCOPE=true: unrecognized argument".
# Cause: it is an env var, not a flag.
# Fix: export it; do not pass it on the command line.
#   export SGLANG_USE_MODELSCOPE=true
#
# PITFALL 4 — Proxy not set on restricted networks
# Symptom: ModelScope also unreachable, download stalls.
# Cause: on-prem egress requires a proxy.
# Fix: set HTTPS_PROXY alongside the source switch.
#   export HTTPS_PROXY=http://proxy.acme.internal:3128
#
# PITFALL 5 — Cache on an ephemeral disk
# Symptom: every CI run re-downloads the full model.
# Cause: cache dir is on the runner's scratch disk.
# Fix: point the cache at a persistent path.
#   export SGLANG_MODEL_CACHE_DIR=/cache/sglang
#
# DEBUGGING CHECKLIST:
# 1. Confirm the value: `echo $SGLANG_USE_MODELSCOPE` prints true.
# 2. Confirm it is exported (visible to child process): `env | grep MODELSCOPE`.
# 3. Confirm the model id is mirrored on ModelScope (search modelscope.cn).
# 4. Confirm egress: `curl -I https://modelscope.cn` works from the host.
# 5. Confirm the cache: `ls $SGLANG_MODEL_CACHE_DIR` shows downloaded files.

# =============================================================================
# SECTION 8 — CHEAT SHEET
# =============================================================================
#
# SGLANG_USE_MODELSCOPE=true   -> download from ModelScope instead of HF
# default                       -> false (Hugging Face)
#
# Where it is read: process environment, at server startup.
#
# Minimal launch:
#   export SGLANG_USE_MODELSCOPE=true
#   python -m sglang.launch_server --model-path Qwen/Qwen2.5-0.5B-Instruct \
#     --host 127.0.0.1 --port 8000
#
# With proxy + persistent cache:
#   export SGLANG_USE_MODELSCOPE=true
#   export HTTPS_PROXY=http://proxy.acme.internal:3128
#   export SGLANG_MODEL_CACHE_DIR=/cache/sglang
#
# Verify:
#   echo $SGLANG_USE_MODELSCOPE        # true
#   env | grep MODELSCOPE              # exported
#   curl -fs http://127.0.0.1:8000/health
#   curl -s  http://127.0.0.1:8000/v1/models
#
# Notes:
#   - model id unchanged for mirrored models
#   - affects download source only, not runtime behavior
#   - not all HF models are mirrored; check ModelScope first

# =============================================================================
# SECTION 9 — WHAT TO LEARN NEXT
# =============================================================================
#
# - Host and port binding (Card 21): once the model is downloaded from
#   ModelScope, configure how clients reach the server.
# - HF_HUB_OFFLINE and local model-path loading: serve a pre-downloaded
#   snapshot without any network egress at all.
# - SGLang model cache layout: understand where weights land and how to
#   pre-warm a cache image for air-gapped deploys.
# - Quantized / GGUF model loading: pair a different source with a smaller
#   footprint format for memory-constrained hosts.
# - Environment variable catalog: SGLang exposes many tuning env vars
#   (logging, attention backends); learn them as a group.
