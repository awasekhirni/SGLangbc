#!/bin/bash
# =============================================================================
# CARD 30 — SGLang Environment Variables: SGLANG_USE_MODELSCOPE Model Download Source
# Category: Environment Variables - Model Download Source
# Skill Level: Beginner
# Reference: https://docs.sglang.io/docs/references/environment_variables
# =============================================================================
# This file is documentation-as-code. The export/echo/env blocks run safely
# and print useful state. Blocks that launch `python -m sglang.launch_server`
# or call curl require a GPU node and a running server; read and copy them in
# a GPU terminal rather than executing the whole file top to bottom.

# =============================================================================
# SECTION 1 — WHAT IS SGLANG_USE_MODELSCOPE? (ELI5)
# =============================================================================
#
# Imagine you run a bakery that orders flour every morning. There are two
# warehouses in town: the big national mill (Hugging Face) and a regional
# depot (ModelScope). The national mill has every grade, but the road there
# from your bakery is long and sometimes closed. The regional depot stocks the
# same grades of flour you actually use, and its truck reaches you fast.
#
# Your ordering tablet has one toggle: "source". Flip it to "regional" and
# every order that day dispatches from the regional depot. Leave it alone and
# orders default to the national mill. The flour is the same grade either way;
# only the warehouse the truck leaves from changes.
#
# SGLANG_USE_MODELSCOPE is that toggle. It is a boolean environment variable
# that defaults to false (Hugging Face is the source). Set it to true and
# SGLang fetches model weights from ModelScope instead. The model id and the
# weights are unchanged for mirrored models; only the download route changes.
#
# So in code, that means you `export SGLANG_USE_MODELSCOPE=true` before
# launching, and the model loader pulls weights from ModelScope instead of
# Hugging Face — with no change to the model id or the launch command.

# =============================================================================
# SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
# =============================================================================
#
# The pain: SGLANG_USE_MODELSCOPE defaults to false, which means that unless
# you explicitly set it, SGLang silently downloads from Hugging Face. In
# regions where huggingface.co is slow, throttled, or blocked by an egress
# allow-list, that silent default causes long stalls, retry storms, and
# startup failures with no message pointing at the source. Operators stare at
# a download bar that never finishes, unaware the fix is one env var away.
#
# BEFORE — default source (HF), silent and failing in restricted regions:

# # no env var set -> default false -> SGLang downloads from Hugging Face
# python -m sglang.launch_server --model-path Qwen/Qwen2.5-0.5B-Instruct
# # Download stalls: "ConnectionError: huggingface.co ..." or a long hang.
# # Nothing in the command tells you the source was HF; it was the default.

# AFTER — explicit source selection, download routed through ModelScope:

# export SGLANG_USE_MODELSCOPE=true   # flip the toggle ON (default is false)
# python -m sglang.launch_server --model-path Qwen/Qwen2.5-0.5B-Instruct
# # SGLang resolves the same id from ModelScope; download completes quickly.

# What improved: the download source is an explicit, visible configuration
# decision, not a silent default; in HF-restricted regions, the same model id
# now downloads reliably from ModelScope.

# =============================================================================
# SECTION 3 — CORE MENTAL MODEL
# =============================================================================
#
# - SGLANG_USE_MODELSCOPE is a boolean environment variable. Default: false,
#   which means Hugging Face is the download source.
# - When set to true, the model loader routes weight downloads through the
#   ModelScope hub instead of the Hugging Face hub.
# - It is read at process startup; export it BEFORE launching the server.
# - For mirrored models (for example the Qwen family), the model id is the
#   same on both sources, so the launch command does not change.
# - It affects WHERE weights are fetched from, not how the model runs.
# - Because the default is false, an UNSET variable silently uses HF; for
#   restricted-region or ModelScope-pinned deploys, set it explicitly and
#   guard against accidental unset.
#
# Source selection flow:
#
#   export SGLANG_USE_MODELSCOPE=true     (default is false -> Hugging Face)
#                |
#                v
#   launch_server --model-path Qwen/Qwen2.5-0.5B-Instruct
#                |
#                v
#   [loader reads env]  -- true --> ModelScope hub
#                |
#                v
#   [download weights]  -> local cache  ->  [load into GPU]
#
# Common misconceptions:
# - "The default downloads from ModelScope." No. The default is false, so the
#   source is Hugging Face; you must set true to switch.
# - "It changes the model or its outputs." No. Same weights, different source;
#   runtime behavior is identical.
# - "You must use a different model id for ModelScope." No. For mirrored models
#   the id is identical; only the source hub changes.

# =============================================================================
# SECTION 4 — APPLICATION SCENARIOS
# =============================================================================

# ---------------------------------------------------------------------------
# Scenario 4A — Healthcare NLP service with restricted HF egress (data)
# Problem: Acme Health runs a biomedical NLP service on a hospital on-prem
# cluster whose egress allow-list permits ModelScope but not huggingface.co.
# The default source (HF) makes every model download fail silently.
# Why this fits: SGLANG_USE_MODELSCOPE=true routes the Qwen download through
# the allowed ModelScope host, with no change to the model id.
# ---------------------------------------------------------------------------

# Pin the source explicitly (default false would silently hit HF and fail).
export SGLANG_USE_MODELSCOPE=true
export ACME_MODEL=Qwen/Qwen2.5-0.5B-Instruct

python -m sglang.launch_server \
  --model-path "${ACME_MODEL}" \
  --host 127.0.0.1 --port 8000 \
  --api-key acme-health-key
# Expected output:
# [launch_server] The server is fired up and ready to get rolling.
# (download progress lines reference ModelScope, not huggingface.co)

# ---------------------------------------------------------------------------
# Scenario 4B — Source-pinned endpoint for a logistics chat API (API service)
# Problem: Acme Logistics exposes a chat API backed by a Qwen model. The same
# Docker image must download from ModelScope in region A (HF is slow there)
# and could use HF in region B; ops wants the source to be a single config
# line, not baked into the image.
# Why this fits: SGLANG_USE_MODELSCOPE in the env-file is the one source
# knob; flipping it changes the download route without touching the image.
# ---------------------------------------------------------------------------

# region-a.env (source pinned to ModelScope for slow-HF regions)
export SGLANG_USE_MODELSCOPE=true
export SGLANG_HOST_IP=0.0.0.0
export SGLANG_PORT=8002
export ACME_MODEL=Qwen/Qwen2.5-0.5B-Instruct

# The entrypoint is source-agnostic; the env-file decides the route.
set -a; . ./region-a.env; set +a
python -m sglang.launch_server --model-path "${ACME_MODEL}" --api-key logistics-key &

for _ in $(seq 1 180); do
  curl -fs "http://${SGLANG_HOST_IP}:${SGLANG_PORT}/health" >/dev/null 2>&1 && break
  sleep 1
done
curl -s "http://${SGLANG_HOST_IP}:${SGLANG_PORT}/v1/chat/completions" \
  -H "Authorization: Bearer logistics-key" \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen/Qwen2.5-0.5B-Instruct","messages":[{"role":"user","content":"Tag the Acme shipment priority as high or normal"}]}'
# Expected output (truncated):
# {"id":"...","object":"chat.completion","choices":[{"message":{"role":"assistant","content":"priority: high"}}]}

# ---------------------------------------------------------------------------
# Scenario 4C — Pre-flight guard against the silent HF default (CLI/testing)
# Problem: QA wants to GUARD against the silent default: if a deploy forgets
# to set SGLANG_USE_MODELSCOPE, the server would quietly download from HF and
# fail in restricted regions. The guard must fail BEFORE launch when the var
# is unset, and confirm the child process actually sees the value.
# Why this fits: a pre-flight check makes the source an explicit, verified
# decision instead of relying on the false default.
# ---------------------------------------------------------------------------

# require_modelscope: fail fast if the source toggle is not explicitly true.
require_modelscope() {
  if [ "${SGLANG_USE_MODELSCOPE:-}" != "true" ]; then
    echo "Refusing to launch: SGLANG_USE_MODELSCOPE is not 'true'." >&2
    echo "Default is false -> weights would download from Hugging Face." >&2
    return 1
  fi
  # Confirm the child python process will actually see the value.
  if ! python -c "import os,sys; sys.exit(0 if os.environ.get('SGLANG_USE_MODELSCOPE')=='true' else 1)" 2>/dev/null; then
    echo "SGLANG_USE_MODELSCOPE set in shell but not exported to children." >&2
    return 2
  fi
  echo "Source OK: ModelScope (SGLANG_USE_MODELSCOPE=true, exported)."
  return 0
}

# Demonstrate: unset -> guard fails (catches the silent HF default).
unset SGLANG_USE_MODELSCOPE
require_modelscope; rc_un=$?
echo "unset rc=$rc_un"

# Demonstrate: set + exported -> guard passes.
export SGLANG_USE_MODELSCOPE=true
require_modelscope; rc_ok=$?
echo "set rc=$rc_ok"
# Expected output:
# Refusing to launch: SGLANG_USE_MODELSCOPE is not 'true'.
# Default is false -> weights would download from Hugging Face.
# unset rc=1
# Source OK: ModelScope (SGLANG_USE_MODELSCOPE=true, exported).
# set rc=0

# =============================================================================
# SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
# =============================================================================
#
# We build a source-aware launcher for the Acme Health service that makes the
# download source explicit, verifies it, and confirms the loaded model id.

# STEP 1 — minimal: set the source and launch
# ---------------------------------------------------------------------------

# launch_modelscope.sh — step 1
export SGLANG_USE_MODELSCOPE=true
python -m sglang.launch_server --model-path Qwen/Qwen2.5-0.5B-Instruct
# What changed: one env var flips the download source from HF (default) to
# ModelScope.
# Why: prove the source switch works before adding checks.
# Run: bash launch_modelscope.sh
# Expected: server boots; download lines reference ModelScope.
# Predict before you run: if you comment out the export, where do weights come
# from? Hugging Face, because the default is false.

# STEP 2 — add feature A: verify the toggle is exported and visible to children
# ---------------------------------------------------------------------------

# launch_modelscope.sh — step 2
export SGLANG_USE_MODELSCOPE=true
# Confirm the shell has it AND the child process will see it (two different
# things: a shell variable that is not exported is invisible to children).
echo "shell value: ${SGLANG_USE_MODELSCOPE}"
python -c "import os; print('child sees:', os.environ.get('SGLANG_USE_MODELSCOPE'))"
python -m sglang.launch_server --model-path Qwen/Qwen2.5-0.5B-Instruct
# What changed: an explicit check that the value is exported, not merely set.
# Why: `SGLANG_USE_MODELSCOPE=true` without export sets a shell variable the
# python child never sees; the check catches that mistake.
# Run: bash launch_modelscope.sh
# Expected:
# shell value: true
# child sees: true
# (then the server boots from ModelScope)
# Predict: what does the child-see line print if you use
# `SGLANG_USE_MODELSCOPE=true python ...` (no export)? "child sees: true" — the
# inline assignment exports for that one command. What about a bare
# `SGLANG_USE_MODELSCOPE=true` line followed by a separate python line?
# "child sees: None" — it was a shell variable, not exported.

# STEP 3 — add feature B: pre-flight guard + model-id verification
# ---------------------------------------------------------------------------

# launch_modelscope.sh — step 3
set -uo pipefail
export SGLANG_USE_MODELSCOPE=true
export SGLANG_HOST_IP="${ACME_HOST_IP:-127.0.0.1}"
export SGLANG_PORT="${ACME_PORT:-8000}"
MODEL="${ACME_MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"

require_modelscope() {
  [ "${SGLANG_USE_MODELSCOPE:-}" = "true" ] || {
    echo "Refusing to launch: SGLANG_USE_MODELSCOPE must be 'true'." >&2; return 1; }
  python -c "import os,sys; sys.exit(0 if os.environ.get('SGLANG_USE_MODELSCOPE')=='true' else 1)" 2>/dev/null || {
    echo "SGLANG_USE_MODELSCOPE set but not exported to children." >&2; return 2; }
}
require_modelscope || exit 2

python -m sglang.launch_server --model-path "$MODEL" &
PID=$!
for _ in $(seq 1 180); do
  curl -fs "http://${SGLANG_HOST_IP}:${SGLANG_PORT}/health" >/dev/null 2>&1 && break
  sleep 1
done
# Verify the LOADED model id matches the one we requested.
curl -s "http://${SGLANG_HOST_IP}:${SGLANG_PORT}/v1/models" | grep -q "$MODEL" \
  && echo "Model id OK: $MODEL" || { echo "Model id mismatch" >&2; exit 3; }
kill "$PID" 2>/dev/null || true
# What changed: a fail-fast guard on the source toggle and a post-launch check
# that the loaded model id matches the request.
# Why: catch the silent HF default before launch, and catch a source mismatch
# (wrong model pulled) after launch.
# Run: bash launch_modelscope.sh
# Expected: "Model id OK: Qwen/Qwen2.5-0.5B-Instruct".
# Predict: if SGLANG_USE_MODELSCOPE is unset, what happens? Exit 2 before any
# server starts, with the "must be 'true'" message.

# STEP 4 — harden: fallback to a known-mirrored id + cleanup trap
# ---------------------------------------------------------------------------

# launch_modelscope.sh — step 4 (final)
set -uo pipefail
export SGLANG_USE_MODELSCOPE=true
export SGLANG_HOST_IP="${ACME_HOST_IP:-127.0.0.1}"
export SGLANG_PORT="${ACME_PORT:-8000}"
MODEL="${ACME_MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"
# A known-mirrored fallback id, used if the requested id is not on ModelScope.
FALLBACK_MODEL="${ACME_FALLBACK_MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"

require_modelscope() {
  [ "${SGLANG_USE_MODELSCOPE:-}" = "true" ] || {
    echo "Refusing to launch: SGLANG_USE_MODELSCOPE must be 'true'." >&2; return 1; }
  python -c "import os,sys; sys.exit(0 if os.environ.get('SGLANG_USE_MODELSCOPE')=='true' else 1)" 2>/dev/null || {
    echo "SGLANG_USE_MODELSCOPE set but not exported to children." >&2; return 2; }
}

SERVER_PID=""
cleanup() { [ -n "$SERVER_PID" ] && kill "$SERVER_PID" 2>/dev/null || true; }
trap cleanup EXIT INT TERM

# Try the requested id; on a ModelScope "not found" (id not mirrored), fall
# back to a known-mirrored id and relaunch.
launch_with_model() {
  local m="$1"
  local log; log=$(mktemp)
  python -m sglang.launch_server --model-path "$m" >"$log" 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 1 180); do
    if curl -fs "http://${SGLANG_HOST_IP}:${SGLANG_PORT}/health" >/dev/null 2>&1; then
      # Confirm the loaded id matches the model we asked for.
      if curl -s "http://${SGLANG_HOST_IP}:${SGLANG_PORT}/v1/models" | grep -q "$m"; then
        echo "Ready at http://${SGLANG_HOST_IP}:${SGLANG_PORT} (model=$m, source=ModelScope)"
        rm -f "$log"; return 0
      fi
    fi
    # Detect a ModelScope "model not found" early from the boot log.
    if grep -qiE 'model.*not.*(found|exist)|modelscope.*404|no such.*model' "$log" 2>/dev/null; then
      echo "Model $m not mirrored on ModelScope; trying fallback." >&2
      kill "$SERVER_PID" 2>/dev/null || true; SERVER_PID=""
      rm -f "$log"; return 1
    fi
    sleep 1
  done
  echo "Server not ready in 180s for $m" >&2; rm -f "$log"; return 1
}

require_modelscope || exit 2
launch_with_model "$MODEL" || launch_with_model "$FALLBACK_MODEL" || {
  echo "Both $MODEL and fallback $FALLBACK_MODEL failed." >&2; exit 3; }
wait "$SERVER_PID" 2>/dev/null || true
# What changed: a guard, a model-id assertion, a cleanup trap, and a fallback
# to a known-mirrored id when the requested id is not on ModelScope.
# Why: the silent HF default is refused; a non-mirrored id is detected from the
# boot log and recovered with a known-good id instead of failing the deploy.
# Run: ACME_MODEL=some/hf-only-id bash launch_modelscope.sh
# Expected: "Model some/hf-only-id not mirrored on ModelScope; trying fallback."
# then "Ready ... (model=Qwen/Qwen2.5-0.5B-Instruct, source=ModelScope)".
# Predict: what happens if BOTH ids fail to download? Exit 3 with "Both ...
# failed." and no orphaned process (the trap killed SERVER_PID).

# =============================================================================
# SECTION 6 — EXERCISES (EXACTLY 3) + SOLUTIONS
# =============================================================================

# ---------------------------------------------------------------------------
# EXERCISE 1 (EASY) — Toggle the source and verify the child process sees it
# ---------------------------------------------------------------------------
# Title: Switch the download source to ModelScope and prove the env var is exported
# Problem: Set SGLANG_USE_MODELSCOPE so weights download from ModelScope, and
# prove BOTH that the shell has the value AND that a child python process sees
# it (i.e., it is exported, not a bare shell variable). Then launch the server.
# Acceptance criteria: `python -c "import os;print(os.environ.get('SGLANG_USE_MODELSCOPE'))"`
# prints `true` before the server starts.
#
# Starter code:

# # TODO: set the source toggle (exported)
# # TODO: print the shell value and the child-see value
# # TODO: launch the server
#
# # <details><summary>Hint</summary>
# # `export SGLANG_USE_MODELSCOPE=true` exports it. Use `python -c` with
# # os.environ.get to confirm the child sees it. Then launch in the same shell.
# # </details>
#
# # <details><summary>Show solution</summary>
# export SGLANG_USE_MODELSCOPE=true
# echo "shell value: ${SGLANG_USE_MODELSCOPE}"
# python -c "import os; print('child sees:', os.environ.get('SGLANG_USE_MODELSCOPE'))"
# python -m sglang.launch_server --model-path Qwen/Qwen2.5-0.5B-Instruct --port 8000 &
# for _ in $(seq 1 180); do
#   curl -fs http://127.0.0.1:8000/health >/dev/null 2>&1 && break
#   sleep 1
# done
# curl -s http://127.0.0.1:8000/v1/models | head -c 120
# # Why this works: `export` puts the value in the process environment so the
# # python child (and the server) read it at startup; the os.environ check
# # proves the mechanism is engaged before launch. Expected: "child sees: true"
# # then a JSON model list downloaded from ModelScope.
# # </details>

# ---------------------------------------------------------------------------
# EXERCISE 2 (MEDIUM) — Source-pinned Docker env-file for a medical model
# ---------------------------------------------------------------------------
# Title: Make the download source a single env-file line
# Problem: Acme Health ships one Docker image for its biomedical Qwen service.
# Provide an env-file that pins SGLANG_USE_MODELSCOPE=true (plus host/port),
# a deploy snippet that sources it and launches with NO source flag, and a
# curl that confirms /v1/models. Show the one-line change that would switch
# the SAME image back to Hugging Face (set the toggle to false).
# Acceptance criteria: with the env-file, /v1/models lists the model; changing
# only the SGLANG_USE_MODELSCOPE line flips the source without touching the
# launch command.
#
# Starter code:

# # acme-health.env  (TODO)
# SGLANG_USE_MODELSCOPE=
# SGLANG_HOST_IP=
# SGLANG_PORT=
# # deploy.sh
# # TODO: source the env-file, launch with no source flag, curl /v1/models
#
# # <details><summary>Hint</summary>
# # `set -a; . ./acme-health.env; set +a` exports every var in the file. Keep
# # the python line free of any source flag. To switch back to HF, set
# # SGLANG_USE_MODELSCOPE=false in the env-file (or unset it).
# # </details>
#
# # <details><summary>Show solution</summary>
# # --- acme-health.env ---
# # SGLANG_USE_MODELSCOPE=true
# # SGLANG_HOST_IP=127.0.0.1
# # SGLANG_PORT=8000
# # --- deploy.sh ---
# set -uo pipefail
# ENV_FILE="${1:-acme-health.env}"
# set -a; . "./${ENV_FILE}"; set +a
# MODEL="Qwen/Qwen2.5-0.5B-Instruct"
# python -m sglang.launch_server --model-path "$MODEL" --api-key acme-health-key &
# PID=$!
# for _ in $(seq 1 180); do
#   curl -fs "http://${SGLANG_HOST_IP}:${SGLANG_PORT}/health" >/dev/null 2>&1 && break
#   sleep 1
# done
# curl -s "http://${SGLANG_HOST_IP}:${SGLANG_PORT}/v1/models" -H "Authorization: Bearer acme-health-key"
# kill "$PID" 2>/dev/null || true
# # To switch the SAME image back to Hugging Face, edit only the env-file:
# #   SGLANG_USE_MODELSCOPE=false
# # Why this works: the env-file is the single source-of-truth knob; `set -a`
# # exports every var to the server, and the launch command never mentions the
# # source, so flipping the line changes the route without rebuilding.
# # Expected: a JSON model list from ModelScope; flip the line -> next boot
# # downloads from HF.
# # </details>

# ---------------------------------------------------------------------------
# EXERCISE 3 (CHALLENGING) — Guard the source, verify the id, fall back if unmirrored
# ---------------------------------------------------------------------------
# Title: Refuse the silent HF default, verify the loaded id, recover on unmirrored
# Problem: Write launch_modelscope.sh that (1) REFUSES to launch unless
# SGLANG_USE_MODELSCOPE=true is set and exported (catching the silent false
# default), (2) launches the requested model, (3) verifies via /v1/models that
# the loaded id matches the request, (4) if the requested id is NOT mirrored on
# ModelScope (detected from the boot log), falls back ONCE to a known-mirrored
# Qwen id, and (5) cleans up on exit. Edge case: the requested id is HF-only
# (not on ModelScope); the fallback id must succeed and the script must report
# which id it ended up serving.
# Acceptance criteria: unset toggle exits 2 before launch; an HF-only id
# triggers the fallback; the final "Ready" line names the actually-served id;
# Ctrl-C cleans up the server.
#
# Starter code:

# MODEL="${1:-some/hf-only-id}"
# FALLBACK="Qwen/Qwen2.5-0.5B-Instruct"
# # TODO: require_modelscope guard (set + exported) -> else exit 2
# # TODO: launch_with_model(m): launch, poll /health, grep boot log for
# #       "not found"/404 -> return 1 to trigger fallback, assert /v1/models id
# # TODO: try MODEL then FALLBACK; report the served id; trap cleanup
#
# # <details><summary>Hint</summary>
# # Guard with [ "${SGLANG_USE_MODELSCOPE:-}" = "true" ] plus an os.environ
# # child check. In launch_with_model, capture stderr to a log and grep for a
# # not-found marker to decide fallback. Use a global SERVER_PID and a trap.
# # </details>
#
# # <details><summary>Show solution</summary>
# set -uo pipefail
# export SGLANG_USE_MODELSCOPE="${SGLANG_USE_MODELSCOPE:-}"
# export SGLANG_HOST_IP="${ACME_HOST_IP:-127.0.0.1}"
# export SGLANG_PORT="${ACME_PORT:-8000}"
# MODEL="${1:-some/hf-only-id}"
# FALLBACK="${ACME_FALLBACK_MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"
#
# require_modelscope() {
#   [ "${SGLANG_USE_MODELSCOPE:-}" = "true" ] || {
#     echo "Refusing to launch: SGLANG_USE_MODELSCOPE must be 'true' (default is false)." >&2; return 1; }
#   python -c "import os,sys; sys.exit(0 if os.environ.get('SGLANG_USE_MODELSCOPE')=='true' else 1)" 2>/dev/null || {
#     echo "SGLANG_USE_MODELSCOPE set but not exported to children." >&2; return 2; }
# }
# require_modelscope || exit 2
#
# SERVER_PID=""
# cleanup() { [ -n "$SERVER_PID" ] && kill "$SERVER_PID" 2>/dev/null || true; }
# trap cleanup EXIT INT TERM
#
# launch_with_model() {
#   local m="$1" log; log=$(mktemp)
#   python -m sglang.launch_server --model-path "$m" >"$log" 2>&1 &
#   SERVER_PID=$!
#   for _ in $(seq 1 180); do
#     if curl -fs "http://${SGLANG_HOST_IP}:${SGLANG_PORT}/health" >/dev/null 2>&1; then
#       if curl -s "http://${SGLANG_HOST_IP}:${SGLANG_PORT}/v1/models" | grep -q "$m"; then
#         echo "Ready (served id=$m, source=ModelScope) at http://${SGLANG_HOST_IP}:${SGLANG_PORT}"
#         rm -f "$log"; return 0
#       fi
#     fi
#     if grep -qiE 'model.*not.*(found|exist)|modelscope.*404|no such.*model' "$log" 2>/dev/null; then
#       echo "id $m not mirrored on ModelScope; falling back." >&2
#       kill "$SERVER_PID" 2>/dev/null || true; SERVER_PID=""
#       rm -f "$log"; return 1
#     fi
#     sleep 1
#   done
#   echo "Server not ready in 180s for $m" >&2; rm -f "$log"; return 1
# }
#
# if launch_with_model "$MODEL"; then
#   :
# elif launch_with_model "$FALLBACK"; then
#   :
# else
#   echo "Both $MODEL and fallback $FALLBACK failed." >&2; exit 3
# fi
# wait "$SERVER_PID" 2>/dev/null || true
# # Why this works: the guard refuses the silent false default; the boot-log
# # grep detects an unmirrored id and triggers the known-mirrored fallback; the
# # /v1/models grep confirms the actually-served id; the trap cleans up.
# # Expected (HF-only requested id): "id some/hf-only-id not mirrored on
# # ModelScope; falling back." then "Ready (served id=Qwen/Qwen2.5-0.5B-Instruct,
# # source=ModelScope) ...". With the toggle unset: exit 2 before launch.
# # </details>

# =============================================================================
# SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
# =============================================================================
#
# PITFALL 1 — Forgetting that the default is false (silent HF download)
# Symptom: in a restricted region the download stalls on huggingface.co.
# Cause: SGLANG_USE_MODELSCOPE was never set, so the default false routes to HF.
# Fix: set it explicitly true, and consider a pre-flight guard.
#   export SGLANG_USE_MODELSCOPE=true
#
# PITFALL 2 — Set but not exported (child never sees it)
# Symptom: download still goes to HF despite the variable being "set".
# Cause: `SGLANG_USE_MODELSCOPE=true` without `export` is a shell variable,
# invisible to the python child.
# Fix: export it, or assign it inline on the command.
#   export SGLANG_USE_MODELSCOPE=true
#   # or: SGLANG_USE_MODELSCOPE=true python -m sglang.launch_server ...
#
# PITFALL 3 — Treating it as a CLI flag
# Symptom: "--SGLANG_USE_MODELSCOPE=true: unrecognized argument".
# Cause: it is an environment variable, not a flag.
# Fix: export it in the shell; do not pass it on the command line.
#   export SGLANG_USE_MODELSCOPE=true
#
# PITFALL 4 — Requesting a model id ModelScope does not mirror
# Symptom: "model not found" on ModelScope, or a 404 during download.
# Cause: not every HF model is mirrored on ModelScope.
# Fix: use a mirrored id (commonly the Qwen/Llama families), or implement a
# fallback to a known-mirrored id.
#   MODEL="Qwen/Qwen2.5-0.5B-Instruct"   # mirrored on ModelScope
#
# PITFALL 5 — Setting it after launch
# Symptom: the source is still HF.
# Cause: the variable was exported in a different shell or after the process
# started, so the server never saw it.
# Fix: export it BEFORE the python command, in the same shell.
#   export SGLANG_USE_MODELSCOPE=true
#   python -m sglang.launch_server ...
#
# PITFALL 6 — ModelScope also unreachable on a restricted network
# Symptom: even with the toggle on, downloads stall.
# Cause: on-prem egress requires a proxy that is not configured.
# Fix: set HTTPS_PROXY alongside the source toggle.
#   export HTTPS_PROXY=http://proxy.acme.internal:3128
#
# DEBUGGING CHECKLIST:
# 1. Confirm the value: `echo $SGLANG_USE_MODELSCOPE` prints true.
# 2. Confirm it is exported: `env | grep MODELSCOPE` shows it.
# 3. Confirm the child sees it: `python -c "import os;print(os.environ.get('SGLANG_USE_MODELSCOPE'))"`.
# 4. Confirm the id is mirrored: search modelscope.cn for the model id.
# 5. Confirm egress: `curl -I https://modelscope.cn` works from the host.

# =============================================================================
# SECTION 8 — CHEAT SHEET
# =============================================================================
#
# SGLANG_USE_MODELSCOPE=true   -> download from ModelScope instead of HF
# default                       -> false (Hugging Face is the source)
#
# Read at: process startup, by the model loader.
# Requirement: must be exported (not a bare shell variable) before launch.
#
# Minimal:
#   export SGLANG_USE_MODELSCOPE=true
#   python -m sglang.launch_server --model-path Qwen/Qwen2.5-0.5B-Instruct
#
# One-shot inline (no export needed):
#   SGLANG_USE_MODELSCOPE=true python -m sglang.launch_server ...
#
# With proxy (restricted egress):
#   export SGLANG_USE_MODELSCOPE=true
#   export HTTPS_PROXY=http://proxy.acme.internal:3128
#
# Source-pinned env-file:
#   set -a; . ./acme.env; set +a   # SGLANG_USE_MODELSCOPE=true is one line
#
# Verify:
#   echo $SGLANG_USE_MODELSCOPE                       # true
#   env | grep MODELSCOPE                             # exported
#   python -c "import os;print(os.environ.get('SGLANG_USE_MODELSCOPE'))"  # true
#   curl -fs http://127.0.0.1:8000/health
#   curl -s  http://127.0.0.1:8000/v1/models
#
# Notes:
#   - default false -> an UNSET var silently uses HF; be explicit
#   - model id unchanged for mirrored models
#   - affects download source only, not runtime behavior
#   - not all HF models are mirrored; check ModelScope first

# =============================================================================
# SECTION 9 — WHAT TO LEARN NEXT
# =============================================================================
#
# - SGLANG_CACHE_DIR (Card 28): once the source is chosen, control WHERE the
#   downloaded weights and compiled kernels are stored.
# - SGLANG_HOST_IP and SGLANG_PORT (Cards 26, 29): with the model downloaded,
#   configure how clients reach the server over the network.
# - SGLANG_ prefix convention (Card 27): the naming rule behind this variable
#   and the legacy SGL_USE_MODELSCOPE it replaced.
# - HF_HUB_OFFLINE and local model-path loading: serve a pre-downloaded
#   snapshot with zero network egress, for fully air-gapped deploys.
# - Multi-region deployment patterns: pair SGLANG_USE_MODELSCOPE with
#   region-specific env-files to route downloads per region from one image.
