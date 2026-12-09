#!/bin/bash
# =============================================================================
# CARD 26 — SGLang Server Arguments: Host IP and Port Environment Variables
# Category: Environment Variables - Server Binding (CLI-flag alternative)
# Skill Level: Beginner
# Reference: https://docs.sglang.io/docs/references/environment_variables
# =============================================================================
# This file is documentation-as-code. The export/echo blocks run safely and
# print useful state. Blocks that launch `python -m sglang.launch_server` or
# call curl require a GPU node and a running server; read and copy them in a
# GPU terminal rather than executing the whole file top to bottom.

# =============================================================================
# SECTION 1 — WHAT IS HOST IP AND PORT ENVIRONMENT VARIABLES? (ELI5)
# =============================================================================
#
# Imagine you run a food truck. Every morning you have two ways to tell your
# crew where to find you. Option A: stand at the window and shout "we park at
# spot zero-zero, walkie-talkie channel thirty-thousand" before every shift,
# and the crew writes it down each time (that is the command-line flag:
# --host 0.0.0.0 --port 30000 repeated on every launch). Option B: pin one
# permanent note on the dashboard that says "we always park at spot zero-zero
# and use channel thirty-thousand" (that is the environment variable). When
# you turn the key, the crew already knows the spot and the channel, so you
# never have to shout again.
#
# SGLang gives you Option B with two environment variables:
#   SGLANG_HOST_IP  -> the parking spot (default 0.0.0.0, all interfaces)
#   SGLANG_PORT     -> the walkie-talkie channel (auto-detected if unset)
#
# Set them once in the environment (a Docker env-file, a CI runner secret, a
# shell profile) and every `python -m sglang.launch_server ...` in that
# environment inherits them, so the launch command no longer needs --host and
# --port.
#
# So in code, that means you export two variables once, then launch the server
# with no host/port flags, and the server reads them from the environment.

# =============================================================================
# SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
# =============================================================================
#
# The pain: every launch script, every container entrypoint, every CI job and
# every runbook repeats `--host 0.0.0.0 --port 30000` by hand. When ops wants
# to move the port from 30000 to 8000, they grep through N files and miss one.
# Containers that bake the flag into the image cannot be retuned without a
# rebuild. The flag lives next to the model path and gets copy-pasted into
# places it does not belong.
#
# BEFORE — host/port pinned on every launch, duplicated across files:

# # analytics-deploy.sh
# python -m sglang.launch_server \
#   --model-path Qwen/Qwen2.5-0.5B-Instruct \
#   --host 0.0.0.0 --port 30000
# # batch-scoring.sh
# python -m sglang.launch_server \
#   --model-path Qwen/Qwen2.5-0.5B-Instruct \
#   --host 0.0.0.0 --port 30000
# # ops changes the port -> edit every file, miss one -> a stale 30000 lingers.

# AFTER — host/port declared once in the environment, launches stay clean:

# export SGLANG_HOST_IP=0.0.0.0
# export SGLANG_PORT=30000
# # analytics-deploy.sh
# python -m sglang.launch_server --model-path Qwen/Qwen2.5-0.5B-Instruct
# # batch-scoring.sh
# python -m sglang.launch_server --model-path Qwen/Qwen2.5-0.5B-Instruct
# # ops retunes the port in ONE env file -> every launch picks it up.

# What improved: a single source of truth for host and port. Retuning the
# endpoint is a one-line env edit, not a multi-file hunt, and the launch
# command shrinks back to what it is actually about: the model.

# =============================================================================
# SECTION 3 — CORE MENTAL MODEL
# =============================================================================
#
# - SGLANG_HOST_IP and SGLANG_PORT are process environment variables read at
#   server startup. They are an ALTERNATIVE to the --host/--port CLI flags.
# - When the matching CLI flag is OMITTED, the server falls back to the env
#   var. Pass the flag explicitly only when you want to override the env value
#   for one specific launch.
# - SGLANG_HOST_IP defaults to 0.0.0.0 (all IPv4 interfaces on the host).
# - SGLANG_PORT is auto-detected when unset (the server picks an available
#   port), so a fixed value is opt-in, not required.
# - They are inherited like any env var: a parent shell, a Docker --env-file,
#   a Kubernetes ConfigMap, or a CI runner secret can all provide them.
#
# Decision flow at startup:
#
#   startup
#      |
#      v
#   is --host flag given?  -- yes --> use the flag value
#      | no
#      v
#   is SGLANG_HOST_IP set?  -- yes --> use the env value (default 0.0.0.0)
#      | no
#      v
#   bind 0.0.0.0
#
#   (same ladder for --port vs SGLANG_PORT, with auto-detect at the bottom)
#
# Common misconceptions:
# - "SGLANG_HOST_IP replaces --host forever." No. The CLI flag still works and
#   overrides the env var for that one launch; the env var is the default.
# - "Setting SGLANG_PORT also changes the client URL." No. The client must
#   still point at the same port; the env var configures the server only.
# - "0.0.0.0 means the public internet can reach me." No. It means every local
#   network interface; a firewall, NAT, or security group still gates access.

# =============================================================================
# SECTION 4 — APPLICATION SCENARIOS
# =============================================================================

# ---------------------------------------------------------------------------
# Scenario 4A — Containerized Acme analytics service (config/infra)
# Problem: Acme Corp ships a model server inside a Docker image used by three
# environments (dev, staging, prod) that differ only in host and port. Baking
# --host/--port into the image forces a rebuild per environment.
# Why this fits: env vars let one image run anywhere; the operator tunes
# SGLANG_HOST_IP and SGLANG_PORT through an env-file per environment.
# ---------------------------------------------------------------------------

# acme-analytics.env (one line per environment; loaded with --env-file)
export SGLANG_HOST_IP=0.0.0.0
export SGLANG_PORT=8000
export ACME_MODEL=Qwen/Qwen2.5-0.5B-Instruct

# The container entrypoint is now environment-agnostic: no host/port flags.
python -m sglang.launch_server --model-path "${ACME_MODEL}"
# Expected output:
# [launch_server] The server is fired up and ready to get rolling.
# (bound to 0.0.0.0:8000 because the env vars supplied the values)

# ---------------------------------------------------------------------------
# Scenario 4B — Internal API gateway with a model-server sidecar (web/API)
# Problem: The Acme support API runs a model server as a sidecar and must
# reach it on a stable internal address without hardcoding flags into the
# gateway config.
# Why this fits: the gateway reads SGLANG_HOST_IP/SGLANG_PORT from the same
# env source, so the gateway URL and the server bind stay in sync.
# ---------------------------------------------------------------------------

# Shared env injected into both the sidecar and the gateway container.
export SGLANG_HOST_IP=127.0.0.1
export SGLANG_PORT=9000
export ACME_MODEL=meta-llama/Llama-3.2-1B-Instruct

# Sidecar: launch with no host/port flags; it binds 127.0.0.1:9000.
python -m sglang.launch_server --model-path "${ACME_MODEL}" --api-key acme-sidecar-key &

# Gateway reads the same vars to build the upstream URL (no magic numbers).
UPSTREAM="http://${SGLANG_HOST_IP}:${SGLANG_PORT}"
echo "Gateway forwarding chat to ${UPSTREAM}"
curl -s "${UPSTREAM}/v1/chat/completions" \
  -H "Authorization: Bearer acme-sidecar-key" \
  -H "Content-Type: application/json" \
  -d '{"model":"meta-llama/Llama-3.2-1B-Instruct","messages":[{"role":"user","content":"Classify the Acme support ticket priority"}]}'
# Expected output (truncated):
# Gateway forwarding chat to http://127.0.0.1:9000
# {"id":"...","object":"chat.completion","choices":[{"message":{"role":"assistant","content":"priority: high"}}]}

# ---------------------------------------------------------------------------
# Scenario 4C — CI runner smoke test driven by env vars (CLI/automation)
# Problem: A CI pipeline must launch the server, prove it is healthy, and tear
# it down, with the host/port supplied by CI variables (not committed flags).
# Why this fits: env vars keep the launch command stable while CI injects the
# endpoint per runner, so the same script works on every runner.
# ---------------------------------------------------------------------------

# CI provides these; defaults make the script runnable locally too.
export SGLANG_HOST_IP="${SGLANG_HOST_IP:-127.0.0.1}"
export SGLANG_PORT="${SGLANG_PORT:-9100}"
export ACME_MODEL="Qwen/Qwen2.5-0.5B-Instruct"

# Launch with NO host/port flags; the server reads the env vars.
python -m sglang.launch_server --model-path "${ACME_MODEL}" &
SERVER_PID=$!

# Health-gate using the same env vars (single source of truth).
READY=0
for _ in $(seq 1 120); do
  if curl -fs "http://${SGLANG_HOST_IP}:${SGLANG_PORT}/health" >/dev/null 2>&1; then
    READY=1; break
  fi
  sleep 1
done

if [ "$READY" -eq 1 ]; then
  echo "CI smoke OK at http://${SGLANG_HOST_IP}:${SGLANG_PORT}"
  curl -s "http://${SGLANG_HOST_IP}:${SGLANG_PORT}/v1/models" | head -c 120
else
  echo "CI smoke FAILED: server not ready in 120s" >&2
fi
kill "$SERVER_PID" 2>/dev/null || true
# Expected output:
# CI smoke OK at http://127.0.0.1:9100
# {"object":"list","data":[{"id":"Qwen/Qwen2.5-0.5B-Instruct", ...}]}

# =============================================================================
# SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
# =============================================================================
#
# We build an env-driven deploy script for the Acme analytics model. Each step
# adds one concern: minimal launch, env defaults, validation, cleanup.

# STEP 1 — minimal: drive host/port purely from env vars
# ---------------------------------------------------------------------------

# deploy_acme_env.sh — step 1
export SGLANG_HOST_IP=0.0.0.0
export SGLANG_PORT=8000
python -m sglang.launch_server --model-path Qwen/Qwen2.5-0.5B-Instruct
# What changed: no --host/--port flags; the server reads the two env vars.
# Why: prove the env path works end to end before adding any logic.
# Run: bash deploy_acme_env.sh
# Expected: "The server is fired up and ready to get rolling." on 0.0.0.0:8000.
# Predict before you run: if you forget to export SGLANG_PORT, what port does
# the server use? The auto-detected one (a free port), NOT 8000.

# STEP 2 — add feature A: sensible defaults so the script runs anywhere
# ---------------------------------------------------------------------------

# deploy_acme_env.sh — step 2
export SGLANG_HOST_IP="${ACME_HOST_IP:-0.0.0.0}"
export SGLANG_PORT="${ACME_PORT:-8000}"
export ACME_MODEL="${ACME_MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"
python -m sglang.launch_server --model-path "${ACME_MODEL}"
# What changed: each env var falls back to a default if the operator did not
# set it, so local dev and prod share one script.
# Why: removes the "works on my machine" gap between environments.
# Run: ACME_PORT=8200 bash deploy_acme_env.sh
# Expected: server binds 0.0.0.0:8200.
# Predict: if ACME_HOST_IP is unset, does the server bind loopback or all
# interfaces? All interfaces, because the default fallback is 0.0.0.0.

# STEP 3 — add feature B: pre-flight validation (range + port free)
# ---------------------------------------------------------------------------

# deploy_acme_env.sh — step 3
set -uo pipefail
export SGLANG_HOST_IP="${ACME_HOST_IP:-0.0.0.0}"
export SGLANG_PORT="${ACME_PORT:-8000}"
export ACME_MODEL="${ACME_MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"

# Validate the port is an integer in range before handing it to the server.
if ! [[ "${SGLANG_PORT}" =~ ^[0-9]+$ ]] || [ "${SGLANG_PORT}" -lt 1 ] || [ "${SGLANG_PORT}" -gt 65535 ]; then
  echo "Invalid SGLANG_PORT: ${SGLANG_PORT}" >&2; exit 2
fi
# Fail fast if something already holds the port.
if nc -z "${SGLANG_HOST_IP}" "${SGLANG_PORT}" 2>/dev/null; then
  echo "Port ${SGLANG_PORT} on ${SGLANG_HOST_IP} already in use" >&2; exit 3
fi
python -m sglang.launch_server --model-path "${ACME_MODEL}"
# What changed: range check + free-port check before launch.
# Why: surface config errors before the server wastes a model load.
# Run: ACME_PORT=99999 bash deploy_acme_env.sh
# Expected: "Invalid SGLANG_PORT: 99999" and exit 2.
# Predict: does the nc -z check catch a server that starts AFTER the check?
# No; it is a pre-flight snapshot only, not a lock.

# STEP 4 — harden: background launch, health gate, cleanup trap
# ---------------------------------------------------------------------------

# deploy_acme_env.sh — step 4 (final)
set -uo pipefail
export SGLANG_HOST_IP="${ACME_HOST_IP:-0.0.0.0}"
export SGLANG_PORT="${ACME_PORT:-8000}"
export ACME_MODEL="${ACME_MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"

if ! [[ "${SGLANG_PORT}" =~ ^[0-9]+$ ]] || [ "${SGLANG_PORT}" -lt 1 ] || [ "${SGLANG_PORT}" -gt 65535 ]; then
  echo "Invalid SGLANG_PORT: ${SGLANG_PORT}" >&2; exit 2
fi
if nc -z "${SGLANG_HOST_IP}" "${SGLANG_PORT}" 2>/dev/null; then
  echo "Port ${SGLANG_PORT} on ${SGLANG_HOST_IP} already in use" >&2; exit 3
fi

SERVER_PID=""
cleanup() {
  [ -n "${SERVER_PID}" ] && kill "${SERVER_PID}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

python -m sglang.launch_server --model-path "${ACME_MODEL}" &
SERVER_PID=$!

for _ in $(seq 1 120); do
  if curl -fs "http://${SGLANG_HOST_IP}:${SGLANG_PORT}/health" >/dev/null 2>&1; then
    echo "Ready at http://${SGLANG_HOST_IP}:${SGLANG_PORT} (pid ${SERVER_PID})"
    wait "${SERVER_PID}"; exit 0
  fi
  sleep 1
done
echo "Server not ready in 120s" >&2; exit 1
# What changed: background launch, readiness loop keyed on the env vars, and a
# cleanup trap so Ctrl-C never orphans the server.
# Why: the script is now safe to run as a long-lived service entrypoint.
# Run: bash deploy_acme_env.sh
# Expected: "Ready at http://0.0.0.0:8000 (pid <N>)".
# Predict: what kills the server when you Ctrl-C the script? The EXIT/INT/TERM
# trap calls cleanup(), which sends SIGTERM to SERVER_PID.

# =============================================================================
# SECTION 6 — EXERCISES (EXACTLY 3) + SOLUTIONS
# =============================================================================

# ---------------------------------------------------------------------------
# EXERCISE 1 (EASY) — Convert a flag-based launch to an env-based launch
# ---------------------------------------------------------------------------
# Title: Drop --host/--port in favor of SGLANG_HOST_IP / SGLANG_PORT
# Problem: A teammate launches the server with `python -m sglang.launch_server
# --model-path Qwen/Qwen2.5-0.5B-Instruct --host 0.0.0.0 --port 8000`. Rewrite
# the launch so the host and port come from environment variables and the
# python command carries no host/port flags. Confirm with curl /health.
# Acceptance criteria: /health returns 200 and `env | grep SGLANG` shows both
# variables exported.
#
# Starter code:

# # TODO: export the two env vars
# # TODO: launch WITHOUT --host/--port
# python -m sglang.launch_server --model-path Qwen/Qwen2.5-0.5B-Instruct
# # TODO: curl /health
#
# # <details><summary>Hint</summary>
# # export SGLANG_HOST_IP and SGLANG_PORT BEFORE the python command, in the
# # same shell. Then poll http://${SGLANG_HOST_IP}:${SGLANG_PORT}/health.
# # </details>
#
# # <details><summary>Show solution</summary>
# export SGLANG_HOST_IP=0.0.0.0
# export SGLANG_PORT=8000
# python -m sglang.launch_server --model-path Qwen/Qwen2.5-0.5B-Instruct &
# for _ in $(seq 1 120); do
#   curl -fs "http://${SGLANG_HOST_IP}:${SGLANG_PORT}/health" >/dev/null 2>&1 && break
#   sleep 1
# done
# curl -s "http://${SGLANG_HOST_IP}:${SGLANG_PORT}/v1/models"
# env | grep SGLANG
# # Why this works: the server reads the env vars at startup because no flag
# # overrides them; curl uses the same vars so client and server agree.
# # Expected: a JSON model list, plus two lines from `env | grep SGLANG`.
# # </details>

# ---------------------------------------------------------------------------
# EXERCISE 2 (MEDIUM) — Docker env-file driven configuration
# ---------------------------------------------------------------------------
# Title: Tune host/port for three environments without rebuilding the image
# Problem: Acme ships one Docker image for the analytics model. Provide a
# shell snippet that (1) sources an env-file to set SGLANG_HOST_IP and
# SGLANG_PORT, (2) launches the server with no host/port flags, and (3) waits
# for /health using the env values. Then show the one-line diff between a
# staging env-file (port 8100) and a prod env-file (port 8200).
# Acceptance criteria: changing only the env-file moves the bound port, and
# the launch command is byte-identical across environments.
#
# Starter code:

# # acme.env  (TODO: fill host and port)
# SGLANG_HOST_IP=
# SGLANG_PORT=
# # deploy.sh
# # TODO: source acme.env
# # TODO: launch with NO host/port flags
# # TODO: health-gate with the env values
#
# # <details><summary>Hint</summary>
# # `set -a; . ./acme.env; set +a` exports every variable in the file. Keep
# # the python line free of --host/--port. Staging vs prod differ only in the
# # SGLANG_PORT line of acme.env.
# # </details>
#
# # <details><summary>Show solution</summary>
# # --- acme.staging.env ---
# # SGLANG_HOST_IP=0.0.0.0
# # SGLANG_PORT=8100
# # --- acme.prod.env ---
# # SGLANG_HOST_IP=0.0.0.0
# # SGLANG_PORT=8200
# # --- deploy.sh (identical for both) ---
# set -uo pipefail
# ENV_FILE="${1:-acme.staging.env}"
# set -a; . "./${ENV_FILE}"; set +a
# python -m sglang.launch_server --model-path Qwen/Qwen2.5-0.5B-Instruct &
# PID=$!
# for _ in $(seq 1 120); do
#   curl -fs "http://${SGLANG_HOST_IP}:${SGLANG_PORT}/health" >/dev/null 2>&1 && break
#   sleep 1
# done
# echo "Serving on http://${SGLANG_HOST_IP}:${SGLANG_PORT}"
# wait "$PID"
# # Why this works: `set -a` exports every var read from the env-file, so the
# # server and the curl loop share one source of truth; the launch command
# # never mentions host/port, so staging and prod differ only in the env-file.
# # Expected: "Serving on http://0.0.0.0:8100" (staging) or ":8200" (prod).
# # </details>

# ---------------------------------------------------------------------------
# EXERCISE 3 (CHALLENGING) — Env defaults, validation, and flag override
# ---------------------------------------------------------------------------
# Title: Build a launcher that respects env defaults and detects a flag override
# Problem: Write deploy.sh that (1) exports SGLANG_HOST_IP/SGLANG_PORT with
# defaults if unset, (2) validates the port range, (3) launches the server
# with NO host/port flags, (4) health-gates, and (5) prints a WARNING if the
# user ALSO passed --port on the command line (an override that beats the env
# var). Edge case: the user runs `./deploy.sh --port 9300`; the server ends up
# on 9300, not on the env value, and the script must warn and still health-gate
# against the ACTUAL port (9300).
# Acceptance criteria: with no extra args it binds the env port; with
# `--port 9300` it binds 9300, prints a warning, and health-gates 9300.
#
# Starter code:

# # TODO: default + validate SGLANG_HOST_IP / SGLANG_PORT
# # TODO: detect a --port arg in "$@" and record the override
# # TODO: launch python ... "$@"  (so flags pass through)
# # TODO: health-gate against the EFFECTIVE port (override or env)
#
# # <details><summary>Hint</summary>
# # Inspect "$@" for a --port token; the value after it is the override. Pass
# # "$@" straight to the python command so the flag reaches the server. The
# # effective port is the override if present, else ${SGLANG_PORT}.
# # </details>
#
# # <details><summary>Show solution</summary>
# set -uo pipefail
# export SGLANG_HOST_IP="${ACME_HOST_IP:-0.0.0.0}"
# export SGLANG_PORT="${ACME_PORT:-8000}"
# if ! [[ "${SGLANG_PORT}" =~ ^[0-9]+$ ]] || [ "${SGLANG_PORT}" -lt 1 ] || [ "${SGLANG_PORT}" -gt 65535 ]; then
#   echo "Invalid SGLANG_PORT: ${SGLANG_PORT}" >&2; exit 2
# fi
# EFFECTIVE_PORT="${SGLANG_PORT}"
# # Scan args for a --port override.
# ARGS=("$@")
# for ((i=0; i<${#ARGS[@]}; i++)); do
#   if [ "${ARGS[$i]}" = "--port" ] && (( i+1 < ${#ARGS[@]} )); then
#     EFFECTIVE_PORT="${ARGS[$((i+1))]}"
#     echo "WARNING: --port ${EFFECTIVE_PORT} overrides SGLANG_PORT=${SGLANG_PORT}" >&2
#   fi
# done
# python -m sglang.launch_server --model-path Qwen/Qwen2.5-0.5B-Instruct "$@" &
# PID=$!
# cleanup() { kill "$PID" 2>/dev/null || true; }
# trap cleanup EXIT INT TERM
# for _ in $(seq 1 120); do
#   curl -fs "http://${SGLANG_HOST_IP}:${EFFECTIVE_PORT}/health" >/dev/null 2>&1 && break
#   sleep 1
# done
# echo "Ready at http://${SGLANG_HOST_IP}:${EFFECTIVE_PORT}"
# wait "$PID"
# # Why this works: the env vars supply defaults; "$@" forwards any CLI flags to
# # the server so an explicit --port wins at the server level; the script
# # detects the override and health-gates against the EFFECTIVE port so the
# # readiness check still matches reality. Expected: with no args, "Ready at
# # http://0.0.0.0:8000"; with `--port 9300`, a warning line then "Ready at
# # http://0.0.0.0:9300".
# # </details>

# =============================================================================
# SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
# =============================================================================
#
# PITFALL 1 — Set the env var but did not export it
# Symptom: server ignores SGLANG_HOST_IP / SGLANG_PORT and uses defaults.
# Cause: `SGLANG_PORT=8000` without `export` sets a shell variable, not an
# environment variable, so the child python process never sees it.
# Fix: export it, or prefix the command.
#   export SGLANG_PORT=8000
#   # or inline for one command:
#   SGLANG_HOST_IP=0.0.0.0 SGLANG_PORT=8000 python -m sglang.launch_server ...
#
# PITFALL 2 — Set the env var in the wrong shell
# Symptom: the server still binds the default port.
# Cause: you exported the var in terminal A, then launched the server in
# terminal B (a different process tree).
# Fix: export and launch in the same shell, or put the export in a sourced
# env-file / shell profile.
#   set -a; . ./acme.env; set +a
#   python -m sglang.launch_server ...
#
# PITFALL 3 — Client URL out of sync with the env port
# Symptom: server is up but curl times out or hits the wrong port.
# Cause: the client hardcodes 30000 while the server read SGLANG_PORT=8000.
# Fix: build the client URL from the same env vars.
#   curl "http://${SGLANG_HOST_IP}:${SGLANG_PORT}/v1/models"
#
# PITFALL 4 — Leftover --host/--port flag silently overrides the env var
# Symptom: you set SGLANG_PORT=8000 but the server binds 30000.
# Cause: a copy-pasted launch still carries --port 30000, which overrides the
# env value for that launch.
# Fix: drop the flags, or keep them only where you want a one-off override.
#   python -m sglang.launch_server --model-path ...   # no --host/--port
#
# PITFALL 5 — Unset SGLANG_PORT leads to a surprising auto-detected port
# Symptom: the server starts on an unexpected high port; clients cannot find it.
# Cause: SGLANG_PORT is auto-detected when unset, so the bound port is not
# fixed.
# Fix: always set SGLANG_PORT explicitly in shared environments.
#   export SGLANG_PORT=8000
#
# DEBUGGING CHECKLIST:
# 1. Confirm the value is exported: `env | grep SGLANG` shows both vars.
# 2. Confirm the child sees them: `python -c "import os;print(os.environ.get('SGLANG_PORT'))"`.
# 3. Confirm no leftover flag: the launch line has no --host/--port.
# 4. Confirm the bind: `ss -ltnp | grep python` shows the real (host, port).
# 5. Confirm the client matches: the curl URL uses the same env vars.

# =============================================================================
# SECTION 8 — CHEAT SHEET
# =============================================================================
#
# SGLANG_HOST_IP=0.0.0.0   -> server bind address (default 0.0.0.0)
# SGLANG_PORT=30000        -> server port (auto-detected if unset)
#
# Read at: process startup, as the fallback when --host/--port are omitted.
# Override: an explicit --host/--port flag beats the env var for one launch.
#
# Minimal (env-driven, no flags):
#   export SGLANG_HOST_IP=0.0.0.0
#   export SGLANG_PORT=8000
#   python -m sglang.launch_server --model-path Qwen/Qwen2.5-0.5B-Instruct
#
# One-shot inline (no export needed):
#   SGLANG_HOST_IP=0.0.0.0 SGLANG_PORT=8000 python -m sglang.launch_server ...
#
# Source an env-file:
#   set -a; . ./acme.env; set +a
#
# Verify:
#   env | grep SGLANG
#   ss -ltnp | grep python
#   curl -fs "http://${SGLANG_HOST_IP}:${SGLANG_PORT}/health"
#
# Docker / Kubernetes:
#   docker run --env-file acme.env <image> python -m sglang.launch_server ...
#   env: ConfigMap key SGLANG_PORT -> container env SGLANG_PORT

# =============================================================================
# SECTION 9 — WHAT TO LEARN NEXT
# =============================================================================
#
# - SGLANG_HOST_IP and SGLANG_PORT as a pair (Card 29): the dedicated reference
#   for these two variables, their defaults, and the auto-detect behavior.
# - SGLANG_ prefix convention and the SGL_ removal (Card 27): why these names
#   start with SGLANG_ and what happens to legacy SGL_* variables in 1.0.
# - Host and port binding with CLI flags (Card 21): the --host/--port side of
#   the same coin, useful when you need a one-off override of the env value.
# - SGLANG_CACHE_DIR (Card 28): another env var in the same family, for kernel
#   and weights cache placement.
# - SGLANG_USE_MODELSCOPE (Card 30): pair env-driven binding with env-driven
#   model download source for a fully environment-configured server.
