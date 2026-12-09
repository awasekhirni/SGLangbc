#!/bin/bash
# =============================================================================
# CARD 7 — SGLang Server Arguments: Model, Host, and Port
# Category: Configuration - Server Launch
# Skill Level: Beginner
# Reference: https://docs.sglang.io/docs/advanced_features/server_arguments
# =============================================================================
# Purpose: Configure fundamental server launch arguments: --model-path,
# --host, --port, and the optional --tokenizer-path.

# =============================================================================
# SECTION 1 — WHAT ARE MODEL, HOST, AND PORT ARGUMENTS? (ELI5)
# =============================================================================
# Imagine you are opening a new branch of a coffee shop. Before you can serve
# anyone, you have to make three decisions and tell the staff:
#
#   1. WHAT you will brew and sell — the beans, the recipe, the whole product.
#      In SGLang this is --model-path: which model to load into GPU memory.
#   2. WHICH STREET the shop sits on — a quiet back alley only locals know
#      (127.0.0.1, localhost) or a main road anyone can walk up to (0.0.0.0).
#      In SGLang this is --host.
#   3. WHICH DOOR number on that street customers knock on. Two shops can share
#      a street but each needs its own door number. In SGLang this is --port.
#
# There is also an optional fourth decision: which RECIPE BOOK the baristas
# follow to turn beans into drinks. Usually the book ships inside the bean bag
# (the tokenizer bundled with the model), but sometimes you want a different
# book — for a fine-tuned model or a merged tokenizer. That is --tokenizer-path.
#
# Until you pick the first three and the staff finish setting up the machines,
# the shop is dark and the door is locked. Once they are ready, customers
# (requests) can walk up to that street, find that door, and order a drink.
#
# So in code, that means: `sglang serve --model-path <model> --host <addr>
# --port <num>` is the one command that picks the product and opens the door.

# =============================================================================
# SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
# =============================================================================
# Without explicit model/host/port arguments, the server either refuses to
# start (model-path has no default) or starts on defaults that are wrong for
# your situation: host 127.0.0.1 that no other machine can reach, or a port
# that collides with another instance you already run.
#
# BEFORE — model path missing, defaults only, and a colleague's app on another
# VM cannot connect:

# sglang serve
# # ERROR: the following arguments are required: --model-path
# # Server refuses to start with no model to load.

# sglang serve --model-path meta-llama/Meta-Llama-3-8B-Instruct
# # Starts on 127.0.0.1:30000 by default. From another machine:
# #   curl http://10.0.20.15:30000/v1/models  -> connection refused
# # because 127.0.0.1 only listens on loopback.

# AFTER — explicit model, host, and port so the right model is loaded and the
# right machines can reach it:

# sglang serve --model-path meta-llama/Meta-Llama-3-8B-Instruct \
#   --host 0.0.0.0 --port 30000
# # Loads the model, binds all interfaces, listens on 30000. From another
# # machine: curl http://10.0.20.15:30000/v1/models returns the model list.

# What improved: the model is named explicitly (no guesswork about which
# weights are loaded), the host is network-reachable, and the port is
# documented and stable for clients and firewall rules.

# =============================================================================
# SECTION 3 — CORE MENTAL MODEL
# =============================================================================
# - --model-path is REQUIRED. It accepts a HuggingFace repo id (e.g.
#   "meta-llama/Meta-Llama-3-8B-Instruct") or a local directory path that
#   contains the weights and config. Nothing else starts without it.
# - --host defaults to 127.0.0.1 (loopback only). Use 0.0.0.0 to accept
#   connections from other machines on your network.
# - --port defaults to 30000. Pick a unique high port (8000+) per instance.
# - --tokenizer-path is OPTIONAL. It overrides the tokenizer that ships inside
#   the model dir, useful for fine-tuned models whose tokenizer differs.
# - The model is loaded once at startup; the `model` field in later requests
#   must match this --model-path string (it does not trigger a reload).
#
# Internal flow:
#
#   sglang serve --model-path M --host H --port P [--tokenizer-path T]
#        |
#        v
#   [load model M (+ tokenizer T) into GPU memory]
#        |
#        v
#   [bind socket H:P]  --> [listen()]
#        |
#        v
#   client (curl / OpenAI SDK) --TCP--> H:P --> handler --> loaded model
#
# Common misconceptions:
# - "I can omit --model-path and the server picks a default." No. --model-path
#   is required; the server exits with an argument error without it.
# - "--model-path downloads the model at request time." No. It is resolved and
#   loaded once at startup (cached from HF or read from disk).
# - "--host 0.0.0.0 means the public internet can reach me." No. It means all
#   local network interfaces; a firewall or NAT still gates outside access.

# =============================================================================
# SECTION 4 — APPLICATION SCENARIOS
# =============================================================================

# ---------------------------------------------------------------------------
# Scenario 4A — Internal dev team: shared model on a GPU box (web/API serving)
# ---------------------------------------------------------------------------
# Problem: Acme's platform team runs one A100 box shared by three app teams.
# They want a single Qwen model exposed on the corporate network so each
# team's service can call it.
# Why this fits: --model-path names the shared model, --host 0.0.0.0 exposes
# it on the network, --port 30000 is the stable endpoint clients configure.

# Launch the shared model bound to all interfaces on the default port.
sglang serve \
  --model-path Qwen/Qwen2.5-7B-Instruct \
  --host 0.0.0.0 \
  --port 30000 &
# Background it (&) so the shell is free; the server logs readiness.

# From any app VM on the same network, confirm it is up and get the model id:
curl -s http://10.0.20.15:30000/v1/models
# Expected output:
# {"object":"list","data":[{"id":"Qwen/Qwen2.5-7B-Instruct","object":"model"}]}

# ---------------------------------------------------------------------------
# Scenario 4B — Local data scientist: private model for a notebook (data-processing)
# ---------------------------------------------------------------------------
# Problem: A data scientist experiments with a model on their laptop and does
# not want colleagues on the office Wi-Fi to query it. They need it reachable
# only from their own notebooks and Jupyter kernel.
# Why this fits: --host 127.0.0.1 keeps the socket on loopback; only local
# processes can connect.

# Bind loopback only, on a non-default port to avoid colliding with teammates.
sglang serve \
  --model-path Qwen/Qwen2.5-0.5B-Instruct \
  --host 127.0.0.1 \
  --port 8001 &

# From the notebook (same machine), query loopback:
curl -s http://127.0.0.1:8001/v1/models | head -c 120
# Expected output:
# {"object":"list","data":[{"id":"Qwen/Qwen2.5-0.5B-Instruct", ...}]}

# ---------------------------------------------------------------------------
# Scenario 4C — CLI/automation: serve a fine-tuned model from disk with a
# custom tokenizer
# ---------------------------------------------------------------------------
# Problem: Acme fine-tuned Llama-3-8B on internal support transcripts and
# merged a larger tokenizer. The merged weights live in /models/acme-llama-ft
# and the tokenizer in /models/acme-llama-ft/tokenizer. A deploy script must
# serve the local weights with the custom tokenizer.
# Why this fits: --model-path accepts a local directory, and --tokenizer-path
# points at the merged tokenizer that differs from the base model's default.

# Point --model-path at the local directory (no download), and override the
# tokenizer with --tokenizer-path.
sglang serve \
  --model-path /models/acme-llama-ft \
  --tokenizer-path /models/acme-llama-ft/tokenizer \
  --host 0.0.0.0 \
  --port 30001 \
  --api-key acme-ft-2026 &

# Verify the local model is loaded under its directory name:
curl -s http://0.0.0.0:30001/v1/models -H "Authorization: Bearer acme-ft-2026"
# Expected output:
# {"object":"list","data":[{"id":"/models/acme-llama-ft","object":"model"}]}

# A quick chat request to confirm the custom tokenizer is active:
curl -s http://0.0.0.0:30001/v1/chat/completions \
  -H "Authorization: Bearer acme-ft-2026" \
  -H "Content-Type: application/json" \
  -d '{"model":"/models/acme-llama-ft","messages":[{"role":"user","content":"Refund status for INV-22047?"}]}'
# Expected output (truncated):
# {"id":"...","choices":[{"message":{"role":"assistant","content":"INV-22047 refund is pending approval."}}]}

# ---------------------------------------------------------------------------
# Scenario 4D — Testing/debugging: confirm what the server actually loaded
# ---------------------------------------------------------------------------
# Problem: After launch you are unsure which model id to pass in requests, or
# whether the custom tokenizer took effect. You need a quick probe.
# Why this fits: /v1/models reports the loaded id, and a tiny chat request
# confirms the tokenizer round-trips your text.

# List loaded models to get the exact id to use as `model` in requests.
curl -s http://0.0.0.0:30001/v1/models -H "Authorization: Bearer acme-ft-2026" | python3 -c "import sys,json; print(json.load(sys.stdin)['data'][0]['id'])"
# Expected output:
# /models/acme-llama-ft

# =============================================================================
# SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
# =============================================================================
# We build a deploy script for "Acme Support Bot" that launches the server
# with explicit model/host/port, waits until it is healthy, and prints the
# endpoint.
#
# STEP 1 — minimal working version
# ---------------------------------------------------------------------------

# deploy_acme_support.sh — step 1
MODEL_PATH="Qwen/Qwen2.5-7B-Instruct"
sglang serve \
  --model-path "$MODEL_PATH" \
  --host 127.0.0.1 \
  --port 30000 &
# What changed vs `sglang serve` alone: named the model and set host/port.
# Why: --model-path is required; explicit host/port give a stable endpoint.
# Run: bash deploy_acme_support.sh
# Expected: server logs "The server is fired up and ready to get rolling."
# Predict before you run: does the script return immediately or wait? It
# returns immediately — the server is backgrounded but not yet ready.

# ---------------------------------------------------------------------------
# STEP 2 — add feature A: health-check wait loop
# ---------------------------------------------------------------------------

# deploy_acme_support.sh — step 2
MODEL_PATH="Qwen/Qwen2.5-7B-Instruct"
HOST="127.0.0.1"
PORT=30000
sglang serve \
  --model-path "$MODEL_PATH" \
  --host "$HOST" --port "$PORT" &

# Poll /health until it responds 200, max ~60 seconds.
for i in $(seq 1 60); do
  if curl -fs "http://$HOST:$PORT/health" >/dev/null 2>&1; then
    echo "Server healthy at http://$HOST:$PORT"
    exit 0
  fi
  sleep 1
done
echo "Server did not become healthy in 60s" >&2
exit 1
# What changed: added a readiness loop keyed on /health.
# Why: callers should not get connection-refused during the ~10-30s startup.
# Run: bash deploy_acme_support.sh
# Expected: "Server healthy at http://127.0.0.1:30000"
# Predict: how many seconds does the loop take? Usually 10-30s for a 7B model.

# ---------------------------------------------------------------------------
# STEP 3 — add feature B: configurable model/host/port via env vars
# ---------------------------------------------------------------------------

# deploy_acme_support.sh — step 3
MODEL_PATH="${ACME_MODEL:-Qwen/Qwen2.5-7B-Instruct}"
HOST="${ACME_HOST:-127.0.0.1}"
PORT="${ACME_PORT:-30000}"
TOKENIZER_PATH="${ACME_TOKENIZER:-}"

# Build the optional --tokenizer-path flag only if an override was given.
TOKENIZER_ARG=()
if [ -n "$TOKENIZER_PATH" ]; then
  TOKENIZER_ARG=(--tokenizer-path "$TOKENIZER_PATH")
fi

sglang serve \
  --model-path "$MODEL_PATH" \
  --host "$HOST" --port "$PORT" \
  "${TOKENIZER_ARG[@]}" &

for i in $(seq 1 60); do
  if curl -fs "http://$HOST:$PORT/health" >/dev/null 2>&1; then
    echo "Server healthy at http://$HOST:$PORT (model=$MODEL_PATH)"
    exit 0
  fi
  sleep 1
done
echo "Server did not become healthy in 60s" >&2
exit 1
# What changed: model/host/port/tokenizer come from env with sensible defaults.
# Why: same script works for local dev (defaults) and prod (ACME_HOST=0.0.0.0),
# and supports a custom tokenizer without editing the script.
# Run: ACME_HOST=0.0.0.0 ACME_PORT=30001 bash deploy_acme_support.sh
# Expected: "Server healthy at http://0.0.0.0:30001 (model=Qwen/Qwen2.5-7B-Instruct)"
# Predict: will curl http://0.0.0.0:30001 work from another machine? Only if the
# network routes to this host — 0.0.0.0 binds all local interfaces, not the
# whole internet.

# ---------------------------------------------------------------------------
# STEP 4 — harden: argument validation and cleanup trap
# ---------------------------------------------------------------------------

# deploy_acme_support.sh — step 4 (final)
set -euo pipefail
MODEL_PATH="${ACME_MODEL:-Qwen/Qwen2.5-7B-Instruct}"
HOST="${ACME_HOST:-127.0.0.1}"
PORT="${ACME_PORT:-30000}"
TOKENIZER_PATH="${ACME_TOKENIZER:-}"

# Validate port is an integer in the valid range.
if ! [[ "$PORT" =~ ^[0-9]+$ ]] || [ "$PORT" -lt 1 ] || [ "$PORT" -gt 65535 ]; then
  echo "Invalid ACME_PORT: $PORT" >&2; exit 2
fi

# Fail fast if the port is already taken.
if nc -z "$HOST" "$PORT" 2>/dev/null; then
  echo "Port $PORT already in use" >&2; exit 3
fi

# If a local model dir is given, confirm it exists before launching.
if [[ "$MODEL_PATH" == /* ]] && [ ! -d "$MODEL_PATH" ]; then
  echo "Model directory not found: $MODEL_PATH" >&2; exit 4
fi

# Build the optional --tokenizer-path flag only if an override was given.
TOKENIZER_ARG=()
if [ -n "$TOKENIZER_PATH" ]; then
  TOKENIZER_ARG=(--tokenizer-path "$TOKENIZER_PATH")
fi

# Kill the server if the script exits early.
SERVER_PID=""
cleanup() {
  if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

sglang serve \
  --model-path "$MODEL_PATH" \
  --host "$HOST" --port "$PORT" \
  "${TOKENIZER_ARG[@]}" &
SERVER_PID=$!

for i in $(seq 1 60); do
  if curl -fs "http://$HOST:$PORT/health" >/dev/null 2>&1; then
    echo "Server healthy at http://$HOST:$PORT (pid $SERVER_PID, model=$MODEL_PATH)"
    wait "$SERVER_PID"
    exit 0
  fi
  sleep 1
done
echo "Server did not become healthy in 60s" >&2
exit 1
# What changed: added validation, pre-flight port/dir checks, optional
# tokenizer flag, and a cleanup trap.
# Why: avoids silent failures from bad config and orphaned server processes.
# Run: bash deploy_acme_support.sh
# Expected: clean startup, or a clear error like "Port 30000 already in use".
# Predict: what happens if you Ctrl-C after health check passes? The trap
# kills the backgrounded server before the shell exits.

# =============================================================================
# SECTION 6 — EXERCISES (EXACTLY 3) + SOLUTIONS
# =============================================================================

# ---------------------------------------------------------------------------
# EXERCISE 1 (EASY) — Launch a named model on a custom loopback port
# ---------------------------------------------------------------------------
# Title: Serve Qwen2.5-0.5B on 127.0.0.1:9000
# Problem: Start the SGLang server with --model-path Qwen/Qwen2.5-0.5B-Instruct
# bound to loopback on port 9000, wait for /health, then list models.
# Acceptance criteria: /health returns 200 and /v1/models lists exactly one
# model with id "Qwen/Qwen2.5-0.5B-Instruct".
#
# Starter code (fill in the TODOs):

# MODEL="Qwen/Qwen2.5-0.5B-Instruct"
# sglang serve \
#   --model-path "$MODEL" \
#   # TODO: set host to loopback
#   # TODO: set port to 9000
# # TODO: wait for /health, then curl /v1/models
#
# # <details><summary>Hint</summary>
# # Use --host 127.0.0.1 and --port 9000. Poll /health with `curl -fs`.
# # </details>
#
# # <details><summary>Show solution</summary>
# MODEL="Qwen/Qwen2.5-0.5B-Instruct"
# sglang serve --model-path "$MODEL" --host 127.0.0.1 --port 9000 &
# for i in $(seq 1 60); do
#   curl -fs http://127.0.0.1:9000/health >/dev/null 2>&1 && break
#   sleep 1
# done
# curl -s http://127.0.0.1:9000/v1/models
# # Why this works: --model-path loads the named model, loopback keeps it
# # private, /health confirms readiness, /v1/models confirms the model id.
# # Expected output: {"object":"list","data":[{"id":"Qwen/Qwen2.5-0.5B-Instruct", ...}]}
# # </details>

# ---------------------------------------------------------------------------
# EXERCISE 2 (MEDIUM) — Network-exposed model with an API key
# ---------------------------------------------------------------------------
# Title: Expose Llama-3-8B on all interfaces with auth
# Problem: Acme needs meta-llama/Meta-Llama-3-8B-Instruct reachable from the
# chat app VM at 10.0.20.15. Configure --model-path, --host, --port, and
# --api-key, then query from a client with and without the key.
# Acceptance criteria: a request without the key is rejected (401/403), and a
# request with the key returns a chat completion.
#
# Starter code:

# MODEL="meta-llama/Meta-Llama-3-8B-Instruct"
# API_KEY="acme-key-2026"
# # TODO: launch with --model-path, --host 0.0.0.0, --port 30000, --api-key
# # TODO: curl without the key and show it is rejected
# # TODO: curl with the key and show a completion
#
# # <details><summary>Hint</summary>
# # Use --host 0.0.0.0, --port 30000, --api-key "$API_KEY". Pass the key via
# # the Authorization: Bearer header on the good request.
# # </details>
#
# # <details><summary>Show solution</summary>
# MODEL="meta-llama/Meta-Llama-3-8B-Instruct"
# API_KEY="acme-key-2026"
# sglang serve --model-path "$MODEL" --host 0.0.0.0 --port 30000 --api-key "$API_KEY" &
# for i in $(seq 1 60); do
#   curl -fs http://0.0.0.0:30000/health >/dev/null 2>&1 && break
#   sleep 1
# done
# # Without key -> rejected:
# curl -s -o /dev/null -w "%{http_code}\n" http://0.0.0.0:30000/v1/models
# # With key -> 200 and model list:
# curl -s http://0.0.0.0:30000/v1/models -H "Authorization: Bearer $API_KEY"
# # Why this works: --model-path loads Llama-3-8B, --api-key enables auth,
# # 0.0.0.0 exposes the socket, and the key gate keeps unauthenticated clients out.
# # Expected output: "401" (or "403") then a JSON model list with the model id.
# # </details>

# ---------------------------------------------------------------------------
# EXERCISE 3 (CHALLENGING) — Local fine-tuned model + custom tokenizer, validated
# ---------------------------------------------------------------------------
# Title: Serve a local fine-tuned model with a custom tokenizer and verify
# Problem: Write a script that serves a fine-tuned model from a local directory
# /models/acme-llama-ft using a custom tokenizer at
# /models/acme-llama-ft/tokenizer, on 0.0.0.0:30001 with an API key. Validate
# that the model dir and tokenizer dir exist BEFORE launching (fail with a
# clear non-zero exit if either is missing), wait for /health, then print the
# loaded model id from /v1/models. Edge case: a missing tokenizer dir must not
# crash the script silently — it must exit 5 with a message.
# Acceptance criteria: missing model dir exits non-zero with a message;
# missing tokenizer dir exits 5 with a message; on success, the model id
# printed equals "/models/acme-llama-ft".
#
# Starter code:

# MODEL_DIR="/models/acme-llama-ft"
# TOKENIZER_DIR="/models/acme-llama-ft/tokenizer"
# API_KEY="acme-ft-2026"
# # TODO: validate MODEL_DIR exists (exit non-zero if not)
# # TODO: validate TOKENIZER_DIR exists (exit 5 if not)
# # TODO: launch sglang serve with --model-path, --tokenizer-path, --host, --port, --api-key
# # TODO: wait for /health, then print the model id from /v1/models
#
# # <details><summary>Hint</summary>
# # Use `[ -d "$MODEL_DIR" ]` and `[ -d "$TOKENIZER_DIR" ]` for dir checks.
# # Use `curl .../v1/models` and parse `data[0].id` with python3 -c or jq.
# # </details>
#
# # <details><summary>Show solution</summary>
# set -euo pipefail
# MODEL_DIR="/models/acme-llama-ft"
# TOKENIZER_DIR="/models/acme-llama-ft/tokenizer"
# API_KEY="acme-ft-2026"
# HOST="0.0.0.0"
# PORT=30001
# if [ ! -d "$MODEL_DIR" ]; then
#   echo "Model directory not found: $MODEL_DIR" >&2; exit 4
# fi
# if [ ! -d "$TOKENIZER_DIR" ]; then
#   echo "Tokenizer directory not found: $TOKENIZER_DIR" >&2; exit 5
# fi
# sglang serve \
#   --model-path "$MODEL_DIR" \
#   --tokenizer-path "$TOKENIZER_DIR" \
#   --host "$HOST" --port "$PORT" \
#   --api-key "$API_KEY" &
# SERVER_PID=$!
# cleanup() { kill "$SERVER_PID" 2>/dev/null || true; }
# trap cleanup EXIT INT TERM
# for i in $(seq 1 60); do
#   curl -fs "http://$HOST:$PORT/health" >/dev/null 2>&1 && break
#   sleep 1
# done
# curl -s "http://$HOST:$PORT/v1/models" -H "Authorization: Bearer $API_KEY" \
#   | python3 -c "import sys,json; print(json.load(sys.stdin)['data'][0]['id'])"
# # Why this works: pre-flight dir checks prevent a confusing startup failure,
# # --tokenizer-path overrides the bundled tokenizer, and parsing /v1/models
# # confirms the server loaded the local dir as its model id.
# # Expected output: /models/acme-llama-ft
# # </details>

# =============================================================================
# SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
# =============================================================================
#
# PITFALL 1 — "the following arguments are required: --model-path"
# Symptom: server exits immediately on launch.
# Cause: --model-path was omitted (it has no default).
# Fix: always pass --model-path with an HF id or a local dir.
#   sglang serve --model-path Qwen/Qwen2.5-7B-Instruct --host 0.0.0.0 --port 30000
#
# PITFALL 2 — "model not found" in /v1/chat/completions
# Symptom: server is up, /v1/models works, but chat requests 404 the model.
# Cause: the `model` field in the request does not match the --model-path
#        string the server loaded.
# Fix: read the exact id from /v1/models and pass that string.
#   curl -s http://localhost:30000/v1/models   # note the "id" field
#
# PITFALL 3 — "Connection refused" from another machine
# Symptom: local curl works, remote curl fails.
# Cause: --host defaulted to 127.0.0.1 (loopback only).
# Fix: bind to 0.0.0.0 and open the firewall for that port.
#   sglang serve --model-path ... --host 0.0.0.0 --port 30000
#
# PITFALL 4 — "Address already in use" on startup
# Symptom: server crashes immediately with EADDRINUSE.
# Cause: another process (often a prior SGLang run) holds the port.
# Fix: pick another port or kill the holder.
#   lsof -i :30000        # find the PID
#   kill <pid>
#   sglang serve --model-path ... --port 30001
#
# PITFALL 5 — Wrong tokenizer after a fine-tune
# Symptom: outputs are garbled or special tokens misrender, even though the
#         model dir is correct.
# Cause: the fine-tuned model uses a merged tokenizer that differs from the
#        base model's bundled one.
# Fix: pass --tokenizer-path to the merged tokenizer directory.
#   sglang serve --model-path /models/acme-llama-ft --tokenizer-path /models/acme-llama-ft/tokenizer
#
# PITFALL 6 — Local model dir path mistaken for an HF id
# Symptom: launch hangs trying to download a model that is already on disk.
# Cause: the path was given as a relative name instead of an absolute dir.
# Fix: use an absolute path for local weights.
#   sglang serve --model-path /models/acme-llama-ft   # absolute, no download
#
# DEBUGGING CHECKLIST:
# 1. Did you pass --model-path? (It is required; no default.)
# 2. Does /v1/models list the id you pass as `model` in requests?
# 3. Does /health return 200 from the host clients actually use?
# 4. For a local model, is the path absolute and does the dir exist?
# 5. For a fine-tuned tokenizer, did you pass --tokenizer-path?

# =============================================================================
# SECTION 8 — CHEAT SHEET
# =============================================================================
#
# --model-path <id|dir>     REQUIRED: HF repo id or local weights directory
# --host 127.0.0.1          default; loopback only (local dev)
# --host 0.0.0.0            all IPv4 interfaces (network reachable)
# --port 30000              default port; use 8000+ to avoid root
# --tokenizer-path <dir>    optional; override the bundled tokenizer
# --api-key <key>           require Authorization: Bearer <key>
#
# Primary command:
#   sglang serve --model-path M --host H --port P [--tokenizer-path T] [--api-key K]
#   (equivalent: python -m sglang.launch_server --model-path M ...)
#
# Endpoints to probe after launch:
#   GET /health            -> 200 when ready
#   GET /v1/models         -> loaded model ids (use as `model` in requests)
#   POST /v1/chat/completions -> chat endpoint
#
# Model path forms:
#   meta-llama/Meta-Llama-3-8B-Instruct   HF repo id (downloaded/cached)
#   /models/acme-llama-ft                 absolute local dir (no download)
#
# Quick patterns:
#   local dev:    --model-path Qwen/Qwen2.5-0.5B --host 127.0.0.1 --port 8001
#   network svc:  --model-path <id> --host 0.0.0.0 --port 30000 --api-key $K
#   fine-tuned:   --model-path /models/ft --tokenizer-path /models/ft/tok

# =============================================================================
# SECTION 9 — WHAT TO LEARN NEXT
# =============================================================================
# - --mem-fraction-static: once the model loads, control how much GPU memory
#   is reserved for the KV cache to prevent OOM under load.
# - --chunked-prefill-size: handle very long prompts without OOM by splitting
#   prefill into token chunks.
# - --tp / --dp (tensor/data parallel): when one GPU cannot hold the model,
#   shard it across several workers behind one endpoint.
# - --api-key and request authentication: the natural next layer after
#   exposing --host 0.0.0.0 to the network.
# - Structured outputs (json_schema / regex): after the model is loaded and
#   reachable, constrain the shape of what it returns.
