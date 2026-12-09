#!/bin/bash
# =============================================================================
# CARD 21 — SGLang Server Arguments: Host and Port Binding
# Category: Configuration - Network
# Skill Level: Beginner
# Reference: https://docs.sglang.io/docs/advanced_features/server_arguments
# =============================================================================

# =============================================================================
# SECTION 1 — WHAT IS HOST AND PORT BINDING? (ELI5)
# =============================================================================
#
# Imagine your SGLang server is a little kitchen inside your house. The kitchen
# makes food (model answers), but it needs a way for people to place orders.
#
# - HOST is like the door policy. "127.0.0.1" means only people already inside
#   your house (your own computer) can order. "0.0.0.0" means you opened the
#   front gate so neighbors on your street (other machines on the network) can
#   also place orders.
# - PORT is like the window number at the kitchen counter. If window 30000 is
#   already busy with another cook, you pick window 8000 instead. Two cooks
#   cannot share the same window at the same time.
#
# When you start the server, you decide the door policy and the window number.
# So in code, that means you tell SGLang "listen on this address, at this port"
# every time you launch it.

# =============================================================================
# SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
# =============================================================================
#
# Without explicit binding, the server uses defaults: host 127.0.0.1 and port
# 30000. That works for solo local testing, but breaks down the moment you want
# to serve another container, another machine, or run two models side by side.
#
# BEFORE — stuck with defaults, cannot be reached from another machine, and the
# default port collides with another instance:

# python -m sglang.launch_server --model-path Qwen/Qwen2.5-0.5B-Instruct
# # Another machine runs: curl http://this-host:30000/v1/models
# # Result: connection refused — 127.0.0.1 only listens on localhost.
# # A second model on the same host: port 30000 already in use -> crash.

# AFTER — explicit host and port, reachable from the network, no collision:

# python -m sglang.launch_server \
#   --model-path Qwen/Qwen2.5-0.5B-Instruct \
#   --host 0.0.0.0 --port 8000
# # Now: curl http://this-host:8000/v1/models returns the model list.

# What improved: the server is reachable from other machines, and a second
# model can run on --port 8001 without fighting over 30000.

# =============================================================================
# SECTION 3 — CORE MENTAL MODEL
# =============================================================================
#
# - HOST selects the network interface the socket binds to. 127.0.0.1 is the
#   loopback interface only; 0.0.0.0 means "all IPv4 interfaces on this host".
# - PORT is a 16-bit number (1-65535). Ports below 1024 require root; prefer
#   8000+ for application servers.
# - The server opens ONE listening TCP socket on (host, port). Clients connect
#   to the same host/port pair they can route to.
# - Binding to 0.0.0.0 exposes the server to every network the machine is on;
#   you must add authentication and a firewall.
#
# Internal flow:
#
#   launch_server
#        |
#        v
#   [bind socket]  host=0.0.0.0 port=8000
#        |
#        v
#   [listen()]  --> waiting for TCP connections
#        |
#        v
#   client (curl / sdk) ----TCP----> 0.0.0.0:8000  --> handler thread
#
# Common misconceptions:
# - "0.0.0.0 means the whole internet can reach me." No. It means every local
#   network interface. A firewall or NAT still controls outside access.
# - "I can bind two servers to the same port." No. One (host, port) pair per
#   socket unless you use SO_REUSEPORT, which SGLang does not by default.
# - "--host localhost is the same as 0.0.0.0." No. localhost usually resolves
#   to 127.0.0.1, loopback only.

# =============================================================================
# SECTION 4 — APPLICATION SCENARIOS
# =============================================================================

# ---------------------------------------------------------------------------
# Scenario 4A — Local single-machine development (data-processing notebook)
# Problem: A data scientist runs a RAG pipeline locally and wants the model
# server isolated to their own laptop so no colleague on the office Wi-Fi can
# query it.
# Why this fits: 127.0.0.1 keeps the socket on loopback; only local
# processes can reach it.
# ---------------------------------------------------------------------------

# Start the server bound to loopback only, on a non-default port.
# --host 127.0.0.1 keeps traffic on this laptop's loopback interface.
# --port 8001 avoids colliding with a colleague who uses 30000.

python -m sglang.launch_server \
  --model-path Qwen/Qwen2.5-0.5B-Instruct \
  --host 127.0.0.1 \
  --port 8001 &

# From the data-processing notebook, query loopback:
curl -s http://127.0.0.1:8001/v1/models | head -c 200

# Expected output:
# {"object":"list","data":[{"id":"Qwen/Qwen2.5-0.5B-Instruct", ...}]}

# ---------------------------------------------------------------------------
# Scenario 4B — Web/API service exposed to an internal network
# Problem: Acme Corp's internal chat app (running on a separate VM) must call
# the model server over the corporate network.
# Why this fits: 0.0.0.0 lets the server accept connections from the app VM,
# and a fixed port makes the firewall rule stable.
# ---------------------------------------------------------------------------

# Bind all interfaces; the security group / firewall in front of port 8002
# is what actually limits who can reach it.
python -m sglang.launch_server \
  --model-path meta-llama/Llama-3.2-1B-Instruct \
  --host 0.0.0.0 \
  --port 8002 \
  --api-key acme-internal-key-2026 &

# From the app VM on the same network:
curl -s http://10.0.20.15:8002/v1/chat/completions \
  -H "Authorization: Bearer acme-internal-key-2026" \
  -H "Content-Type: application/json" \
  -d '{"model":"meta-llama/Llama-3.2-1B-Instruct","messages":[{"role":"user","content":"Summarize ticket #4821"}]}'

# Expected output (truncated):
# {"id":"...","object":"chat.completion","choices":[{"message":{"role":"assistant","content":"Ticket #4821 ..."}}]}

# ---------------------------------------------------------------------------
# Scenario 4C — CLI automation: running two models side by side
# Problem: A logistics route planner needs a small fast model for tagging and
# a larger model for summaries, both launched from a deploy script.
# Why this fits: distinct ports let both servers coexist on one host.
# ---------------------------------------------------------------------------

# Model A: small tagger on port 8010
python -m sglang.launch_server \
  --model-path Qwen/Qwen2.5-0.5B-Instruct \
  --host 0.0.0.0 --port 8010 \
  --api-key logistics-tagger &

# Model B: larger summarizer on port 8011
python -m sglang.launch_server \
  --model-path Qwen/Qwen2.5-3B-Instruct \
  --host 0.0.0.0 --port 8011 \
  --api-key logistics-summarizer &

# CLI check that both are up:
curl -s http://0.0.0.0:8010/v1/models -H "Authorization: Bearer logistics-tagger"
curl -s http://0.0.0.0:8011/v1/models -H "Authorization: Bearer logistics-summarizer"

# Expected output: two distinct model id lines, one per port.

# ---------------------------------------------------------------------------
# Scenario 4D — Testing/debugging: picking a free port programmatically
# Problem: In CI you cannot hardcode a port because parallel test runners may
# grab it. You need a deterministic but conflict-free choice.
# Why this fits: a shell helper can scan and pick the first free port.
# ---------------------------------------------------------------------------

# Find a free TCP port in the range 9000-9100, then launch the server on it.
FREE_PORT=0
for P in $(seq 9000 9100); do
  # nc -z returns 0 if something is listening; we want the opposite.
  if ! nc -z 127.0.0.1 "$P" 2>/dev/null; then
    FREE_PORT=$P
    break
  fi
done

if [ "$FREE_PORT" -eq 0 ]; then
  echo "No free port in 9000-9100" >&2
  exit 1
fi

echo "Using port $FREE_PORT"
python -m sglang.launch_server \
  --model-path Qwen/Qwen2.5-0.5B-Instruct \
  --host 127.0.0.1 \
  --port "$FREE_PORT" &

# Expected output:
# Using port 9003
# [launch_server] The server is fired up and ready to get rolling.

# =============================================================================
# SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
# =============================================================================
#
# We build a small deploy script for "Acme Support Bot" that launches the
# server, waits until it is healthy, and prints the endpoint.
#
# STEP 1 — minimal working version
# ---------------------------------------------------------------------------

# deploy_acme_support.sh — step 1
MODEL_PATH="Qwen/Qwen2.5-0.5B-Instruct"
python -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --host 127.0.0.1 \
  --port 8000 &
# What changed vs default: explicit host (loopback) and port (8000).
# Why: we want a stable, documented endpoint.
# Run: bash deploy_acme_support.sh
# Expected: server prints "fired up and ready to get rolling".
# Predict before you run: does the script return immediately or wait?
# It returns immediately — the server is backgrounded but not yet ready.

# ---------------------------------------------------------------------------
# STEP 2 — add feature A: health-check wait loop
# ---------------------------------------------------------------------------

# deploy_acme_support.sh — step 2
MODEL_PATH="Qwen/Qwen2.5-0.5B-Instruct"
HOST="127.0.0.1"
PORT=8000
python -m sglang.launch_server \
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
# Why: callers should not get connection-refused during startup.
# Run: bash deploy_acme_support.sh
# Expected: "Server healthy at http://127.0.0.1:8000"
# Predict: how many seconds does the loop typically take? Usually 10-30s.

# ---------------------------------------------------------------------------
# STEP 3 — add feature B: configurable host/port via env vars
# ---------------------------------------------------------------------------

# deploy_acme_support.sh — step 3
MODEL_PATH="${ACME_MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"
HOST="${ACME_HOST:-127.0.0.1}"
PORT="${ACME_PORT:-8000}"

python -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --host "$HOST" --port "$PORT" &

for i in $(seq 1 60); do
  if curl -fs "http://$HOST:$PORT/health" >/dev/null 2>&1; then
    echo "Server healthy at http://$HOST:$PORT"
    exit 0
  fi
  sleep 1
done
echo "Server did not become healthy in 60s" >&2
exit 1
# What changed: host/port/model now come from env with sensible defaults.
# Why: same script works for local dev (defaults) and prod (ACME_HOST=0.0.0.0).
# Run: ACME_HOST=0.0.0.0 ACME_PORT=8020 bash deploy_acme_support.sh
# Expected: "Server healthy at http://0.0.0.0:8020"
# Predict: will curl http://0.0.0.0:8020 work from another machine? Only if
# the network routes to this host — 0.0.0.0 is local "all interfaces".

# ---------------------------------------------------------------------------
# STEP 4 — harden: argument validation and cleanup trap
# ---------------------------------------------------------------------------

# deploy_acme_support.sh — step 4 (final)
set -euo pipefail
MODEL_PATH="${ACME_MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"
HOST="${ACME_HOST:-127.0.0.1}"
PORT="${ACME_PORT:-8000}"

# Validate port is an integer in the valid range.
if ! [[ "$PORT" =~ ^[0-9]+$ ]] || [ "$PORT" -lt 1 ] || [ "$PORT" -gt 65535 ]; then
  echo "Invalid ACME_PORT: $PORT" >&2; exit 2
fi

# Fail fast if the port is already taken.
if nc -z "$HOST" "$PORT" 2>/dev/null; then
  echo "Port $PORT already in use" >&2; exit 3
fi

# Kill the server if the script exits early.
SERVER_PID=""
cleanup() {
  if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

python -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --host "$HOST" --port "$PORT" &
SERVER_PID=$!

for i in $(seq 1 60); do
  if curl -fs "http://$HOST:$PORT/health" >/dev/null 2>&1; then
    echo "Server healthy at http://$HOST:$PORT (pid $SERVER_PID)"
    wait "$SERVER_PID"
    exit 0
  fi
  sleep 1
done
echo "Server did not become healthy in 60s" >&2
exit 1
# What changed: added validation, pre-flight port check, and a cleanup trap.
# Why: avoids silent failures from bad config and orphaned processes.
# Run: bash deploy_acme_support.sh
# Expected: clean startup, or a clear error like "Port 8000 already in use".
# Predict: what happens if you Ctrl-C after health check passes? The trap
# kills the backgrounded server before the shell exits.

# =============================================================================
# SECTION 6 — EXERCISES (EXACTLY 3) + SOLUTIONS
# =============================================================================

# ---------------------------------------------------------------------------
# EXERCISE 1 (EASY) — Launch on a custom loopback port
# ---------------------------------------------------------------------------
# Title: Run the server on 127.0.0.1:9000
# Problem: Start the SGLang server bound to loopback on port 9000 and verify
# it responds to /health. Acceptance criteria: /health returns 200 and
# /v1/models lists exactly one model.
#
# Starter code (fill in the TODOs):

# MODEL="Qwen/Qwen2.5-0.5B-Instruct"
# python -m sglang.launch_server \
#   --model-path "$MODEL" \
#   # TODO: set host to loopback
#   # TODO: set port to 9000
# # TODO: wait for /health and then curl /v1/models
#
# # <details><summary>Hint</summary>
# # Use --host 127.0.0.1 and --port 9000. Poll /health with curl -fs.
# # </details>
#
# # <details><summary>Show solution</summary>
# MODEL="Qwen/Qwen2.5-0.5B-Instruct"
# python -m sglang.launch_server --model-path "$MODEL" --host 127.0.0.1 --port 9000 &
# for i in $(seq 1 60); do
#   curl -fs http://127.0.0.1:9000/health >/dev/null 2>&1 && break
#   sleep 1
# done
# curl -s http://127.0.0.1:9000/v1/models
# # Why this works: loopback keeps it private, /health confirms readiness,
# # /v1/models confirms the model is loaded.
# # Expected output: a JSON list with one model id.
# # </details>

# ---------------------------------------------------------------------------
# EXERCISE 2 (MEDIUM) — Network-exposed server with an API key
# ---------------------------------------------------------------------------
# Title: Expose the server on all interfaces with auth
# Problem: Acme Corp needs the server reachable from the chat app VM at
# 10.0.20.15. Configure binding and an API key, then query from a client.
# Acceptance criteria: a request without the key is rejected with 401/403,
# and a request with the key returns a chat completion.
#
# Starter code:

# MODEL="meta-llama/Llama-3.2-1B-Instruct"
# API_KEY="acme-key-2026"
# # TODO: launch on all interfaces, port 8002, with --api-key
# # TODO: curl without the key and show it is rejected
# # TODO: curl with the key and show a completion
#
# # <details><summary>Hint</summary>
# # Use --host 0.0.0.0, --port 8002, --api-key "$API_KEY". Pass the key via
# # the Authorization: Bearer header on the good request.
# # </details>
#
# # <details><summary>Show solution</summary>
# MODEL="meta-llama/Llama-3.2-1B-Instruct"
# API_KEY="acme-key-2026"
# python -m sglang.launch_server --model-path "$MODEL" \
#   --host 0.0.0.0 --port 8002 --api-key "$API_KEY" &
# for i in $(seq 1 60); do
#   curl -fs http://0.0.0.0:8002/health >/dev/null 2>&1 && break
#   sleep 1
# done
# # Without key -> rejected:
# curl -s -o /dev/null -w "%{http_code}\n" http://0.0.0.0:8002/v1/models
# # With key -> 200 and model list:
# curl -s http://0.0.0.0:8002/v1/models -H "Authorization: Bearer $API_KEY"
# # Why this works: --api-key enables auth; 0.0.0.0 exposes the socket but
# # the key gate keeps unauthenticated clients out.
# # Expected output: "401" or "403" then a JSON model list.
# # </details>

# ---------------------------------------------------------------------------
# EXERCISE 3 (CHALLENGING) — Conflict-free multi-model launcher with validation
# ---------------------------------------------------------------------------
# Title: Launch two models on auto-selected free ports, validate, then query
# Problem: Write a script that launches two models on 0.0.0.0, each on the
# first free port in 8010-8020, validates both are healthy, prints their
# endpoints, and cleans up both on exit. Edge case: if no free port exists,
# fail with a clear message and exit non-zero.
# Acceptance criteria: two servers up, two endpoints printed, Ctrl-C kills
# both, and a port collision produces a non-zero exit.
#
# Starter code:

# MODELS=("Qwen/Qwen2.5-0.5B-Instruct" "Qwen/Qwen2.5-3B-Instruct")
# # TODO: function to find first free port in 8010-8020
# # TODO: launch each model on its own free port with --host 0.0.0.0
# # TODO: wait for both /health endpoints
# # TODO: trap to kill both on exit
#
# # <details><summary>Hint</summary>
# # Use nc -z to test ports, a bash array for PIDs, and `trap 'kill ${PIDS[@]}' EXIT`.
# # </details>
#
# # <details><summary>Show solution</summary>
# set -euo pipefail
# MODELS=("Qwen/Qwen2.5-0.5B-Instruct" "Qwen/Qwen2.5-3B-Instruct")
# PIDS=()
# cleanup() { for p in "${PIDS[@]:-}"; do kill "$p" 2>/dev/null || true; done; }
# trap cleanup EXIT INT TERM
# free_port() {
#   for p in $(seq 8010 8020); do
#     nc -z 0.0.0.0 "$p" 2>/dev/null || { echo "$p"; return 0; }
#   done
#   return 1
# }
# ENDPOINTS=()
# for m in "${MODELS[@]}"; do
#   port=$(free_port) || { echo "No free port"; exit 4; }
#   python -m sglang.launch_server --model-path "$m" --host 0.0.0.0 --port "$port" &
#   PIDS+=("$!")
#   ENDPOINTS+=("http://0.0.0.0:$port")
# done
# for ep in "${ENDPOINTS[@]}"; do
#   for i in $(seq 1 60); do
#     curl -fs "$ep/health" >/dev/null 2>&1 && break
#     sleep 1
#   done
#   echo "Healthy: $ep"
# done
# wait
# # Why this works: each model gets a unique validated port, both are waited
# # on, and the trap guarantees cleanup even on Ctrl-C or port exhaustion.
# # Expected output: two "Healthy: http://0.0.0.0:80XX" lines.
# # </details>

# =============================================================================
# SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
# =============================================================================
#
# PITFALL 1 — "Connection refused" from another machine
# Symptom: curl from a remote host fails; local curl works.
# Cause: --host defaulted to 127.0.0.1, loopback only.
# Fix: bind to 0.0.0.0 and open the firewall.
#   python -m sglang.launch_server --host 0.0.0.0 --port 8000
#
# PITFALL 2 — "Address already in use" on startup
# Symptom: server crashes immediately with EADDRINUSE.
# Cause: another process (often a prior SGLang run) holds the port.
# Fix: pick another port or kill the holder.
#   lsof -i :30000        # find the PID
#   kill <pid>
#   python -m sglang.launch_server --port 8001
#
# PITFALL 3 — Port below 1024 rejected
# Symptom: permission denied / EACCES on --port 80.
# Cause: privileged ports need root; running as a normal user.
# Fix: use a high port (8000+), or grant CAP_NET_BIND_SERVICE.
#   python -m sglang.launch_server --port 8080
#
# PITFALL 4 — Clients hit the wrong host after 0.0.0.0
# Symptom: server is up but the client gets a timeout.
# Cause: client is still pointed at 127.0.0.1 instead of the machine's IP.
# Fix: use the routable IP or hostname in the client URL.
#   curl http://10.0.20.15:8000/v1/models
#
# PITFALL 5 — Two servers, one port, second never starts
# Symptom: only the first model is reachable.
# Cause: both commands used the same --port and the second failed silently.
# Fix: give each instance a distinct port.
#   # model A: --port 8010 ; model B: --port 8011
#
# DEBUGGING CHECKLIST:
# 1. Confirm host: `ss -ltnp | grep <port>` shows the bound address.
# 2. Confirm health: `curl -fs http://<host>:<port>/health`.
# 3. Confirm auth: a missing API key returns 401/403, not 200.
# 4. Confirm reachability: from the client host, `nc -zv <host> <port>`.
# 5. Confirm uniqueness: only one process listening on (host, port).

# =============================================================================
# SECTION 8 — CHEAT SHEET
# =============================================================================
#
# --host 127.0.0.1   -> loopback only (default; safest for local dev)
# --host 0.0.0.0     -> all IPv4 interfaces (network reachable)
# --port 30000       -> default port
# --port 8000        -> common app port; use 8000+ to avoid root
# --api-key <key>    -> require Authorization: Bearer <key>
# /health            -> readiness probe (200 when ready)
# /v1/models         -> list loaded models
# /v1/chat/completions -> chat endpoint
#
# Quick patterns:
#   loopback dev:  --host 127.0.0.1 --port 8000
#   network svc:   --host 0.0.0.0   --port 8000 --api-key $KEY
#   two models:    model A --port 8010 ; model B --port 8011
#   find free:     for p in $(seq 9000 9100); do nc -z 127.0.0.1 $p || echo $p && break; done
#
# Port sanity:
#   1-1023    privileged (needs root)
#   1024-49151 registered/user
#   49152-65535 dynamic/private (great for ephemeral)

# =============================================================================
# SECTION 9 — WHAT TO LEARN NEXT
# =============================================================================
#
# - SGLANG_USE_MODELSCOPE: switch model download source when HF is slow in
#   your region — pairs naturally with launching the server.
# - --api-key and request authentication: the next layer after exposing the
#   port to the network.
# - --tp / --dp (tensor/data parallel): once one port works, scale across
#   GPUs and learn how workers coordinate under one endpoint.
# - Structured outputs (json_schema / regex / ebnf): after the server is
#   reachable, control the shape of what it returns.
# - SGLang frontend (sgl.function, sgl.system): move from raw HTTP to a
#   typed Python frontend that targets your host/port endpoint.
