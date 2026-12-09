#!/bin/bash
# =============================================================================
# CARD 34 — SGLang Server Management Endpoints: /health, /ready, /flush_cache, /refresh_metrics
# Category:    API - Server Management / Ops
# Skill Level: Beginner
# =============================================================================
#
# ELI5: The server exposes simple endpoints to check if it is alive, ready,
# to clear its cache, or to refresh metrics - the control panel for ops
# scripts.
#
# Reference: https://docs.sglang.io/docs/basic_usage/native_api
# =============================================================================


# =============================================================================
# SECTION 1 — WHAT ARE THE MANAGEMENT ENDPOINTS? (ELI5)
# =============================================================================
#
# Picture a hotel front desk with a row of labeled buttons. One rings the
# night guard to confirm the guard is at the post (alive check). One asks
# the kitchen "can you take a new room-service order right now?" (ready
# check). One hits the buzzer that clears the lobby of everyone waiting so
# the next tour group starts fresh (flush the cache). One tells the meter
# reader to read the electricity dial right now and write it down (refresh
# the metrics). Each button does ONE small thing and answers with a clear
# yes or no.
#
# SGLang is the hotel. The buttons are its management endpoints. GET /health
# is the alive check (liveness): the process is up and the HTTP server is
# listening. GET /ready is the ready check (readiness): the server is
# actually accepting generation requests (200) or is still starting, paused,
# or shutting down (503). POST /flush_cache empties the radix cache so the
# next request starts with a cold cache — essential between benchmark
# phases. POST /refresh_metrics forces the Prometheus counters to update on
# demand instead of waiting for the next scrape. GET /ping is a trivial
# round-trip, and POST /tokenize / /detokenize round-trip text to token ids.
#
# So in code, that means: point your K8s liveness probe at /health, your
# readiness probe at /ready, call /flush_cache between benchmark phases, and
# call /refresh_metrics when you want the metrics to reflect right now.


# =============================================================================
# SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
# =============================================================================
#
# Without dedicated management endpoints, ops scripts have to send a real
# generation request to check the server, which is expensive and pollutes
# the cache and the metrics; and there is no clean way to reset the cache
# between test phases, so the second phase silently benefits from the first
# phase cache and the numbers are not comparable.
#
# --- BEFORE: probing with a real generation request ------------------------

# To check the server, you send a tiny /v1/chat/completions call:
# curl -s http://localhost:30000/v1/chat/completions \
#   -H "Content-Type: application/json" \
#   -d '{"model":"meta-llama/Meta-Llama-3.1-8B-Instruct",
#        "messages":[{"role":"user","content":"ping"}]}'
# Problems: (1) every probe costs a generation, (2) the probe warms the
# radix cache so the first real request looks artificially fast, (3) the
# probe inflates the request-count metrics, (4) you cannot tell "still
# loading" from "ready" — both return something.

# --- AFTER: dedicated lightweight management endpoints ---------------------

curl -s -o /dev/null -w "ready: %{http_code}\n" http://localhost:30000/ready
# ready: 200   (or 503 while starting / shutting down)
curl -X POST "http://localhost:30000/flush_cache?timeout=5" -o /dev/null -w "flush: %{http_code}\n"
# flush: 200   (radix cache emptied; next request is cold)
# What improved: probing costs no generation, "still loading" vs "ready" is a
# clean 503 vs 200, the cache can be reset deterministically between phases,
# and the metrics reflect exactly the state you ask about.


# =============================================================================
# SECTION 3 — CORE MENTAL MODEL
# =============================================================================
#
# - /health is a LIGHT liveness probe: the HTTP server is listening and the
#   process is alive. It does not run a generation unless
#   SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION is true (default true), in which
#   case /health_generate runs a tiny generation.
# - /ready is the READINESS probe: returns 200 only when the server is
#   accepting requests; returns 503 while starting, paused, or shutting down.
#   This is the endpoint to gate traffic on.
# - /flush_cache clears the radix cache. The optional ?timeout=N query param
#   (seconds, default 0) bounds how long it waits for in-flight requests
#   before clearing; a non-zero timeout avoids evicting entries that an
#   active request is about to reuse.
# - /refresh_metrics forces the Prometheus counters behind /metrics to
#   recompute on demand, useful right before a scrape or after a workload.
# - /ping is a trivial round-trip (latency-only); /tokenize and /detokenize
#   round-trip text to token ids and back (see Card 32 for using ids).
#
# Endpoint map:
#
#   GET  /health            liveness (light, or with a tiny gen if enabled)
#   GET  /health_generate   liveness (always runs a tiny generation)
#   GET  /ready             readiness  -> 200 ready | 503 starting/paused/down
#   GET  /ping              trivial round-trip (latency only)
#   POST /flush_cache?timeout=N   clear the radix cache
#   POST /refresh_metrics   recompute Prometheus counters now
#   POST /tokenize          text -> token ids
#   POST /detokenize        token ids -> text
#
# Common misconceptions:
#  1) "/health and /ready are the same." WRONG. /health means the process is
#     up; /ready means it will ACCEPT requests. A server mid-shutdown returns
#     200 on /health but 503 on /ready.
#  2) "/flush_cache?timeout=5 waits 5 seconds before flushing." WRONG. The
#     timeout bounds how long it waits for IN-FLIGHT requests to finish
#     before evicting; it does not delay the clear on an idle server.
#  3) "/refresh_metrics is needed before every scrape." WRONG. Prometheus
#     scrapes /metrics directly; /refresh_metrics is for on-demand snapshots
#     outside the scrape cadence.


# =============================================================================
# SECTION 4 — APPLICATION SCENARIOS (AT LEAST 3)
# ============================================================================

# ---------------------------------------------------------------------------
# Scenario 4A — Kubernetes readiness and liveness probes (DevOps)
# ---------------------------------------------------------------------------
# Problem: Acme Platform runs Meta-Llama-3.1-8B-Instruct in a Kubernetes
# Deployment. The liveness probe must restart a frozen process; the readiness
# probe must stop routing traffic to a pod that is still loading or is
# shutting down. The team tried pointing both probes at /v1/chat/completions
# and the probes cost a generation each and polluted the cache.
#
# Fit: /health is the cheap liveness check (process alive); /ready is the
# readiness check that flips 503->200 only when the pod accepts traffic.

python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
  --port 30000 &
SERVER_PID=$!
sleep 20

# Readiness: 200 only when accepting requests.
READY=$(curl -s -o /dev/null -w "%{http_code}" http://localhost:30000/ready)
echo "readiness /ready -> $READY"

# Liveness: 200 means the process is up and the HTTP server listens.
ALIVE=$(curl -s -o /dev/null -w "%{http_code}" http://localhost:30000/health)
echo "liveness /health -> $ALIVE"

# Corresponding K8s manifest snippet (commented):
#   livenessProbe:
#     httpGet: { path: /health, port: 30000 }
#     periodSeconds: 10
#     failureThreshold: 3
#   readinessProbe:
#     httpGet: { path: /ready, port: 30000 }
#     periodSeconds: 5
#     failureThreshold: 2
#
# Expected output:
#   readiness /ready -> 200
#   liveness /health -> 200
kill $SERVER_PID 2>/dev/null


# ---------------------------------------------------------------------------
# Scenario 4B — Flushing the radix cache between benchmark phases
# ---------------------------------------------------------------------------
# Problem: Northwind Benchmarks measures cold-start latency for two prompt
# sets. Without a cache flush, the second set reuses KV from the first and
# the numbers look artificially fast. They need a deterministic cold reset
# between phases, bounded so in-flight requests can finish.
#
# Fit: POST /flush_cache?timeout=5 waits up to 5 seconds for active requests
# to drain, then clears the radix cache, so phase 2 starts cold.

python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
  --port 30000 &
SERVER_PID=$!
sleep 20

# Phase 1: warm the cache with one prompt set.
curl -s http://localhost:30000/generate -H "Content-Type: application/json" \
  -d '{"text":"Northwind route Seattle Portland","sampling_params":{"temperature":0,"max_new_tokens":4}}' \
  -o /dev/null

# Flush between phases so phase 2 does not inherit phase 1 KV.
FLUSH=$(curl -s -o /dev/null -w "%{http_code}" -X POST "http://localhost:30000/flush_cache?timeout=5")
echo "flush_cache -> $FLUSH"

# Phase 2: now cold again; cached_tokens should be 0 on the next call.
curl -s http://localhost:30000/generate -H "Content-Type: application/json" \
  -d '{"text":"Northwind route Seattle Portland","sampling_params":{"temperature":0,"max_new_tokens":4}}' \
  | grep -o '"cached_tokens":[0-9]*'
#
# Expected output:
#   flush_cache -> 200
#   "cached_tokens":0
# The flush cleared the radix cache, so the phase-2 repeat of the SAME prompt
# is cold (cached_tokens=0), making the two phases comparable.
kill $SERVER_PID 2>/dev/null


# ---------------------------------------------------------------------------
# Scenario 4C — Load balancer health gating + on-demand metrics refresh (SRE)
# ---------------------------------------------------------------------------
# Problem: Globex serves a fine-tuned Qwen2.5-7B from three nodes behind a
# load balancer. During a rolling restart, half-loaded nodes must NOT receive
# traffic, and the on-call wants to pull a fresh metrics snapshot right after
# a traffic shift to verify queue depth — without waiting for the next scrape.
#
# Fit: /ready gates traffic (503 while loading, 200 when ready); the heavier
# /health_generate confirms a node can actually generate (catches a node that
# is "up" but returning errors); /refresh_metrics forces the counters to
# recompute on demand.

python -m sglang.launch_server \
  --model-path Qwen/Qwen2.5-7B-Instruct \
  --port 30000 \
  --enable-metrics &
SERVER_PID=$!
sleep 20

# Light liveness + readiness for the load balancer upstream check.
curl -s -o /dev/null -w "ready: %{http_code}\n" http://localhost:30000/ready
curl -s -o /dev/null -w "health: %{http_code}\n" http://localhost:30000/health

# Heavier check: confirm the node can actually generate (catches half-broken).
curl -s -o /dev/null -w "health_generate: %{http_code}\n" http://localhost:30000/health_generate

# After a traffic shift, refresh metrics on demand, then scrape.
curl -s -o /dev/null -w "refresh_metrics: %{http_code}\n" -X POST http://localhost:30000/refresh_metrics
curl -s http://localhost:30000/metrics | grep -m1 "sglang:num_requests_running"
#
# Expected output:
#   ready: 200
#   health: 200
#   health_generate: 200
#   refresh_metrics: 200
#   sglang:num_requests_running 0
# The balancer only routes to nodes whose /ready is 200; the on-call gets a
# fresh metrics snapshot immediately after the shift instead of waiting for
# the next Prometheus scrape.
kill $SERVER_PID 2>/dev/null


# =============================================================================
# SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
# =============================================================================
# We build a small readiness-gated benchmark harness in four steps.

# ---------------------------------------------------------------------------
# Step 1 — Minimal: probe /ready and /health
# ---------------------------------------------------------------------------
# What changed: baseline. Confirm the two core probes return 200.
# Predict before running: while the model is still loading, which endpoint
# returns 503?

python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
  --port 30000 &
SERVER_PID=$!
sleep 20
curl -s -o /dev/null -w "ready: %{http_code}\n" http://localhost:30000/ready
curl -s -o /dev/null -w "health: %{http_code}\n" http://localhost:30000/health
kill $SERVER_PID 2>/dev/null
# Expected output:
#   ready: 200
#   health: 200
# /ready flips to 200 only after loading; /health is 200 once the HTTP server
# is listening (so during loading /ready is 503 while /health may already be 200).


# ---------------------------------------------------------------------------
# Step 2 — Edge case A: flush_cache and observe cached_tokens drop to 0
# ---------------------------------------------------------------------------
# What changed & why: send the same prompt twice; flush between; confirm the
# second call is cold (cached_tokens=0). This is the deterministic reset.
# Predict: without the flush, would the second call have cached_tokens > 0?
python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
  --port 30000 &
SERVER_PID=$!
sleep 20

URL=http://localhost:30000/generate
BODY='{"text":"Acme refund window is 30 days","sampling_params":{"temperature":0,"max_new_tokens":4}}'

echo "before flush:"; curl -s "$URL" -H "Content-Type: application/json" -d "$BODY" | grep -o '"cached_tokens":[0-9]*'
curl -s -o /dev/null -w "flush: %{http_code}\n" -X POST "http://localhost:30000/flush_cache?timeout=5"
echo "after flush:";  curl -s "$URL" -H "Content-Type: application/json" -d "$BODY" | grep -o '"cached_tokens":[0-9]*'
kill $SERVER_PID 2>/dev/null
# Expected output:
#   before flush:
#   "cached_tokens":5
#   flush: 200
#   after flush:
#   "cached_tokens":0
# The first repeat hit the cache (5); after the flush, the same prompt is cold.


# ---------------------------------------------------------------------------
# Step 3 — Edge case B: lighter /health and on-demand /refresh_metrics
# ---------------------------------------------------------------------------
# What changed & why: relaunch with SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=false
# so /health skips the tiny generation (lighter probe for high-frequency
# liveness), then call /refresh_metrics and scrape /metrics.
# Predict: with generation disabled on /health, will /health_generate still
# run a generation? (Yes — /health_generate always generates; only /health is
# lightened.)
export SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=false
python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
  --port 30000 --enable-metrics &
SERVER_PID=$!
sleep 20

curl -s -o /dev/null -w "health (light): %{http_code}\n" http://localhost:30000/health
curl -s -o /dev/null -w "refresh_metrics: %{http_code}\n" -X POST http://localhost:30000/refresh_metrics
curl -s http://localhost:30000/metrics | grep -m1 -E "sglang:num_requests_running|sglang:cache_hit_rate"
kill $SERVER_PID 2>/dev/null
unset SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION
# Expected output:
#   health (light): 200
#   refresh_metrics: 200
#   sglang:num_requests_running 0
# /health is now lighter (no generation); /refresh_metrics forced a counter
# recompute before the scrape.


# ---------------------------------------------------------------------------
# Step 4 — Harden: a readiness-gated benchmark with flush between phases
# ---------------------------------------------------------------------------
# What changed & why: production hardening. We (a) wait for /ready=200 before
# any work, (b) run phase 1, (c) flush with a bounded timeout, (d) run phase 2
# and assert its cached_tokens is 0, (e) refresh metrics and scrape. Guards
# turn silent problems into loud failures.
# Predict: if the server never becomes ready, which guard fires and with what
# exit code?

set -uo pipefail
PORT=30000
BASE=http://localhost:$PORT

python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
  --port "$PORT" --enable-metrics &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT

# Guard A: wait for readiness, fail loudly if it never comes.
READY=0
for I in $(seq 1 60); do
  CODE=$(curl -s -o /dev/null -w "%{http_code}" "$BASE/ready")
  if [ "$CODE" = "200" ]; then READY=1; break; fi
  sleep 2
done
[ "$READY" = "1" ] || { echo "ERROR: server never became ready" >&2; exit 2; }
echo "server ready"

# Phase 1 + flush + Phase 2 (assert cold).
BODY='{"text":"Northwind route Seattle Portland","sampling_params":{"temperature":0,"max_new_tokens":4}}'
curl -s "$BASE/generate" -H "Content-Type: application/json" -d "$BODY" >/dev/null
FLUSH=$(curl -s -o /dev/null -w "%{http_code}" -X POST "$BASE/flush_cache?timeout=5")
[ "$FLUSH" = "200" ] || { echo "ERROR: flush_cache returned $FLUSH" >&2; exit 3; }
CACHED=$(curl -s "$BASE/generate" -H "Content-Type: application/json" -d "$BODY" \
         | grep -o '"cached_tokens":[0-9]*' | grep -o '[0-9]*$')
echo "phase 2 cached_tokens: $CACHED"
[ "$CACHED" = "0" ] || { echo "ERROR: cache not cleared (cached_tokens=$CACHED)" >&2; exit 4; }

# Refresh metrics and scrape the running-request gauge.
curl -s -o /dev/null -X POST "$BASE/refresh_metrics"
RUNNING=$(curl -s "$BASE/metrics" | grep -m1 -o 'sglang:num_requests_running [0-9]*' | grep -o '[0-9]*$')
echo "running requests: $RUNNING"
# Expected output:
#   server ready
#   phase 2 cached_tokens: 0
#   running requests: 0
# Each guard turns a silent failure (never ready, flush failed, cache not
# cleared) into a distinct non-zero exit code.


# =============================================================================
# SECTION 6 — EXERCISES (EXACTLY 3) + SOLUTIONS
# ============================================================================

# ---------------------------------------------------------------------------
# EASY — "Probe /ready and assert 200"
# ---------------------------------------------------------------------------
# Problem: Launch Meta-Llama-3.1-8B-Instruct, wait until /ready returns 200,
# and print PASS. Fail with a non-zero exit if it does not become ready
# within 120 seconds.
# Acceptance: prints PASS and exits 0 once /ready is 200; exits 1 if not
# ready within 120s.

# Starter code:
# python -m sglang.launch_server --model-path meta-llama/Meta-Llama-3.1-8B-Instruct --port 30000 &
# SERVER_PID=$!
# # TODO: poll /ready every 3s for up to 120s
# # TODO: print PASS and exit 0 on 200, else exit 1
# kill $SERVER_PID 2>/dev/null

# <details><summary>Hint</summary>
# Use curl -s -o /dev/null -w "%{http_code}" to capture the status code.
# Loop with a counter and sleep 3; 120s / 3s = 40 attempts.
# </details>

# <details><summary>Show solution</summary>
# python -m sglang.launch_server \
#   --model-path meta-llama/Meta-Llama-3.1-8B-Instruct --port 30000 &
# SERVER_PID=$!
# READY=0
# for I in $(seq 1 40); do
#   CODE=$(curl -s -o /dev/null -w "%{http_code}" http://localhost:30000/ready)
#   if [ "$CODE" = "200" ]; then READY=1; break; fi
#   sleep 3
# done
# kill $SERVER_PID 2>/dev/null
# if [ "$READY" = "1" ]; then echo "PASS"; exit 0; else echo "FAIL"; exit 1; fi
#
# Explanation (line by line):
#  launch_server & SERVER_PID=$!  -> start server, remember the pid to kill later
#  seq 1 40 * sleep 3             -> at most 120 seconds of polling
#  curl -w "%{http_code}"         -> capture just the HTTP status
#  kill before the verdict        -> never leave the server running
#  exit 0 / exit 1                -> distinct codes for a pipeline to check
#
# Expected output:
#   PASS
#
# Why this works: /ready flips 503 -> 200 exactly when the server starts
# accepting requests, so polling it is the cheapest correct readiness gate.
# </details>


# ---------------------------------------------------------------------------
# MEDIUM — "Flush the cache and prove the next call is cold"
# ---------------------------------------------------------------------------
# Problem: Send the SAME prompt to /generate twice. Between the two calls,
# POST /flush_cache?timeout=5. Print the cached_tokens of BOTH calls and
# assert the second call has cached_tokens equal to 0.
# Acceptance: prints cached_tokens for call 1 (>0 expected on the repeat,
# since the first call warms it) and call 2 (==0), and exits non-zero if the
# second call is not cold.
#
# NOTE on sequencing: to observe a cache HIT on call 1, send the prompt ONCE
# to warm it, THEN send call 1 (which hits), flush, then send call 2 (cold).

# Starter code:
# URL=http://localhost:30000/generate
# BODY='{"text":"Acme refund window is 30 days","sampling_params":{"temperature":0,"max_new_tokens":4}}'
# # TODO: warm once, then send call 1 and capture cached_tokens
# # TODO: POST /flush_cache?timeout=5
# # TODO: send call 2 and capture cached_tokens; assert == 0

# <details><summary>Hint</summary>
# Warm the cache first with an identical request, so call 1 is a repeat (hit).
# Parse cached_tokens with grep -o '"cached_tokens":[0-9]*' then grep -o '[0-9]*$'.
# </details>

# <details><summary>Show solution</summary>
# URL=http://localhost:30000/generate
# BODY='{"text":"Acme refund window is 30 days","sampling_params":{"temperature":0,"max_new_tokens":4}}'
#
# # Warm the cache so call 1 is a repeat that hits.
# curl -s "$URL" -H "Content-Type: application/json" -d "$BODY" >/dev/null
# C1=$(curl -s "$URL" -H "Content-Type: application/json" -d "$BODY" \
#      | grep -o '"cached_tokens":[0-9]*' | grep -o '[0-9]*$')
# echo "call 1 cached_tokens: $C1"
#
# curl -s -o /dev/null -w "flush: %{http_code}\n" -X POST "http://localhost:30000/flush_cache?timeout=5"
#
# C2=$(curl -s "$URL" -H "Content-Type: application/json" -d "$BODY" \
#      | grep -o '"cached_tokens":[0-9]*' | grep -o '[0-9]*$')
# echo "call 2 cached_tokens: $C2"
# [ "$C2" = "0" ] || { echo "FAIL: cache not cleared"; exit 1; }
#
# Explanation:
#  warm call (discarded)        -> populates the radix cache for the prompt
#  call 1 (captured)            -> repeat, so cached_tokens > 0 (a hit)
#  flush_cache?timeout=5        -> clear the radix cache, bounded for in-flight
#  call 2 (captured)            -> same prompt, now cold, cached_tokens == 0
#  grep -o '[0-9]*$'            -> pull just the trailing integer
#
# Expected output:
#   call 1 cached_tokens: 8
#   flush: 200
#   call 2 cached_tokens: 0
#
# Why this works: the radix cache keys on the exact token sequence; an
# identical repeat hits, and /flush_cache evicts every entry so the next
# identical repeat is cold with cached_tokens=0.
# </details>


# ---------------------------------------------------------------------------
# CHALLENGING — "A K8s-style probe wrapper with backoff and exit codes"
# ---------------------------------------------------------------------------
# Problem: Write a Bash function probe(URL, KIND) that implements a Kubernetes-
# style probe with exponential backoff. KIND is "liveness" or "readiness".
# For "readiness", a 503 is a transient failure (retry); for "liveness", a 503
# is a hard failure (stop). Retry up to 4 times with backoff 1s,2s,4s,8s.
# Exit 0 on success, 10 on hard failure, 11 on timeout (all retries exhausted
# for readiness). Handle the error case where curl itself fails (connection
# refused) by treating it as a retryable failure for readiness, hard for
# liveness.
# Acceptance: probe readiness against a starting server eventually returns 0
# once /ready flips to 200; probe liveness against a port with no server
# returns 10 quickly.

# Starter code:
# probe() {
#   URL="$1"; KIND="$2"
#   # TODO: loop up to 4 attempts with backoff 1,2,4,8
#   # TODO: capture HTTP code; treat curl failure (000) per KIND
#   # TODO: 200 -> exit 0; 503 -> readiness retries, liveness hard-fails (10)
#   # TODO: retries exhausted on readiness -> exit 11
# }

# <details><summary>Hint</summary>
# curl -s -o /dev/null -w "%{http_code}" returns "000" when the connection
# itself fails (no server). Use an array of backoffs: (1 2 4 8).
# Distinguish a 503 (server up, not ready) from a 000 (no server).
# </details>

# <details><summary>Show solution</summary>
# set -uo pipefail
# probe() {
#   URL="$1"; KIND="$2"
#   BACKOFFS=(1 2 4 8)
#   for ATTEMPT in $(seq 0 3); do
#     CODE=$(curl -s -o /dev/null -w "%{http_code}" --max-time 3 "$URL")
#     if [ "$CODE" = "200" ]; then
#       echo "OK ($KIND) $URL -> 200 (attempt $((ATTEMPT+1)))"
#       return 0
#     fi
#     # Distinguish "server up but not ready" (503) from "no server" (000).
#     if [ "$KIND" = "liveness" ]; then
#       if [ "$CODE" = "503" ] || [ "$CODE" = "000" ]; then
#         echo "HARD FAIL ($KIND) $URL -> $CODE"
#         return 10
#       fi
#     fi
#     # readiness: 503 or 000 both retryable.
#     echo "retry ($KIND) $URL -> $CODE (attempt $((ATTEMPT+1)))"
#     sleep "${BACKOFFS[$ATTEMPT]}"
#   done
#   echo "TIMEOUT ($KIND) $URL after 4 attempts"
#   return 11
# }
#
# # Example calls (server assumed up on :30000, nothing on :30099):
# probe http://localhost:30000/ready readiness   && echo "ready exit: $?"
# probe http://localhost:30000/health liveness   && echo "liveness exit: $?"
# probe http://localhost:30099/health liveness   && echo "no-server exit: $?"
#
# Explanation:
#  curl -w "%{http_code}" --max-time 3  -> capture status, bound the wait
#  CODE=000                             -> connection refused / timeout
#  liveness 503 or 000 -> return 10     -> hard fail, K8s would restart the pod
#  readiness 503 or 000 -> retry        -> server may still be starting
#  BACKOFFS=(1 2 4 8)                   -> exponential backoff between retries
#  return 11 after 4 retries            -> distinct code for "never became ready"
#
# Expected output (server up on :30000):
#   OK (readiness) http://localhost:30000/ready -> 200 (attempt 1)
#   ready exit: 0
#   OK (liveness) http://localhost:30000/health -> 200 (attempt 1)
#   liveness exit: 0
#   HARD FAIL (liveness) http://localhost:30099/health -> 000
#   no-server exit: 10
#
# Expected output (server still starting, /ready=503 then 200):
#   retry (readiness) http://localhost:30000/ready -> 503 (attempt 1)
#   retry (readiness) http://localhost:30000/ready -> 503 (attempt 2)
#   OK (readiness) http://localhost:30000/ready -> 200 (attempt 3)
#   ready exit: 0
#
# Why this works: liveness and readiness have different failure semantics
# (a not-ready server is normal during startup, a not-alive server is fatal),
# so the wrapper routes 503/000 by KIND and uses distinct exit codes a
# pipeline or orchestrator can branch on.
# </details>


# =============================================================================
# SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
# =============================================================================
#
# Pitfall 1 — Pointing the readiness probe at /health
#   Symptom: traffic routes to a pod that is mid-shutdown and returns errors.
#   Cause:   /health is 200 while the HTTP server still listens, even when
#            the server is shutting down and not accepting requests.
#   Fix:     point readiness at /ready (503 while shutting down):
#            curl http://localhost:30000/ready
#
# Pitfall 2 — Forgetting the ?timeout on /flush_cache under load
#   Symptom: a flush evicts a KV entry an in-flight request was about to
#   reuse, spiking latency on that request.
#   Cause:   default timeout=0 clears immediately, mid-flight.
#   Fix:     pass a bound so in-flight requests drain first:
#            curl -X POST "http://localhost:30000/flush_cache?timeout=5"
#
# Pitfall 3 — Probing with a real generation request
#   Symptom: probe traffic inflates metrics and warms the cache.
#   Cause:   using /v1/chat/completions or /generate as the probe.
#   Fix:     use /health and /ready (no generation, no cache effect).
#
# Pitfall 4 — Expecting /refresh_metrics to change /metrics semantics
#   Symptom: scraped numbers still look stale right after refresh.
#   Cause:   /refresh_metrics recomputes internal counters; the scrape itself
#            still reads the same /metrics text endpoint.
#   Fix:     call /refresh_metrics, THEN scrape /metrics in sequence.
#
# Pitfall 5 — Treating 503 from /ready as a hard failure
#   Symptom: the readiness probe restarts a pod that was only still loading.
#   Cause:   the probe has no retry/backoff, so a transient 503 is fatal.
#   Fix:     give readiness a retry window (see the Challenging exercise);
#            503 during startup is expected, 503 steady-state is not.
#
# Debugging checklist (run in order):
#   [ ] 1. Does curl /health return 200? (process alive)
#   [ ] 2. Does curl /ready return 200? (accepting requests)
#   [ ] 3. Did you pass ?timeout=N on /flush_cache under load?
#   [ ] 4. After /refresh_metrics, did you scrape /metrics?
#   [ ] 5. Is the readiness probe retrying 503 instead of failing fast?


# =============================================================================
# SECTION 8 — CHEAT SHEET
# =============================================================================
#
# Liveness (process alive):
#   GET /health            -> 200 up | 5xx down
#   GET /health_generate   -> 200 up AND can generate | 5xx down
#   env: SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=false -> lighter /health
#
# Readiness (accepting traffic):
#   GET /ready             -> 200 ready | 503 starting/paused/shutting down
#   GET /ping              -> trivial round-trip (latency only)
#
# Cache control:
#   POST /flush_cache              -> clear radix cache (timeout default 0)
#   POST /flush_cache?timeout=5    -> drain in-flight for 5s, then clear
#
# Metrics:
#   POST /refresh_metrics   -> recompute counters now
#   GET  /metrics           -> Prometheus scrape (requires --enable-metrics)
#
# Token round-trip:
#   POST /tokenize   {"text": "..."}        -> {"input_ids": [...]}
#   POST /detokenize {"input_ids": [...]}   -> {"text": "..."}
#
# K8s probe recipe:
#   livenessProbe:  httpGet /health        periodSeconds 10 failureThreshold 3
#   readinessProbe: httpGet /ready         periodSeconds 5  failureThreshold 2
#
# Benchmark phase reset:
#   curl -X POST "http://localhost:30000/flush_cache?timeout=5"
#
# Reference: https://docs.sglang.io/docs/basic_usage/native_api


# =============================================================================
# SECTION 9 — WHAT TO LEARN NEXT
# =============================================================================
#
# 1. SGLANG_HEALTH_CHECK_TIMEOUT (Card 31): the env var that bounds how long
#    /health and /health_generate will block before declaring the server
#    unhealthy — the partner setting to these endpoints.
# 2. Radix cache internals: how the cache that /flush_cache clears actually
#    keys entries, and why repeated prefixes hit (see Card 32 cached_tokens).
# 3. /metrics and Prometheus labels: the full set of SGLang counters and
#    gauges behind /metrics, and how to alert on queue depth and cache hit rate.
# 4. --enable-metrics and --api-key: enabling the metrics endpoint and
#    protecting management endpoints behind authentication in production.
# 5. Graceful shutdown: how /ready flips to 503 during SIGTERM so a load
#    balancer drains a node before the process exits.
