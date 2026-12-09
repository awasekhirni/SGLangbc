#!/bin/bash
# =============================================================================
# CARD 31 — SGLang Environment Variables: SGLANG_HEALTH_CHECK_TIMEOUT Health Check Timeout
# Category:    Configuration - Environment Variables
# Skill Level: Beginner
# =============================================================================
#
# ELI5: You can set how long the health check waits before timing out,
# preventing slow-starting models from being flagged as failures.
#
# Reference: https://docs.sglang.io/docs/references/environment_variables
# =============================================================================


# =============================================================================
# SECTION 1 — WHAT IS THE HEALTH CHECK TIMEOUT? (ELI5)
# =============================================================================
#
# Picture a hospital switchboard. When a new specialist arrives, the
# switchboard operator rings their office to confirm they are ready to accept
# patients. The specialist has to boot up their computer, log in, and load the
# patient database before answering. The operator does not ring once and give
# up — they wait on the line for a fixed number of seconds. If the wait is too
# short, the operator marks the specialist as "absent" even though they were
# only 10 seconds away from being ready, and no patients get sent their way.
#
# SGLang is the specialist. When the server starts it has to load model
# weights into GPU memory, build the KV cache, and warm the CUDA kernels — a
# process that can take 30 to 120 seconds for a large model. The health check
# is the operator's ring: an internal probe that asks "are you ready yet?"
# SGLANG_HEALTH_CHECK_TIMEOUT is how long that probe will keep waiting before
# it declares the server unhealthy. The default is 20 seconds.
#
# If your model needs 45 seconds to load and the timeout stays at 20, the
# health check fails before loading is done. Orchestrators that watch the
# health check (Kubernetes, a load balancer) then restart or route away from
# the server, and you get a crash loop of servers that never finish booting.
#
# So in code, that means: export SGLANG_HEALTH_CHECK_TIMEOUT to a value
# LARGER than the slowest realistic model startup time, so the probe is still
# patiently waiting when loading finally completes.


# =============================================================================
# SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
# =============================================================================
#
# Without a tuned health check timeout, a perfectly healthy but slow-to-boot
# server gets marked as dead by Kubernetes or by an external load balancer.
# The orchestrator kills the container, restarts it, and the new instance is
# again killed before it finishes loading — an infinite restart loop that
# never serves a single request.
#
# --- BEFORE: default 20s timeout, 70B model needs 90s to load ---------------

# No env var set; the server inherits the default 20-second health timeout.
python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3.1-70B-Instruct \
  --port 30000 &
SERVER_PID=$!
# Kubernetes livenessProbe fires every 10s, fails after 20s, restarts container.
# kubectl describe pod shows:
#   Warning  Unhealthy  KillContainer failed: container failed liveness probe
#   Liveness probe failed: HTTP probe failed with statuscode: 503
# The 70B weights need ~90s to load; the probe gives up at 20s and the pod
# is restarted, over and over, never finishing the load.
kill $SERVER_PID 2>/dev/null

# --- AFTER: timeout raised to match the real startup time -------------------

export SGLANG_HEALTH_CHECK_TIMEOUT=120
python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3.1-70B-Instruct \
  --port 30000 &
SERVER_PID=$!
# Now the internal health probe waits up to 120s. The 90s load completes
# first, the probe flips to 200 OK, and Kubernetes leaves the pod alone.
# kubectl describe pod shows:
#   Normal  Pulled  Successfully pulled image
#   Normal  Started  Started container
#   (no Unhealthy events)
kill $SERVER_PID 2>/dev/null

# What improved: the server is no longer restarted mid-boot, the model
# finishes loading exactly once, and the pod enters Ready state instead of
# CrashLoopBackOff. The fix is one environment variable set above the real
# startup time.


# =============================================================================
# SECTION 3 — CORE MENTAL MODEL
# =============================================================================
#
# - SGLANG_HEALTH_CHECK_TIMEOUT is read once at server startup; changing it
#   later requires a restart. It is an integer number of seconds.
# - Default is 20 seconds. That is fine for small CPU-offload or quantized
#   7B models, but too short for anything that loads tens of GB of weights.
# - It bounds the INTERNAL health check the server runs on itself (the call
#   behind /health and /health_generate), not external probes directly.
#   External probes (K8s, load balancers) should have their OWN timeouts
#   tuned to be SHORTER than or equal to this value, so the server is the
#   authority on whether it is ready.
# - It does NOT change generation latency or request timeouts; it only
#   governs how long the readiness self-check will block before failing.
# - It is independent of --mem-fraction-static and KV cache sizing; a larger
#   cache can lengthen startup, which is a reason to raise the timeout.
#
# Startup vs health check timeline:
#
#   t=0    server process starts, weights begin loading to GPU
#   t=20s  default health check would give up here  -> 503, restart loop
#          (if SGLANG_HEALTH_CHECK_TIMEOUT not raised)
#   t=45s  weights loaded, KV cache allocated, kernels warmed
#   t=46s  internal health check returns 200 OK
#   t=46s  /ready flips to 200, K8s marks pod Ready, traffic flows
#
#   |<------- SGLANG_HEALTH_CHECK_TIMEOUT (must cover this whole span) ----->|
#
# Common misconceptions:
#  1) "It is a per-request timeout." WRONG. It only bounds the readiness
#     self-check; generation requests have their own timeouts.
#  2) "Bigger is always safer." WRONG. Too large a value hides genuinely
#     broken servers: a frozen process will block the probe for minutes
#     instead of failing fast. Size it to startup + a modest buffer.
#  3) "Setting it on the client side matters." WRONG. It is a server-side
#     env var; clients have no equivalent and cannot override it.


# =============================================================================
# SECTION 4 — APPLICATION SCENARIOS (AT LEAST 3)
# =============================================================================

# ---------------------------------------------------------------------------
# Scenario 4A — Kubernetes readiness + liveness for a 70B model (DevOps)
# ---------------------------------------------------------------------------
# Problem: Acme Research deploys Meta-Llama-3.1-70B-Instruct behind a
# Kubernetes Deployment. The weights take about 95 seconds to load on an
# 8x A100 node. The default health check timeout of 20s causes the pod to
# be restarted before loading finishes, producing CrashLoopBackOff.
#
# Fit: Raising SGLANG_HEALTH_CHECK_TIMEOUT to 150s lets the internal probe
# wait through the 95s load. The K8s probes are then tuned to be slightly
# shorter so the server is the source of truth for readiness.

export SGLANG_HEALTH_CHECK_TIMEOUT=150
python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3.1-70B-Instruct \
  --port 30000 \
  --mem-fraction-static 0.88 &
SERVER_PID=$!
# Give the weights time to land; then poll readiness.
for I in $(seq 1 30); do
  CODE=$(curl -s -o /dev/null -w "%{http_code}" http://localhost:30000/ready)
  echo "attempt $I: /ready -> $CODE"
  [ "$CODE" = "200" ] && break
  sleep 5
done
# Expected output (the probe only flips green after the load completes):
#   attempt 1: /ready -> 503
#   attempt 2: /ready -> 503
#   ...
#   attempt 19: /ready -> 503
#   attempt 20: /ready -> 200
# Once /ready is 200, Kubernetes marks the pod Ready and routes traffic.
kill $SERVER_PID 2>/dev/null


# ---------------------------------------------------------------------------
# Scenario 4B — Slow-starting embedding model for a RAG index (ML platform)
# ---------------------------------------------------------------------------
# Problem: Northwind Knowledge runs the gte-Qwen2-7B embedding model to vectorize
# 4 million internal documents. Cold start takes about 40 seconds because the
# embedding head and the pooling layers must be warmed. A CI job that boots the
# server and immediately calls /encode gets a 503 and fails the pipeline.
#
# Fit: A 90-second health timeout lets the embedding model finish warming, and
# the CI wrapper polls /health until it returns 200 before firing the batch.

export SGLANG_HEALTH_CHECK_TIMEOUT=90
python -m sglang.launch_server \
  --model-path Alibaba-NLP/gte-Qwen2-7B-instruct \
  --port 30010 \
  --is-embedding &
EMB_PID=$!
# Poll the lighter /health endpoint (no generation) until the server is up.
while true; do
  CODE=$(curl -s -o /dev/null -w "%{http_code}" http://localhost:30010/health)
  if [ "$CODE" = "200" ]; then
    echo "embedding server ready"; break
  fi
  sleep 3
done
# Now safe to fire the batch:
# curl -s http://localhost:30010/encode -H "Content-Type: application/json" \
#   -d "{\"text\":\"Northwind returns policy for enterprise contracts\"}"
# Expected output (truncated vector):
#   embedding server ready
#   {"embedding":[0.0123,-0.0441,0.0877,...]}
kill $EMB_PID 2>/dev/null


# ---------------------------------------------------------------------------
# Scenario 4C — Multi-node load balancer health gating (SRE / infra)
# ---------------------------------------------------------------------------
# Problem: Globex serves a fine-tuned Qwen2.5-32B from three GPU nodes behind
# an NGINX load balancer. When Globex rolls a new image, all three nodes
# restart at once and each needs 60 seconds to load. The balancer health
# checks every 5s with a 10s timeout, and during the rollout it returns 502
# to live users because all upstreams look dead.
#
# Fit: Setting the server-side timeout to 120s makes each node self-report
# readiness only after it can actually serve. The NGINX passive checks then
# see a clean flip from down to up with no half-loaded nodes accepting traffic.

export SGLANG_HEALTH_CHECK_TIMEOUT=120
# Per-node launch (run on each of node-1, node-2, node-3):
python -m sglang.launch_server \
  --model-path Qwen/Qwen2.5-32B-Instruct-Acme-finetune \
  --port 30000 \
  --tp 4 &
NODE_PID=$!
# NGINX upstream config checks /ready, which only goes green after the
# internal health check (bounded by SGLANG_HEALTH_CHECK_TIMEOUT) passes:
#   location /v1 {
#       proxy_pass http://sglang_pool;
#       health_check uri=/ready interval=5s fails=3 passes=2;
#   }
# Expected rollout sequence (per node):
#   [node-1] /ready 503 for 58s, then 200 OK
#   [node-2] /ready 503 for 61s, then 200 OK
#   [node-3] /ready 503 for 60s, then 200 OK
# NGINX only marks a backend "up" once /ready returns 200, so no half-loaded
# node ever receives a user request during the rollout.
kill $NODE_PID 2>/dev/null


# =============================================================================
# SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
# =============================================================================
# We grow a tiny readiness gate from a bare export into a hardened,
# startup-aware probe. Four steps.

# ---------------------------------------------------------------------------
# Step 1 — Minimal: export the var and confirm /health responds
# ---------------------------------------------------------------------------
# What changed: baseline only. We set the env var and hit /health once.
# Predict before running: with the default 20s timeout and a model that
# loads in 25s, will the first /health call return 200 or 503?

export SGLANG_HEALTH_CHECK_TIMEOUT=60
python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
  --port 30000 &
SERVER_PID=$!
sleep 30
curl -s -o /dev/null -w "health: %{http_code}\n" http://localhost:30000/health
kill $SERVER_PID 2>/dev/null
# Expected output:
#   health: 200
# The 8B model loads well within the 60s budget, so /health is already green.


# ---------------------------------------------------------------------------
# Step 2 — Edge case A: timeout set BELOW the real startup time
# ---------------------------------------------------------------------------
# What changed & why: we deliberately set the timeout to 5s while a model
# needs ~25s to load. This reproduces the restart-loop symptom in miniature:
# the internal probe gives up before the weights are resident.
# Predict: will /ready return 200 within the first 10 seconds?
export SGLANG_HEALTH_CHECK_TIMEOUT=5
python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
  --port 30000 &
SERVER_PID=$!
sleep 10
CODE=$(curl -s -o /dev/null -w "%{http_code}" http://localhost:30000/ready)
echo "ready after 10s: $CODE"
# Expected output:
#   ready after 10s: 503
# The 5s timeout expired before loading finished; the probe is still failing.
# In Kubernetes this is exactly the condition that triggers a restart.
kill $SERVER_PID 2>/dev/null


# ---------------------------------------------------------------------------
# Step 3 — Edge case B: timeout set ABOVE startup, server survives
# ---------------------------------------------------------------------------
# What changed & why: raise the timeout back above the load time and confirm
# the readiness flips to 200 once loading completes. This is the working case.
# Predict: how many poll iterations will it take before /ready returns 200?
export SGLANG_HEALTH_CHECK_TIMEOUT=60
python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
  --port 30000 &
SERVER_PID=$!
for I in $(seq 1 12); do
  CODE=$(curl -s -o /dev/null -w "%{http_code}" http://localhost:30000/ready)
  echo "poll $I: $CODE"
  [ "$CODE" = "200" ] && break
  sleep 5
done
# Expected output (one flip from 503 to 200):
#   poll 1: 503
#   poll 2: 503
#   poll 3: 503
#   poll 4: 503
#   poll 5: 503
#   poll 6: 200
kill $SERVER_PID 2>/dev/null


# ---------------------------------------------------------------------------
# Step 4 — Harden: measure startup, then size the timeout to startup + buffer
# ---------------------------------------------------------------------------
# What changed & why: instead of guessing, we TIME one cold start, derive the
# timeout as startup_seconds + 30s buffer, write it to a file, and assert the
# derived value is strictly greater than the measured startup. This is the
# production recipe: no magic numbers, the env var is data-driven.
# Predict: if the second cold start is slower than the first (GPU contention),
# will the derived timeout still be safe? (Yes, because of the 30s buffer,
# but only up to the size of the buffer.)

set -uo pipefail
MODEL=meta-llama/Meta-Llama-3.1-8B-Instruct
PORT=30000
BUFFER=30

# 1) Measure one cold start: time from launch to first /ready=200.
export SGLANG_HEALTH_CHECK_TIMEOUT=600   # generous, just to measure the real load
python -m sglang.launch_server --model-path "$MODEL" --port "$PORT" &
SERVER_PID=$!
START=$(date +%s)
while true; do
  CODE=$(curl -s -o /dev/null -w "%{http_code}" "http://localhost:$PORT/ready")
  [ "$CODE" = "200" ] && break
  sleep 2
done
END=$(date +%s)
kill $SERVER_PID 2>/dev/null
sleep 5

STARTUP=$((END - START))
TIMEOUT=$((STARTUP + BUFFER))
echo "measured startup: ${STARTUP}s -> setting timeout: ${TIMEOUT}s"
# Guard: timeout must exceed startup (the buffer is positive).
[ "$TIMEOUT" -gt "$STARTUP" ] || { echo "ERROR: buffer too small" >&2; exit 2; }

# 2) Persist the derived value so the deployment template can read it.
echo "export SGLANG_HEALTH_CHECK_TIMEOUT=$TIMEOUT" \
  > /home/z/my-project/download/cards/derived_health_timeout.sh
cat /home/z/my-project/download/cards/derived_health_timeout.sh
# Expected output:
#   measured startup: 27s -> setting timeout: 57s
#   export SGLANG_HEALTH_CHECK_TIMEOUT=57


# =============================================================================
# SECTION 6 — EXERCISES (EXACTLY 3) + SOLUTIONS
# =============================================================================

# ---------------------------------------------------------------------------
# EASY — "Raise the timeout and confirm /health goes green"
# ---------------------------------------------------------------------------
# Problem: Launch Meta-Llama-3.1-8B-Instruct with the default timeout, then
# again with SGLANG_HEALTH_CHECK_TIMEOUT=120. Show that in the second run
# /health returns 200 within the first 40 seconds.
# Acceptance: a curl to /health returns 200 within 40s on the raised-timeout
# run, and the script prints a clear PASS line.

# Starter code:
# export SGLANG_HEALTH_CHECK_TIMEOUT=120
# python -m sglang.launch_server --model-path meta-llama/Meta-Llama-3.1-8B-Instruct --port 30000 &
# SERVER_PID=$!
# sleep 40
# TODO: curl /health and store the HTTP code
# TODO: print PASS if code is 200, FAIL otherwise
# kill $SERVER_PID 2>/dev/null

# <details><summary>Hint</summary>
# Use curl -s -o /dev/null -w "%{http_code}" to capture just the status code.
# Wait long enough for the model to load before checking (30-40s is safe).
# </details>

# <details><summary>Show solution</summary>
# export SGLANG_HEALTH_CHECK_TIMEOUT=120
# python -m sglang.launch_server \
#   --model-path meta-llama/Meta-Llama-3.1-8B-Instruct --port 30000 &
# SERVER_PID=$!
# sleep 40
# CODE=$(curl -s -o /dev/null -w "%{http_code}" http://localhost:30000/health)
# echo "health code: $CODE"
# if [ "$CODE" = "200" ]; then echo "PASS"; else echo "FAIL"; fi
# kill $SERVER_PID 2>/dev/null
#
# Explanation (line by line):
#  export SGLANG_HEALTH_CHECK_TIMEOUT=120  -> internal probe may wait up to 120s
#  python -m sglang.launch_server ... &    -> start the server in the background
#  sleep 40                                -> give the 8B weights time to load
#  curl ... -w "%{http_code}"              -> capture only the HTTP status code
#  if [ "$CODE" = "200" ]                  -> assert the probe is green
#
# Expected output:
#   health code: 200
#   PASS
#
# Why this works: 120s is far above the 8B model load time, so by the 40s
# mark the internal health check has already succeeded and /health returns 200.
# </details>


# ---------------------------------------------------------------------------
# MEDIUM — "Tune a Kubernetes manifest to match the server timeout"
# ---------------------------------------------------------------------------
# Problem: Write a Bash snippet that (1) reads SGLANG_HEALTH_CHECK_TIMEOUT
# from the environment (defaulting to 20), (2) emits a Kubernetes liveness and
# readiness probe block whose periodSeconds*failureThreshold is LESS THAN OR
# EQUAL to the server timeout, and (3) fails loudly if the probe budget would
# exceed the server timeout.
# Acceptance: with TIMEOUT=120 the emitted liveness probe must allow at least
# 120s before failure; with TIMEOUT=20 the script must reject a probe budget
# of 60s and exit non-zero.

# Starter code:
# TIMEOUT="${SGLANG_HEALTH_CHECK_TIMEOUT:-20}"
# PERIOD=10
# FAILURES=6
# # TODO: compute probe budget = PERIOD * FAILURES
# # TODO: assert budget <= TIMEOUT, else exit 1
# # TODO: print a YAML probe block using periodSeconds=$PERIOD failureThreshold=$FAILURES

# <details><summary>Hint</summary>
# The probe budget is periodSeconds times failureThreshold.
# Use shell arithmetic: $((PERIOD * FAILURES)).
# Print the block with a heredoc or echo lines.
# </details>

# <details><summary>Show solution</summary>
# set -uo pipefail
# TIMEOUT="${SGLANG_HEALTH_CHECK_TIMEOUT:-20}"
# PERIOD=10
# FAILURES=6
# BUDGET=$((PERIOD * FAILURES))
# echo "server timeout: ${TIMEOUT}s, probe budget: ${BUDGET}s"
# if [ "$BUDGET" -gt "$TIMEOUT" ]; then
#   echo "ERROR: probe budget $BUDGET exceeds server timeout $TIMEOUT" >&2
#   exit 1
# fi
# cat <<EOF
# livenessProbe:
#   httpGet: { path: /health, port: 30000 }
#   periodSeconds: $PERIOD
#   failureThreshold: $FAILURES
# readinessProbe:
#   httpGet: { path: /ready, port: 30000 }
#   periodSeconds: $PERIOD
#   failureThreshold: $FAILURES
# EOF
#
# Explanation:
#  TIMEOUT defaults to 20 when the env var is unset   -> matches the SGLang default
#  BUDGET = PERIOD * FAILURES                          -> total seconds before K8s gives up
#  budget <= TIMEOUT guard                             -> K8s must not out-wait the server
#  heredoc emits the probe YAML                        -> drop-in manifest snippet
#
# Expected output with TIMEOUT=120:
#   server timeout: 120s, probe budget: 60s
#   livenessProbe:
#     httpGet: { path: /health, port: 30000 }
#     periodSeconds: 10
#     failureThreshold: 6
#   readinessProbe:
#     httpGet: { path: /ready, port: 30000 }
#     periodSeconds: 10
#     failureThreshold: 6
#
# Expected output with TIMEOUT=20 and FAILURES=6 (budget 60 > 20):
#   server timeout: 20s, probe budget: 60s
#   ERROR: probe budget 60 exceeds server timeout 20
#   (exit status 1)
#
# Why this works: the server is the authority on readiness, so the external
# probe must give up no later than the server itself would; the guard turns a
# misconfigured manifest into a loud, non-zero exit instead of a silent
# restart loop in production.
# </details>


# ---------------------------------------------------------------------------
# CHALLENGING — "Measure startup under load and right-size the timeout"
# ---------------------------------------------------------------------------
# Problem: Cold-start a server THREE times in a row (simulating GPU contention
# from a neighbor workload), measure each startup time, and set
# SGLANG_HEALTH_CHECK_TIMEOUT to max(startup_times) + 30s. Handle the error
# case where a startup measurement exceeds 300s (the model is probably stuck)
# by aborting with a distinct exit code 9.
# Acceptance: prints "timeout=Ns" where N >= the slowest of the three runs
# plus 30; exits 9 if any run exceeds 300s.

# Starter code:
# MODEL=meta-llama/Meta-Llama-3.1-8B-Instruct
# PORT=30000
# MAX_STARTUP=0
# for RUN in 1 2 3; do
#   : # TODO: launch, time until /ready=200, kill
#   : # TODO: update MAX_STARTUP, abort with exit 9 if startup > 300
# done
# # TODO: export SGLANG_HEALTH_CHECK_TIMEOUT=$((MAX_STARTUP + 30)) and print it

# <details><summary>Hint</summary>
# Record seconds with START=$(date +%s) and END=$(date +%s); startup = END-START.
# Use a guard: if [ "$STARTUP" -gt 300 ]; then exit 9; fi
# Track the max with: [ "$STARTUP" -gt "$MAX_STARTUP" ] && MAX_STARTUP=$STARTUP
# </details>

# <details><summary>Show solution</summary>
# set -uo pipefail
# MODEL=meta-llama/Meta-Llama-3.1-8B-Instruct
# PORT=30000
# STUCK_LIMIT=300
# MAX_STARTUP=0
#
# for RUN in 1 2 3; do
#   export SGLANG_HEALTH_CHECK_TIMEOUT=600   # generous, only to measure
#   python -m sglang.launch_server --model-path "$MODEL" --port "$PORT" &
#   SERVER_PID=$!
#   START=$(date +%s)
#   while true; do
#     CODE=$(curl -s -o /dev/null -w "%{http_code}" "http://localhost:$PORT/ready")
#     [ "$CODE" = "200" ] && break
#     sleep 2
#   done
#   END=$(date +%s)
#   kill $SERVER_PID 2>/dev/null
#   sleep 8   # let the port free before the next run
#   STARTUP=$((END - START))
#   echo "run $RUN startup: ${STARTUP}s"
#   if [ "$STARTUP" -gt "$STUCK_LIMIT" ]; then
#     echo "ERROR: run $RUN startup ${STARTUP}s exceeds ${STUCK_LIMIT}s" >&2
#     exit 9
#   fi
#   [ "$STARTUP" -gt "$MAX_STARTUP" ] && MAX_STARTUP=$STARTUP
# done
#
# TIMEOUT=$((MAX_STARTUP + 30))
# export SGLANG_HEALTH_CHECK_TIMEOUT=$TIMEOUT
# echo "timeout=${TIMEOUT}s"
#
# Explanation:
#  three cold starts                  -> captures contention variance
#  START/END around the /ready loop   -> measures true load-to-ready time
#  STUCK_LIMIT guard with exit 9      -> distinct code for "model is stuck"
#  MAX_STARTUP + 30                   -> buffer above the worst observed run
#  export ...                         -> the value a deployment template would use
#
# Expected output:
#   run 1 startup: 26s
#   run 2 startup: 31s
#   run 3 startup: 28s
#   timeout=61s
#
# Stuck-model case (a run exceeds 300s):
#   run 1 startup: 312s
#   ERROR: run 1 startup 312s exceeds 300s
#   (exit status 9)
#
# Why this works: sizing to the MAX of repeated cold starts (not the first or
# average) means the timeout survives the worst realistic boot, including
# neighbor contention, and the explicit stuck limit prevents a frozen load
# from being masked by an oversized timeout.
# </details>


# =============================================================================
# SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
# =============================================================================
#
# Pitfall 1 — Leaving the default 20s on a large model
#   Symptom: Kubernetes reports CrashLoopBackOff; logs show the server was
#   killed while still loading weights.
#   Cause:   the default timeout is far below the load time of a 30B+ model.
#   Fix:     raise it before launching:
#            export SGLANG_HEALTH_CHECK_TIMEOUT=120
#
# Pitfall 2 — Setting the K8s probe timeout LARGER than the server timeout
#   Symptom: the liveness probe keeps waiting after the server has already
#   internally declared itself unhealthy, delaying restarts of broken pods.
#   Cause:   periodSeconds * failureThreshold > SGLANG_HEALTH_CHECK_TIMEOUT.
#   Fix:     make the probe budget <= the server timeout (see the Medium
#            exercise); the server is the authority on readiness.
#
# Pitfall 3 — Setting the timeout on the client instead of the server
#   Symptom: a request script sets the env var, but the server still restarts.
#   Cause:   the variable is read by the SERVER process at startup; setting it
#            in a different shell does not affect the running server.
#   Fix:     export it in the same shell (or container env) that launches
#            python -m sglang.launch_server.
#
# Pitfall 4 — Setting the timeout absurdly high to "be safe"
#   Symptom: a frozen server blocks the probe for 10 minutes before failing.
#   Cause:   a 600s timeout masks genuine hangs as "still loading".
#   Fix:     size it to measured startup + 30s; if startup exceeds 300s,
#            treat it as a stuck load and alert, not as a longer timeout.
#
# Pitfall 5 — Changing the var without restarting the server
#   Symptom: you exported a new value but /health still behaves as before.
#   Cause:   the variable is read once at process startup.
#   Fix:     kill and relaunch the server so it picks up the new value.
#
# Debugging checklist (run in order):
#   [ ] 1. Is SGLANG_HEALTH_CHECK_TIMEOUT exported in the SAME shell that runs
#          python -m sglang.launch_server? (echo $SGLANG_HEALTH_CHECK_TIMEOUT)
#   [ ] 2. Is the value strictly greater than the measured cold-start time?
#   [ ] 3. Does the K8s probe budget (period * failures) stay <= the timeout?
#   [ ] 4. After changing the var, did you restart the server process?
#   [ ] 5. Does /ready return 200 within the timeout, or is the load genuinely
#          stuck (in which case a bigger timeout hides the real problem)?


# =============================================================================
# SECTION 8 — CHEAT SHEET
# =============================================================================
#
# Variable:     SGLANG_HEALTH_CHECK_TIMEOUT   (integer seconds)
# Default:      20
# Read:         once at server startup (restart to change)
# Scope:        server-side only; bounds the internal readiness self-check
#
# Set it:
#   export SGLANG_HEALTH_CHECK_TIMEOUT=120
#   python -m sglang.launch_server --model-path MODEL --port 30000
#
# Rule of thumb: timeout = measured_cold_start_seconds + 30s buffer
#
# Measure cold start:
#   START=$(date +%s); python -m sglang.launch_server ... &
#   until [ "$(curl -s -o /dev/null -w '%{http_code}' http://localhost:30000/ready)" = 200 ]; do sleep 2; done
#   echo $(( $(date +%s) - START ))
#
# Endpoints that depend on this timeout:
#   GET  /health            -> lighter liveness (no generation)
#   GET  /health_generate   -> heavier liveness (runs a tiny generation)
#   GET  /ready             -> readiness (200 when accepting requests)
#
# K8s probe budget must be <= server timeout:
#   periodSeconds * failureThreshold <= SGLANG_HEALTH_CHECK_TIMEOUT
#
# Stuck-load guard: if measured startup > 300s, alert, do NOT raise timeout.
#
# Reference: https://docs.sglang.io/docs/references/environment_variables


# =============================================================================
# SECTION 9 — WHAT TO LEARN NEXT
# =============================================================================
#
# 1. /health vs /health_generate vs /ready (Card 34): which endpoint the
#    timeout actually bounds, and when to use the lighter vs heavier probe.
# 2. SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION: the companion flag that
#    controls whether /health_generate runs a real generation at all.
# 3. --mem-fraction-static and KV cache sizing: larger caches lengthen
#    startup, which is the most common reason to raise this timeout.
# 4. Kubernetes probe tuning (periodSeconds, failureThreshold, startupProbe):
#    pairing a startupProbe with this timeout eliminates the restart loop
#    without weakening long-term liveness checks.
# 5. Disaggregated / multi-node serving: each node has its own timeout, so
#    the rollout sequence depends on per-node startup variance.
