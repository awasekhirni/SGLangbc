#!/bin/bash
# =============================================================================
# CARD 8 — SGLang Server Arguments: Memory Fraction and KV Cache Sizing
# Category: Configuration - Memory Management
# Skill Level: Beginner
# Reference: https://docs.sglang.io/docs/advanced_features/server_arguments
# =============================================================================
# Purpose: Control GPU memory allocation for the KV cache pool using
# --mem-fraction-static, preventing OOM errors.

# =============================================================================
# SECTION 1 — WHAT IS MEMORY FRACTION (KV CACHE SIZING)? (ELI5)
# =============================================================================
# Imagine a kitchen with a fixed-size counter. On that counter you must fit
# three things: the stove and pots that live there permanently (the model
# weights), a workspace the chef needs to chop and stir while cooking
# (activations), and a big tray where you lay out all the half-prepared
# ingredients for the orders in progress (the KV cache).
#
# --mem-fraction-static is the dial that decides what fraction of the whole
# counter gets reserved up front for that ingredient tray. Set it to 0.9 and
# you rope off 90% of the counter for in-flight orders — great for handling
# many customers at once, but the chef has almost no workspace left, and a big
# order can knock pots off the counter (out of memory).
#
# Turn the dial DOWN (say 0.7) and you shrink the ingredient tray, leaving
# more room for the stove and the chef's workspace. Fewer orders can be in
# flight at once, but a large order no longer crashes the kitchen.
#
# The default is roughly 0.9, which assumes the kitchen is dedicated to
# serving. When it is not — when you share the GPU with a training job, or the
# model nearly fills memory already — you turn the dial down.
#
# So in code, that means: --mem-fraction-static <number between 0 and 1>
# tells SGLang how much GPU memory to reserve for the KV cache pool before it
# starts taking orders.

# =============================================================================
# SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
# =============================================================================
# Without an explicit --mem-fraction-static, SGLang uses a default around 0.9,
# which assumes the whole GPU belongs to the server. On a shared box, or with a
# large model that already consumes most of the memory for weights, that
# default reserves a KV cache pool so large that activations and weights no
# longer fit, and the server OOMs either at startup or under the first burst
# of concurrent requests.
#
# BEFORE — default fraction on a tight GPU, server OOMs under load:

# python -m sglang.launch_server --model-path meta-llama/Meta-Llama-3-8B-Instruct
# # Uses ~0.9 mem fraction. Under 32 concurrent requests:
# #   CUDA out of memory. Tried to allocate ... KV cache pool too large.
# # Server crashes mid-burst; in-flight requests are lost.

# AFTER — explicit, lower fraction so weights + activations + KV cache all fit:

# python -m sglang.launch_server \
#   --model-path meta-llama/Meta-Llama-3-8B-Instruct \
#   --mem-fraction-static 0.7
# # Reserves ~70% for the KV cache; the remaining ~30% safely holds weights
# # and activations. 32 concurrent requests now succeed without OOM.

# What improved: the memory budget is split deliberately instead of
# optimistically, so the server survives bursts and coexists with other GPU
# workloads instead of crashing the moment load arrives.

# =============================================================================
# SECTION 3 — CORE MENTAL MODEL
# =============================================================================
# - Total GPU memory is partitioned into three buckets: MODEL WEIGHTS (fixed
#   at load time), ACTIVATIONS (transient, scales with batch/sequence), and
#   the KV CACHE POOL (reserved up front for in-flight requests).
# - --mem-fraction-static sets the fraction of total GPU memory reserved for
#   the KV cache pool BEFORE any request arrives. The default is ~0.9.
# - Raising it increases max concurrency (more slots for in-flight requests)
#   but risks OOM if weights + activations no longer fit in the remainder.
# - Lowering it leaves more headroom for weights and activations, preventing
#   OOM, at the cost of fewer concurrent in-flight requests.
# - It is a STATIC reservation: the pool size is fixed at startup and does
#   not grow or shrink with load.
#
# Memory budget on one GPU:
#
#   |<---------------- total GPU memory ---------------->|
#   |  weights (fixed)  | activations (transient) | KV cache pool |
#   |                                          ^--- --mem-fraction-static sets this
#   |                              remaining headroom must hold weights + activations
#
# Common misconceptions:
# - "--mem-fraction-static is the fraction used for the model weights." No.
#   It is the fraction reserved for the KV cache pool; weights come out of the
#   remainder.
# - "A higher fraction is always better for throughput." No. Past the point
#   where weights + activations no longer fit, the server OOMs and throughput
#   collapses to zero.
# - "The pool grows when more requests arrive." No. It is static; if it fills,
#   new requests queue or get rejected rather than allocating more memory.

# =============================================================================
# SECTION 4 — APPLICATION SCENARIOS
# =============================================================================

# ---------------------------------------------------------------------------
# Scenario 4A — Serving a 70B model on an 80GB GPU without OOM (data/serving)
# ---------------------------------------------------------------------------
# Problem: Acme's analytics team runs Llama-3-70B on a single 80GB A100. The
# weights alone consume ~140GB in FP16 (sharded), but even with INT4/AWQ
# quantization (~40GB weights) the default 0.9 fraction leaves no room for
# activations on long context, so the server OOMs under concurrent requests.
# Why this fits: lowering --mem-fraction-static reserves a smaller KV cache
# pool so weights + activations fit comfortably in the remainder.

# Launch the quantized 70B with a conservative fraction to leave headroom.
python -m sglang.launch_server \
  --model-path acme/Llama-3-70B-Instruct-AWQ \
  --mem-fraction-static 0.55 \
  --host 0.0.0.0 --port 30000 &

# Watch the memory split during a burst of requests.
nvidia-smi --query-gpu=memory.used,memory.total --format=csv -l 2
# Expected output (steady state under load):
# memory.used, memory.total
# 41200 MiB, 81920 MiB     # ~40GB weights + activations + KV pool, headroom left

# ---------------------------------------------------------------------------
# Scenario 4B — Co-locating serving with a training job (resource sharing)
# ---------------------------------------------------------------------------
# Problem: The ML platform shares one 80GB GPU between a Qwen serving instance
# and a small fine-tuning job that needs ~25GB. The default 0.9 serving
# fraction would reserve ~72GB for the KV cache alone and starve the trainer.
# Why this fits: lowering the fraction to ~0.45 leaves room for the trainer
# while still giving the server a usable KV cache pool.

# Reserve only ~45% for the server's KV cache; the trainer uses the rest.
python -m sglang.launch_server \
  --model-path Qwen/Qwen2.5-7B-Instruct \
  --mem-fraction-static 0.45 \
  --host 127.0.0.1 --port 30001 &

# Confirm both workloads fit without OOM:
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
# Expected output:
# memory.used, memory.total
# 62000 MiB, 81920 MiB     # serving ~37GB + trainer ~25GB, headroom remains

# ---------------------------------------------------------------------------
# Scenario 4C — Max concurrency on a small model (web/API)
# ---------------------------------------------------------------------------
# Problem: Acme's high-traffic chat front-end runs Qwen2.5-0.5B on a 24GB GPU.
# The model is tiny (~1GB weights), so most memory is free; the team wants the
# largest possible KV cache pool to maximize concurrent in-flight chats.
# Why this fits: with weights negligible, --mem-fraction-static can be raised
# toward 0.9 to convert free memory into concurrency capacity.

# Small model: raise the fraction to maximize the KV cache pool.
python -m sglang.launch_server \
  --model-path Qwen/Qwen2.5-0.5B-Instruct \
  --mem-fraction-static 0.88 \
  --host 0.0.0.0 --port 30002 &

# After startup, check how many concurrent requests the pool can hold by
# reading the server log line that reports max tokens / KV cache size.
grep -i "max_total_num_tokens" /tmp/sglang_30002.log || true
# Expected output (illustrative):
# # max_total_num_tokens=1835008 (KV cache pool capacity in tokens)

# ---------------------------------------------------------------------------
# Scenario 4D — Testing/debugging: pick a fraction from free memory
# ---------------------------------------------------------------------------
# Problem: In CI you do not know what else is using the GPU, so a hardcoded
# fraction either OOMs (too high) or wastes capacity (too low). You want to
# compute a safe fraction from the actually free memory at launch time.
# Why this fits: nvidia-smi reports free memory; dividing a target KV cache
# budget by total memory yields a fraction that adapts to the box.

# Read free memory (MiB), target ~70% of FREE for the KV cache, clamp 0.3-0.85.
FREE_MIB=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n1)
TOTAL_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1)
FRACTION=$(python3 -c "f=max(0.30,min(0.85,(${FREE_MIB}*0.70)/${TOTAL_MIB})); print(f'{f:.2f}')")
echo "Computed mem-fraction-static=$FRACTION (free=${FREE_MIB}MiB total=${TOTAL_MIB}MiB)"

python -m sglang.launch_server \
  --model-path Qwen/Qwen2.5-7B-Instruct \
  --mem-fraction-static "$FRACTION" \
  --host 127.0.0.1 --port 30003 &
# Expected output:
# Computed mem-fraction-static=0.62 (free=58000MiB total=81920MiB)
# [launch_server] The server is fired up and ready to get rolling.

# =============================================================================
# SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
# =============================================================================
# We tune --mem-fraction-static for Acme's support bot, starting from the OOM-
# prone default and converging on a safe, high-concurrency setting.
#
# STEP 1 — minimal working version (default fraction, observe OOM)
# ---------------------------------------------------------------------------

# serve_acme_support.sh — step 1
MODEL_PATH="meta-llama/Meta-Llama-3-8B-Instruct"
python -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --host 0.0.0.0 --port 30000 &
# What changed vs nothing: named the model; fraction defaults to ~0.9.
# Why: reproduce the baseline so the OOM under load is visible.
# Run: bash serve_acme_support.sh, then hammer with 32 concurrent requests.
# Expected under load: "CUDA out of memory ... KV cache" and a crash.
# Predict before you run: will it OOM at startup or only under load? With an
# 8B model on an 80GB GPU it usually survives startup but OOMs under burst.

# ---------------------------------------------------------------------------
# STEP 2 — add feature A: lower the fraction and monitor with nvidia-smi
# ---------------------------------------------------------------------------

# serve_acme_support.sh — step 2
MODEL_PATH="meta-llama/Meta-Llama-3-8B-Instruct"
HOST="0.0.0.0"
PORT=30000
python -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --mem-fraction-static 0.7 \
  --host "$HOST" --port "$PORT" &

# Sample memory every 2s to confirm weights + activations + KV pool fit.
nvidia-smi --query-gpu=memory.used,memory.total --format=csv -l 2
# What changed: --mem-fraction-static 0.7 (down from ~0.9) + a monitor.
# Why: a smaller KV pool leaves headroom so bursts no longer OOM.
# Run: same, then send the same 32-concurrent burst.
# Expected: used memory plateaus below total; no OOM; all requests succeed.
# Predict: how much did max concurrency drop? Roughly proportional to the pool
# shrink (0.7/0.9 ≈ 78% of the original concurrent slots).

# ---------------------------------------------------------------------------
# STEP 3 — add feature B: raise the fraction if free memory allows
# ---------------------------------------------------------------------------

# serve_acme_support.sh — step 3
MODEL_PATH="meta-llama/Meta-Llama-3-8B-Instruct"
HOST="0.0.0.0"
PORT=30000
# After step 2 showed ~22GB free at 0.7, push the fraction up to 0.82 to
# reclaim capacity while keeping a safety margin.
python -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --mem-fraction-static 0.82 \
  --host "$HOST" --port "$PORT" &

for i in $(seq 1 90); do
  if curl -fs "http://$HOST:$PORT/health" >/dev/null 2>&1; then
    echo "Healthy at http://$HOST:$PORT (fraction=0.82)"
    break
  fi
  sleep 1
done
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
# What changed: raised the fraction to 0.82 with a health check + monitor.
# Why: free memory observed in step 2 says we can afford a bigger KV pool for
# more concurrency without OOM.
# Run: same, then re-run the burst.
# Expected: higher concurrency than step 2, still no OOM.
# Predict: is 0.82 always safe? No — on a smaller GPU or a larger model the
# same fraction OOMs; the right value depends on weights size and free memory.

# ---------------------------------------------------------------------------
# STEP 4 — harden: compute the fraction from free memory, validate, monitor
# ---------------------------------------------------------------------------

# serve_acme_support.sh — step 4 (final)
set -euo pipefail
MODEL_PATH="${ACME_MODEL:-meta-llama/Meta-Llama-3-8B-Instruct}"
HOST="${ACME_HOST:-0.0.0.0}"
PORT="${ACME_PORT:-30000}"
# Target ~75% of FREE memory for the KV pool, clamped to a safe [0.3, 0.85].
FREE_MIB=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n1)
TOTAL_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1)
FRACTION=$(python3 -c \
  "f=max(0.30,min(0.85,(${FREE_MIB}*0.75)/${TOTAL_MIB})); print(f'{f:.2f}')")
echo "[mem] free=${FREE_MIB}MiB total=${TOTAL_MIB}MiB -> fraction=$FRACTION"

SERVER_PID=""
cleanup() { [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null && kill "$SERVER_PID" 2>/dev/null || true; }
trap cleanup EXIT INT TERM

python -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --mem-fraction-static "$FRACTION" \
  --host "$HOST" --port "$PORT" &
SERVER_PID=$!

for i in $(seq 1 120); do
  if curl -fs "http://$HOST:$PORT/health" >/dev/null 2>&1; then
    echo "Healthy at http://$HOST:$PORT (pid $SERVER_PID, fraction=$FRACTION)"
    wait "$SERVER_PID"
    exit 0
  fi
  sleep 1
done
echo "Server did not become healthy in 120s" >&2
exit 1
# What changed: fraction is computed from current free memory and clamped,
# with a cleanup trap and a longer readiness window.
# Why: the same script adapts to clean GPUs (higher fraction) and busy ones
# (lower fraction) without manual tuning, and never OOMs from an optimistic
# hardcoded value.
# Answer to the Step-1 prediction: with a computed fraction the server no
# longer OOMs under the same burst that crashed step 1.
# Run: bash serve_acme_support.sh   Expected: a "Healthy ..." line with the
# computed fraction, surviving the burst.

# =============================================================================
# SECTION 6 — EXERCISES (EXACTLY 3) + SOLUTIONS
# =============================================================================

# ---------------------------------------------------------------------------
# EXERCISE 1 (EASY) — Launch with a conservative fraction and confirm health
# ---------------------------------------------------------------------------
# Title: Serve Llama-3-8B at mem-fraction-static 0.7
# Problem: Launch the SGLang server for meta-llama/Meta-Llama-3-8B-Instruct
# with --mem-fraction-static 0.7, wait for /health, and report the memory used.
# Acceptance criteria: /health returns 200 and `nvidia-smi` shows used memory
# below total (no OOM).
#
# Starter code:

# MODEL="meta-llama/Meta-Llama-3-8B-Instruct"
# python -m sglang.launch_server \
#   --model-path "$MODEL" \
#   # TODO: set --mem-fraction-static 0.7
# # TODO: wait for /health, then run nvidia-smi to show memory.used
#
# # <details><summary>Hint</summary>
# # Pass --mem-fraction-static 0.7 right after --model-path. Poll /health with
# # `curl -fs`, then `nvidia-smi --query-gpu=memory.used,memory.total --format=csv`.
# # </details>
#
# # <details><summary>Show solution</summary>
# MODEL="meta-llama/Meta-Llama-3-8B-Instruct"
# python -m sglang.launch_server \
#   --model-path "$MODEL" \
#   --mem-fraction-static 0.7 \
#   --host 127.0.0.1 --port 30000 &
# for i in $(seq 1 120); do
#   curl -fs http://127.0.0.1:30000/health >/dev/null 2>&1 && break
#   sleep 1
# done
# nvidia-smi --query-gpu=memory.used,memory.total --format=csv
# # Why this works: 0.7 reserves a smaller KV cache pool, leaving headroom for
# # the 8B weights and activations, so the server starts and stays under total.
# # Expected output: "memory.used, memory.total" with used < total.
# # </details>

# ---------------------------------------------------------------------------
# EXERCISE 2 (MEDIUM) — Compare max concurrency at two fraction settings
# ---------------------------------------------------------------------------
# Title: Measure how fraction changes concurrent capacity
# Problem: Launch Qwen/Qwen2.5-0.5B-Instruct twice on the same GPU (sequentially,
# not at once): once with --mem-fraction-static 0.5 and once with 0.85. For
# each, grep the server log for the max_total_num_tokens line (KV pool capacity
# in tokens) and print both values. Acceptance criteria: the 0.85 run reports a
# strictly larger max_total_num_tokens than the 0.5 run, and neither OOMs.
#
# Starter code:

# MODEL="Qwen/Qwen2.5-0.5B-Instruct"
# # TODO: launch with --mem-fraction-static 0.5, wait healthy, grep max_total_num_tokens, kill
# # TODO: launch with --mem-fraction-static 0.85, wait healthy, grep max_total_num_tokens, kill
# # TODO: print both values
#
# # <details><summary>Hint</summary>
# # Redirect server stderr to a log file, poll /health, then
# # `grep -i "max_total_num_tokens" /path/to/log`. Kill the server between runs
# # with `kill $PID` so the GPU is free for the next launch.
# # </details>
#
# # <details><summary>Show solution</summary>
# MODEL="Qwen/Qwen2.5-0.5B-Instruct"
# run_and_report() {
#   local frac="$1"
#   local log="/tmp/sglang_frac_${frac}.log"
#   python -m sglang.launch_server --model-path "$MODEL" \
#     --mem-fraction-static "$frac" --host 127.0.0.1 --port 30010 2>"$log" &
#   local pid=$!
#   for i in $(seq 1 120); do
#     curl -fs http://127.0.0.1:30010/health >/dev/null 2>&1 && break
#     sleep 1
#   done
#   grep -i "max_total_num_tokens" "$log" || true
#   kill "$pid" 2>/dev/null || true
#   wait "$pid" 2>/dev/null || true
#   sleep 5  # let the GPU free before the next launch
# }
# echo "=== fraction 0.5 ==="; run_and_report 0.5
# echo "=== fraction 0.85 ==="; run_and_report 0.85
# # Why this works: max_total_num_tokens is the KV pool capacity in tokens and
# # scales with --mem-fraction-static, so the higher fraction yields a larger
# # pool (more concurrent capacity) when weights leave enough headroom.
# # Expected output: two lines, the second with a larger token count.
# # </details>

# ---------------------------------------------------------------------------
# EXERCISE 3 (CHALLENGING) — Compute a safe fraction from free memory + load test
# ---------------------------------------------------------------------------
# Title: Adaptive fraction that survives a concurrency burst
# Problem: Write a script that (1) reads free and total GPU memory via
# nvidia-smi, (2) computes --mem-fraction-static as 0.75 * (free/total) clamped
# to [0.3, 0.85], (3) launches the server with that fraction, (4) waits for
# /health, and (5) runs a 16-way concurrent curl load test and confirms zero
# OOM and all 16 responses returned. Edge case: if computed fraction < 0.3
# (GPU nearly full), exit 7 with a clear message instead of launching.
# Acceptance criteria: on a busy GPU the script exits 7 without launching; on
# a free GPU it launches, survives the burst, and prints the chosen fraction.
#
# Starter code:

# MODEL="meta-llama/Meta-Llama-3-8B-Instruct"
# FREE_MIB=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n1)
# TOTAL_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1)
# # TODO: compute fraction = clamp(0.75*free/total, 0.3, 0.85)
# # TODO: if fraction would be < 0.3 before clamping, exit 7 with a message
# # TODO: launch, wait for /health, run 16 concurrent curls, confirm all OK
#
# # <details><summary>Hint</summary>
# # Compute the RAW ratio first (0.75*free/total) and exit 7 if raw < 0.3
# # BEFORE clamping. Use `xargs -P 16 -I{}` or a bash `&` loop with `wait` to
# # fire 16 concurrent curls; count successful HTTP 200s.
# # </details>
#
# # <details><summary>Show solution</summary>
# set -euo pipefail
# MODEL="meta-llama/Meta-Llama-3-8B-Instruct"
# HOST="127.0.0.1"
# PORT=30020
# FREE_MIB=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n1)
# TOTAL_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1)
# RAW=$(python3 -c "print(((${FREE_MIB}*0.75)/${TOTAL_MIB}))")
# RAW_OK=$(python3 -c "print(1 if ${RAW}>=0.30 else 0)")
# if [ "$RAW_OK" -eq 0 ]; then
#   echo "GPU too full: raw fraction $RAW < 0.30 (free=${FREE_MIB}MiB)" >&2
#   exit 7
# fi
# FRACTION=$(python3 -c "print(f'{min(0.85,${RAW}):.2f}')")
# echo "[mem] fraction=$FRACTION (raw=$RAW free=${FREE_MIB}MiB)"
# python -m sglang.launch_server --model-path "$MODEL" \
#   --mem-fraction-static "$FRACTION" --host "$HOST" --port "$PORT" &
# SERVER_PID=$!
# cleanup() { kill "$SERVER_PID" 2>/dev/null || true; }
# trap cleanup EXIT INT TERM
# for i in $(seq 1 120); do
#   curl -fs "http://$HOST:$PORT/health" >/dev/null 2>&1 && break
#   sleep 1
# done
# # Fire 16 concurrent requests; count HTTP 200s.
# mkdir -p /tmp/acme_load
# for j in $(seq 1 16); do
#   (curl -s -o /tmp/acme_load/r_$j.json -w "%{http_code}" \
#     http://$HOST:$PORT/v1/chat/completions \
#     -H "Content-Type: application/json" \
#     -d '{"model":"meta-llama/Meta-Llama-3-8B-Instruct","messages":[{"role":"user","content":"hi"}]}' \
#     > /tmp/acme_load/code_$j) &
# done
# wait
# OK=$(grep -l "200" /tmp/acme_load/code_* 2>/dev/null | wc -l)
# echo "Concurrent OK: $OK / 16"
# [ "$OK" -eq 16 ] || { echo "Load test failed" >&2; exit 8; }
# # Why this works: the raw check exits before launch when the GPU is too full,
# # the clamped fraction keeps a safety margin, and the 16-way burst proves the
# # KV pool + activations fit without OOM.
# # Expected output: "Concurrent OK: 16 / 16" on a free GPU; exit 7 on a full one.
# # </details>

# =============================================================================
# SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
# =============================================================================
#
# PITFALL 1 — OOM under concurrent load (but not at startup)
# Symptom: server starts fine, then "CUDA out of memory" on a burst.
# Cause: default ~0.9 fraction leaves no headroom for activations under load.
# Fix: lower the fraction.
#   python -m sglang.launch_server --model-path M --mem-fraction-static 0.7
#
# PITFALL 2 — OOM at startup with a large model
# Symptom: server crashes while loading weights, before /health.
# Cause: fraction too high for the model; weights + KV pool exceed total.
# Fix: lower the fraction until weights fit with headroom.
#   python -m sglang.launch_server --model-path big-model --mem-fraction-static 0.5
#
# PITFALL 3 — Co-located job starves
# Symptom: a training job sharing the GPU OOMs after the server starts.
# Cause: server reserved ~0.9 of total, leaving almost nothing for the trainer.
# Fix: lower the fraction so both fit.
#   python -m sglang.launch_server --model-path M --mem-fraction-static 0.45
#
# PITFALL 4 — Fraction > 1 or <= 0
# Symptom: argparse error or instant crash.
# Cause: passed 90 instead of 0.9, or a negative/zero value.
# Fix: the value is a fraction in (0, 1), not a percentage.
#   --mem-fraction-static 0.7   # NOT 70
#
# PITFALL 5 — "Concurrency dropped after tuning"
# Symptom: fewer concurrent requests succeed than before lowering the fraction.
# Cause: expected — a smaller KV pool holds fewer in-flight requests.
# Fix: accept the trade-off, or raise the fraction back toward the OOM edge
# only if free memory (nvidia-smi) shows real headroom.
#
# PITFALL 6 — Ignoring the server's reported pool size
# Symptom: guessing whether the pool is big enough for the workload.
# Cause: not reading the startup log line that reports max_total_num_tokens.
# Fix: grep the log and size requests against the reported token budget.
#   grep -i "max_total_num_tokens" /tmp/sglang.log
#
# DEBUGGING CHECKLIST:
# 1. Did you set --mem-fraction-static explicitly (not rely on the ~0.9 default)?
# 2. Does `nvidia-smi` show used < total at steady state AND under burst?
# 3. Did you grep the log for max_total_num_tokens to size your workload?
# 4. Is the value a fraction in (0,1), not a percentage like 70?
# 5. On a shared GPU, did you leave room for the co-located workload?

# =============================================================================
# SECTION 8 — CHEAT SHEET
# =============================================================================
#
# --mem-fraction-static <0..1>   fraction of GPU memory for the KV cache pool
#                                default ~0.9 (assumes a dedicated GPU)
#
# Memory budget on one GPU:
#   total = weights(fixed) + activations(transient) + KV cache pool(static)
#   --mem-fraction-static sets the KV cache pool slice, reserved up front
#
# Knob direction:
#   raise  -> bigger KV pool -> more concurrency -> higher OOM risk
#   lower  -> smaller KV pool -> fewer slots -> safer under load / on shared GPU
#
# Observability:
#   nvidia-smi --query-gpu=memory.used,memory.total --format=csv
#   grep -i "max_total_num_tokens" <server log>   # KV pool capacity in tokens
#   GET /health                                    # 200 when ready
#
# Quick patterns:
#   tight GPU / big model:  --mem-fraction-static 0.5
#   shared with training:   --mem-fraction-static 0.45
#   small model, max conc:  --mem-fraction-static 0.88
#   adaptive from free mem: frac = clamp(0.75*free/total, 0.3, 0.85)
#
# Value sanity:
#   0.7  safe default for a mid-size model on a dedicated GPU
#   0.85 only when weights are small and free memory is ample
#   0.45 when co-locating with another GPU workload

# =============================================================================
# SECTION 9 — WHAT TO LEARN NEXT
# =============================================================================
# - --chunked-prefill-size: when long prompts OOM during prefill even with a
#   safe fraction, split prefill into token chunks instead of lowering the pool.
# - --max-running-requests: cap the number of in-flight requests directly, a
#   complement to sizing the KV pool with --mem-fraction-static.
# - KV cache reuse / RadixAttention: SGLang reuses KV entries across requests
#   with shared prefixes, so the effective capacity can exceed the static pool.
# - --tp / --dp (tensor/data parallel): when one GPU cannot hold the model at
#   any safe fraction, shard across several GPUs.
# - Quantization (AWQ / GPTQ / FP8): shrink the weights slice of the budget so
#   more memory is free for the KV cache pool at the same fraction.
