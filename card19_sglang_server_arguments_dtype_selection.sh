#!/bin/bash
# =============================================================================
# CARD 19 — SGLang Server Arguments: Dtype Selection
# Category:    Model Loading - Precision
# Skill Level: Beginner
# =============================================================================
#
# ELI5: You can choose the number format (like float16 or bfloat16) for the
# model's computations.
#
# Reference: https://docs.sglang.io/docs/advanced_features/server_arguments
# =============================================================================


# =============================================================================
# SECTION 1 — WHAT IS DTYPE? (ELI5)
# =============================================================================
#
# Imagine a kitchen scale that can weigh ingredients two ways. One mode shows
# weight to the nearest gram — fast, cheap, and good enough for most recipes.
# The other mode weighs to the nearest tenth of a gram — more precise, but
# slower and it tires the cook's arm. The ingredient is the same either way;
# only the precision of the NUMBER you write down changes.
#
# A neural network's weights are numbers — millions of them. The dtype
# ("data type") is the scale mode you choose for storing and multiplying those
# numbers. float32 is the tenth-of-a-gram scale: very precise, but each number
# takes 32 bits and the GPU does fewer per second. float16 and bfloat16 are
# the gram scale: each number takes 16 bits, so you fit a bigger model in the
# same memory and the GPU multiplies them roughly twice as fast, at a tiny
# cost in precision. `auto` lets SGLang pick the mode the model was trained
# for, so you do not have to remember.
#
# So in code, that means: --dtype picks the number format for the model's
# weights and math — `auto` is the safe default, `bfloat16` for stability,
# `float16` for memory savings, and `float32` only when you cannot afford any
# rounding at all.


# =============================================================================
# SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
# =============================================================================
#
# Without choosing dtype deliberately, you hit one of two walls: either the
# model runs in float32 by accident, eating 2x the memory and halving
# throughput, OR it runs in float16 on a model that overflows in float16 and
# produces NaN garbage. Both look like "the server is broken" until you read
# the dtype line in the startup log.
#
# --- BEFORE: float32 by accident, slow and memory-hungry -------------------

# No dtype flag; on some builds the default for safety is float32:
# python -m sglang.launch_server \
#   --model-path meta-llama/Meta-Llama-3.1-8B-Instruct
# Startup log:
#   [info] model weights loaded in dtype: float32
#   [info] kv cache: 32768 tokens (OOM risk on a 16GB GPU)
# Generation is slow (~12 tok/s), and an 8B model barely fits.

# --- AFTER: pick bfloat16 explicitly for stability and speed ---------------

python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
  --dtype bfloat16
# Startup log:
#   [info] model weights loaded in dtype: bfloat16
#   [info] kv cache: 65536 tokens
# Throughput roughly doubles (~24 tok/s) and the kv cache doubles because
# each weight now takes 16 bits instead of 32.
#
# What improved: same model, same GPU, but the right dtype cut memory in half,
# doubled the kv cache, and roughly doubled tokens/sec — purely by choosing
# the number format the model was trained for.


# =============================================================================
# SECTION 3 — CORE MENTAL MODEL
# =============================================================================
#
# - dtype controls TWO things at once: the on-disk/in-memory size of each
#   weight, AND the format used in the GPU matmuls. Smaller dtype = less
#   memory and more math/second, at the cost of precision.
# - Valid values: auto | half | float16 | bfloat16 | float | float32.
#   ("half" and "float16" are aliases; "float" and "float32" are aliases.)
# - `auto` reads the model's config.json torch_dtype and uses THAT — usually
#   the right answer because it matches how the weights were trained.
# - bfloat16 vs float16: both are 16 bits, but bfloat16 keeps more EXPONENT
#   bits (wider numeric range, less overflow) and fewer MANTISSA bits (slightly
#   less precision). bfloat16 is the safer pick for training-era stability;
#   float16 occasionally overflows to NaN on some attention paths.
# - dtype is set ONCE at load time. You cannot change it per-request.
#
# Internal flow:
#
#   config.json (torch_dtype)        --model-path
#        |                                |
#        v                                v
#   [ --dtype auto ]  <-- or explicit half/float16/bfloat16/float/float32
#        |
#        v
#   [ weights cast to chosen dtype on load ]
#        |
#        +--> GPU memory footprint (16-bit = half of 32-bit)
#        +--> matmul kernel selection (fp16 / bf16 / fp32 kernels)
#        +--> kv cache dtype (usually follows weights)
#        v
#   generation
#
# Common misconceptions:
#  1) "float16 and bfloat16 are the same."  WRONG. Same SIZE (16 bits), very
#     different RANGE. bfloat16 rarely overflows; float16 can produce NaN.
#  2) "Lower dtype always means lower quality."  WRONG in practice: 16-bit is
#     the trained precision for modern LLMs, so 16-bit often matches the
#     training math BETTER than naively upcasting to float32.
#  3) "You can switch dtype per request."  WRONG. It is a load-time decision;
#     changing it requires restarting the server.


# =============================================================================
# SECTION 4 — APPLICATION SCENARIOS (AT LEAST 3)
# =============================================================================

# ---------------------------------------------------------------------------
# Scenario 4A — Fit an 8B model on a single 16GB GPU (data-processing)
# ---------------------------------------------------------------------------
# Problem: Acme Corp's data team wants to run Llama-3.1-8B-Instruct for batch
# document classification on a single 16GB GPU. In float32 the weights alone
# are ~32GB — they cannot even load. They need a dtype that fits and stays
# stable for long batch runs.
#
# Fit: bfloat16 cuts weights to ~16GB and keeps the wide exponent range that
# prevents NaN drift across thousands of documents. `auto` would also work
# here (the model's config.json is bfloat16), but specifying it makes the
# memory budget explicit and survives a future config change.

python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
  --dtype bfloat16 \
  --port 30000 \
  > /home/z/my-project/download/sglang.log 2>&1 &
SERVER_PID=$!
sleep 60

# Batch-classify 200 Acme support tickets (one curl per doc, abbreviated):
# for DOC in /home/z/my-project/upload/tickets/*.txt; do
#   BODY=$(jq -Rs '{model:"meta-llama/Meta-Llama-3.1-8B-Instruct",
#                   messages:[{role:"user",
#                   content:"Classify as refund|shipping|bug|other: " + .}]} ' < "$DOC")
#   curl -s http://localhost:30000/v1/chat/completions \
#     -H "Content-Type: application/json" -d "$BODY" \
#     | jq -r '.choices[0].message.content' >> /home/z/my-project/download/classes.txt
# done
#
# Expected output (startup log line, then per-doc one-line class):
#   [info] model weights loaded in dtype: bfloat16
#   [info] kv cache: 65536 tokens
#   refund
#   shipping
#   bug
#   ...
# 200 docs classified; GPU memory stays under 16GB; no NaN drift.
kill $SERVER_PID


# ---------------------------------------------------------------------------
# Scenario 4B — Low-latency chat API on a memory-tight instance (web/API)
# ---------------------------------------------------------------------------
# Problem: MedLogix serves a clinical chat endpoint on a cost-optimized GPU
# instance. Throughput matters more than the last decimal of precision, and
# they have observed occasional NaN outputs with float16 on this model family
# in the past. They want the fastest STABLE option.
#
# Fit: bfloat16 gives float16-class speed AND the wider exponent range that
# avoids the NaN problem they hit before — the explicit choice documents WHY
# they did not pick float16.

python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
  --dtype bfloat16 \
  --port 30000 \
  > /home/z/my-project/download/sglang.log 2>&1 &
SERVER_PID=$!
sleep 60

# A clinician asks for a one-line summary:
# curl -s http://localhost:30000/v1/chat/completions \
#   -H "Content-Type: application/json" \
#   -d '{"model":"meta-llama/Meta-Llama-3.1-8B-Instruct",
#        "messages":[{"role":"user",
#        "content":"One-line summary: 54yo male, cough x3w, smoker, afebrile."}]}' \
#   | jq -r '.choices[0].message.content'
#
# Expected output:
#   Persistent cough in a smoking 54yo male with no fever warrants chest imaging.
# Fast (sub-second first token), stable across thousands of similar turns.
kill $SERVER_PID


# ---------------------------------------------------------------------------
# Scenario 4C — CLI smoke test that the chosen dtype actually loaded (CLI)
# ---------------------------------------------------------------------------
# Problem: Northwind Logistics' deploy script sets --dtype bfloat16, but an
# operator once saw the server fall back to float32 after a config change and
# quietly halve throughput. CI should fail if the loaded dtype is not what was
# requested.
#
# Fit: Launch with the explicit dtype, grep the startup log for the loaded
# dtype line, and assert it matches the request. Cheap, no extra tooling.

python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
  --dtype bfloat16 \
  --port 30000 \
  > /home/z/my-project/download/sglang.log 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT
sleep 60

# Assert the log reports the dtype we asked for:
if grep -qi "dtype: bfloat16\|dtype=bfloat16\|bfloat16" /home/z/my-project/download/sglang.log; then
  echo "OK: bfloat16 loaded"
else
  echo "ERROR: bfloat16 not in startup log — dtype fell back" >&2; exit 7
fi
# Expected output:
#   OK: bfloat16 loaded
# CI catches a silent fallback to float32 before users do.


# =============================================================================
# SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
# =============================================================================
# We build a deploy-and-verify script for dtype selection in 4 steps.

# ---------------------------------------------------------------------------
# Step 1 — Minimal: launch with --dtype and read the loaded dtype from the log
# ---------------------------------------------------------------------------
# What changed: baseline. Confirm the server reports the dtype we asked for.
# Predict before running: will the log say "bfloat16" or "torch.bfloat16"?

python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
  --dtype bfloat16 \
  --port 30000 \
  > /home/z/my-project/download/sglang.log 2>&1 &
SERVER_PID=$!
sleep 60
grep -i "dtype" /home/z/my-project/download/sglang.log | head -5
kill $SERVER_PID
# Expected: one or more lines mentioning bfloat16.


# ---------------------------------------------------------------------------
# Step 2 — Edge case A: try float16 and confirm it loads (and watch for NaN)
# ---------------------------------------------------------------------------
# What changed & why: switch to float16 to see the OTHER 16-bit option load.
# We also send a few prompts to check for NaN (a known float16 failure mode
# on some attention paths).
# Predict: will float16 load cleanly, or will the first long prompt produce NaN?

python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
  --dtype float16 \
  --port 30000 \
  > /home/z/my-project/download/sglang.log 2>&1 &
SERVER_PID=$!
sleep 60

RESP=$(curl -s http://localhost:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"meta-llama/Meta-Llama-3.1-8B-Instruct",
       "messages":[{"role":"user",
       "content":"Summarize the Acme refund policy in two sentences."}]}')
GEN=$(echo "$RESP" | jq -r '.choices[0].message.content // ""')
echo "gen=[$GEN]"
case "$GEN" in *"NaN"*|*"nan"*|*"inf"*) echo "WARN: non-finite output";; esac
# Expected: a normal summary, no NaN. (If NaN appears, switch back to bfloat16.)
kill $SERVER_PID


# ---------------------------------------------------------------------------
# Step 3 — Feature B: compare memory footprint bfloat16 vs float32
# ---------------------------------------------------------------------------
# What changed & why: quantify WHY dtype matters. We read the kv-cache size
# line from each launch log to show the doubling that 16-bit gives over 32-bit.
# Predict: will the float32 kv cache be roughly HALF the bfloat16 one?

for DT in bfloat16 float32; do
  python -m sglang.launch_server \
    --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
    --dtype "$DT" \
    --port 30000 \
    > /home/z/my-project/download/sglang_$DT.log 2>&1 &
  PID=$!
  sleep 60
  kill $PID 2>/dev/null
  echo "=== $DT ==="
  grep -i "kv cache\|dtype" /home/z/my-project/download/sglang_$DT.log | head -3
done
# Expected: bfloat16 reports ~2x the kv-cache tokens of float32 at the same
# memory budget, confirming the memory win.


# ---------------------------------------------------------------------------
# Step 4 — Harden: validate dtype name, assert it loaded, fail on NaN
# ---------------------------------------------------------------------------
# What changed & why: production CI shape. We (a) reject an unknown dtype
# string early, (b) assert the startup log reports the requested dtype,
# (c) send a probe prompt and fail if the output is non-finite (NaN/inf).
# Predict: which guard fires first if you pass --dtype bf16 (a typo)?

set -uo pipefail
DT="${DTYPE:-bfloat16}"
LOG=/home/z/my-project/download/sglang.log

# Guard A: only allow documented dtype values.
case "$DT" in
  auto|half|float16|bfloat16|float|float32) : ;;
  *) echo "ERROR: unknown dtype '$DT' (use auto|half|float16|bfloat16|float|float32)" >&2; exit 2 ;;
esac

python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
  --dtype "$DT" \
  --port 30000 \
  > "$LOG" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT
sleep 60

# Guard B: the loaded dtype must match the request.
if ! grep -qi "$DT" "$LOG"; then
  echo "ERROR: requested dtype '$DT' not found in startup log" >&2; exit 3
fi

# Guard C: a probe prompt must produce finite output.
GEN=$(curl -s http://localhost:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"meta-llama/Meta-Llama-3.1-8B-Instruct",
       "messages":[{"role":"user","content":"Acme refund window in 4 words."}]}' \
  | jq -r '.choices[0].message.content // ""')
case "$GEN" in
  *"NaN"*|*"nan"*|*"inf"*|"")
    echo "ERROR: non-finite or empty output for dtype '$DT': [$GEN]" >&2; exit 4 ;;
esac
echo "OK: dtype=$DT loaded, probe output finite: [$GEN]"
# Expected: OK line; on float16-with-NaN it exits 4 and names the dtype.


# =============================================================================
# SECTION 6 — EXERCISES (EXACTLY 3) + SOLUTIONS
# =============================================================================

# ---------------------------------------------------------------------------
# EASY — "Launch with --dtype bfloat16 and confirm it loaded"
# ---------------------------------------------------------------------------
# Problem: Launch Llama-3.1-8B-Instruct with --dtype bfloat16 and confirm the
# startup log mentions bfloat16. Print the matching log line.
# Acceptance: at least one log line contains "bfloat16".

# Starter code:
# python -m sglang.launch_server \
#   --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
#   --port 30000 > /home/z/my-project/download/sglang.log 2>&1 &
# sleep 60
# TODO: add --dtype bfloat16 above
# TODO: grep the log for bfloat16 and print the first matching line

# <details><summary>Hint</summary>
# Capture stdout+stderr with > file 2>&1 so the dtype line lands in the file.
# grep -i makes the search case-insensitive in case the log says "torch.bfloat16".
# </details>

# <details><summary>Show solution</summary>
# python -m sglang.launch_server \
#   --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
#   --dtype bfloat16 \
#   --port 30000 > /home/z/my-project/download/sglang.log 2>&1 &
# sleep 60
# grep -i "dtype\|bfloat16" /home/z/my-project/download/sglang.log | head -3
#
# Explanation (line by line):
#  --dtype bfloat16        -> the 16-bit wide-exponent format
#  > file 2>&1             -> merge stderr into the log file (dtype lines live there)
#  sleep 60                -> wait for weights to load before grepping
#  grep -i                 -> case-insensitive; matches "torch.bfloat16" too
#
# Expected output:
#   [info] model weights loaded in dtype: bfloat16
#   [info] kv cache dtype: bfloat16
#
# Why this works: SGLang prints the resolved dtype at load time; grepping the
# captured log is the cheapest way to confirm the flag took effect.
# </details>


# ---------------------------------------------------------------------------
# MEDIUM — "Compare kv-cache size between bfloat16 and float32"
# ---------------------------------------------------------------------------
# Problem: Launch the SAME model twice — once with --dtype bfloat16, once with
# --dtype float32 — and print the kv-cache token count reported in each startup
# log. Confirm bfloat16 reports roughly 2x the tokens of float32.
# Acceptance: a printed pair where bfloat16_tokens >= 1.5 * float32_tokens.

# Starter code:
# for DT in bfloat16 float32; do
#   python -m sglang.launch_server --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
#     --dtype "$DT" --port 30000 > /home/z/my-project/download/sglang_$DT.log 2>&1 &
#   PID=$!; sleep 60; kill $PID 2>/dev/null
#   TODO: grep the kv-cache token count out of the log for this DT
# done
# TODO: assert bfloat16 >= 1.5 * float32

# <details><summary>Hint</summary>
# The kv-cache line usually looks like "kv cache: NNNN tokens".
# Extract with: grep -oP 'kv cache:\s*\K\d+' file.log
# Compare the two integers in Bash with [ "$A" -ge $((B * 3 / 2)) ].
# </details>

# <details><summary>Show solution</summary>
# for DT in bfloat16 float32; do
#   pkill -f sglang.launch_server 2>/dev/null; sleep 5
#   python -m sglang.launch_server --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
#     --dtype "$DT" --port 30000 > /home/z/my-project/download/sglang_$DT.log 2>&1 &
#   sleep 60
#   pkill -f sglang.launch_server 2>/dev/null
# done
# BF16=$(grep -oP 'kv cache:\s*\K\d+' /home/z/my-project/download/sglang_bfloat16.log | head -1)
# FP32=$(grep -oP 'kv cache:\s*\K\d+' /home/z/my-project/download/sglang_float32.log | head -1)
# echo "bfloat16_kv_tokens=$BF16  float32_kv_tokens=$FP32"
# [ "$BF16" -ge $((FP32 * 3 / 2)) ] && echo PASS || echo FAIL
#
# Explanation:
#  two launches, same model+GPU, only dtype differs  -> isolates the variable
#  pkill between runs                  -> free the port and GPU memory
#  grep -oP 'kv cache:\s*\K\d+'        -> pull just the integer token count
#  BF16 >= 1.5 * FP32                   -> 16-bit should roughly double the cache
#
# Expected output:
#   bfloat16_kv_tokens=65536  float32_kv_tokens=32768
#   PASS
#
# Why this works: kv-cache memory is allocated per token in the weights' dtype;
# halving the bits per weight halves the per-token cost, so the same memory
# budget holds roughly twice as many tokens.
# </details>


# ---------------------------------------------------------------------------
# CHALLENGING — "Detect NaN output from an unstable dtype and auto-fallback"
# ---------------------------------------------------------------------------
# Problem: Write a Bash script that launches with a given --dtype, sends a
# probe prompt, and if the output contains "NaN"/"nan"/"inf" OR is empty,
# restarts the server with --dtype bfloat16 as a safe fallback. Print which
# dtype ended up serving the probe. Exit 0 if the fallback served a finite
# answer, exit 5 if even the fallback produced non-finite output.
# Acceptance: on a healthy dtype, no restart happens; on a NaN-producing dtype,
# exactly one restart to bfloat16 occurs and the final output is finite.

# Starter code:
# DTYPE="${1:-float16}"
# TODO: launch with $DTYPE, send probe, check for NaN/empty
# TODO: if bad, kill, relaunch with bfloat16, re-probe
# TODO: print final dtype + output; exit 0 on finite, 5 on still-bad

# <details><summary>Hint</summary>
# Factor "send probe and print GEN" into a function so you can call it twice.
# Restart cleanly: kill the PID, sleep to free the port, then relaunch.
# </details>

# <details><summary>Show solution</summary>
# set -uo pipefail
# DTYPE="${1:-float16}"
# MODEL="meta-llama/Meta-Llama-3.1-8B-Instruct"
# LOG=/home/z/my-project/download/sglang.log
#
# probe() {  # echoes the generated text from a probe prompt
#   curl -s http://localhost:30000/v1/chat/completions \
#     -H "Content-Type: application/json" \
#     -d '{"model":"'"$MODEL"'",
#          "messages":[{"role":"user","content":"Acme refund window in 4 words."}]}' \
#     | jq -r '.choices[0].message.content // ""'
# }
#
# launch() {  # $1 = dtype
#   pkill -f sglang.launch_server 2>/dev/null; sleep 5
#   python -m sglang.launch_server --model-path "$MODEL" --dtype "$1" \
#     --port 30000 > "$LOG" 2>&1 &
#   SERVER_PID=$!
#   sleep 60
# }
#
# is_bad() {  # $1 = generated text; returns 0 (true) if non-finite or empty
#   case "$1" in *"NaN"*|*"nan"*|*"inf"*|"") return 0;; *) return 1;; esac
# }
#
# launch "$DTYPE"
# GEN=$(probe)
# FINAL_DT="$DTYPE"
# if is_bad "$GEN"; then
#   echo "WARN: dtype=$DTYPE produced bad output [$GEN]; falling back to bfloat16"
#   launch bfloat16
#   GEN=$(probe)
#   FINAL_DT="bfloat16"
# fi
# pkill -f sglang.launch_server 2>/dev/null
#
# if is_bad "$GEN"; then
#   echo "ERROR: even bfloat16 produced bad output [$GEN]" >&2; exit 5
# fi
# echo "OK: final dtype=$FINAL_DT output=[$GEN]"
# exit 0
#
# Explanation:
#  probe() / launch() / is_bad()  -> tiny helpers so the main flow reads top-down
#  is_bad matches NaN/nan/inf/""  -> covers every non-finite shape we have seen
#  one fallback to bfloat16       -> safe default with the widest exponent range
#  exit 5 if fallback ALSO bad    -> distinct code for "model itself is broken"
#
# Expected output (float16 that NaNs):
#   WARN: dtype=float16 produced bad output [NaN...]; falling back to bfloat16
#   OK: final dtype=bfloat16 output=[Refund within thirty days.]
#   (exit 0)
#
# Expected output (healthy bfloat16, no fallback):
#   OK: final dtype=bfloat16 output=[Refund within thirty days.]
#   (exit 0, no restart)
#
# Why this works: it treats dtype as a runtime health check, not a static
# config — a NaN-producing dtype is recovered automatically to the most
# stable 16-bit option, and a model that NaNs even in bfloat16 is flagged
# loudly so an operator investigates rather than shipping garbage.
# </details>


# =============================================================================
# SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
# =============================================================================
#
# Pitfall 1 — Typo'd dtype silently rejected
#   Symptom: server starts but in float32, ignoring your --dtype.
#   Cause:   "bf16", "fp16", "half-precision" are NOT valid values.
#   Fix:     use the exact tokens: auto | half | float16 | bfloat16 | float | float32
#
# Pitfall 2 — float16 produces NaN on long prompts
#   Symptom: short prompts work, long ones return "NaN" or empty.
#   Cause:   float16's narrow exponent overflows on some attention paths.
#   Fix:     switch to bfloat16 (same memory, wider range):
#            --dtype bfloat16
#
# Pitfall 3 — Assuming lower dtype always lowers quality
#   Symptom: operator forces float32 "for accuracy" and gets OOM.
#   Cause:   modern LLMs are TRAINED in 16-bit; float32 upcast adds memory
#            without adding real signal.
#   Fix:     use --dtype auto (reads config.json torch_dtype) or bfloat16.
#
# Pitfall 4 — Changing dtype without restarting
#   Symptom: "I set --dtype but nothing changed."
#   Cause:   dtype is resolved at LOAD time; a running server ignores it.
#   Fix:     stop and relaunch:
#            pkill -f sglang.launch_server; sleep 5
#            python -m sglang.launch_server ... --dtype bfloat16
#
# Pitfall 5 — Mixing up "half" and "bfloat16"
#   Symptom: chose "half" expecting bfloat16's stability, got float16's NaNs.
#   Cause:   "half" and "float16" are aliases; they are NOT bfloat16.
#   Fix:     be explicit: --dtype bfloat16 when you want the wide-exponent one.
#
# Debugging checklist (run in order):
#   [ ] 1. Is the dtype value one of auto|half|float16|bfloat16|float|float32?
#   [ ] 2. Does the startup log report the dtype you requested?
#   [ ] 3. Does a probe prompt return finite, non-empty text?
#   [ ] 4. Did you restart the server after changing the flag?
#   [ ] 5. Is the kv-cache token count consistent with your dtype (16-bit ~2x 32-bit)?


# =============================================================================
# SECTION 8 — CHEAT SHEET
# =============================================================================
#
# Flag:        --dtype <value>
# Values:      auto | half | float16 | bfloat16 | float | float32
# Aliases:     half == float16 ; float == float32
#
# Pick by goal:
#   safe default           -> auto          (reads model config.json torch_dtype)
#   stability, no NaN      -> bfloat16      (16-bit, wide exponent range)
#   max memory savings     -> float16       (16-bit, narrow range; watch for NaN)
#   max precision, big GPU -> float32       (rarely needed; 2x memory, ~1/2 speed)
#
# Memory rule of thumb (8B model, weights only):
#   float32  ~ 32 GB
#   float16  ~ 16 GB
#   bfloat16 ~ 16 GB
#
# bfloat16 vs float16:
#   both 16 bits; bfloat16 = wider range (more exponent), float16 = more precision
#   prefer bfloat16 unless you have a specific reason for float16
#
# Confirm it loaded:
#   python -m sglang.launch_server ... --dtype bfloat16 > sglang.log 2>&1 &
#   grep -i "dtype" sglang.log
#
# NaN check on a probe:
#   GEN=$(curl -s .../v1/chat/completions -d '{...}' | jq -r '.choices[0].message.content')
#   case "$GEN" in *"NaN"*|*"nan"*|*"inf"*|"") echo "bad dtype";; esac
#
# Load-time only: changing --dtype requires restarting the server.


# =============================================================================
# SECTION 9 — WHAT TO LEARN NEXT
# =============================================================================
#
# 1. KV cache dtype and --kv-cache-dtype: the cache can use a SEPARATE dtype
#    from the weights (e.g., fp8 cache with bfloat16 weights) for even more
#    memory savings — the natural next knob after weight dtype.
# 2. Quantization (--quantization fp8 / awq / gptq): dtype is bit-width;
#    quantization is structured compression. They compose for bigger memory
#    wins than dtype alone.
# 3. --mem-fraction-static: once dtype shrinks the weights, this flag controls
#    how much of the freed GPU memory becomes KV cache vs. reserved headroom.
# 4. torch_dtype in HuggingFace config.json: understanding the model's trained
#    precision tells you when `auto` is the right call and when to override.
# 5. FlashAttention / kernel selection: the dtype you pick determines which
#    fused kernels SGLang can use, which is the real source of the speedup
#    beyond just memory savings.
