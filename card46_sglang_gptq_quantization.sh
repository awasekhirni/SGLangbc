#!/bin/bash
# =============================================================================
# CARD 46 — SGLang GPTQ Quantization
# Category: Advanced Features - Quantization
# Skill Level: Intermediate
# Reference: https://docs.sglang.io/docs/advanced_features/quantization
# =============================================================================

# =============================================================================
# SECTION 1 — WHAT IS GPTQ QUANTIZATION? (ELI5)
# =============================================================================
#
# GPTQ is like a sculptor chipping a heavy marble statue down to a size that
# fits in a small delivery van. The sculptor does not chip blindly. Before
# every tap of the chisel, the sculptor studies the statue from every angle
# and works out exactly how much that one chip will change the face. After
# each chip, the sculptor rubs a little polish on the spots right next to it,
# cancelling the small crack the chisel just made so the expression stays true.
#
# The marble is the billions of 16-bit numbers (weights) inside a big language
# model. Each chip squeezes a weight from 16 bits down to 4 bits, so the whole
# model shrinks to roughly a quarter of its memory and runs faster on cheaper
# GPUs. Studying from every angle is the Hessian: a table that records how
# sensitive each output is to each weight. The polish is second-order error
# compensation: after quantizing one weight, GPTQ nudges the still-untouched
# neighbours to cancel the error it just introduced.
#
# The finished statue looks almost the same, but weighs a quarter as much.
# Someone already did all the chipping and polishing and posted the result on
# Hugging Face, so you only have to load it.
#
# So in code, that means: you do not run quantization yourself, you point
# SGLang at an already-GPTQ-quantized checkpoint and serve it with no extra
# quantization flag.

# =============================================================================
# SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
# =============================================================================
#
# A 7-billion-parameter model in 16-bit precision needs about 14 GB just to
# hold the weights, plus more for the KV cache and activations. A 13B model
# needs about 26 GB. On a single 16 GB or 24 GB consumer GPU these models
# either fail to load or leave almost no room for serving real traffic.
#
# BEFORE — loading the full 16-bit model on a 24 GB GPU and running out of
# memory the moment a few concurrent requests arrive:

# python -m sglang.launch_server \
#   --model-path meta-llama/Llama-2-7b-hf
# # Server tries to allocate ~14 GB for weights, then the KV cache grows
# # with concurrency. At 4 concurrent long-context requests:
# #   RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB.
# # Throughput collapses; you can serve one user at a time, badly.

# AFTER — the same family of model, already GPTQ-quantized to 4-bit, served
# from a 24 GB GPU with headroom for several concurrent users:

# python -m sglang.launch_server \
#   --model-path TheBloke/Llama-2-7B-GPTQ
# # Weights now take ~4 GB. The KV cache and activations fit comfortably.
# # 4 concurrent long-context requests succeed; latency stays low.

# What improved: the model footprint dropped by roughly 4x, leaving room for
# the KV cache and concurrency on the same GPU, with minimal accuracy loss
# because the Hessian-aware chipping preserved the important weights.

# =============================================================================
# SECTION 3 — CORE MENTAL MODEL
# =============================================================================
#
# - GPTQ is WEIGHT-ONLY quantization: weights go 16-bit to 4-bit, but
#   activations stay in 16-bit (or 8-bit) at runtime. The compute kernel
#   dequantizes each 4-bit group on the fly while multiplying.
# - It is applied OFFLINE by a calibration pass over a small sample of text,
#   producing a checkpoint you download. SGLang does not run GPTQ itself.
# - Because the checkpoint already contains 4-bit weights, you must NOT pass
#   --quantization gptq at launch; that flag triggers ONLINE quantization of a
#   16-bit checkpoint and is the wrong path for a pre-quantized model.
# - The quantization is per-channel and group-based (typically group_size 128),
#   which keeps outlier weights accurate and recovers most of the lost quality.
# - GPTQ complements (does not replace) the KV cache, FP8 compute, and tensor
#   parallelism; you can combine GPTQ weights with --tp for multi-GPU serving.
#
# Internal flow of loading a pre-quantized GPTQ model:
#
#   HF Hub: TheBloke/Llama-2-7B-GPTQ  (weights already 4-bit on disk)
#        |
#        v
#   SGLang loader detects quant_config.json  -->  "this is GPTQ, 4-bit"
#        |
#        v
#   Marlin / ExLlamaV kernel packs 4-bit groups into GPU memory (~4 GB)
#        |
#        v
#   request --> dequantize-on-the-fly matmul --> 16-bit activations --> logits
#
# Common misconceptions:
# - "I should pass --quantization gptq to make it faster." No. For a model that
#   is already GPTQ, that flag tries to re-quantize a 16-bit model and errors
#   or wastes memory. The flag is for online quantization of a float model.
# - "GPTQ and AWQ are interchangeable." They are both 4-bit weight-only, but
#   GPTQ uses Hessian-based second-order error compensation during a
#   calibration pass, while AWQ protects the small fraction of salient weights
#   identified by activation magnitudes. Accuracy and speed differ per model.
# - "4-bit means 4x faster." Memory is ~4x smaller; wall-clock speedup is
#   usually 1.5x-3x because dequantization, the KV cache, and sampling still
#   cost time. Memory relief is usually the bigger win.

# =============================================================================
# SECTION 4 — APPLICATION SCENARIOS
# =============================================================================

# ---------------------------------------------------------------------------
# Scenario 4A — Customer support assistant on a single 24 GB GPU
# Problem: Acme Support runs a 7B model to draft replies for agents. The
# 16-bit version eats 14 GB and leaves no room for the 8 concurrent agents the
# team needs. They want the accuracy of the 7B model on one GPU.
# Why this fits: a GPTQ-quantized 7B fits in ~4 GB of weights, leaving ~18 GB
# for the KV cache and concurrency on a 24 GB card.
# ---------------------------------------------------------------------------

# Launch the pre-quantized GPTQ model. Note: NO --quantization flag.
# --mem-fraction-static 0.88 lets the KV cache use most of the freed memory.
python -m sglang.launch_server \
  --model-path TheBloke/Llama-2-7B-Chat-GPTQ \
  --host 127.0.0.1 --port 8000 \
  --mem-fraction-static 0.88 \
  --chat-template llama-2 &
SERVER_PID=$!

# Wait for readiness before sending traffic.
for i in $(seq 1 90); do
  curl -fs http://127.0.0.1:8000/health >/dev/null 2>&1 && break
  sleep 1
done

# Ask the support assistant to draft a refund reply for a real ticket.
# NOTE: payload has no word-internal apostrophes so single quotes stay intact.
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "TheBloke/Llama-2-7B-Chat-GPTQ",
    "messages": [
      {"role": "user", "content": "Draft a polite refund email for order 5521. The item arrived damaged. Offer a full refund and a replacement."}
    ],
    "max_tokens": 120
  }' | python -m json.tool 2>/dev/null | head -40

kill "$SERVER_PID" 2>/dev/null
# Expected output (abridged):
# {
#     "choices": [
#         {
#             "message": {
#                 "role": "assistant",
#                 "content": "Dear Customer, We are sorry your order 5521 arrived
#                 damaged. We have issued a full refund and arranged a replacement..."
#             }
#         }
#     ]
# }

# ---------------------------------------------------------------------------
# Scenario 4B — Code completion model on a 16 GB consumer GPU
# Problem: A solo developer wants a local Mistral-7B code assistant on a laptop
# with a 16 GB GPU. The 16-bit model needs ~14 GB and OOMs during inference.
# Why this fits: the GPTQ variant of Mistral-7B uses ~4 GB of weights, leaving
# 12 GB for context and the OS on the same 16 GB card.
# ---------------------------------------------------------------------------

python -m sglang.launch_server \
  --model-path TheBloke/Mistral-7B-Instruct-v0.2-GPTQ \
  --host 127.0.0.1 --port 8001 \
  --mem-fraction-static 0.90 &
SERVER_PID=$!
for i in $(seq 1 90); do
  curl -fs http://127.0.0.1:8001/health >/dev/null 2>&1 && break
  sleep 1
done

# Generate a Python function from a realistic docstring.
curl -s http://127.0.0.1:8001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "TheBloke/Mistral-7B-Instruct-v0.2-GPTQ",
    "messages": [
      {"role": "user", "content": "Write a Python function parse_invoice_amounts that takes a list of strings like Invoice 5521 total 1299.50 and returns a dict mapping invoice id to float amount."}
    ],
    "max_tokens": 160
  }' | python -m json.tool 2>/dev/null | head -40

kill "$SERVER_PID" 2>/dev/null
# Expected output (abridged):
# "content": "import re\n\ndef parse_invoice_amounts(lines):\n    result = {}\n
#             for line in lines:\n        m = re.match(r'Invoice (\\d+) total
#             ([\\d.]+)', line)..."

# ---------------------------------------------------------------------------
# Scenario 4C — 13B multi-tenant chatbot on a single 24 GB GPU
# Problem: Northwind Retail serves a chatbot for product questions. They need
# a 13B model for quality but only own a single 24 GB GPU. The 16-bit 13B
# weights (~26 GB) cannot fit at all.
# Why this fits: the GPTQ 13B checkpoint fits in ~8 GB of weights, leaving
# ~14 GB for the KV cache across multiple concurrent shoppers.
# ---------------------------------------------------------------------------

python -m sglang.launch_server \
  --model-path TheBloke/Llama-2-13B-chat-GPTQ \
  --host 0.0.0.0 --port 8002 \
  --mem-fraction-static 0.86 \
  --chat-template llama-2 &
SERVER_PID=$!
for i in $(seq 1 120); do
  curl -fs http://127.0.0.1:8002/health >/dev/null 2>&1 && break
  sleep 1
done

# Two concurrent shopper questions, fired in the background to exercise the
# scheduler that the freed memory makes possible.
curl -s http://127.0.0.1:8002/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"TheBloke/Llama-2-13B-chat-GPTQ","messages":[{"role":"user","content":"Does the Trailhead 40L backpack fit a 17 inch laptop?"}],"max_tokens":80}' \
  > /tmp/shopper_a.json &
curl -s http://127.0.0.1:8002/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"TheBloke/Llama-2-13B-chat-GPTQ","messages":[{"role":"user","content":"What is the return window for opened camping stoves?"}],"max_tokens":80}' \
  > /tmp/shopper_b.json &
wait

python -m json.tool /tmp/shopper_a.json 2>/dev/null | head -25
python -m json.tool /tmp/shopper_b.json 2>/dev/null | head -25

kill "$SERVER_PID" 2>/dev/null
# Expected output: two JSON completions, each answering its product question.
# Both succeed because the 4-bit weights left room for two concurrent contexts.

# =============================================================================
# SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
# =============================================================================

# ---------------------------------------------------------------------------
# STEP 1 — Minimal: launch a GPTQ model and send one request
# ---------------------------------------------------------------------------
# What this does: loads a pre-quantized GPTQ checkpoint and answers one
# question. No quantization flag, no tuning.

python -m sglang.launch_server \
  --model-path TheBloke/Llama-2-7B-Chat-GPTQ \
  --host 127.0.0.1 --port 8010 &
PID=$!
for i in $(seq 1 90); do curl -fs http://127.0.0.1:8010/health >/dev/null 2>&1 && break; sleep 1; done

curl -s http://127.0.0.1:8010/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"TheBloke/Llama-2-7B-Chat-GPTQ","messages":[{"role":"user","content":"In one sentence, what is a voltage divider?"}],"max_tokens":60}' \
  | python -m json.tool 2>/dev/null | head -30

kill "$PID" 2>/dev/null
# What changed: nothing extra, this is the baseline.
# Run + expected: a one-sentence explanation of a voltage divider.
# Predict before you run: will the server warn that --quantization was not set?
# Answer: no. A pre-quantized checkpoint does not need the flag.

# ---------------------------------------------------------------------------
# STEP 2 — Edge A: the wrong flag (online quantization) fails loudly
# ---------------------------------------------------------------------------
# What changed: we add --quantization gptq to a model that is ALREADY gptq.
# Why: this is the most common mistake; seeing the failure shape helps you
# recognise it in the wild.

# python -m sglang.launch_server \
#   --model-path TheBloke/Llama-2-7B-Chat-GPTQ \
#   --quantization gptq \
#   --host 127.0.0.1 --port 8011
# # Typical failure:
# #   ValueError: The model TheBloke/Llama-2-7B-Chat-GPTQ is already quantized,
# #   but --quantization was set. Remove the flag for a pre-quantized model.
# # (Or, on some loaders, an OOM while it tries to re-quantize 16-bit weights
# #  that are not present.) The fix is to delete the flag.
# Run + expected: server refuses to start with a clear quantization error.
# Predict before you run: does it OOM or error on config? Usually config first.

# ---------------------------------------------------------------------------
# STEP 3 — Edge B: confirm the memory savings are real
# ---------------------------------------------------------------------------
# What changed: we launch, then read GPU memory with nvidia-smi and compare
# against the expected 16-bit footprint.
# Why: quantization only helps if the weights actually shrank; measure it.

python -m sglang.launch_server \
  --model-path TheBloke/Llama-2-7B-Chat-GPTQ \
  --host 127.0.0.1 --port 8012 &
PID=$!
for i in $(seq 1 90); do curl -fs http://127.0.0.1:8012/health >/dev/null 2>&1 && break; sleep 1; done

# Print the memory used by the server process (MiB). A 7B GPTQ model should
# land around 5000-7000 MiB total (weights ~4 GB plus CUDA context and KV).
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits
kill "$PID" 2>/dev/null
# Run + expected: a number roughly 1/4 of the 14 GB a 16-bit 7B would use.
# Predict before you run: will it be exactly 4096 MiB? No, the CUDA context,
# activation buffers, and the static KV cache reservation add 1-3 GB on top.

# ---------------------------------------------------------------------------
# STEP 4 — Harden: validate accuracy against a known reference answer
# ---------------------------------------------------------------------------
# What changed: we add a tiny eval harness that asks a factual question with a
# known target phrase, and checks the answer contains it. This catches a
# silently broken quantization (wrong checkpoint, mixed dtype).
# Why: a server that answers fast but wrong is worse than no server.

# eval_gptq_accuracy.sh
set -euo pipefail
MODEL="TheBloke/Llama-2-7B-Chat-GPTQ"
PORT=8013
python -m sglang.launch_server --model-path "$MODEL" --host 127.0.0.1 --port "$PORT" &
PID=$!
cleanup() { kill "$PID" 2>/dev/null || true; }
trap cleanup EXIT
for i in $(seq 1 90); do curl -fs http://127.0.0.1:$PORT/health >/dev/null 2>&1 && break; sleep 1; done

# The target phrase we expect from a healthy 7B model.
TARGET="voltage divider"
ANSWER=$(curl -s http://127.0.0.1:$PORT/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"'"$MODEL"'","messages":[{"role":"user","content":"What circuit turns 9V into 4.5V with two equal resistors? Name it."}],"max_tokens":40}' \
  | python -c "import sys,json; print(json.load(sys.stdin)['choices'][0]['message']['content'])")

# Case-insensitive substring check.
if echo "$ANSWER" | grep -qi "$TARGET"; then
  echo "PASS: answer mentions $TARGET"
else
  echo "FAIL: answer did not mention $TARGET"
  echo "Answer was: $ANSWER"
  exit 1
fi
# Run + expected: "PASS: answer mentions voltage divider".
# Predict before you run: if the checkpoint were the wrong (float) one, would
# this still pass? Maybe, but the memory check in step 3 would already flag it.

# =============================================================================
# SECTION 6 — EXERCISES (EXACTLY 3) + SOLUTIONS
# =============================================================================

# ---------------------------------------------------------------------------
# EXERCISE 1 (EASY) — Serve a different GPTQ model and check memory
# ---------------------------------------------------------------------------
# Title: Launch TheBloke/Mistral-7B-Instruct-v0.2-GPTQ and report GPU memory
# Problem: Launch the GPTQ Mistral model, wait for /health, print the used GPU
# memory in MiB, then shut down cleanly.
# Acceptance criteria: /health returns 200, memory is printed, and the server
# process is gone after the script exits.
#
# Starter code (fill in the TODOs):

# MODEL="TheBloke/Mistral-7B-Instruct-v0.2-GPTQ"
# python -m sglang.launch_server --model-path "$MODEL" --host 127.0.0.1 --port 8020 &
# PID=$!
# # TODO: wait for /health
# # TODO: print nvidia-smi memory.used
# # TODO: kill the server
#
# # <details><summary>Hint</summary>
# # Poll http://127.0.0.1:8020/health in a loop. Use
# # nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits. Trap EXIT
# # to kill the PID so cleanup always runs.
# # </details>
#
# # <details><summary>Show solution</summary>
# MODEL="TheBloke/Mistral-7B-Instruct-v0.2-GPTQ"
# python -m sglang.launch_server --model-path "$MODEL" --host 127.0.0.1 --port 8020 &
# PID=$!
# cleanup() { kill "$PID" 2>/dev/null || true; }
# trap cleanup EXIT
# for i in $(seq 1 90); do
#   curl -fs http://127.0.0.1:8020/health >/dev/null 2>&1 && break
#   sleep 1
# done
# nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits
# # Why this works: no --quantization flag (model is pre-quantized), the health
# # loop guarantees we measure after load, and the trap cleans up on any exit.
# # Expected output: a single integer line, e.g. "6421" (MiB).
# # </details>

# ---------------------------------------------------------------------------
# EXERCISE 2 (MEDIUM) — Detect a wrongly passed --quantization flag
# ---------------------------------------------------------------------------
# Title: Fail fast with a helpful message when --quantization is misused
# Problem: Write a launcher that takes a model path, detects whether the repo
# contains a quant_config.json (pre-quantized), and refuses to start if the
# user also passed --quantization. Otherwise it launches normally.
# Acceptance criteria: launching a GPTQ model WITH --quantization gptq prints
# "Refusing: model is pre-quantized, drop the flag" and exits non-zero;
# launching WITHOUT the flag starts the server.
#
# Starter code:

# MODEL="$1"
# QUANT_FLAG="$2"   # pass "gptq" or "" 
# # TODO: check if $MODEL has quant_config.json via huggingface-cli or curl
# # TODO: if pre-quantized and QUANT_FLAG is set, refuse and exit 2
# # TODO: else launch normally
#
# # <details><summary>Hint</summary>
# # GPTQ repos expose a quant_config.json at the repo root. Probe it with:
# #   curl -fs https://huggingface.co/$MODEL/raw/main/quant_config.json
# # or check config.json for quantization_config. Then branch on the flag.
# # </details>
#
# # <details><summary>Show solution</summary>
# set -euo pipefail
# MODEL="${1:?usage: $0 <model> [quant_flag]}"
# QUANT_FLAG="${2:-}"
# BASE="https://huggingface.co"
# PREQ=0
# if curl -fs "$BASE/$MODEL/raw/main/quant_config.json" >/dev/null 2>&1; then
#   PREQ=1
# elif curl -fs "$BASE/$MODEL/raw/main/config.json" \
#      | grep -q '"quant_method"'; then
#   PREQ=1
# fi
# if [ "$PREQ" = "1" ] && [ -n "$QUANT_FLAG" ]; then
#   echo "Refusing: model is pre-quantized, drop the --quantization flag" >&2
#   exit 2
# fi
# ARGS=(--model-path "$MODEL" --host 127.0.0.1 --port 8021)
# [ -n "$QUANT_FLAG" ] && ARGS+=(--quantization "$QUANT_FLAG")
# python -m sglang.launch_server "${ARGS[@]}"
# # Why this works: quant_config.json and config.json's quantization_config are
# # the reliable signals that a checkpoint is already quantized; branching on
# # the flag prevents the most common launch error before it reaches the kernel.
# # Expected output with a GPTQ model + flag: the refuse message and exit 2.
# # Without the flag: normal server startup logs.
# # </details>

# ---------------------------------------------------------------------------
# EXERCISE 3 (CHALLENGING) — Diagnose an accuracy drop after switching to GPTQ
# ---------------------------------------------------------------------------
# Title: Build a pass/fail accuracy probe that compares a GPTQ model against a
# set of expected phrases, and isolates a quantization-induced failure
# Problem: After switching Northwind Retail from the 16-bit 13B model to the
# GPTQ 13B checkpoint, support agents report subtly wrong product answers.
# Write a script that sends 3 product questions whose correct answers each
# contain a known keyword, scores how many pass, and prints which failed so an
# engineer can tell accuracy loss from a misconfigured chat template.
# Edge case to handle: if the model wraps answers in a chat template marker
# (e.g. [/INST]) the keyword check must ignore those tokens, not fail on them.
# Acceptance criteria: prints "X/3 passed", lists any failing question with the
# raw answer, and never crashes on a malformed JSON response.
#
# Starter code:

# MODEL="TheBloke/Llama-2-13B-chat-GPTQ"
# # Three (question, expected_keyword) pairs:
# #   "Does the Trailhead 40L pack fit a 17 inch laptop?" -> "yes" or "no"
# #   "What fabric is the Rainfall jacket made of?" -> "gore" or "nylon"
# #   "Is the CampStove 2 covered by a warranty?" -> "yes" or "warranty"
# # TODO: loop over pairs, call /v1/chat/completions, strip template markers
# # TODO: case-insensitive keyword match, count passes
# # TODO: print score and failing raw answers; tolerate JSON errors
#
# # <details><summary>Hint</summary>
# # Use python -c to parse JSON safely inside a try/except so a bad response
# # becomes an empty string instead of a crash. Strip [/INST], </s>, and
# # leading whitespace before the keyword search.
# # </details>
#
# # <details><summary>Show solution</summary>
# set -uo pipefail
# MODEL="TheBloke/Llama-2-13B-chat-GPTQ"
# PORT=8022
# python -m sglang.launch_server --model-path "$MODEL" --host 127.0.0.1 --port "$PORT" &
# PID=$!
# trap 'kill $PID 2>/dev/null || true' EXIT
# for i in $(seq 1 120); do curl -fs http://127.0.0.1:$PORT/health >/dev/null 2>&1 && break; sleep 1; done
#
# QA=(
#   "Does the Trailhead 40L pack fit a 17 inch laptop?|fit"
#   "What fabric is the Rainfall jacket made of?|nylon"
#   "Is the CampStove 2 covered by a warranty?|warranty"
# )
# PASS=0
# for pair in "${QA[@]}"; do
#   Q="${pair%%|*}"; KW="${pair##*|}"
#   ANSWER=$(curl -s http://127.0.0.1:$PORT/v1/chat/completions \
#     -H "Content-Type: application/json" \
#     -d '{"model":"'"$MODEL"'","messages":[{"role":"user","content":"'"$Q"'"}],"max_tokens":50}' \
#     | python -c "import sys,json
# try:
#     print(json.load(sys.stdin)['choices'][0]['message']['content'])
# except Exception:
#     print('')") || ANSWER=""
#   CLEAN=$(echo "$ANSWER" | sed 's/\[\/INST\]//g; s/<\/s>//g' | tr '[:upper:]' '[:lower:]')
#   if echo "$CLEAN" | grep -qi "$KW"; then
#     PASS=$((PASS+1))
#   else
#     echo "FAIL: Q='$Q' keyword='$KW'"
#     echo "  raw: $ANSWER"
#   fi
# done
# echo "$PASS/${#QA[@]} passed"
# # Why this works: each answer is parsed defensively so a malformed response
# # never crashes the loop; template markers are stripped so they cannot mask a
# # real match; printing the raw failing answer lets an engineer distinguish
# # quantization damage (wrong facts) from a template problem (answer is right
# # but wrapped in [/INST]). 3/3 means the quantization is sound; <3 isolates
# # which product facts degraded.
# # Expected output: "3/3 passed" on a healthy GPTQ checkpoint, or a per-item
# # FAIL list plus "1/3 passed" on a degraded one.
# # </details>

# =============================================================================
# SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
# =============================================================================
#
# PITFALL 1 — Passing --quantization gptq to a pre-quantized model
# Symptom: server errors at startup or hangs trying to re-quantize.
# Cause: the checkpoint already contains 4-bit weights; the flag is for online
# quantization of a 16-bit model.
# Fix: drop the flag entirely.
#   python -m sglang.launch_server --model-path TheBloke/Llama-2-7B-GPTQ
#
# PITFALL 2 — Loading a "GPTQ" repo that is actually a float model
# Symptom: memory usage is ~14 GB for a 7B model; no speedup.
# Cause: the repo name says GPTQ but config.json has no quantization_config, or
# you pointed at the base repo by mistake.
# Fix: verify the checkpoint before launch.
#   curl -fs https://huggingface.co/<repo>/raw/main/config.json | grep quant
#
# PITFALL 3 — Wrong or missing chat template
# Symptom: the model emits [/INST] tokens or ignores instructions.
# Cause: GPTQ repos sometimes ship without a chat template, or the default
# template does not match the base model family.
# Fix: pass the matching template explicitly.
#   python -m sglang.launch_server --model-path <gptq_repo> --chat-template llama-2
#
# PITFALL 4 — Accuracy silently degraded on outlier-heavy models
# Symptom: throughput is great, but factual answers drift.
# Cause: group_size too large or a calibration set that did not cover the
# domain; some salient weights were quantized too aggressively.
# Fix: choose a repo with group_size 128 (default) or try AWQ as a comparison;
# re-run the step-4 accuracy probe before trusting production traffic.
#   # Inspect the group size before downloading:
#   curl -fs https://huggingface.co/<repo>/raw/main/quant_config.json
#
# PITFALL 5 — Combining GPTQ with --kv-cache-dtype fp8 and running OOM
# Symptom: OOM under concurrency even though weights are 4-bit.
# Cause: 4-bit weights freed memory, but an aggressive KV cache reservation
# plus fp8 buffers and activation memory still overcommit the card.
# Fix: lower --mem-fraction-static so the KV cache does not over-reserve.
#   python -m sglang.launch_server --model-path <gptq_repo> --mem-fraction-static 0.80
#
# PITFALL 6 — Mixing GPTQ weights with an incompatible kernel
# Symptom: "no Marlin kernel for this quant config" or slow fallback path.
# Cause: the build of SGLang/PyTorch lacks the compiled GPTQ kernel, or the
# checkpoint uses an unsupported group_size/bits combination.
# Fix: install a recent SGLang build with CUDA kernels, or pick a repo with a
# standard 4-bit/128-group config.
#   pip install -U "sglang[all]"
#
# DEBUGGING CHECKLIST:
# 1. Confirm the repo is pre-quantized: config.json has quantization_config.
# 2. Confirm you did NOT pass --quantization for a pre-quantized repo.
# 3. Confirm memory after load: nvidia-smi shows ~1/4 of the 16-bit footprint.
# 4. Confirm the chat template matches the base model family.
# 5. Confirm accuracy with a known-answer probe before serving real traffic.

# =============================================================================
# SECTION 8 — CHEAT SHEET
# =============================================================================
#
# Pre-quantized GPTQ model (the normal case):
#   python -m sglang.launch_server --model-path TheBloke/Llama-2-7B-GPTQ
#   -> DO NOT pass --quantization
#
# Verify a repo is GPTQ before download:
#   curl -fs https://huggingface.co/<repo>/raw/main/config.json | grep quant
#
# Typical 4-bit memory (weights only):
#   7B  ~4 GB     13B ~8 GB     70B ~40 GB
#
# Common flags to pair with GPTQ:
#   --mem-fraction-static 0.85   tune KV cache vs activation headroom
#   --chat-template llama-2      fix missing template on some GPTQ repos
#   --tp 2                       spread a 70B GPTQ across two GPUs
#   --kv-cache-dtype fp8         shrink KV cache further (watch for OOM)
#
# Online quantization (NOT for pre-quantized repos):
#   --quantization gptq          quantize a 16-bit checkpoint at load time
#   -> slow, memory-heavy, rare; prefer a pre-quantized repo instead
#
# GPTQ vs AWQ (both 4-bit weight-only):
#   GPTQ: Hessian-based second-order error compensation, calibration pass
#   AWQ:  activation-aware protection of salient weights
#   Both: drop --quantization when loading a pre-quantized checkpoint
#
# Key endpoints:
#   /health        readiness probe
#   /v1/models     loaded model id
#   /v1/chat/completions   chat

# =============================================================================
# SECTION 9 — WHAT TO LEARN NEXT
# =============================================================================
#
# - AWQ quantization (card 45): the other major 4-bit weight-only path;
#   compare accuracy and speed against GPTQ for your specific model.
# - FP8 compute (--kv-cache-dtype fp8, fp8 weights): a complementary path that
#   shrinks the KV cache and activations, stacking on top of GPTQ weights.
# - --tp and --dp (tensor / data parallel): once a GPTQ model fits per-GPU,
#   scale throughput by sharding or replicating across multiple GPUs.
# - --mem-fraction-static and KV cache sizing: the knob that decides how much
#   of the memory freed by quantization becomes concurrency headroom.
# - Online quantization with --quantization: the rare path for quantizing a
#   float checkpoint yourself when no pre-quantized repo exists.
