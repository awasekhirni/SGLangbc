#!/bin/bash
# =============================================================================
# CARD 9 — SGLang Chunked Prefill for Long Prompts
# Category: Configuration - Long Context
# Skill Level: Beginner
# Reference: https://docs.sglang.io/docs/advanced_features/server_arguments
# =============================================================================
# Purpose: Handle long prompts without OOM by splitting prefill into chunks
# using --chunked-prefill-size.

# =============================================================================
# SECTION 1 — WHAT IS CHUNKED PREFILL? (ELI5)
# =============================================================================
# Imagine a giant pizza so big it cannot fit in your mouth in one bite. If you
# try to shove the whole thing in at once, you choke. The solution is obvious:
# you cut the pizza into slices and eat them one at a time. Each bite is small
# enough to chew comfortably, and by the end the whole pizza is gone.
#
# In SGLang, the "pizza" is a long input prompt, and "eating" it is the
# PREFILL step — the phase where the model reads your prompt and builds the
# internal notes (the KV cache) it will need to answer. A very long prompt,
# processed all at once, makes the model's working memory (activations) spike
# so high that the GPU runs out of memory — the model "chokes."
#
# --chunked-prefill-size is the slice size. It tells SGLang: do not eat the
# whole prompt in one bite; cut it into chunks of this many tokens and process
# them one chunk at a time. Each chunk needs only a small, bounded amount of
# working memory, so a 100,000-token prompt no longer crashes the GPU.
#
# Smaller slices are safer (less working memory per bite) but take a few more
# passes; larger slices are faster but need more working memory. You pick the
# slice size that fits your GPU.
#
# So in code, that means: --chunked-prefill-size 4096 tells SGLang to process
# long prompts 4096 tokens at a time so prefill never chokes on memory.

# =============================================================================
# SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
# =============================================================================
# Without chunked prefill, SGLang processes the whole prompt in a single
# forward pass. Activation memory for prefill grows with the prompt length, so
# a long enough prompt blows past the GPU's free memory and the request OOMs
# — often taking the whole server down with it, not just the one request.
#
# BEFORE — a 60K-token legal contract prompt OOMs the server on a single
# forward pass:

# python -m sglang.launch_server --model-path meta-llama/Meta-Llama-3-8B-Instruct
# # Client sends a 60000-token contract as the prompt:
# curl ... -d '{"model":"...","messages":[{"role":"user","content":"<60K tokens>"}]}'
# # Result: "CUDA out of memory" during prefill; the request fails and the
# # server may crash, dropping every other in-flight request too.

# AFTER — the same long prompt processed 4096 tokens at a time, no OOM:

# python -m sglang.launch_server \
#   --model-path meta-llama/Meta-Llama-3-8B-Instruct \
#   --chunked-prefill-size 4096
# # The 60000-token prompt is split into ~15 chunks of 4096 tokens each;
# # prefill memory stays bounded, and the request completes normally.

# What improved: prefill memory is bounded by the chunk size instead of
# growing with the prompt length, so long-context workloads that used to crash
# the server now run reliably.

# =============================================================================
# SECTION 3 — CORE MENTAL MODEL
# =============================================================================
# - PREFILL is the phase that reads the prompt and fills the KV cache for it;
#   it is distinct from DECODE, which generates the answer one token at a time.
# - Prefill activation memory scales with the prompt length when processed in
#   one pass: a 60K-token prompt needs far more working memory than a 4K one.
# - --chunked-prefill-size caps the number of tokens processed per prefill
#   pass, bounding activation memory to that chunk regardless of total length.
# - Smaller chunks = lower peak memory, slightly more passes (a little more
#   latency); larger chunks = fewer passes, higher peak memory.
# - Chunked prefill composes with --mem-fraction-static: the fraction sizes the
#   KV cache pool, the chunk size bounds the prefill activation spike.
#
# Prefill flow with chunking:
#
#   long prompt (e.g. 60000 tokens)
#        |
#        v
#   [split into chunks of --chunked-prefill-size]
#        |-- chunk 1 (4096) --> prefill pass --> KV entries --> |
#        |-- chunk 2 (4096) --> prefill pass --> KV entries --> |
#        |-- ...                                                |
#        |-- chunk 15 (~remaining) --> prefill pass -> KV entries
#        v
#   full KV cache for the prompt ready --> DECODE begins (answer tokens)
#
# Common misconceptions:
# - "Chunked prefill splits the answer, not the prompt." No. It splits the
#   INPUT prompt during prefill; decoding still produces one token at a time.
# - "A bigger chunk is always faster." No. Past the point where the chunk's
#   activation memory stops fitting, the request OOMs and fails outright.
# - "Chunked prefill raises total memory use." No. It lowers the PEAK memory
#   of a single prefill pass; the total KV stored is the same as without it.

# =============================================================================
# SECTION 4 — APPLICATION SCENARIOS
# =============================================================================

# ---------------------------------------------------------------------------
# Scenario 4A — Legal contract review with 100K-token PDFs (data-processing)
# ---------------------------------------------------------------------------
# Problem: Acme Legal ingests M&A contracts as text (often 80,000-120,000
# tokens) and asks the model to flag risky clauses. The prompts are so long
# that a single-pass prefill OOMs the 24GB GPU mid-batch.
# Why this fits: --chunked-prefill-size 4096 bounds the prefill peak so each
# contract is processed reliably without lowering the KV cache pool.

# Launch the contract analyzer with small chunks to bound prefill memory.
python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3-8B-Instruct \
  --chunked-prefill-size 4096 \
  --mem-fraction-static 0.85 \
  --host 0.0.0.0 --port 30000 &

# Send a long contract (here, a generated 100K-token stand-in) and confirm it
# completes instead of OOMing.
python3 -c "
import json, urllib.request
contract = 'Section 1. Definitions. ' * 12000  # ~100K tokens stand-in
body = json.dumps({'model':'meta-llama/Meta-Llama-3-8B-Instruct',
  'messages':[{'role':'system','content':'List the top 3 risky clauses.'},
              {'role':'user','content':contract}]}).encode()
req = urllib.request.Request('http://0.0.0.0:30000/v1/chat/completions',
  data=body, headers={'Content-Type':'application/json'})
print(urllib.request.urlopen(req, timeout=300).read()[:200])
"
# Expected output (truncated): a JSON completion whose choices[0].message.content
# lists risky clauses; no CUDA out-of-memory error.

# ---------------------------------------------------------------------------
# Scenario 4B — Codebase Q&A with the whole repository as context (CLI/automation)
# ---------------------------------------------------------------------------
# Problem: A developer CLI tool concatenates an entire repo's source into one
# prompt (~40K tokens) to ask "where is the auth check for password reset?".
# Without chunking, the long prefill OOMs the shared dev GPU.
# Why this fits: a moderate chunk size (8192) handles 40K-token prompts with
# fewer passes than 4096 while still bounding peak memory on a free GPU.

# Launch with a larger chunk for the repo-Q&A tool on a 24GB dev GPU.
python -m sglang.launch_server \
  --model-path Qwen/Qwen2.5-7B-Instruct \
  --chunked-prefill-size 8192 \
  --host 127.0.0.1 --port 30001 &

# Build the repo prompt from all Python files and ask a question.
REPO_PROMPT=$(find /home/z/my-project/scripts -name '*.py' -exec cat {} + 2>/dev/null | head -c 160000)
curl -s http://127.0.0.1:30001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d "$(python3 -c "
import json,sys
print(json.dumps({'model':'Qwen/Qwen2.5-7B-Instruct',
  'messages':[{'role':'system','content':'Answer where in the repo the auth check lives.'},
              {'role':'user','content':'''$REPO_PROMPT'''}]}))
")" | head -c 200
# Expected output (truncated): a JSON completion pointing to the auth file;
# no prefill OOM despite the multi-file repo prompt.

# ---------------------------------------------------------------------------
# Scenario 4C — Long conversation history summarization (web/API)
# ---------------------------------------------------------------------------
# Problem: Acme's support chat app keeps a full transcript and, every 20
# turns, asks the model to summarize the conversation so far. By turn 20 the
# transcript prompt exceeds 30K tokens and the summarization request OOMs the
# serving GPU, breaking the chat for that user.
# Why this fits: chunked prefill bounds the summarization prefill so long
# transcripts no longer crash the shared chat server.

# Launch the chat summarizer with chunked prefill sized for long transcripts.
python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3-8B-Instruct \
  --chunked-prefill-size 4096 \
  --host 0.0.0.0 --port 30002 \
  --api-key acme-chat-2026 &

# Simulate a 30K-token transcript summarization request.
curl -s http://0.0.0.0:30002/v1/chat/completions \
  -H "Authorization: Bearer acme-chat-2026" \
  -H "Content-Type: application/json" \
  -d "$(python3 -c "
import json
transcript = 'Customer: ... Agent: ... ' * 3000  # ~30K tokens stand-in
print(json.dumps({'model':'meta-llama/Meta-Llama-3-8B-Instruct',
  'messages':[{'role':'system','content':'Summarize this support transcript in 3 bullets.'},
              {'role':'user','content':transcript}]}))
")" | head -c 200
# Expected output (truncated): a JSON completion with 3 summary bullets; the
# long transcript no longer triggers a prefill OOM.

# ---------------------------------------------------------------------------
# Scenario 4D — Testing/debugging: confirm chunking prevents OOM
# ---------------------------------------------------------------------------
# Problem: You turned on --chunked-prefill-size but want proof it actually
# prevents the OOM that occurred without it. You need a controlled before/after.
# Why this fits: launch twice (without then with the flag), send the same long
# prompt, and compare success vs OOM in the server log.

# Without chunking: reproduce the OOM.
python -m sglang.launch_server --model-path Qwen/Qwen2.5-7B-Instruct \
  --host 127.0.0.1 --port 30010 2>/tmp/sglang_nochunk.log &
NOCHUNK_PID=$!
for i in $(seq 1 120); do curl -fs http://127.0.0.1:30010/health >/dev/null 2>&1 && break; sleep 1; done
python3 -c "
import json,urllib.request
long='Acme contract clause. ' * 20000  # ~80K tokens stand-in
body=json.dumps({'model':'Qwen/Qwen2.5-7B-Instruct',
  'messages':[{'role':'user','content':long}]}).encode()
try:
  print(urllib.request.urlopen(urllib.request.Request(
    'http://127.0.0.1:30010/v1/chat/completions',data=body,
    headers={'Content-Type':'application/json'}),timeout=120).status)
except Exception as e:
  print('FAILED:', type(e).__name__)
"
kill $NOCHUNK_PID 2>/dev/null || true; wait $NOCHUNK_PID 2>/dev/null || true
grep -i "out of memory" /tmp/sglang_nochunk.log || echo "no OOM in no-chunk log"
# Expected output: "FAILED: ..." and a matching "out of memory" line in the log.

# With chunking: same prompt now succeeds.
python -m sglang.launch_server --model-path Qwen/Qwen2.5-7B-Instruct \
  --chunked-prefill-size 4096 --host 127.0.0.1 --port 30011 2>/tmp/sglang_chunk.log &
CHUNK_PID=$!
for i in $(seq 1 120); do curl -fs http://127.0.0.1:30011/health >/dev/null 2>&1 && break; sleep 1; done
python3 -c "
import json,urllib.request
long='Acme contract clause. ' * 20000
body=json.dumps({'model':'Qwen/Qwen2.5-7B-Instruct',
  'messages':[{'role':'user','content':long}]}).encode()
print(urllib.request.urlopen(urllib.request.Request(
  'http://127.0.0.1:30011/v1/chat/completions',data=body,
  headers={'Content-Type':'application/json'}),timeout=300).status)
"
kill $CHUNK_PID 2>/dev/null || true; wait $CHUNK_PID 2>/dev/null || true
grep -i "out of memory" /tmp/sglang_chunk.log && echo "OOM with chunking!" || echo "no OOM with chunking"
# Expected output: "200" then "no OOM with chunking".

# =============================================================================
# SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
# =============================================================================
# We tune --chunked-prefill-size for Acme's contract analyzer, starting from
# the OOM-prone default and converging on a safe, low-latency chunk size.
#
# STEP 1 — minimal working version (no chunking, observe OOM)
# ---------------------------------------------------------------------------

# serve_acme_contracts.sh — step 1
MODEL_PATH="meta-llama/Meta-Llama-3-8B-Instruct"
python -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --host 0.0.0.0 --port 30000 &
# What changed vs nothing: named the model; chunking left at default (large).
# Why: reproduce the baseline so the long-prompt OOM is visible.
# Run: bash serve_acme_contracts.sh, then send an 80K-token contract prompt.
# Expected: "CUDA out of memory" during prefill and a failed request.
# Predict before you run: does it OOM at startup or only on the long prompt?
# At startup it is fine; the OOM happens the moment the long prompt is prefilled.

# ---------------------------------------------------------------------------
# STEP 2 — add feature A: small chunk size, confirm no OOM
# ---------------------------------------------------------------------------

# serve_acme_contracts.sh — step 2
MODEL_PATH="meta-llama/Meta-Llama-3-8B-Instruct"
HOST="0.0.0.0"
PORT=30000
python -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --chunked-prefill-size 4096 \
  --host "$HOST" --port "$PORT" &

for i in $(seq 1 120); do
  if curl -fs "http://$HOST:$PORT/health" >/dev/null 2>&1; then
    echo "Healthy at http://$HOST:$PORT (chunked-prefill-size=4096)"
    break
  fi
  sleep 1
done
# Send the same 80K-token contract prompt; it should now complete.
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
# What changed: --chunked-prefill-size 4096 + a health check + memory monitor.
# Why: a 4096-token chunk bounds the prefill peak so long prompts no longer OOM.
# Run: same, then send the long contract.
# Expected: the request completes; memory.used peaks lower than in step 1.
# Predict: how many prefill passes does an 80K-token prompt take at 4096? About
# 20 (80000 / 4096), each with a bounded activation footprint.

# ---------------------------------------------------------------------------
# STEP 3 — add feature B: raise the chunk size if memory allows
# ---------------------------------------------------------------------------

# serve_acme_contracts.sh — step 3
MODEL_PATH="meta-llama/Meta-Llama-3-8B-Instruct"
HOST="0.0.0.0"
PORT=30000
# Step 2 left ~6GB free at 4096; raise the chunk to 8192 for fewer passes.
python -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --chunked-prefill-size 8192 \
  --mem-fraction-static 0.82 \
  --host "$HOST" --port "$PORT" &

for i in $(seq 1 120); do
  if curl -fs "http://$HOST:$PORT/health" >/dev/null 2>&1; then
    echo "Healthy at http://$HOST:$PORT (chunked-prefill-size=8192)"
    break
  fi
  sleep 1
done
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
# What changed: raised the chunk to 8192 and paired it with an explicit
# mem fraction that leaves headroom for the larger prefill pass.
# Why: fewer prefill passes mean slightly lower latency, as long as the bigger
# chunk's activation memory still fits.
# Run: same, then re-send the long contract and time it.
# Expected: lower end-to-end latency than step 2; still no OOM.
# Predict: is 8192 always safe? No — on a smaller GPU or with a bigger model,
# 8192 can OOM where 4096 was fine; the safe size depends on free memory.

# ---------------------------------------------------------------------------
# STEP 4 — harden: validate chunk size, compose with mem fraction, load test
# ---------------------------------------------------------------------------

# serve_acme_contracts.sh — step 4 (final)
set -euo pipefail
MODEL_PATH="${ACME_MODEL:-meta-llama/Meta-Llama-3-8B-Instruct}"
HOST="${ACME_HOST:-0.0.0.0}"
PORT="${ACME_PORT:-30000}"
CHUNK="${ACME_CHUNK:-4096}"
# Validate chunk size is a positive integer.
if ! [[ "$CHUNK" =~ ^[0-9]+$ ]] || [ "$CHUNK" -lt 512 ]; then
  echo "Invalid ACME_CHUNK: $CHUNK (must be an integer >= 512)" >&2; exit 2
fi

SERVER_PID=""
cleanup() { [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null && kill "$SERVER_PID" 2>/dev/null || true; }
trap cleanup EXIT INT TERM

python -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --chunked-prefill-size "$CHUNK" \
  --mem-fraction-static "${ACME_FRACTION:-0.82}" \
  --host "$HOST" --port "$PORT" &
SERVER_PID=$!

for i in $(seq 1 180); do
  if curl -fs "http://$HOST:$PORT/health" >/dev/null 2>&1; then
    echo "Healthy at http://$HOST:$PORT (chunk=$CHUNK, pid $SERVER_PID)"
    break
  fi
  sleep 1
done

# Load test: send one long prompt and confirm HTTP 200 with no OOM in the log.
LONG_PROMPT=$(python3 -c "print('Acme clause. ' * 20000)")  # ~80K tokens
HTTP_CODE=$(curl -s -o /tmp/acme_long_resp.json -w "%{http_code}" \
  "http://$HOST:$PORT/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d "$(python3 -c "
import json,os
print(json.dumps({'model':'$MODEL_PATH',
  'messages':[{'role':'user','content':os.environ['LONG_PROMPT']}]}))
" )" --max-time 300)
echo "Long-prompt HTTP status: $HTTP_CODE"
[ "$HTTP_CODE" = "200" ] || { echo "Long prompt failed" >&2; exit 3; }
wait "$SERVER_PID"
# What changed: chunk size is validated, composed with an explicit mem
# fraction, and verified with a real long-prompt load test.
# Why: a chunk size that is too small wastes latency, one too large OOMs; the
# load test proves the chosen value survives the actual workload.
# Answer to the Step-1 prediction: with chunking the long prompt returns 200
# instead of OOMing the server.
# Run: bash serve_acme_contracts.sh   Expected: "Long-prompt HTTP status: 200".

# =============================================================================
# SECTION 6 — EXERCISES (EXACTLY 3) + SOLUTIONS
# =============================================================================

# ---------------------------------------------------------------------------
# EXERCISE 1 (EASY) — Launch with chunked prefill and confirm health
# ---------------------------------------------------------------------------
# Title: Serve Llama-3-8B with --chunked-prefill-size 4096
# Problem: Launch the SGLang server for meta-llama/Meta-Llama-3-8B-Instruct
# with --chunked-prefill-size 4096, wait for /health, and report GPU memory.
# Acceptance criteria: /health returns 200 and nvidia-smi shows used < total.
#
# Starter code:

# MODEL="meta-llama/Meta-Llama-3-8B-Instruct"
# python -m sglang.launch_server \
#   --model-path "$MODEL" \
#   # TODO: set --chunked-prefill-size 4096
# # TODO: wait for /health, then run nvidia-smi
#
# # <details><summary>Hint</summary>
# # Pass --chunked-prefill-size 4096 after --model-path. Poll /health with
# # `curl -fs`, then `nvidia-smi --query-gpu=memory.used,memory.total --format=csv`.
# # </details>
#
# # <details><summary>Show solution</summary>
# MODEL="meta-llama/Meta-Llama-3-8B-Instruct"
# python -m sglang.launch_server \
#   --model-path "$MODEL" \
#   --chunked-prefill-size 4096 \
#   --host 127.0.0.1 --port 30000 &
# for i in $(seq 1 120); do
#   curl -fs http://127.0.0.1:30000/health >/dev/null 2>&1 && break
#   sleep 1
# done
# nvidia-smi --query-gpu=memory.used,memory.total --format=csv
# # Why this works: 4096 bounds the prefill peak so the server starts and stays
# # under total memory; /health confirms readiness.
# # Expected output: "memory.used, memory.total" with used < total.
# # </details>

# ---------------------------------------------------------------------------
# EXERCISE 2 (MEDIUM) — Before/after: long prompt with and without chunking
# ---------------------------------------------------------------------------
# Title: Prove chunked prefill prevents the long-prompt OOM
# Problem: Launch Qwen/Qwen2.5-7B-Instruct twice (sequentially): once WITHOUT
# --chunked-prefill-size and once WITH --chunked-prefill-size 4096. Send the
# same ~60K-token prompt to each and record whether the request succeeds
# (HTTP 200) or fails. Acceptance criteria: the no-chunk run fails (non-200 or
# exception), the chunked run returns 200, and you print both outcomes.
#
# Starter code:

# MODEL="Qwen/Qwen2.5-7B-Instruct"
# # TODO: launch WITHOUT chunking on port 30010, send ~60K-token prompt, record outcome, kill
# # TODO: launch WITH --chunked-prefill-size 4096 on port 30011, send same prompt, record outcome, kill
# # TODO: print both outcomes
#
# # <details><summary>Hint</summary>
# # Build a ~60K-token prompt with `python3 -c "print('Acme clause. ' * 15000)"`.
# # Redirect server stderr to a log file and `grep -i "out of memory"` to
# # confirm the failure cause. Kill the server between runs with `kill $PID`.
# # </details>
#
# # <details><summary>Show solution</summary>
# MODEL="Qwen/Qwen2.5-7B-Instruct"
# LONG=$(python3 -c "print('Acme clause. ' * 15000)")  # ~60K tokens
# send_long() {
#   local port="$1"
#   curl -s -o /dev/null -w "%{http_code}" --max-time 300 \
#     "http://127.0.0.1:$port/v1/chat/completions" \
#     -H "Content-Type: application/json" \
#     -d "$(python3 -c "
# import json,os
# print(json.dumps({'model':'$MODEL',
#   'messages':[{'role':'user','content':os.environ['LONG']}]}))
# )"
# }
# export LONG
# # Without chunking
# python -m sglang.launch_server --model-path "$MODEL" --host 127.0.0.1 --port 30010 2>/tmp/nolog &
# P1=$!
# for i in $(seq 1 120); do curl -fs http://127.0.0.1:30010/health >/dev/null 2>&1 && break; sleep 1; done
# echo "no-chunk: $(send_long 30010)"
# kill $P1 2>/dev/null || true; wait $P1 2>/dev/null || true; sleep 5
# # With chunking
# python -m sglang.launch_server --model-path "$MODEL" --chunked-prefill-size 4096 --host 127.0.0.1 --port 30011 2>/tmp/yeslog &
# P2=$!
# for i in $(seq 1 120); do curl -fs http://127.0.0.1:30011/health >/dev/null 2>&1 && break; sleep 1; done
# echo "chunked:  $(send_long 30011)"
# kill $P2 2>/dev/null || true; wait $P2 2>/dev/null || true
# grep -i "out of memory" /tmp/nolog && echo "(confirmed OOM without chunking)"
# # Why this works: without chunking the 60K-token prefill spikes activation
# # memory past free GPU memory; with chunking each 4096-token pass stays bounded.
# # Expected output: "no-chunk: 000" (or non-200) and "chunked:  200".
# # </details>

# ---------------------------------------------------------------------------
# EXERCISE 3 (CHALLENGING) — Chunking + mem fraction + latency measurement
# ---------------------------------------------------------------------------
# Title: Pick the largest safe chunk size for a 50K-token workload
# Problem: Write a script that launches meta-llama/Meta-Llama-3-8B-Instruct
# with --mem-fraction-static 0.82 and tries --chunked-prefill-size values from
# {4096, 8192, 16384} in sequence. For each, send a ~50K-token prompt, measure
# end-to-end latency, and record (chunk, http_status, latency_seconds). Edge
# case: if a chunk size OOMs (non-200 response or "out of memory" in the log),
# record it as FAILED and move to the next smaller-safe value, exiting early
# only if even 4096 fails. Acceptance criteria: prints a 3-row table; the row
# with the lowest latency among the 200-status rows is identified as "best".
#
# Starter code:

# MODEL="meta-llama/Meta-Llama-3-8B-Instruct"
# FRACTION=0.82
# LONG=$(python3 -c "print('Acme clause. ' * 12500)")  # ~50K tokens
# for CHUNK in 4096 8192 16384; do
#   # TODO: launch with --chunked-prefill-size $CHUNK --mem-fraction-static $FRACTION
#   # TODO: wait for /health
#   # TODO: send $LONG, record http_status and latency
#   # TODO: if OOM, mark FAILED; kill server; sleep before next
#   :
# done
# # TODO: print the table and the best chunk
#
# # <details><summary>Hint</summary>
# # Time the request with `curl -w "%{http_code} %{time_total}"`. Check the log
# # with `grep -i "out of memory"`. Kill and `sleep 5` between launches so the
# # GPU is free. Use a bash associative array or a temp file to collect rows.
# # </details>
#
# # <details><summary>Show solution</summary>
# set -euo pipefail
# MODEL="meta-llama/Meta-Llama-3-8B-Instruct"
# FRACTION=0.82
# HOST=127.0.0.1
# PORT=30030
# export LONG=$(python3 -c "print('Acme clause. ' * 12500)")  # ~50K tokens
# RESULTS=""
# for CHUNK in 4096 8192 16384; do
#   LOG="/tmp/sglang_chunk_${CHUNK}.log"
#   python -m sglang.launch_server --model-path "$MODEL" \
#     --chunked-prefill-size "$CHUNK" --mem-fraction-static "$FRACTION" \
#     --host "$HOST" --port "$PORT" 2>"$LOG" &
#   PID=$!
#   cleanup() { kill "$PID" 2>/dev/null || true; }
#   READY=0
#   for i in $(seq 1 120); do
#     if curl -fs "http://$HOST:$PORT/health" >/dev/null 2>&1; then READY=1; break; fi
#     sleep 1
#   done
#   if [ "$READY" -ne 1 ]; then
#     RESULTS+="$CHUNK FAILED startup\n"; cleanup; wait "$PID" 2>/dev/null || true; sleep 5; continue
#   fi
#   OUT=$(curl -s -o /dev/null -w "%{http_code} %{time_total}" --max-time 300 \
#     "http://$HOST:$PORT/v1/chat/completions" \
#     -H "Content-Type: application/json" \
#     -d "$(python3 -c "
# import json,os
# print(json.dumps({'model':'$MODEL','messages':[{'role':'user','content':os.environ['LONG']}]}))
# )")
#   CODE=$(echo "$OUT" | awk '{print $1}')
#   SECS=$(echo "$OUT" | awk '{print $2}')
#   if [ "$CODE" = "200" ] && ! grep -qi "out of memory" "$LOG"; then
#     RESULTS+="$CHUNK OK ${SECS}s\n"
#   else
#     RESULTS+="$CHUNK FAILED (http=$CODE)\n"
#   fi
#   cleanup; wait "$PID" 2>/dev/null || true; sleep 5
# done
# printf "chunk  status\n"; printf "$RESULTS"
# printf "best: " ; printf "$RESULTS" | awk '$2=="OK"{print $1, $3}' | sort -k2 -n | head -n1
# # Why this works: each chunk size is tested in isolation with the same
# # fraction and prompt, so the table directly compares peak-memory safety and
# # latency; the largest chunk that still returns 200 with no OOM is the best.
# # Expected output: a 3-row table; typically 8192 is OK and fastest, 16384 may
# # FAIL (OOM), 4096 OK but slower.
# # </details>

# =============================================================================
# SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
# =============================================================================
#
# PITFALL 1 — Long prompt OOMs even with chunking
# Symptom: still get "CUDA out of memory" on a very long prompt.
# Cause: chunk size is too large for the free memory after weights + KV pool.
# Fix: lower the chunk size.
#   python -m sglang.launch_server --model-path M --chunked-prefill-size 2048
#
# PITFALL 2 — Chunking on but short prompts got slower
# Symptom: latency rose for normal-length prompts after enabling chunking.
# Cause: chunking adds overhead per pass; for short prompts one pass was enough.
# Fix: keep chunking ON but raise the chunk size so short prompts fit one pass.
#   --chunked-prefill-size 8192   # short prompts (<8192) take one pass again
#
# PITFALL 3 — OOM at decode, not prefill
# Symptom: prefill succeeds but the server OOMs while generating the answer.
# Cause: chunked prefill only bounds prefill; a huge KV pool + long output can
#        still exhaust memory during decode.
# Fix: lower --mem-fraction-static or cap output length; chunking will not help.
#   --mem-fraction-static 0.7  --max-new-tokens 1024
#
# PITFALL 4 — Chunk size larger than context window
# Symptom: argument accepted but no benefit, or odd truncation.
# Cause: chunk size exceeds the model's max context, so each "chunk" is the
#        whole prompt anyway.
# Fix: set the chunk size below the model's context window (e.g. <= 8192 for
#   an 8K-context model).
#
# PITFALL 5 — Forgetting to compose with --mem-fraction-static
# Symptom: chunking prevents prefill OOM but the KV pool is still too large.
# Cause: chunking bounds prefill activation memory, not the KV cache pool.
# Fix: set both together.
#   --chunked-prefill-size 4096 --mem-fraction-static 0.82
#
# PITFALL 6 — Not checking the log for the actual failure cause
# Symptom: request "fails" and you assume chunking is broken.
# Cause: the failure was a timeout, a bad model id, or a decode OOM, not prefill.
# Fix: grep the server log before changing the chunk size.
#   grep -iE "out of memory|timeout|error" /tmp/sglang.log
#
# DEBUGGING CHECKLIST:
# 1. Did you set --chunked-prefill-size to a value below the model context window?
# 2. Does the OOM happen during prefill (long prompt) or decode (long output)?
#    Chunking only fixes the former.
# 3. Did you also set --mem-fraction-static so the KV pool and prefill both fit?
# 4. Did you grep the log to confirm the failure is a prefill OOM, not a timeout?
# 5. For short-prompt latency regressions, is the chunk size big enough that one
#    pass still covers a normal prompt?

# =============================================================================
# SECTION 8 — CHEAT SHEET
# =============================================================================
#
# --chunked-prefill-size <tokens>   tokens processed per prefill pass (e.g. 4096)
#                                   bounds prefill peak memory for long prompts
#
# What it splits: the INPUT prompt during prefill (not the output/decode).
# What it bounds: prefill ACTIVATION peak memory (not the KV cache pool).
# Pairs with:    --mem-fraction-static (sizes the KV cache pool).
#
# Knob direction:
#   smaller chunk -> lower peak memory, more passes, slightly more latency
#   larger chunk  -> fewer passes, lower latency, higher peak memory (OOM risk)
#
# Pass count:    ceil(prompt_tokens / chunk_size)
#
# Quick patterns:
#   very long prompts (100K):   --chunked-prefill-size 4096
#   medium prompts (30-50K):    --chunked-prefill-size 8192
#   short prompts (<8K):        chunking optional; large chunk keeps one pass
#   combined safe config:       --chunked-prefill-size 4096 --mem-fraction-static 0.82
#
# Observability:
#   nvidia-smi --query-gpu=memory.used,memory.total --format=csv
#   grep -i "out of memory" <server log>     # confirm prefill OOM vs other cause
#   curl -w "%{http_code} %{time_total}"     # status + latency per request
#
# Sanity:
#   chunk <= model context window
#   chunk is a token count (e.g. 4096), not bytes or characters

# =============================================================================
# SECTION 9 — WHAT TO LEARN NEXT
# =============================================================================
# - --mem-fraction-static: chunking bounds the prefill spike; the fraction
#   sizes the KV cache pool that holds the prefilled entries.
# - --max-running-requests and --max-total-tokens: cap concurrency and total
#   in-flight tokens to keep long-context workloads from overfilling the pool.
# - KV cache reuse / RadixAttention: SGLang reuses KV entries across requests
#   with shared prefixes, which compounds with chunked prefill for long shared
#   contexts (e.g. a system prompt repeated across many users).
# - Tensor parallelism (--tp): when one GPU cannot hold a long-context model
#   even with chunking, shard it across GPUs to grow effective memory.
# - Context-length extension (RoPE scaling / YaRN): for prompts beyond the
#   model's trained context, extend the effective window before relying on
#   chunking alone.
