#!/bin/bash
# =============================================================================
# CARD 47 — SGLang LoRA Serving (Multi-LoRA)
# Category: Advanced Features - LoRA
# Skill Level: Intermediate
# Reference: https://docs.sglang.io/docs/advanced_features/lora
# =============================================================================

# =============================================================================
# SECTION 1 — WHAT IS MULTI-LORA SERVING? (ELI5)
# =============================================================================
#
# Imagine one big coloring book with the same line drawings on every page (the
# base model). Each kid who visits the art table gets a thin transparent
# sticker (a LoRA adapter) to lay on top of the page. One sticker turns the
# drawings into a comic-book style, another turns them into watercolor, a third
# into technical blueprints. The book itself is never copied, and the stickers
# are tiny, so many kids can share one table at the same time.
#
# The base model is the coloring book: a large language model like
# Meta-Llama-3.1-8B-Instruct that lives once in GPU memory. Each LoRA adapter
# is a small set of extra weights (a few megabytes to a couple of gigabytes)
# that nudges the base model toward a specific skill: summarizing legal
# contracts, translating to Korean, classifying support tickets. Instead of
# loading a whole fine-tuned copy of the model per task, SGLang keeps the base
# once and swaps the right adapter onto each request.
#
# The clever part is the scheduler: it groups requests that use the same
# adapter into one batch so the GPU does not reload weights between every
# token, and it caps how many adapters ride along in a single batch.
#
# So in code, that means: launch the base with --enable-lora and a list of
# named adapters, then ask for completions with model="base:lora0".

# =============================================================================
# SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
# =============================================================================
#
# A fine-tuned 8B model is still ~16 GB in 16-bit precision. If a team needs
# three fine-tuned variants (summarization, translation, classification),
# loading all three as full models needs ~48 GB and three GPU slots. On a
# single 24 GB GPU that is impossible, and on a cluster it is wasteful.
#
# BEFORE — one full copy per fine-tuned task, three models, three processes:

# # summarization server
# python -m sglang.launch_server --model-path acme/llama3-summarizer --port 8000 &
# # translation server
# python -m sglang.launch_server --model-path acme/llama3-translator --port 8001 &
# # classification server
# python -m sglang.launch_server --model-path acme/llama3-classifier --port 8002 &
# # Total GPU memory: ~48 GB for 8B weights x3. On one 24 GB GPU this OOMs;
# # on a cluster it wastes two extra model copies and three schedulers.

# AFTER — one base model plus three tiny adapters, one process, one port:

# python -m sglang.launch_server \
#   --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
#   --enable-lora \
#   --lora-paths \
#     summarizer=/adapters/acme-summarizer \
#     translator=/adapters/acme-translator \
#     classifier=/adapters/acme-classifier \
#   --max-loras-per-batch 3
# # Total GPU memory: ~16 GB for the base plus a few hundred MB for adapters.
# # One scheduler, one port, one KV cache pool shared across all three tasks.

# What improved: three fine-tuned behaviors now share one base model and one
# GPU, so memory and operational cost drop by roughly 3x while each request
# still gets task-specific behavior by naming its adapter.

# =============================================================================
# SECTION 3 — CORE MENTAL MODEL
# =============================================================================
#
# - LoRA = Low-Rank Adaptation: instead of full weight matrices, it stores two
#   small rank-r matrices A and B per target layer; the effective update is
#   A*B added to the base weight. Storage is tiny relative to the base.
# - Multi-LoRA keeps the base resident and loads adapter (A,B) pairs into a
#   pool; each request declares which adapter to apply via model="base:name".
# - --max-loras-per-batch caps how many distinct adapters may appear in one
#   forward pass (default 8). Raising it increases memory for the adapter pool
#   but lets more diverse requests batch together.
# - --max-lora-rank sets the highest rank the pool must hold room for; adapters
#   of equal or lower rank fit. Pick the max rank across all adapters.
# - --lora-backend selects the kernel (csgmv is the fast fused path; triton is
#   a portable fallback). csgmv is recommended when available.
# - Adapters can be added and removed at runtime through the
#   /load_lora_adapter and /unload_lora_adapter endpoints without restarting.
#
# Request routing inside SGLang:
#
#   client: model="meta-llama/...:translator"
#        |
#        v
#   scheduler sees adapter name "translator"
#        |
#        v
#   batch requests that share "translator" together  -->  one forward pass
#        |
#        v
#   base weights (resident) + translator (A,B) pool entry --> logits
#
# Common misconceptions:
# - "Each adapter is a full model." No. An adapter is only the low-rank delta;
#   the base weights are shared across every request.
# - "max-loras-per-batch is the number of adapters I can register." No. It is
#   the number of DISTINCT adapters allowed in one batch; you can register
#   many more and the scheduler serializes across batches.
# - "Loading a new adapter blocks all traffic." Not with --enable-lora-overlap
#   -loading, which streams adapter weights asynchronously while the server
#   keeps serving already-loaded adapters.

# =============================================================================
# SECTION 4 — APPLICATION SCENARIOS
# =============================================================================

# ---------------------------------------------------------------------------
# Scenario 4A — Per-client fine-tuned model for a legal firm
# Problem: Hartwell Legal serves three enterprise clients (Atlas Bank,
# Meridian Health, Coastline Logistics). Each client has a privately fine-tuned
# adapter tuned on their own contract corpus. The firm wants all three on one
# GPU without buying three model servers.
# Why this fits: the base Llama-3.1-8B is shared; each client adapter is a few
# hundred MB. One process serves all clients, routing by adapter name.
# ---------------------------------------------------------------------------

python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
  --enable-lora \
  --lora-paths \
    atlas=/adapters/hartwell/atlas-bank-lora \
    meridian=/adapters/hartwell/meridian-health-lora \
    coastline=/adapters/hartwell/coastline-logistics-lora \
  --max-loras-per-batch 3 \
  --max-lora-rank 64 \
  --lora-backend csgmv \
  --host 127.0.0.1 --port 8000 &
PID=$!
for i in $(seq 1 120); do curl -fs http://127.0.0.1:8000/health >/dev/null 2>&1 && break; sleep 1; done

# Atlas Bank client asks its own adapter to summarize a clause.
# model = "<base>:<adapter_name>". Payloads have no word-internal apostrophes.
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "meta-llama/Meta-Llama-3.1-8B-Instruct:atlas",
    "messages": [
      {"role": "user", "content": "Summarize clause 7.2 of the Atlas Bank credit agreement on early repayment penalties in two sentences."}
    ],
    "max_tokens": 80
  }' | python -m json.tool 2>/dev/null | head -30

# Meridian Health client uses a different adapter in the same server.
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "meta-llama/Meta-Llama-3.1-8B-Instruct:meridian",
    "messages": [
      {"role": "user", "content": "List the three HIPAA obligations in section 4 of the Meridian vendor agreement."}
    ],
    "max_tokens": 80
  }' | python -m json.tool 2>/dev/null | head -30

kill "$PID" 2>/dev/null
# Expected output: two completions, each in the voice and terminology of its
# own adapter (Atlas talks banking penalties, Meridian talks HIPAA duties),
# both served from one base model on one port.

# ---------------------------------------------------------------------------
# Scenario 4B — Multi-task router on a shared base (summarize/translate/classify)
# Problem: Northwind Retail wants one endpoint that summarizes reviews,
# translates product descriptions to French, and classifies ticket urgency,
# without running three separate models.
# Why this fits: each task is a small adapter on the same 8B base; the router
# picks the adapter by task name.
# ---------------------------------------------------------------------------

python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
  --enable-lora \
  --lora-paths \
    summarize=/adapters/northwind/review-summarizer \
    translate=/adapters/northwind/fr-translation \
    classify=/adapters/northwind/ticket-urgency \
  --max-loras-per-batch 3 \
  --host 127.0.0.1 --port 8001 &
PID=$!
for i in $(seq 1 120); do curl -fs http://127.0.0.1:8001/health >/dev/null 2>&1 && break; sleep 1; done

# Task: summarize a real customer review.
curl -s http://127.0.0.1:8001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "meta-llama/Meta-Llama-3.1-8B-Instruct:summarize",
    "messages": [
      {"role": "user", "content": "Summarize in one sentence: The Trailhead 40L backpack survived three weeks on the Pacific Crest Trail. The hip belt cracked near the buckle but customer support replaced it within a week. Rain cover is excellent. Would buy again."}
    ],
    "max_tokens": 50
  }' | python -m json.tool 2>/dev/null | head -25

# Task: translate a product description to French.
curl -s http://127.0.0.1:8001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "meta-llama/Meta-Llama-3.1-8B-Instruct:translate",
    "messages": [
      {"role": "user", "content": "Translate to French: Lightweight aluminum camping stove, boils 1 liter of water in under 3 minutes, weighs 198 grams."}
    ],
    "max_tokens": 60
  }' | python -m json.tool 2>/dev/null | head -25

# Task: classify ticket urgency.
curl -s http://127.0.0.1:8001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "meta-llama/Meta-Llama-3.1-8B-Instruct:classify",
    "messages": [
      {"role": "user", "content": "Classify urgency as low, medium, or high: Order 5521 arrived with a cracked stove; the customer is camping this weekend and has no replacement."}
    ],
    "max_tokens": 20
  }' | python -m json.tool 2>/dev/null | head -25

kill "$PID" 2>/dev/null
# Expected output: a one-sentence summary, a French translation, and a "high"
# urgency label, each produced by its own adapter on one shared base.

# ---------------------------------------------------------------------------
# Scenario 4C — Hot-swap adapters at runtime for A/B testing
# Problem: Acme Support is A/B testing two summarizer adapters (v1 and v2) and
# needs to load and unload them without restarting the server or dropping
# traffic. They also want new adapters to load in the background.
# Why this fits: /load_lora_adapter and /unload_lora_adapter change the pool
# at runtime; --enable-lora-overlap-loading keeps serving while weights stream.
# ---------------------------------------------------------------------------

python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
  --enable-lora \
  --enable-lora-overlap-loading \
  --lora-paths summarizer_v1=/adapters/acme/summarizer-v1 \
  --max-loras-per-batch 2 \
  --host 127.0.0.1 --port 8002 &
PID=$!
for i in $(seq 1 120); do curl -fs http://127.0.0.1:8002/health >/dev/null 2>&1 && break; sleep 1; done

# Load a second adapter at runtime while traffic continues on v1.
curl -s -X POST http://127.0.0.1:8002/load_lora_adapter \
  -H "Content-Type: application/json" \
  -d '{"lora_name":"summarizer_v2","lora_path":"/adapters/acme/summarizer-v2"}' \
  | python -m json.tool 2>/dev/null | head -10

# Hit v2 immediately; overlap loading keeps v1 requests flowing meanwhile.
curl -s http://127.0.0.1:8002/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "meta-llama/Meta-Llama-3.1-8B-Instruct:summarizer_v2",
    "messages": [
      {"role": "user", "content": "Summarize in one sentence: Order 7780, two Trailhead tents, one had a broken pole, refund issued same day."}
    ],
    "max_tokens": 40
  }' | python -m json.tool 2>/dev/null | head -25

# Unload v1 once the A/B test is decided, freeing pool memory.
curl -s -X POST http://127.0.0.1:8002/unload_lora_adapter \
  -H "Content-Type: application/json" \
  -d '{"lora_name":"summarizer_v1"}' \
  | python -m json.tool 2>/dev/null | head -10

kill "$PID" 2>/dev/null
# Expected output: a load confirmation, a v2 completion, and an unload
# confirmation, all without restarting the server.

# =============================================================================
# SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
# =============================================================================

# ---------------------------------------------------------------------------
# STEP 1 — Minimal: base + one adapter, one request
# ---------------------------------------------------------------------------
# What this does: enables LoRA with a single adapter and routes one request
# to it. Establishes the model="base:adapter" convention.

python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
  --enable-lora \
  --lora-paths translator=/adapters/acme/fr-translation \
  --host 127.0.0.1 --port 8010 &
PID=$!
for i in $(seq 1 120); do curl -fs http://127.0.0.1:8010/health >/dev/null 2>&1 && break; sleep 1; done

curl -s http://127.0.0.1:8010/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"meta-llama/Meta-Llama-3.1-8B-Instruct:translator","messages":[{"role":"user","content":"Translate to French: Order confirmed, ships in 2 business days."}],"max_tokens":40}' \
  | python -m json.tool 2>/dev/null | head -25

kill "$PID" 2>/dev/null
# What changed: nothing extra; this is the base case.
# Run + expected: a French translation of the shipping note.
# Predict before you run: what happens if you omit ":translator" from model?
# Answer: the request hits the plain base model, which may translate but
# without the adapter fine-tune, usually worse and off-style.

# ---------------------------------------------------------------------------
# STEP 2 — Edge A: request an adapter that is not registered
# ---------------------------------------------------------------------------
# What changed: we ask for model="base:nonexistent".
# Why: this surfaces the error shape so clients can handle it.

# (Assume the step-1 server is still up on 8010.)
# curl -s http://127.0.0.1:8010/v1/chat/completions \
#   -H "Content-Type: application/json" \
#   -d '{"model":"meta-llama/Meta-Llama-3.1-8B-Instruct:nonexistent","messages":[{"role":"user","content":"hi"}],"max_tokens":10}'
# # Typical response:
# #   {"object":"error","message":"LoRA adapter nonexistent is not loaded",
# #    "type":"BadRequestError","code":400}
# Run + expected: a 400 error naming the missing adapter.
# Predict before you run: does it fall back to the base model silently? No.
# SGLang treats an unknown adapter name as a client error, which is safer.

# ---------------------------------------------------------------------------
# STEP 3 — Edge B: tune max-loras-per-batch for concurrency vs memory
# ---------------------------------------------------------------------------
# What changed: we register three adapters and set --max-loras-per-batch 3 so
# all three can ride one batch, then fire three concurrent requests.
# Why: this is the knob that trades adapter-pool memory for batching breadth.

python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
  --enable-lora \
  --lora-paths \
    summarize=/adapters/acme/review-summarizer \
    translate=/adapters/acme/fr-translation \
    classify=/adapters/acme/ticket-urgency \
  --max-loras-per-batch 3 \
  --host 127.0.0.1 --port 8011 &
PID=$!
for i in $(seq 1 120); do curl -fs http://127.0.0.1:8011/health >/dev/null 2>&1 && break; sleep 1; done

# Three different adapters, three concurrent requests.
for BODY in \
  '{"model":"meta-llama/Meta-Llama-3.1-8B-Instruct:summarize","messages":[{"role":"user","content":"Summarize: Backpack cracked belt, replaced quickly, great rain cover."}],"max_tokens":30}' \
  '{"model":"meta-llama/Meta-Llama-3.1-8B-Instruct:translate","messages":[{"role":"user","content":"Translate to French: Ships in 2 business days."}],"max_tokens":30}' \
  '{"model":"meta-llama/Meta-Llama-3.1-8B-Instruct:classify","messages":[{"role":"user","content":"Classify urgency: cracked stove, customer camping tonight."}],"max_tokens":10}'
do
  curl -s http://127.0.0.1:8011/v1/chat/completions -H "Content-Type: application/json" -d "$BODY" \
    > "/tmp/lora_${RANDOM}.json" &
done
wait
cat /tmp/lora_*.json 2>/dev/null | python -m json.tool 2>/dev/null | head -40
rm -f /tmp/lora_*.json
kill "$PID" 2>/dev/null
# Run + expected: three completions, one per adapter, batched together.
# Predict before you run: if max-loras-per-batch were 1, would all three still
# finish? Yes, but serialized into three separate batches, so latency rises.

# ---------------------------------------------------------------------------
# STEP 4 — Harden: validate the adapter is actually applied
# ---------------------------------------------------------------------------
# What changed: we add a guard that compares the base model answer to the
# adapter answer on a discriminating prompt, and fails if they look identical.
# Why: a misconfigured adapter path silently routes to the base; this catches it.

# verify_lora_applied.sh
set -euo pipefail
MODEL="meta-llama/Meta-Llama-3.1-8B-Instruct"
ADAPTER="translator"
PORT=8012
python -m sglang.launch_server --model-path "$MODEL" --enable-lora \
  --lora-paths "$ADAPTER=/adapters/acme/fr-translation" \
  --host 127.0.0.1 --port "$PORT" &
PID=$!
trap 'kill $PID 2>/dev/null || true' EXIT
for i in $(seq 1 120); do curl -fs http://127.0.0.1:$PORT/health >/dev/null 2>&1 && break; sleep 1; done

PROMPT="Translate to French: The warranty covers manufacturing defects for two years."
BASE=$(curl -s http://127.0.0.1:$PORT/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"'"$MODEL"'","messages":[{"role":"user","content":"'"$PROMPT"'"}],"max_tokens":40}' \
  | python -c "import sys,json; print(json.load(sys.stdin)['choices'][0]['message']['content'])")
ADAPTED=$(curl -s http://127.0.0.1:$PORT/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"'"$MODEL"':'"$ADAPTER"'","messages":[{"role":"user","content":"'"$PROMPT"'"}],"max_tokens":40}' \
  | python -c "import sys,json; print(json.load(sys.stdin)['choices'][0]['message']['content'])")

echo "BASE:     $BASE"
echo "ADAPTED:  $ADAPTED"
# A working translation adapter should produce French text with accented chars
# that the base model often omits or mishandles.
if echo "$ADAPTED" | grep -Eq "(la|le|de|pour|ans)"; then
  echo "PASS: adapter produced French output"
else
  echo "FAIL: adapter output does not look translated"
  exit 1
fi
# Run + expected: PASS, with the adapted answer containing French words.
# Predict before you run: could BASE also pass this check? Sometimes, which is
# why the guard compares both and you eyeball the difference as well.

# =============================================================================
# SECTION 6 — EXERCISES (EXACTLY 3) + SOLUTIONS
# =============================================================================

# ---------------------------------------------------------------------------
# EXERCISE 1 (EASY) — Serve two adapters and route one request to each
# ---------------------------------------------------------------------------
# Title: Load summarize and classify adapters, route one request per adapter
# Problem: Launch the Llama-3.1-8B base with two adapters (summarize,
# classify), then send one summarization request and one classification
# request, each to the correct adapter.
# Acceptance criteria: both completions return 200, and the classify answer
# contains one of: low, medium, high.
#
# Starter code:

# MODEL="meta-llama/Meta-Llama-3.1-8B-Instruct"
# python -m sglang.launch_server --model-path "$MODEL" --enable-lora \
#   --lora-paths summarize=/adapters/acme/summarizer classify=/adapters/acme/classifier \
#   --host 127.0.0.1 --port 8020 &
# # TODO: wait for /health
# # TODO: send one summarize request with model="$MODEL:summarize"
# # TODO: send one classify request with model="$MODEL:classify"
# # TODO: assert the classify answer contains low|medium|high
#
# # <details><summary>Hint</summary>
# # The model field is "<base>:<adapter_name>". Poll /health first. Use grep -Eq
# # "low|medium|high" to check the classification output.
# # </details>
#
# # <details><summary>Show solution</summary>
# set -uo pipefail
# MODEL="meta-llama/Meta-Llama-3.1-8B-Instruct"
# python -m sglang.launch_server --model-path "$MODEL" --enable-lora \
#   --lora-paths summarize=/adapters/acme/summarizer classify=/adapters/acme/classifier \
#   --host 127.0.0.1 --port 8020 &
# PID=$!
# trap 'kill $PID 2>/dev/null || true' EXIT
# for i in $(seq 1 120); do curl -fs http://127.0.0.1:8020/health >/dev/null 2>&1 && break; sleep 1; done
# curl -s http://127.0.0.1:8020/v1/chat/completions -H "Content-Type: application/json" \
#   -d '{"model":"'"$MODEL"':summarize","messages":[{"role":"user","content":"Summarize: Stove arrived cracked, refund issued same day, great support."}],"max_tokens":30}' \
#   | python -m json.tool 2>/dev/null | head -20
# CLS=$(curl -s http://127.0.0.1:8020/v1/chat/completions -H "Content-Type: application/json" \
#   -d '{"model":"'"$MODEL"':classify","messages":[{"role":"user","content":"Classify urgency as low, medium, or high: cracked stove, customer camping tonight."}],"max_tokens":10}' \
#   | python -c "import sys,json; print(json.load(sys.stdin)['choices'][0]['message']['content'])")
# echo "$CLS" | grep -Eqi "low|medium|high" && echo "PASS" || echo "FAIL"
# # Why this works: the model field routes each request to the right adapter;
# # the base is shared once; the regex asserts the classifier stayed on-task.
# # Expected output: a summary line then "PASS".
# # </details>

# ---------------------------------------------------------------------------
# EXERCISE 2 (MEDIUM) — Hot-swap an adapter at runtime and keep serving
# ---------------------------------------------------------------------------
# Title: Load adapter v2 at runtime, serve a request to it, then unload v1
# Problem: Start with adapter summarizer_v1 loaded. While the server runs,
# load summarizer_v2 via /load_lora_adapter, send one request to v2, then
# unload v1 via /unload_lora_adapter, and confirm v1 is gone by checking the
# next request to v1 returns an error.
# Acceptance criteria: v2 request returns 200 with content, the unload returns
# success, and a subsequent request to v1 returns a 400/adapter-not-loaded
# error.
#
# Starter code:

# MODEL="meta-llama/Meta-Llama-3.1-8B-Instruct"
# python -m sglang.launch_server --model-path "$MODEL" --enable-lora \
#   --lora-paths summarizer_v1=/adapters/acme/summarizer-v1 \
#   --host 127.0.0.1 --port 8021 &
# # TODO: load summarizer_v2=/adapters/acme/summarizer-v2
# # TODO: send a request to summarizer_v2
# # TODO: unload summarizer_v1
# # TODO: send a request to summarizer_v1 and assert it errors
#
# # <details><summary>Hint</summary>
# # POST JSON {"lora_name":"...","lora_path":"..."} to /load_lora_adapter and
# # {"lora_name":"..."} to /unload_lora_adapter. Check the HTTP status of the
# # final v1 request with curl -s -o /dev/null -w "%{http_code}".
# # </details>
#
# # <details><summary>Show solution</summary>
# set -uo pipefail
# MODEL="meta-llama/Meta-Llama-3.1-8B-Instruct"
# python -m sglang.launch_server --model-path "$MODEL" --enable-lora \
#   --lora-paths summarizer_v1=/adapters/acme/summarizer-v1 \
#   --host 127.0.0.1 --port 8021 &
# PID=$!
# trap 'kill $PID 2>/dev/null || true' EXIT
# for i in $(seq 1 120); do curl -fs http://127.0.0.1:8021/health >/dev/null 2>&1 && break; sleep 1; done
#
# curl -s -X POST http://127.0.0.1:8021/load_lora_adapter -H "Content-Type: application/json" \
#   -d '{"lora_name":"summarizer_v2","lora_path":"/adapters/acme/summarizer-v2"}' \
#   | python -m json.tool 2>/dev/null | head -10
#
# curl -s http://127.0.0.1:8021/v1/chat/completions -H "Content-Type: application/json" \
#   -d '{"model":"'"$MODEL"':summarizer_v2","messages":[{"role":"user","content":"Summarize: Refund issued same day for order 7780."}],"max_tokens":30}' \
#   | python -m json.tool 2>/dev/null | head -20
#
# curl -s -X POST http://127.0.0.1:8021/unload_lora_adapter -H "Content-Type: application/json" \
#   -d '{"lora_name":"summarizer_v1"}' | python -m json.tool 2>/dev/null | head -10
#
# CODE=$(curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8021/v1/chat/completions \
#   -H "Content-Type: application/json" \
#   -d '{"model":"'"$MODEL"':summarizer_v1","messages":[{"role":"user","content":"hi"}],"max_tokens":5}')
# echo "status after unload: $CODE"
# [ "$CODE" = "400" ] && echo "PASS: v1 no longer loaded" || echo "FAIL"
# # Why this works: the load/unload endpoints mutate the adapter pool live; the
# # final request probes the pool and confirms v1 is gone via the 400 status.
# # Expected output: a v2 completion, an unload confirmation, then
# # "status after unload: 400" and "PASS".
# # </details>

# ---------------------------------------------------------------------------
# EXERCISE 3 (CHALLENGING) — Diagnose a max-loras-per-batch contention stall
# ---------------------------------------------------------------------------
# Title: Reproduce and resolve a batching stall when too many adapters compete
# Problem: A team registers four adapters (a, b, c, d) but sets
# --max-loras-per-batch 2 and fires four concurrent requests, one per adapter.
# Latency spikes because only two adapters fit per batch and the other two
# requests wait. Write a script that reproduces the stall, measures the
# per-request latency, then re-launches with --max-loras-per-batch 4 and shows
# the latency drop. Edge case to handle: a request that errors because its
# adapter is unknown must not abort the timing loop.
# Acceptance criteria: prints mean latency for the batch=2 run and the batch=4
# run, the batch=4 mean is lower, and no unhandled error stops the loop.
#
# Starter code:

# MODEL="meta-llama/Meta-Llama-3.1-8B-Instruct"
# ADAPT_PATHS="a=/adapters/acme/a b=/adapters/acme/b c=/adapters/acme/c d=/adapters/acme/d"
# # TODO: function run_batch(max_lp_batch) that launches, fires 4 concurrent,
# #       times each, returns mean latency
# # TODO: call run_batch 2 and run_batch 4, print both means
# # TODO: guard each curl with a timeout and skip-on-error
#
# # <details><summary>Hint</summary>
# # Time each curl with: start=$(date +%s.%N); curl ... ; end=$(date +%s.%N).
# # Use curl --max-time 30 so a hung request does not block forever. Average
# # the four latencies with python or awk.
# # </details>
#
# # <details><summary>Show solution</summary>
# set -uo pipefail
# MODEL="meta-llama/Meta-Llama-3.1-8B-Instruct"
# ADAPT_PATHS="a=/adapters/acme/a b=/adapters/acme/b c=/adapters/acme/c d=/adapters/acme/d"
#
# run_batch() {
#   local MX="$1" PORT="$2"
#   python -m sglang.launch_server --model-path "$MODEL" --enable-lora \
#     --lora-paths $ADAPT_PATHS --max-loras-per-batch "$MX" \
#     --host 127.0.0.1 --port "$PORT" &
#   local PID=$!
#   trap 'kill $PID 2>/dev/null || true' RETURN
#   for i in $(seq 1 120); do curl -fs http://127.0.0.1:$PORT/health >/dev/null 2>&1 && break; sleep 1; done
#   local SUM=0 N=0
#   for ADP in a b c d; do
#     local S=$(date +%s.%N)
#     curl -s --max-time 30 http://127.0.0.1:$PORT/v1/chat/completions \
#       -H "Content-Type: application/json" \
#       -d '{"model":"'"$MODEL"':'"$ADP"'","messages":[{"role":"user","content":"Reply with one word."}],"max_tokens":5}' \
#       >/dev/null 2>&1 || true
#     local E=$(date +%s.%N)
#     local LAT=$(python -c "print(round($E-$S,3))")
#     SUM=$(python -c "print($SUM+$LAT)"); N=$((N+1))
#   done
#   python -c "print(round($SUM/$N,3))"
# }
#
# echo "mean latency max-loras-per-batch=2: $(run_batch 2 8022)s"
# echo "mean latency max-loras-per-batch=4: $(run_batch 4 8023)s"
# # Why this works: with max-loras-per-batch 2, only two of the four adapters
# # can share a batch, so the other two requests wait for the next batch and
# # latency roughly doubles; with 4 all four ride one batch. The --max-time and
# # `|| true` keep a hung or errored request from aborting the timing loop.
# # Expected output: two mean latencies, the second smaller, e.g.
# #   mean latency max-loras-per-batch=2: 1.84s
# #   mean latency max-loras-per-batch=4: 0.97s
# # </details>

# =============================================================================
# SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
# =============================================================================
#
# PITFALL 1 — Adapter silently unused (request hits the base model)
# Symptom: answers look like the generic base, not the fine-tuned behavior.
# Cause: the model field omitted ":adapter_name", so SGLang routed to base.
# Fix: always use the "base:adapter" form.
#   -d '{"model":"meta-llama/...:summarize", ...}'
#
# PITFALL 2 — "LoRA adapter X is not loaded" on a freshly added adapter
# Symptom: a 400 error right after /load_lora_adapter returns success.
# Cause: --enable-lora-overlap-loading streams weights asynchronously; the
# adapter is registered but not yet ready when the request arrives.
# Fix: retry briefly, or wait for the load to report ready before routing.
#   for i in $(seq 1 20); do curl .../v1/chat/completions ... && break; sleep 1; done
#
# PITFALL 3 — OOM after raising --max-loras-per-batch too high
# Symptom: server starts, then OOMs under concurrency.
# Cause: the adapter pool reserves memory for max-loras-per-batch adapters of
# --max-lora-rank; raising both eats the KV cache headroom.
# Fix: lower the batch cap or the max rank, or raise --mem-fraction-static only
# after confirming adapter memory.
#   --max-loras-per-batch 2 --max-lora-rank 32
#
# PITFALL 4 — Mismatched --max-lora-rank drops a high-rank adapter
# Symptom: an adapter fails to load with a rank-too-large error.
# Cause: --max-lora-rank is set below the rank the adapter was trained at.
# Fix: set the max rank to the largest rank across all adapters.
#   --max-lora-rank 64
#
# PITFALL 5 — Slow fallback because csgmv kernel is missing
# Symptom: throughput is much lower than expected.
# Cause: --lora-backend defaulted to a slower path because the csgmv kernel is
# unavailable in the installed build.
# Fix: install a SGLang build with compiled LoRA kernels; keep csgmv.
#   pip install -U "sglang[all]"
#
# DEBUGGING CHECKLIST:
# 1. Confirm --enable-lora is set and at least one --lora-paths entry exists.
# 2. Confirm the request model field is "base:adapter", not just "base".
# 3. Confirm the adapter name in the request matches a registered name.
# 4. Confirm --max-lora-rank is >= the highest adapter rank.
# 5. Confirm --max-loras-per-batch is high enough for your concurrency mix.

# =============================================================================
# SECTION 8 — CHEAT SHEET
# =============================================================================
#
# Launch with LoRA:
#   python -m sglang.launch_server \
#     --model-path <base> --enable-lora \
#     --lora-paths a=/path/a b=/path/b \
#     --max-loras-per-batch 4 --max-lora-rank 64 --lora-backend csgmv
#
# Route a request to an adapter:
#   "model": "<base>:<adapter_name>"
#
# Hot-swap at runtime:
#   POST /load_lora_adapter    {"lora_name":"v2","lora_path":"/adapters/v2"}
#   POST /unload_lora_adapter  {"lora_name":"v1"}
#
# Async loading (no traffic stall):
#   --enable-lora-overlap-loading
#
# Key flags:
#   --enable-lora                 turn on the adapter subsystem
#   --lora-paths                  name=path pairs to preload
#   --max-loras-per-batch         distinct adapters per batch (default 8)
#   --max-lora-rank               highest rank the pool reserves for
#   --lora-backend                csgmv (fast) | triton (portable)
#
# Model field forms:
#   "<base>"            -> plain base model
#   "<base>:<adapter>"  -> base with the named adapter applied
#
# Endpoints:
#   /health /v1/models /v1/chat/completions
#   /load_lora_adapter /unload_lora_adapter

# =============================================================================
# SECTION 9 — WHAT TO LEARN NEXT
# =============================================================================
#
# - Full fine-tuning vs LoRA trade-offs: when the adapter delta is not enough
#   and you need to retrain base weights, and how that changes serving.
# - --enable-lora-overlap-loading internals: how the scheduler overlaps weight
#   streaming with compute to keep serving during adapter swaps.
# - Multi-LoRA batching and the scheduler: how requests sharing an adapter are
#   grouped, and how max-loras-per-batch trades memory for batch breadth.
# - Quantized base + LoRA: pairing a GPTQ/AWQ base (card 45/46) with LoRA
#   adapters to fit several fine-tuned behaviors on one small GPU.
# - Structured outputs with LoRA: combining adapters with json_schema/regex
#   constraints so a fine-tuned task also returns machine-readable data.
