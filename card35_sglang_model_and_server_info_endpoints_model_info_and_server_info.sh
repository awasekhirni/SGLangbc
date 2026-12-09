#!/bin/bash
# =============================================================================
# CARD 35 — SGLang Model and Server Info Endpoints: /model_info and /server_info
# Category:    API - Introspection / Ops
# Skill Level: Beginner
# =============================================================================
#
# ELI5: Ask the server what model it is running and how it is configured -
# the two info endpoints report model metadata and server limits.
#
# Reference: https://docs.sglang.io/docs/basic_usage/native_api
# =============================================================================


# =============================================================================
# SECTION 1 — WHAT ARE THE INFO ENDPOINTS? (ELI5)
# =============================================================================
#
# Picture a restaurant with two signs at the door. The first sign is the
# menu card: it says what KIND of food the kitchen makes (grill or bakery?),
# the name of the chef, whether they offer kids' portions, and the recipe
# version they cook from. The second sign is the kitchen specs sheet: it
# says the kitchen capacity (how many plates it can hold at once), which
# equipment was switched on at open, and the largest single order the line
# can handle. You read the menu card to decide whether you can order what
# you want; you read the specs sheet to know the limits before you place a
# big order.
#
# SGLang is the restaurant. POST /model_info is the menu card: it reports
# model_path, served_model_name, is_generation (true) vs embedding, the
# model_type, preferred_sampling_params, the reasoning_parser and
# tool_call_parser in use, the weight_version, and the disaggregation_mode.
# POST /server_info is the kitchen specs: it reports the CLI arguments the
# server was launched with, the token limits (max_total_num_tokens,
# max_prefill_tokens, context_len), and the memory pool sizes.
#
# Both have older aliases — /get_model_info and /get_server_info — that are
# deprecated; prefer the new names.
#
# So in code, that means: POST to /model_info to learn what the server IS,
# POST to /server_info to learn what the server can HANDLE, and branch your
# client or deployment checks on the fields they return.


# =============================================================================
# SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
# =============================================================================
#
# Without introspection endpoints, a client cannot tell whether a server is a
# chat model or an embedding model until it tries a request and fails, and an
# operator cannot confirm a deploy actually picked up the intended CLI flags
# without grepping the launch command in the process table. Both lead to
# avoidable errors and slow diagnosis.
#
# --- BEFORE: guessing the server's capabilities ---------------------------

# You only know what you launched, not what is actually running:
python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
  --port 30000 &
SERVER_PID=$!
# A client connecting later must GUESS the model name, GUESS whether it is a
# generation or embedding server, and GUESS the max context length. Wrong
# guesses produce 400 errors at request time:
#   curl http://localhost:30000/encode ...   -> 404 (this is a generation server)
# To confirm flags, the operator runs ps and parses the command line by hand.
kill $SERVER_PID 2>/dev/null

# --- AFTER: query the info endpoints for ground truth ---------------------

python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
  --port 30000 &
SERVER_PID=$!
sleep 20
curl -s -X POST http://localhost:30000/model_info | jq '{model_path, is_generation, served_model_name}'
curl -s -X POST http://localhost:30000/server_info | jq '.max_total_num_tokens'
# What improved: the client reads is_generation and routes to /generate or
# /encode accordingly; the operator reads max_total_num_tokens and
# context_len to confirm the deploy matches the plan — no guessing, no ps.
kill $SERVER_PID 2>/dev/null


# =============================================================================
# SECTION 3 — CORE MENTAL MODEL
# =============================================================================
#
# - Both endpoints are POST (not GET), even though they only read state.
#   A bare `curl URL` (GET) returns 405; use `curl -X POST URL`.
# - /model_info answers "what IS this server?" — model identity and parser
#   config. Key fields: model_path, served_model_name, is_generation,
#   embedding, model_type, preferred_sampling_params, reasoning_parser,
#   tool_call_parser, weight_version, disaggregation_mode.
# - /server_info answers "what can this server HANDLE?" — capacity and
#   launch config. Key fields: max_total_num_tokens, max_prefill_tokens,
#   context_len, the CLI args (server_args), and memory pool sizes.
# - is_generation vs embedding is the single most useful field: it tells a
#   client whether to call /generate (and /v1/chat/completions) or /encode
#   (and /v1/embeddings). One boolean, no trial-and-error.
# - /get_model_info and /get_server_info are DEPRECATED aliases for the same
#   data; prefer the new names — the old ones may be removed in a future
#   release.
#
# Two-endpoint mental model:
#
#   "What IS this server?"            "What can it HANDLE?"
#        POST /model_info                  POST /server_info
#             |                                 |
#             v                                 v
#   model_path                            max_total_num_tokens
#   served_model_name                     max_prefill_tokens
#   is_generation / embedding             context_len
#   model_type                            server_args (CLI flags)
#   preferred_sampling_params             memory pool sizes
#   reasoning_parser                      disaggregation config
#   tool_call_parser
#   weight_version
#
# Common misconceptions:
#  1) "They are GET endpoints." WRONG. They are POST; a GET returns 405.
#  2) "/server_info is just the CLI echo." WRONG. It includes DERIVED values
#     like max_total_num_tokens that depend on the GPU and the
#     --mem-fraction-static, not just the CLI flags.
#  3) "The deprecated aliases return different data." WRONG. /get_model_info
#     and /get_server_info return the SAME fields; they are just old names.


# =============================================================================
# SECTION 4 — APPLICATION SCENARIOS (AT LEAST 3)
# ============================================================================

# ---------------------------------------------------------------------------
# Scenario 4A — Client-side capability detection (chat vs. embeddings)
# ---------------------------------------------------------------------------
# Problem: Northwind Search runs ONE SGLang host URL in a config file, but
# the deployment behind it may be a chat model today and an embedding model
# tomorrow. The client must branch at runtime: call /generate for chat, or
# /encode for embeddings — without a trial request that errors out.
#
# Fit: POST /model_info returns is_generation and embedding booleans, so the
# client picks the right endpoint family before sending any workload.

python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
  --port 30000 &
SERVER_PID=$!
sleep 20

IS_GEN=$(curl -s -X POST http://localhost:30000/model_info | jq -r '.is_generation')
echo "is_generation: $IS_GEN"
if [ "$IS_GEN" = "true" ]; then
  echo "routing to /generate (chat/completions)"
  curl -s http://localhost:30000/generate -H "Content-Type: application/json" \
    -d '{"text":"The capital of France is","sampling_params":{"temperature":0,"max_new_tokens":4}}' \
    | jq -r '.text'
else
  echo "routing to /encode (embeddings)"
  curl -s http://localhost:30000/encode -H "Content-Type: application/json" \
    -d '{"text":"The capital of France is"}' | jq '.embedding | length'
fi
kill $SERVER_PID 2>/dev/null
# Expected output:
#   is_generation: true
#   routing to /generate (chat/completions)
#   " Paris"
# The client branched on is_generation, so it never sent an embedding request
# to a generation server (which would 404).


# ---------------------------------------------------------------------------
# Scenario 4B — Verifying server configuration before debugging
# ---------------------------------------------------------------------------
# Problem: Acme Platform got a ticket: "responses are getting cut off at
# 4000 tokens." The engineer suspects the context length or the
# max_total_num_tokens was misconfigured at launch. They need to confirm the
# ACTUAL running values, not the launch command someone claims to have used.
#
# Fit: /server_info reports the derived max_total_num_tokens and context_len,
# and the full server_args, so the engineer compares actual vs. intended.

python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
  --port 30000 \
  --context-length 8192 \
  --mem-fraction-static 0.85 &
SERVER_PID=$!
sleep 20

curl -s -X POST http://localhost:30000/server_info \
  | jq '{max_total_num_tokens, context_len, mem_fraction_static: .server_args.mem_fraction_static}'
# Also dump the parsers in use (debugging tool-call / reasoning issues):
curl -s -X POST http://localhost:30000/model_info \
  | jq '{reasoning_parser, tool_call_parser, weight_version}'
kill $SERVER_PID 2>/dev/null
# Expected output:
#   {
#     "max_total_num_tokens": 104857,
#     "context_len": 8192,
#     "mem_fraction_static": 0.85
#   }
#   {
#     "reasoning_parser": null,
#     "tool_call_parser": null,
#     "weight_version": "default"
#   }
# If context_len had been 4096, that explains the 4000-token cutoff; the
# engineer fixes the launch flag instead of chasing the model.


# ---------------------------------------------------------------------------
# Scenario 4C — Automated deployment check (CI gate)
# ---------------------------------------------------------------------------
# Problem: Globex rolls model servers via a pipeline. A bad rollout (wrong
# model path, embedding flag dropped, context too small) must be caught
# BEFORE traffic shifts. The team wants a CI gate that asserts the live
# server reports the expected model_path, is_generation, and a
# max_total_num_tokens above a floor.
#
# Fit: A Bash gate POSTs to both endpoints, extracts fields with jq, and
# exits non-zero with a distinct code per failure so the pipeline can report
# which assertion failed.

python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
  --port 30000 &
SERVER_PID=$!
sleep 20

EXPECTED_MODEL="meta-llama/Meta-Llama-3.1-8B-Instruct"
TOKEN_FLOOR=80000

MI=$(curl -s -X POST http://localhost:30000/model_info)
SI=$(curl -s -X POST http://localhost:30000/server_info)

MODEL_PATH=$(echo "$MI" | jq -r '.model_path')
IS_GEN=$(echo "$MI" | jq -r '.is_generation')
MAX_TOK=$(echo "$SI" | jq -r '.max_total_num_tokens')

[ "$MODEL_PATH" = "$EXPECTED_MODEL" ] || { echo "FAIL model_path=$MODEL_PATH"; exit 20; }
[ "$IS_GEN" = "true" ]               || { echo "FAIL is_generation=$IS_GEN"; exit 21; }
[ "$MAX_TOK" -ge "$TOKEN_FLOOR" ]    || { echo "FAIL max_total_num_tokens=$MAX_TOK < $TOKEN_FLOOR"; exit 22; }
echo "PASS: model=$MODEL_PATH is_generation=$IS_GEN max_tokens=$MAX_TOK"
kill $SERVER_PID 2>/dev/null
# Expected output:
#   PASS: model=meta-llama/Meta-Llama-3.1-8B-Instruct is_generation=true max_tokens=104857
# Distinct exit codes (20 model, 21 generation flag, 22 token floor) let the
# pipeline name the failing assertion in the rollout report.


# =============================================================================
# SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
# =============================================================================
# We build a deploy-verification gate in four steps.

# ---------------------------------------------------------------------------
# Step 1 — Minimal: POST /model_info and print one field
# ---------------------------------------------------------------------------
# What changed: baseline. Confirm the endpoint answers and read one field.
# Predict before running: will a bare `curl URL` (GET) work, or do you need
# -X POST?

python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
  --port 30000 &
SERVER_PID=$!
sleep 20
curl -s -X POST http://localhost:30000/model_info | jq -r '.served_model_name'
kill $SERVER_PID 2>/dev/null
# Expected output:
#   meta-llama/Meta-Llama-3.1-8B-Instruct
# A GET would have returned 405; the -X POST is required.


# ---------------------------------------------------------------------------
# Step 2 — Edge case A: read capacity from /server_info
# ---------------------------------------------------------------------------
# What changed & why: now read the DERIVED capacity values that depend on the
# GPU and --mem-fraction-static, not the CLI flags alone. This is what tells
# you the real budget.
# Predict: if you relaunch with a smaller --mem-fraction-static, will
# max_total_num_tokens go up or down? (Down — less KV cache memory.)

python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
  --port 30000 \
  --mem-fraction-static 0.85 &
SERVER_PID=$!
sleep 20
curl -s -X POST http://localhost:30000/server_info \
  | jq '{max_total_num_tokens, max_prefill_tokens, context_len}'
kill $SERVER_PID 2>/dev/null
# Expected output:
#   {
#     "max_total_num_tokens": 104857,
#     "max_prefill_tokens": 8192,
#     "context_len": 8192
#   }
# max_total_num_tokens is the KV-cache capacity in tokens — the real budget.


# ---------------------------------------------------------------------------
# Step 3 — Edge case B: branch on is_generation vs embedding
# ---------------------------------------------------------------------------
# What changed & why: use the boolean to pick the right endpoint family
# automatically, so the same client script works against either deployment.
# Predict: against an embedding server, will is_generation be "true" or
# "false"? (false — and embedding will be true.)
export SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=true
python -m sglang.launch_server \
  --model-path Alibaba-NLP/gte-Qwen2-7B-instruct \
  --is-embedding \
  --port 30000 &
SERVER_PID=$!
sleep 20
MI=$(curl -s -X POST http://localhost:30000/model_info)
IS_GEN=$(echo "$MI" | jq -r '.is_generation')
IS_EMB=$(echo "$MI" | jq -r '.embedding')
echo "is_generation=$IS_GEN embedding=$IS_EMB"
if [ "$IS_EMB" = "true" ]; then
  echo "embedding server -> use /encode and /v1/embeddings"
fi
kill $SERVER_PID 2>/dev/null
unset SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION
# Expected output:
#   is_generation=false embedding=true
#   embedding server -> use /encode and /v1/embeddings
# The boolean flipped because --is-embedding was set; the client branches
# without a trial request.


# ---------------------------------------------------------------------------
# Step 4 — Harden: a CI gate asserting model, capability, and token floor
# ---------------------------------------------------------------------------
# What changed & why: production hardening. We assert model_path,
# is_generation, AND a max_total_num_tokens floor, with a distinct exit code
# per failure and a guard that the endpoints themselves answer (non-empty
# JSON). This is the gate a rollout pipeline calls before shifting traffic.
# Predict: if /server_info returns an empty body (server crashed mid-query),
# which guard fires?

set -uo pipefail
PORT=30000
EXPECTED_MODEL="meta-llama/Meta-Llama-3.1-8B-Instruct"
TOKEN_FLOOR=80000

python -m sglang.launch_server \
  --model-path "$EXPECTED_MODEL" --port "$PORT" &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT

# Wait for readiness first (info endpoints answer once the server is up).
for I in $(seq 1 40); do
  [ "$(curl -s -o /dev/null -w "%{http_code}" http://localhost:$PORT/ready)" = "200" ] && break
  sleep 3
done

MI=$(curl -s -X POST http://localhost:$PORT/model_info)
SI=$(curl -s -X POST http://localhost:$PORT/server_info)

# Guard: endpoints must return non-empty JSON.
echo "$MI" | jq -e . >/dev/null || { echo "FAIL: /model_info empty" >&2; exit 30; }
echo "$SI" | jq -e . >/dev/null || { echo "FAIL: /server_info empty" >&2; exit 31; }

MODEL_PATH=$(echo "$MI" | jq -r '.model_path')
IS_GEN=$(echo "$MI" | jq -r '.is_generation')
MAX_TOK=$(echo "$SI" | jq -r '.max_total_num_tokens')

[ "$MODEL_PATH" = "$EXPECTED_MODEL" ] || { echo "FAIL model_path=$MODEL_PATH" >&2; exit 20; }
[ "$IS_GEN" = "true" ]               || { echo "FAIL is_generation=$IS_GEN" >&2; exit 21; }
[ "$MAX_TOK" -ge "$TOKEN_FLOOR" ]    || { echo "FAIL max_total_num_tokens=$MAX_TOK < $TOKEN_FLOOR" >&2; exit 22; }
echo "PASS model=$MODEL_PATH is_generation=$IS_GEN max_tokens=$MAX_TOK"
# Expected output:
#   PASS model=meta-llama/Meta-Llama-3.1-8B-Instruct is_generation=true max_tokens=104857
# Each guard maps a distinct failure to a distinct exit code so the pipeline
# can name the failing assertion in the rollout report.


# =============================================================================
# SECTION 6 — EXERCISES (EXACTLY 3) + SOLUTIONS
# ============================================================================

# ---------------------------------------------------------------------------
# EASY — "Read served_model_name from /model_info"
# ---------------------------------------------------------------------------
# Problem: Northwind IT wants a one-line check that prints the model a live
# server is running. POST to /model_info and print only the served_model_name.
# Acceptance: prints the model name string and nothing else; exits non-zero
# if the endpoint does not return JSON.

# Starter code:
# # TODO: curl -s -X POST http://localhost:30000/model_info
# # TODO: pipe through jq -r '.served_model_name'
# # TODO: exit 1 if the response is not valid JSON

# <details><summary>Hint</summary>
# The endpoint is POST, so include -X POST.
# jq -e . returns non-zero on invalid JSON; use that for the guard.
# </details>

# <details><summary>Show solution</summary>
# RESP=$(curl -s -X POST http://localhost:30000/model_info)
# echo "$RESP" | jq -e . >/dev/null || { echo "ERROR: invalid JSON from /model_info" >&2; exit 1; }
# echo "$RESP" | jq -r '.served_model_name'
#
# Explanation (line by line):
#  curl -s -X POST          -> POST is required; GET returns 405
#  jq -e . >/dev/null       -> validate JSON; exit 1 if malformed
#  jq -r '.served_model_name' -> raw string, no quotes, nothing else printed
#
# Expected output:
#   meta-llama/Meta-Llama-3.1-8B-Instruct
#
# Why this works: /model_info reports the model the server actually loaded,
# so this is ground truth (not the launch command someone claims to have run).
# </details>


# ---------------------------------------------------------------------------
# MEDIUM — "Detect embedding vs generation and branch"
# ---------------------------------------------------------------------------
# Problem: Acme Search has one host URL that may serve a chat model or an
# embedding model. Write a Bash snippet that POSTs to /model_info, reads
# is_generation and embedding, and prints either "USE /generate" or
# "USE /encode" based on the booleans. Exit non-zero if BOTH booleans are
# false (a server that is neither generation nor embedding is misconfigured).
# Acceptance: against a generation server prints "USE /generate"; against an
# embedding server prints "USE /encode"; exits 2 if neither boolean is true.

# Starter code:
# MI=$(curl -s -X POST http://localhost:30000/model_info)
# IS_GEN=$(echo "$MI" | jq -r '.is_generation')
# IS_EMB=$(echo "$MI" | jq -r '.embedding')
# # TODO: if IS_GEN=true -> print USE /generate
# # TODO: elif IS_EMB=true -> print USE /encode
# # TODO: else exit 2

# <details><summary>Hint</summary>
# jq -r outputs the boolean as the string "true" or "false".
# Compare with [ "$IS_GEN" = "true" ].
# A server should be exactly one of generation or embedding.
# </details>

# <details><summary>Show solution</summary>
# MI=$(curl -s -X POST http://localhost:30000/model_info)
# IS_GEN=$(echo "$MI" | jq -r '.is_generation')
# IS_EMB=$(echo "$MI" | jq -r '.embedding')
# if [ "$IS_GEN" = "true" ]; then
#   echo "USE /generate"
# elif [ "$IS_EMB" = "true" ]; then
#   echo "USE /encode"
# else
#   echo "ERROR: server is neither generation nor embedding" >&2
#   exit 2
# fi
#
# Explanation:
#  POST /model_info              -> the only reliable way to read the booleans
#  jq -r '.is_generation'        -> raw "true"/"false" string for shell compare
#  if/elif/else                  -> generation first, embedding second, else fail
#  exit 2                        -> distinct code for the misconfigured case
#
# Expected output (generation server):
#   USE /generate
# Expected output (embedding server):
#   USE /encode
# Expected output (misconfigured, both false):
#   ERROR: server is neither generation nor embedding
#   (exit status 2)
#
# Why this works: is_generation and embedding are mutually exclusive booleans
# that the server sets from the model and the --is-embedding flag, so the
# client branches on ground truth instead of a trial request that would 404.
# </details>


# ---------------------------------------------------------------------------
# CHALLENGING — "CI gate with distinct exit codes and an empty-response guard"
# ---------------------------------------------------------------------------
# Problem: Write a Bash function verify_deploy(URL, EXPECTED_MODEL,
# TOKEN_FLOOR) that (1) waits for /ready=200 up to 120s, (2) POSTs to
# /model_info and /server_info, (3) guards that BOTH responses are valid
# JSON (exit 30 / 31 otherwise), (4) asserts model_path matches EXPECTED_MODEL
# (exit 20), is_generation is true (exit 21), and max_total_num_tokens >=
# TOKEN_FLOOR (exit 23), and (5) prints a PASS line with all three values.
# Handle the error case where jq itself is missing by checking command -v jq
# first and exiting 40 with a clear message.
# Acceptance: prints PASS and exits 0 on a healthy generation server; exits
# 20/21/23/30/31/40 with a named message on each distinct failure.

# Starter code:
# verify_deploy() {
#   URL="$1"; EXPECTED_MODEL="$2"; TOKEN_FLOOR="$3"
#   # TODO: check command -v jq, else exit 40
#   # TODO: wait for /ready=200 up to 120s
#   # TODO: fetch /model_info and /server_info, guard valid JSON (30/31)
#   # TODO: assert model_path (20), is_generation (21), max_total_num_tokens (23)
#   # TODO: print PASS line, exit 0
# }

# <details><summary>Hint</summary>
# command -v jq >/dev/null || { echo "jq missing"; exit 40; }
# Validate JSON with: echo "$RESP" | jq -e . >/dev/null || exit N.
# Compare max_total_num_tokens as an integer with [ "$MAX" -ge "$FLOOR" ].
# </details>

# <details><summary>Show solution</summary>
# set -uo pipefail
# verify_deploy() {
#   URL="$1"; EXPECTED_MODEL="$2"; TOKEN_FLOOR="$3"
#
#   command -v jq >/dev/null || { echo "ERROR: jq not installed" >&2; exit 40; }
#
#   # 1) Wait for readiness (info endpoints answer once the server is up).
#   READY=0
#   for I in $(seq 1 40); do
#     CODE=$(curl -s -o /dev/null -w "%{http_code}" "$URL/ready")
#     [ "$CODE" = "200" ] && { READY=1; break; }
#     sleep 3
#   done
#   [ "$READY" = "1" ] || { echo "ERROR: server never became ready" >&2; exit 5; }
#
#   # 2) Fetch and guard valid JSON.
#   MI=$(curl -s -X POST "$URL/model_info")
#   SI=$(curl -s -X POST "$URL/server_info")
#   echo "$MI" | jq -e . >/dev/null || { echo "FAIL: /model_info empty/invalid" >&2; exit 30; }
#   echo "$SI" | jq -e . >/dev/null || { echo "FAIL: /server_info empty/invalid" >&2; exit 31; }
#
#   # 3) Assertions with distinct exit codes.
#   MODEL_PATH=$(echo "$MI" | jq -r '.model_path')
#   IS_GEN=$(echo "$MI"    | jq -r '.is_generation')
#   MAX_TOK=$(echo "$SI"   | jq -r '.max_total_num_tokens')
#
#   [ "$MODEL_PATH" = "$EXPECTED_MODEL" ] || { echo "FAIL model_path=$MODEL_PATH" >&2; exit 20; }
#   [ "$IS_GEN" = "true" ]               || { echo "FAIL is_generation=$IS_GEN" >&2; exit 21; }
#   [ "$MAX_TOK" -ge "$TOKEN_FLOOR" ]    || { echo "FAIL max_total_num_tokens=$MAX_TOK < $TOKEN_FLOOR" >&2; exit 23; }
#
#   echo "PASS model=$MODEL_PATH is_generation=$IS_GEN max_tokens=$MAX_TOK"
#   exit 0
# }
#
# # Example call:
# verify_deploy http://localhost:30000 meta-llama/Meta-Llama-3.1-8B-Instruct 80000
#
# Explanation:
#  command -v jq                       -> fail fast (exit 40) if the parser is absent
#  /ready wait loop                    -> info endpoints only answer once the server is up
#  jq -e . guard                       -> empty/invalid JSON is a distinct failure (30/31)
#  model_path / is_generation / tokens -> three assertions, three exit codes (20/21/23)
#  PASS line + exit 0                  -> the pipeline only proceeds on a clean pass
#
# Expected output (healthy server):
#   PASS model=meta-llama/Meta-Llama-3.1-8B-Instruct is_generation=true max_tokens=104857
#
# Token-floor failure:
#   FAIL max_total_num_tokens=40960 < 80000
#   (exit status 23)
#
# Empty-response failure (server crashed mid-query):
#   FAIL: /server_info empty/invalid
#   (exit status 31)
#
# Missing-jq failure:
#   ERROR: jq not installed
#   (exit status 40)
#
# Why this works: each distinct failure mode gets a distinct exit code, so a
# rollout pipeline can name the failing assertion in its report instead of a
# generic "deploy failed"; the readiness wait and JSON guards catch the
# transient cases (server still booting, server crashed mid-query) that a
# naive assertion-only check would misreport as a wrong model.
# </details>


# =============================================================================
# SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
# =============================================================================
#
# Pitfall 1 — Using GET instead of POST
#   Symptom: 405 Method Not Allowed.
#   Cause:   the info endpoints are POST-only.
#   Fix:     add -X POST:
#            curl -s -X POST http://localhost:30000/model_info
#
# Pitfall 2 — Using the deprecated /get_model_info, /get_server_info aliases
#   Symptom: works today, breaks on a future upgrade.
#   Cause:   the get_* names are deprecated and may be removed.
#   Fix:     use /model_info and /server_info.
#
# Pitfall 3 — Assuming max_total_num_tokens equals the CLI context length
#   Symptom: budget calculations are off by a large factor.
#   Cause:   max_total_num_tokens is the KV-cache CAPACITY (depends on GPU +
#            --mem-fraction-static), not the per-request context length.
#   Fix:     read both: context_len for per-request limit, max_total_num_tokens
#            for the whole-server budget.
#
# Pitfall 4 — Comparing served_model_name to a display name
#   Symptom: assertion fails even though the right model is loaded.
#   Cause:   served_model_name can be overridden by --served-model-name and may
#            differ from model_path.
#   Fix:     assert on model_path for "what weights are loaded"; assert on
#            served_model_name only if you set --served-model-name deliberately.
#
# Pitfall 5 — Querying before the server is ready
#   Symptom: curl returns empty or a 503-bearing body; jq fails.
#   Cause:   the info endpoints answer only once the server is up.
#   Fix:     wait for /ready=200 first (see Card 34), then POST /model_info.
#
# Debugging checklist (run in order):
#   [ ] 1. Did you use -X POST (not a bare GET)?
#   [ ] 2. Is the server ready? curl /ready -> 200.
#   [ ] 3. Is the response valid JSON? `echo "$RESP" | jq -e .` exits 0.
#   [ ] 4. Are you using /model_info and /server_info (not the get_* aliases)?
#   [ ] 5. Are you comparing model_path (weights) vs served_model_name (display)?


# =============================================================================
# SECTION 8 — CHEAT SHEET
# =============================================================================
#
# What IS this server?      POST /model_info
#   model_path, served_model_name, is_generation, embedding, model_type,
#   preferred_sampling_params, reasoning_parser, tool_call_parser,
#   weight_version, disaggregation_mode
#
# What can it HANDLE?       POST /server_info
#   max_total_num_tokens, max_prefill_tokens, context_len,
#   server_args (the CLI flags), memory pool sizes
#
# Both are POST (GET -> 405). Deprecated aliases: /get_model_info, /get_server_info.
#
# Quick reads (jq required):
#   curl -s -X POST http://localhost:30000/model_info  | jq '{model_path, is_generation, served_model_name}'
#   curl -s -X POST http://localhost:30000/server_info | jq '.max_total_num_tokens'
#   curl -s -X POST http://localhost:30000/model_info  | jq '{reasoning_parser, tool_call_parser}'
#
# Branch client on capability:
#   IS_GEN=$(curl -s -X POST http://localhost:30000/model_info | jq -r '.is_generation')
#   [ "$IS_GEN" = "true" ] && echo "USE /generate" || echo "USE /encode"
#
# CI gate exit codes (suggested):
#   40 jq missing | 5 never ready | 30/31 empty JSON | 20 model | 21 generation | 23 token floor
#
# Remember: max_total_num_tokens = whole-server KV budget; context_len = per-request limit.
#
# Reference: https://docs.sglang.io/docs/basic_usage/native_api


# =============================================================================
# SECTION 9 — WHAT TO LEARN NEXT
# =============================================================================
#
# 1. preferred_sampling_params: the per-model defaults /model_info advertises
#    (e.g., a reasoning model may prefer temperature 0.6), and how to honor
#    them client-side.
# 2. reasoning_parser and tool_call_parser fields (Cards 15/16): how the
#    parser names reported here map to structured output and tool-call parsing.
# 3. --mem-fraction-static and KV cache sizing (Card 08): the lever that
#    drives the max_total_num_tokens value /server_info reports.
# 4. /ready and /health (Card 34): the readiness gate you should wait on
#    BEFORE querying the info endpoints, so they always answer.
# 5. disaggregated serving: the disaggregation_mode field in /model_info and
#    how prefill/decode split across nodes changes the server_info capacity.
