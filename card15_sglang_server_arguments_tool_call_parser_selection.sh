#!/bin/bash
# =============================================================================
# CARD 15 — SGLang Server Arguments: Tool Call Parser Selection
# Category: Tool Calling - Configuration
# Skill Level: Beginner
# =============================================================================

# =============================================================================
# SECTION 1 — WHAT IS A TOOL CALL PARSER? (ELI5)
# =============================================================================
# Imagine you receive a letter written in French, but you only speak English. To
# understand it, you need a translator who knows French. If you hand the letter
# to a Spanish translator by mistake, you get nonsense — the words look similar
# but the meaning is completely wrong.
#
# When a language model wants to call a tool (like a calculator or a web
# search), it writes that request in its OWN style of text. Different model
# families write tool calls differently — one writes XML tags, another writes
# Python-like code, another writes a special JSON shape. The server needs to
# read that text and pull out a clean, structured tool call (name + arguments).
#
# The tool call parser is the translator. --tool-call-parser tells SGLang which
# "language" your specific model writes tool calls in. Pick the right one and
# tool calls come out clean; pick the wrong one and you get malformed calls or
# nothing at all.
#
# So in code, that means when you launch the server you pass
# --tool-call-parser matching your model family (e.g., qwen25 for Qwen2.5).

# =============================================================================
# SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
# =============================================================================
# Without matching the parser to the model, the server cannot extract tool calls
# reliably. The model emits its native tool-call text, but the parser expects a
# different format, so tool_calls comes back empty, half-parsed, or with garbled
# argument JSON. Apps then fail silently — the tool never runs.

# --- BEFORE: wrong parser (or none) for a Qwen2.5 model ----------------------
# python -m sglang.launch_server \
#   --model-path Qwen/Qwen2.5-7B-Instruct
#   # no --tool-call-parser set -> default parser cannot read Qwen's tool format
#
# # Client sends a request with tools:
# curl -s http://localhost:30000/v1/chat/completions -H 'Content-Type: application/json' -d '{
#   "model": "Qwen/Qwen2.5-7B-Instruct",
#   "messages": [{"role":"user","content":"What is 12 * 7?"}],
#   "tools": [{"type":"function","function":{"name":"calculator","parameters":{}}}]
# }' | jq '.choices[0].message.tool_calls'
# # -> null   (the model tried to call calculator, but parsing failed)

# --- AFTER: matching parser for the model family ----------------------------
python -m sglang.launch_server \
  --model-path Qwen/Qwen2.5-7B-Instruct \
  --tool-call-parser qwen25
# Now the same request returns a clean tool_calls array the app can execute.

# What improved: the parser matches the model's native tool-call format, so
# structured tool calls are extracted correctly and apps can act on them.

# =============================================================================
# SECTION 3 — CORE MENTAL MODEL
# =============================================================================
# - The model outputs raw text; the parser converts that text into a structured
#   tool_calls list (name + JSON arguments) before the response is returned.
# - --tool-call-parser is a SERVER-LAUNCH flag, not a per-request flag: you pick
#   it once when starting the server, and it applies to all requests on that
#   server.
# - Each parser name targets a model family's trained tool-call format:
#     qwen25    -> Qwen2.5 / Qwen2.5-Instruct family
#     pythonic  -> models trained to emit Python-style function calls
#     deepseek  -> DeepSeek tool-call format
#     mistral   -> Mistral / Mixtral tool-call format
# - Mismatching parser and model is the #1 cause of empty tool_calls.
#
#   client request (tools=[...])
#        |
#        v
#   sglang server  --[model generates raw text]---> raw tool-call string
#        |                                              |
#        |                                     --tool-call-parser=qwen25
#        |                                              v
#        |                                   [parser extracts structured call]
#        v                                              |
#   response.choices[0].message.tool_calls  <-----------+
#
# Common misconceptions:
# 1) "The parser is chosen per request." No — it is a server launch flag; all
#    requests to that server instance use the same parser.
# 2) "Any parser works with any model." No — each parser expects a specific
#    output format the model was trained to produce; mismatch => empty/garbled.
# 3) "Without tools in the request, the parser errors." No — if the request has
#    no tools, the parser has nothing to extract; normal text is returned.

# =============================================================================
# SECTION 4 — APPLICATION SCENARIOS
# =============================================================================

# -----------------------------------------------------------------------------
# Scenario 1 — Data Processing: Acme finance calculator bot (Qwen2.5)
# -----------------------------------------------------------------------------
# Problem: Acme Finance runs an internal bot that answers expense questions by
# calling a `calculator` tool for arithmetic. They host Qwen2.5-7B-Instruct
# on-prem. Requests return empty tool_calls because the default parser cannot
# read Qwen's tool format.
# Why this concept fits: --tool-call-parser qwen25 matches the Qwen2.5 family
# exactly, so tool calls parse cleanly.
# Launch the server (run in a separate terminal or background):
python -m sglang.launch_server \
  --model-path Qwen/Qwen2.5-7B-Instruct \
  --tool-call-parser qwen25 \
  --port 30000 &
# Give it a moment to load, then send a tool-calling request:
sleep 5
curl -s http://localhost:30000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen/Qwen2.5-7B-Instruct",
    "messages": [{"role": "user", "content": "What is 12 * 7 using the calculator?"}],
    "tools": [{
      "type": "function",
      "function": {
        "name": "calculator",
        "description": "Evaluate a math expression.",
        "parameters": {"type": "object", "properties": {"expr": {"type": "string"}}, "required": ["expr"]}
      }
    }]
  }' | jq '.choices[0].message.tool_calls'
# Expected output (illustrative):
# [
#   {
#     "id": "call_abc123",
#     "type": "function",
#     "function": {"name": "calculator", "arguments": "{\"expr\": \"12 * 7\"}"}
#   }
# ]

# -----------------------------------------------------------------------------
# Scenario 2 — Web/API: Acme support router with Mistral function calling
# -----------------------------------------------------------------------------
# Problem: Acme Support serves a chat widget that routes queries to a
# `search_kb` tool. The team standardized on Mistral-7B-Instruct for EU data
# residency. Without the mistral parser, the model's tool-call tokens leak into
# the visible reply and tool_calls is null.
# Why this concept fits: --tool-call-parser mistral reads Mistral's native
# format, hiding the raw tokens and returning clean tool_calls.
python -m sglang.launch_server \
  --model-path mistralai/Mistral-7B-Instruct-v0.3 \
  --tool-call-parser mistral \
  --port 30001 &
sleep 5
curl -s http://localhost:30001/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "mistralai/Mistral-7B-Instruct-v0.3",
    "messages": [{"role": "user", "content": "Find KB articles about export timeouts."}],
    "tools": [{
      "type": "function",
      "function": {
        "name": "search_kb",
        "description": "Search Acme knowledge base.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}
      }
    }]
  }' | jq '{tool_calls: .choices[0].message.tool_calls, content: .choices[0].message.content}'
# Expected output (illustrative):
# {"tool_calls": [{"id":"call_1","type":"function","function":{"name":"search_kb","arguments":"{\"query\":\"export timeouts\"}"}}], "content": null}

# -----------------------------------------------------------------------------
# Scenario 3 — CLI/automation: pick parser from a model registry and launch
# -----------------------------------------------------------------------------
# Problem: A CLI deploy script launches servers for several Acme models and must
# pick the right parser per model without editing the script each time. The team
# keeps a small registry mapping model family -> parser.
# Why this concept fits: a bash function maps the model path to a parser name
# and passes it to the launcher, so deploys are repeatable.
# Model -> parser registry (extend as new families are added).
declare -A PARSER_FOR_MODEL=(
  ["Qwen/Qwen2.5-7B-Instruct"]="qwen25"
  ["Qwen/Qwen2.5-14B-Instruct"]="qwen25"
  ["mistralai/Mistral-7B-Instruct-v0.3"]="mistral"
  ["deepseek-ai/DeepSeek-V2-Chat"]="deepseek"
  ["meta-llama/Meta-Llama-3.1-8B-Instruct"]="pythonic"
)

launch_with_parser() {
  local model_path="$1"
  local port="${2:-30000}"
  # Look up the parser; fail fast with a clear message if the model is unknown.
  local parser="${PARSER_FOR_MODEL[$model_path]}"
  if [[ -z "$parser" ]]; then
    echo "[error] no parser registered for model: $model_path" >&2
    echo "[hint]   add it to PARSER_FOR_MODEL, or pass --tool-call-parser manually." >&2
    return 1
  fi
  echo "[launch] model=$model_path parser=$parser port=$port"
  python -m sglang.launch_server \
    --model-path "$model_path" \
    --tool-call-parser "$parser" \
    --port "$port"
}

# Example deploy for the Acme support router (uncomment to run):
# launch_with_parser "Qwen/Qwen2.5-7B-Instruct" 30000
# Expected output when called with an unknown model:
#   [error] no parser registered for model: some/unknown-model
#   [hint]   add it to PARSER_FOR_MODEL, or pass --tool-call-parser manually.

# =============================================================================
# SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
# =============================================================================
# We build an Acme tool-calling server launch script incrementally.

# -----------------------------------------------------------------------------
# Step 1 — minimal working server launch with a parser
# -----------------------------------------------------------------------------
# Goal: start a Qwen2.5 server with the matching parser.
python -m sglang.launch_server \
  --model-path Qwen/Qwen2.5-7B-Instruct \
  --tool-call-parser qwen25 \
  --port 30000
# What changed: minimal launch with the single most important flag.
# Run: bash card15_*.sh   (this blocks; in practice run in its own terminal)
# Expected: server logs show "The server is fired up and ready to roll".
# Predict before you run: if you omit --tool-call-parser, will the server start?
# (Yes — it starts, but tool calls from Qwen will not parse.)

# -----------------------------------------------------------------------------
# Step 2 — add feature A: send a tool-calling request and verify parsing
# -----------------------------------------------------------------------------
# After launch, send a request with tools and assert tool_calls is non-null.
# (Assumes the server from Step 1 is running on :30000.)
RESP=$(curl -s http://localhost:30000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen/Qwen2.5-7B-Instruct",
    "messages": [{"role": "user", "content": "Use the calculator to compute 9 * 13."}],
    "tools": [{
      "type": "function",
      "function": {
        "name": "calculator",
        "description": "Evaluate a math expression.",
        "parameters": {"type": "object", "properties": {"expr": {"type": "string"}}, "required": ["expr"]}
      }
    }]
  }')
# Extract the tool_calls array; jq -e exits non-zero if the result is null/false.
echo "$RESP" | jq -e '.choices[0].message.tool_calls | length > 0' \
  && echo "[ok] tool_calls parsed" \
  || echo "[fail] no tool_calls — check your parser"
# What changed: a verification step that proves the parser works end-to-end.
# Run: after the server is up, run this block.
# Expected: [ok] tool_calls parsed
# Predict before you run: what prints if you launched with the wrong parser?
# ([fail] no tool_calls — check your parser)

# -----------------------------------------------------------------------------
# Step 3 — add feature B: also pass --tool-call-parser for a second model
# -----------------------------------------------------------------------------
# Show that the same script pattern works for a different family (Mistral).
python -m sglang.launch_server \
  --model-path mistralai/Mistral-7B-Instruct-v0.3 \
  --tool-call-parser mistral \
  --port 30001
# Then verify the same way against :30001.
RESP=$(curl -s http://localhost:30001/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "mistralai/Mistral-7B-Instruct-v0.3",
    "messages": [{"role": "user", "content": "Search the KB for refund policy."}],
    "tools": [{
      "type": "function",
      "function": {
        "name": "search_kb",
        "description": "Search Acme knowledge base.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}
      }
    }]
  }')
echo "$RESP" | jq -e '.choices[0].message.tool_calls | length > 0' \
  && echo "[ok] mistral tool_calls parsed" \
  || echo "[fail] no tool_calls for mistral"
# What changed: demonstrates the parser flag is model-specific; mistral parser
# for the Mistral model. Run: with the :30001 server up.
# Expected: [ok] mistral tool_calls parsed
# Predict before you run: would qwen25 parser work on Mistral? (No — different
# format; you'd get [fail].)

# -----------------------------------------------------------------------------
# Step 4 — refactor / harden: registry-driven launch + readiness wait
# -----------------------------------------------------------------------------
# Centralize the model->parser mapping, wait for the server health endpoint
# before sending requests, and validate args.
declare -A PARSER_REGISTRY=(
  ["Qwen/Qwen2.5-7B-Instruct"]="qwen25"
  ["mistralai/Mistral-7B-Instruct-v0.3"]="mistral"
  ["deepseek-ai/DeepSeek-V2-Chat"]="deepseek"
  ["meta-llama/Meta-Llama-3.1-8B-Instruct"]="pythonic"
)

wait_for_health() {
  local url="http://localhost:$1/health"
  for _ in $(seq 1 30); do           # up to ~30 seconds
    if curl -sf "$url" >/dev/null 2>&1; then
      echo "[ready] $url"
      return 0
    fi
    sleep 1
  done
  echo "[error] server not ready at $url after 30s" >&2
  return 1
}

deploy_model() {
  local model_path="$1"
  local port="${2:-30000}"
  if [[ -z "$model_path" ]]; then
    echo "[error] model_path is required" >&2; return 1
  fi
  local parser="${PARSER_REGISTRY[$model_path]}"
  if [[ -z "$parser" ]]; then
    echo "[error] no parser registered for: $model_path" >&2
    echo "[hint]   add it to PARSER_REGISTRY." >&2
    return 1
  fi
  echo "[launch] $model_path with --tool-call-parser $parser on :$port"
  python -m sglang.launch_server \
    --model-path "$model_path" \
    --tool-call-parser "$parser" \
    --port "$port" &
  local srv_pid=$!
  wait_for_health "$port" || return 1
  echo "[pid] $srv_pid"
}

# Example (uncomment to deploy):
# deploy_model "Qwen/Qwen2.5-7B-Instruct" 30000
# Expected output:
# [launch] Qwen/Qwen2.5-7B-Instruct with --tool-call-parser qwen25 on :30000
# [ready] http://localhost:30000/health
# [pid] 12345
# Predict before you run: what happens with an unknown model?
# ([error] no parser registered for: ... and a hint to extend the registry.)

# =============================================================================
# SECTION 6 — EXERCISES + SOLUTIONS
# =============================================================================

# -----------------------------------------------------------------------------
# Exercise 1 (EASY) — Launch Qwen2.5 with the correct parser
# -----------------------------------------------------------------------------
# Title: Start a Qwen server that can parse tool calls
# Problem: Write a one-block launch command that starts Qwen/Qwen2.5-7B-Instruct
# on port 30000 with the parser that matches its family.
# Acceptance criteria:
#   - uses --tool-call-parser with the value matching Qwen2.5
#   - sets --port 30000
#
# Starter code:
# python -m sglang.launch_server \
#   --model-path Qwen/Qwen2.5-7B-Instruct \
#   # TODO: add the parser flag for Qwen2.5 \
#   --port 30000
#
# # <details><summary>Hint</summary>
# # Hint 1: the Qwen2.5 family parser name is qwen25.
# # Hint 2: the flag is --tool-call-parser (kebab-case).
# # Hint 3: place the flag before --port.
# # </details>

# <details><summary>Show solution</summary>
python -m sglang.launch_server \
  --model-path Qwen/Qwen2.5-7B-Instruct \
  --tool-call-parser qwen25 \
  --port 30000
# Expected: server logs end with "The server is fired up and ready to roll",
# and tool-calling requests on :30000 return a populated tool_calls array.
# Line-by-line:
#  --model-path: which weights to load.
#  --tool-call-parser qwen25: tells the server to parse Qwen2.5's tool format.
#  --port 30000: the port clients will hit.
# Why this works: qwen25 is the parser trained to read Qwen2.5's native tool-call
# text, so structured tool calls are extracted before the response is returned.
# </details>

# -----------------------------------------------------------------------------
# Exercise 2 (MEDIUM) — Verify tool parsing with a curl + jq assertion
# -----------------------------------------------------------------------------
# Title: Prove the parser works end-to-end
# Problem: After launching Qwen2.5 with --tool-call-parser qwen25 on :30000,
# send a tool-calling request for a `get_weather(city)` tool and assert (with
# jq -e) that tool_calls has at least one entry. Print [ok] or [fail].
# Acceptance criteria:
#   - request includes a tools array with get_weather
#   - uses jq -e to assert tool_calls length > 0
#   - prints [ok] tool_calls parsed on success, [fail] otherwise
#
# Starter code:
# RESP=$(curl -s http://localhost:30000/v1/chat/completions \
#   -H 'Content-Type: application/json' \
#   -d '{ ... # TODO: model, messages, tools with get_weather }')
# # TODO: assert and print [ok]/[fail]
#
# # <details><summary>Hint</summary>
# # Hint 1: tools[].function.name = "get_weather", parameters has "city".
# # Hint 2: jq -e '.choices[0].message.tool_calls | length > 0' exits non-zero on null.
# # Hint 3: chain with && echo "[ok]..." || echo "[fail]...".
# # </details>

# <details><summary>Show solution</summary>
RESP=$(curl -s http://localhost:30000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen/Qwen2.5-7B-Instruct",
    "messages": [{"role": "user", "content": "What is the weather in Seattle?"}],
    "tools": [{
      "type": "function",
      "function": {
        "name": "get_weather",
        "description": "Get current weather for a city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
      }
    }]
  }')
echo "$RESP" | jq -e '.choices[0].message.tool_calls | length > 0' >/dev/null \
  && echo "[ok] tool_calls parsed" \
  || echo "[fail] no tool_calls — check parser"
echo "$RESP" | jq '.choices[0].message.tool_calls'
# Expected output:
# [ok] tool_calls parsed
# [{"id":"call_x","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Seattle\"}"}}]
# Line-by-line:
#  curl -s: silent POST to the chat completions endpoint.
#  tools=[...]: advertises get_weather so the model can choose to call it.
#  jq -e '... | length > 0': exits non-zero if tool_calls is null/empty.
#  &&/||: prints the matching verdict.
# Why this works: with the qwen25 parser active, the model's native tool-call
# text is converted into a structured tool_calls array, so length > 0 holds.
# </details>

# -----------------------------------------------------------------------------
# Exercise 3 (CHALLENGING) — Registry-driven launch + readiness + unknown-model guard
# -----------------------------------------------------------------------------
# Title: Robust deploy script with parser lookup and health wait
# Problem: Write a bash script with: (1) a PARSER_REGISTRY mapping four model
# paths to parsers (qwen25, mistral, deepseek, pythonic); (2) a deploy_model
# function that fails fast with a clear message if the model is not in the
# registry; (3) a wait_for_health function that polls /health up to 30s; (4)
# launch the server in the background, wait for health, and print the PID. Handle
# the edge case where the port is already in use by detecting a non-zero launch
# exit and reporting it.
# Acceptance criteria:
#   - unknown model prints "[error] no parser registered for: <model>" and returns 1
#   - empty model_path prints "[error] model_path is required" and returns 1
#   - health wait prints "[ready]" on success, "[error] not ready" on timeout
#   - returns the server PID on success
#
# Starter code:
# declare -A PARSER_REGISTRY=( ... )   # TODO: four entries
# wait_for_health() { ... }            # TODO: poll /health up to 30s
# deploy_model() { ... }               # TODO: validate, look up parser, launch, wait, print PID
# # TODO: call deploy_model on a registered and an unregistered model
#
# # <details><summary>Hint</summary>
# # Hint 1: declare -A PARSER_REGISTRY=(["Qwen/Qwen2.5-7B-Instruct"]="qwen25" ...).
# # Hint 2: [[ -z "$model_path" ]] -> error; [[ -z "${PARSER_REGISTRY[$model_path]}" ]] -> error.
# # Hint 3: launch in background with &, capture $!, then wait_for_health.
# # </details>

# <details><summary>Show solution</summary>
declare -A PARSER_REGISTRY=(
  ["Qwen/Qwen2.5-7B-Instruct"]="qwen25"
  ["mistralai/Mistral-7B-Instruct-v0.3"]="mistral"
  ["deepseek-ai/DeepSeek-V2-Chat"]="deepseek"
  ["meta-llama/Meta-Llama-3.1-8B-Instruct"]="pythonic"
)

wait_for_health() {
  local port="$1"
  local url="http://localhost:${port}/health"
  for _ in $(seq 1 30); do
    if curl -sf "$url" >/dev/null 2>&1; then
      echo "[ready] $url"; return 0
    fi
    sleep 1
  done
  echo "[error] server not ready at $url after 30s" >&2
  return 1
}

deploy_model() {
  local model_path="$1"
  local port="${2:-30000}"
  if [[ -z "$model_path" ]]; then
    echo "[error] model_path is required" >&2; return 1
  fi
  local parser="${PARSER_REGISTRY[$model_path]}"
  if [[ -z "$parser" ]]; then
    echo "[error] no parser registered for: $model_path" >&2
    echo "[hint]   add it to PARSER_REGISTRY." >&2
    return 1
  fi
  # Detect a port already in use before launching.
  if curl -sf "http://localhost:${port}/health" >/dev/null 2>&1; then
    echo "[error] port ${port} already serving a server" >&2; return 1
  fi
  echo "[launch] $model_path --tool-call-parser $parser on :${port}"
  python -m sglang.launch_server \
    --model-path "$model_path" \
    --tool-call-parser "$parser" \
    --port "$port" &
  local srv_pid=$!
  if ! wait_for_health "$port"; then
    echo "[error] launch failed; killing pid $srv_pid" >&2
    kill "$srv_pid" 2>/dev/null
    return 1
  fi
  echo "[pid] $srv_pid"
}

# Registered model (uncomment to actually deploy):
# deploy_model "Qwen/Qwen2.5-7B-Instruct" 30000
# Expected output:
# [launch] Qwen/Qwen2.5-7B-Instruct --tool-call-parser qwen25 on :30000
# [ready] http://localhost:30000/health
# [pid] 4242

# Edge case: unknown model
deploy_model "some/unknown-model" 30002
# Expected output:
# [error] no parser registered for: some/unknown-model
# [hint]   add it to PARSER_REGISTRY.

# Edge case: empty model
deploy_model "" 30003
# Expected output:
# [error] model_path is required
# Line-by-line:
#  declare -A PARSER_REGISTRY: bash associative array, model path -> parser.
#  wait_for_health: polls /health once per second, up to 30 tries.
#  deploy_model: validates inputs, looks up parser, detects an already-used
#    port, launches in the background, waits for health, and prints the PID.
#  kill on failure: cleans up the background process if health never comes up.
# Why this works: the registry centralizes the model->parser mapping so deploys
# are repeatable, the health wait avoids sending requests to a half-loaded
# server, and the guards surface configuration errors clearly instead of failing
# silently with empty tool_calls.
# </details>

# =============================================================================
# SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
# =============================================================================
# Pitfall 1
#   Symptom: tool_calls is always null, but the model clearly tried to call a tool.
#   Cause: parser does not match the model family (e.g., default parser on Qwen).
#   Fix:
#     python -m sglang.launch_server --model-path Qwen/Qwen2.5-7B-Instruct \
#       --tool-call-parser qwen25
#
# Pitfall 2
#   Symptom: "unknown tool call parser" error at launch.
#   Cause: typo in the parser name (e.g., "qwen2.5" instead of "qwen25").
#   Fix: use the exact registered name: qwen25, pythonic, deepseek, mistral.
#
# Pitfall 3
#   Symptom: tool_calls arguments are malformed JSON the app cannot parse.
#   Cause: a parser that is close-but-wrong (e.g., pythonic on a model that
#          emits JSON-style calls) partially extracts but corrupts arguments.
#   Fix: switch to the parser named for your model family.
#
# Pitfall 4
#   Symptom: changing the parser does not seem to take effect.
#   Cause: you edited the launch command but restarted against a cached/old
#          server process on the same port.
#   Fix: kill the old server first: pkill -f "sglang.launch_server" ; then relaunch.
#
# Pitfall 5
#   Symptom: requests without tools still seem to invoke the parser and slow down.
#   Cause: misdiagnosis — if no tools are in the request, the parser is a no-op;
#          check the actual latency cause (model size, batch, hardware).
#   Fix: confirm with a no-tools baseline request before blaming the parser.
#
# Alternative approach note: if your model emits a non-standard format not
# covered by a built-in parser, you can post-process the raw content yourself
# client-side, but matching a built-in parser is the primary, supported path.
#
# Debugging checklist (5 items):
#   1) Does --tool-call-parser match the model family you loaded?
#   2) Is the parser name spelled exactly (qwen25, not qwen2.5)?
#   3) Did you restart the server (old process not still bound to the port)?
#   4) Does the request actually include a tools array?
#   5) Does jq show tool_calls populated, or is content leaking raw tool tokens?

# =============================================================================
# SECTION 8 — CHEAT SHEET
# =============================================================================
# --tool-call-parser <name>        # SERVER launch flag (not per-request)
# qwen25                            # Qwen2.5 / Qwen2.5-Instruct family
# pythonic                          # Python-style function-call emitters
# deepseek                          # DeepSeek tool-call format
# mistral                           # Mistral / Mixtral family
# --model-path <path>              # weights to load
# --port <n>                       # port to serve on
# /v1/chat/completions             # OpenAI-compatible endpoint
# request "tools": [...]           # advertise tools so the model can call them
# .choices[0].message.tool_calls   # parsed structured tool calls
# jq -e '... | length > 0'         # assert tool_calls is populated
# pkill -f sglang.launch_server    # clear stale servers before relaunch

# =============================================================================
# SECTION 9 — WHAT TO LEARN NEXT
# =============================================================================
# 1) Sending tool-calling requests — learn the client-side tools array and how
#    to execute the returned tool_calls in your app loop.
# 2) Multi-turn tool-use loops — feed the tool result back as a new message so
#    the model can answer using the tool's output.
# 3) Streaming responses — tool calls can stream too; learn how tool_call deltas
#    arrive versus regular content deltas.
# 4) Backend selection (RuntimeEndpoint vs OpenAI) — when the server you launch
#    here is the backend an SGLang frontend program connects to.
# 5) Structured output constraints (regex/JSON) — pair tool parsing with output
#    schemas to make non-tool structured replies equally reliable.
