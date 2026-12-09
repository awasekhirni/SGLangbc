#!/bin/bash
# =============================================================================
# CARD 18 — SGLang Server Arguments: Model Name Override for /v1/models
# Category:    API - Model Metadata
# Skill Level: Beginner
# =============================================================================
#
# ELI5: You can change the name that appears in the /v1/models endpoint, which
# is useful for clients that expect a specific model name.
#
# Reference: https://github.com/sgl-project/sglang
# =============================================================================


# =============================================================================
# SECTION 1 — WHAT IS THE MODEL NAME OVERRIDE? (ELI5)
# =============================================================================
#
# Think of a restaurant menu. Each dish is listed under a name the kitchen
# uses internally — say, "SKU-7741-pasta-alfredo-v2". But the menu customers
# read just says "Fettuccine Alfredo". The kitchen code and the menu label
# point to the same plate of food; only the public label differs.
#
# SGLang is the kitchen. By default, the public label it shows in the
# /v1/models endpoint is the raw --model-path, something long like
# "meta-llama/Meta-Llama-3.1-8B-Instruct". That is the SKU, not a friendly
# menu name. Client apps (chat UIs, IDE plugins, internal gateways) often
# hard-code the name they expect to see — "acme-support-llm", "claude-proxy",
# "gpt-4o-mini" — and refuse to talk to a server whose model name does not
# match. The model-name override flag is the menu printer: it changes only the
# public label while the underlying weights stay exactly the same.
#
# So in code, that means: one launch flag rewrites the "id" field that
# /v1/models reports, so a server hosting meta-llama weights can answer to
# whatever name the client was configured to expect.


# =============================================================================
# SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
# =============================================================================
#
# Without an override, the public model id is the verbatim HuggingFace path.
# Clients that compare `model` in their config to the id in /v1/models fail
# the check, refuse to send requests, or send requests with a model field that
# the server then rejects as "unknown model".
#
# --- BEFORE: raw model path leaks as the public id -------------------------

# Launch with no override:
# python -m sglang.launch_server \
#   --model-path meta-llama/Meta-Llama-3.1-8B-Instruct
#
# curl -s http://localhost:30000/v1/models | jq .
# {
#   "object": "list",
#   "data": [
#     { "id": "meta-llama/Meta-Llama-3.1-8B-Instruct",   <-- raw SKU
#       "object": "model", "created": 1733685..., "owned_by": "sglang" }
#   ]
# }
#
# The Acme chat UI is configured with model="acme-support-llm", sees this id,
# and refuses to connect: "model acme-support-llm not served by this server".

# --- AFTER: override the public id to what the client expects ---------------

# Discover the exact flag from --help (SGLang renames flags across versions):
python3 -m sglang.launch_server --help | grep -i model-name
# Typical match:  --model-name TEXT   Override the model name returned by /v1/models

python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
  --model-name acme-support-llm
# curl -s http://localhost:30000/v1/models | jq -r '.data[0].id'
# "acme-support-llm"
#
# What improved: the Acme chat UI now sees the id it expects, accepts the
# server, and sends requests with "model": "acme-support-llm" — which SGLang
# routes to the right weights. One flag fixed a client compatibility wall
# without changing the model itself.


# =============================================================================
# SECTION 3 — CORE MENTAL MODEL
# =============================================================================
#
# - The override changes ONLY the public "id" string in /v1/models and the
#   accepted value of the "model" field in /v1/chat/completions requests.
#   It does NOT move, rename, or modify the weights on disk.
# - Both names remain valid as the "model" field in a request: the override
#   name AND (in most builds) the original model-path. The override is the
#   advertised one.
# - The flag name has shifted between SGLang versions (--served-model-name,
#   --model-name). Always confirm with --help rather than guessing; the spec
#   for THIS card uses --help | grep -i model-name.
# - It is a string substitution in the OpenAI-compatible metadata layer, not
#   a routing layer; there is still exactly one model loaded.
#
# Internal flow:
#
#   --model-path  (weights on disk: meta-llama/Meta-Llama-3.1-8B-Instruct)
#        |
#        +-- --model-name  (public label override: "acme-support-llm")
#        |        |
#        |        v
#        |   +-------------------+
#        |   | OpenAI API layer  |  /v1/models -> id = "acme-support-llm"
#        |   +-------------------+
#        |        |
#        |        v
#        |   client reads id, sends "model": "acme-support-llm"
#        |        |
#        v        v
#   weights <-- request routed by server-internal mapping
#
# Common misconceptions:
#  1) "The override loads a different model."  WRONG. Same weights; only the
#     public label changes.
#  2) "The original path stops working as a request model field."  WRONG in
#     most builds — both names are accepted; the override is just advertised.
#  3) "There is one canonical flag name."  WRONG. It has been --served-model-name
#     and --model-name at different times; always grep --help for your build.


# =============================================================================
# SECTION 4 — APPLICATION SCENARIOS (AT LEAST 3)
# =============================================================================

# ---------------------------------------------------------------------------
# Scenario 4A — Backwards-compatible drop-in for a legacy client (web/API)
# ---------------------------------------------------------------------------
# Problem: Acme Corp built a chat UI three years ago hard-coded to send
# "model": "acme-support-llm" to a now-deprecated vendor. They want to swap
# the backend to a self-hosted Llama-3.1-8B without touching the UI code.
#
# Fit: --model-name acme-support-llm makes the new server answer to the exact
# string the legacy UI already sends; no client code changes, no redeploy.

# First, confirm the flag name on YOUR SGLang build:
python3 -m sglang.launch_server --help | grep -i model-name
# (expect something like: --model-name TEXT  Override the model name ...)

python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
  --model-name acme-support-llm \
  --port 30000 \
  > /home/z/my-project/download/sglang.log 2>&1 &
SERVER_PID=$!
sleep 60

# The legacy UI sends this unchanged request:
# curl -s http://localhost:30000/v1/chat/completions \
#   -H "Content-Type: application/json" \
#   -d '{"model":"acme-support-llm",
#        "messages":[{"role":"user",
#        "content":"What is Acme's 30-day refund window?"}]}'
#
# Expected output:
# { "choices": [{ "message": { "content": "Acme allows refunds within 30 days
#   of purchase (policy section 4.2)." } }], "model": "acme-support-llm", ... }
# The UI never learns the backend changed; cutover is invisible to it.
kill $SERVER_PID


# ---------------------------------------------------------------------------
# Scenario 4B — Multi-tenant gateway that exposes stable names (data/API)
# ---------------------------------------------------------------------------
# Problem: MedLogix runs ONE Llama-3.1-8B server shared by three departments:
# Cardiology, Radiology, Pharmacy. Each department's client is configured with
# a department-specific model name for audit logging, but they all hit the same
# weights. MedLogix does not want to run three GPU servers.
#
# Fit: This card covers a single-server override (one name). For multiple
# aliases on one server, the gateway in front maps each department name to the
# single SGLang override name; the override gives the gateway ONE stable id to
# rewrite to, instead of the raw HuggingFace path leaking everywhere.

python3 -m sglang.launch_server --help | grep -i model-name   # confirm flag

python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
  --model-name medlogix-clinical-llm \
  --port 30000 \
  > /home/z/my-project/download/sglang.log 2>&1 &
SERVER_PID=$!
sleep 60

# Gateway rewrites each department's model field to the override id:
# for DEPT in cardiology radiology pharmacy; do
#   curl -s http://localhost:30000/v1/chat/completions \
#     -H "Content-Type: application/json" \
#     -d "{\"model\":\"medlogix-clinical-llm\",
#          \"messages\":[{\"role\":\"user\",
#          \"content\":\"$DEPT: summarize today's intake.\"}]}" \
#     | jq -r '.model'
# done
#
# Expected output (one stable id for all three departments):
#   medlogix-clinical-llm
#   medlogix-clinical-llm
#   medlogix-clinical-llm
# Audit logs keep the per-department name from the gateway; SGLang sees one id.
kill $SERVER_PID


# ---------------------------------------------------------------------------
# Scenario 4C — CLI smoke test that the override actually took (CLI/automation)
# ---------------------------------------------------------------------------
# Problem: An operator at Northwind Logistics is scripting a deploy and wants
# CI to fail fast if the model-name override did NOT apply (e.g., a typo in
# the flag, or an SGLang version that renamed the flag).
#
# Fit: A tiny Bash assertion: launch, query /v1/models, compare the returned
# id to the expected override string, exit non-zero on mismatch.

python3 -m sglang.launch_server --help | grep -i model-name   # guard: flag exists

EXPECTED="northwind-router-llm"
python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
  --model-name "$EXPECTED" \
  --port 30000 \
  > /home/z/my-project/download/sglang.log 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT
sleep 60

ACTUAL=$(curl -s http://localhost:30000/v1/models | jq -r '.data[0].id // ""')
echo "expected=$EXPECTED actual=$ACTUAL"
if [ "$ACTUAL" != "$EXPECTED" ]; then
  echo "ERROR: override did not apply" >&2; exit 9
fi
echo "OK: override applied"
# Expected output:
#   expected=northwind-router-llm actual=northwind-router-llm
#   OK: override applied
# CI gate passes only when the public id equals the expected override string.


# =============================================================================
# SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
# =============================================================================
# We build a CI-style smoke check for the model-name override in 4 steps.

# ---------------------------------------------------------------------------
# Step 1 — Minimal: discover the flag and launch with an override
# ---------------------------------------------------------------------------
# What changed: baseline. We grep --help to find the flag (it has been renamed
# across versions) and launch with a chosen override name.
# Predict before running: will grep find zero, one, or many matches?

python3 -m sglang.launch_server --help | grep -i model-name
# Suppose it prints:  --model-name TEXT  Override the model name returned by /v1/models

python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
  --model-name acme-support-llm \
  --port 30000 \
  > /home/z/my-project/download/sglang.log 2>&1 &
SERVER_PID=$!
sleep 60
curl -s http://localhost:30000/v1/models | jq -r '.data[0].id'
# Expected: acme-support-llm
kill $SERVER_PID


# ---------------------------------------------------------------------------
# Step 2 — Edge case A: send a request with a NON-matching model field
# ---------------------------------------------------------------------------
# What changed & why: confirm what happens when a client sends a model field
# the server does NOT recognize. This tells us whether to fail loud or accept.
# Predict: will the server 400 the request, or silently use the loaded model?

python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
  --model-name acme-support-llm \
  --port 30000 \
  > /home/z/my-project/download/sglang.log 2>&1 &
SERVER_PID=$!
sleep 60

# Send a request whose model field does NOT match the override:
CODE=$(curl -s -o /tmp/resp.json -w "%{http_code}" \
  http://localhost:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"some-other-name",
       "messages":[{"role":"user","content":"hi"}]}')
echo "http_code=$CODE"
cat /tmp/resp.json | jq . 2>/dev/null || cat /tmp/resp.json
# Expected: an error response (400 or 404) with a "model not found" message.
kill $SERVER_PID


# ---------------------------------------------------------------------------
# Step 3 — Feature B: send a request whose model field IS the override
# ---------------------------------------------------------------------------
# What changed & why: now the positive case — the override name works as the
# model field in chat/completions, not just in /v1/models. This is what the
# legacy client relies on.
# Predict: will the response's "model" field echo the override or the raw path?

python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
  --model-name acme-support-llm \
  --port 30000 \
  > /home/z/my-project/download/sglang.log 2>&1 &
SERVER_PID=$!
sleep 60

RESP=$(curl -s http://localhost:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"acme-support-llm",
       "messages":[{"role":"user","content":"Acme refund window in 4 words."}]}')
echo "$RESP" | jq -r '.model'        # which name is echoed back?
echo "$RESP" | jq -r '.choices[0].message.content'
# Expected: .model == "acme-support-llm"; a short refund-policy answer.
kill $SERVER_PID


# ---------------------------------------------------------------------------
# Step 4 — Harden: validate flag existence, id match, and request acceptance
# ---------------------------------------------------------------------------
# What changed & why: production CI shape. We (a) fail if the flag is missing
# from --help (version drift), (b) fail if /v1/models id does not match the
# expected override, (c) fail if a chat request with the override name is
# rejected. Three independent gates.
# Predict: which gate fires first on an SGLang build that renamed the flag?

set -uo pipefail
EXPECTED="acme-support-llm"
MODEL_PATH="meta-llama/Meta-Llama-3.1-8B-Instruct"
PORT=30000

# Gate A: the flag must exist in --help for this SGLang build.
if ! python3 -m sglang.launch_server --help 2>/dev/null \
     | grep -qi -- '--model-name\|--served-model-name'; then
  echo "ERROR: no model-name override flag in this SGLang build" >&2; exit 2
fi

python -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --model-name "$EXPECTED" \
  --port "$PORT" \
  > /home/z/my-project/download/sglang.log 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT
sleep 60

# Gate B: /v1/models must advertise the override id.
ACTUAL=$(curl -s "http://localhost:$PORT/v1/models" | jq -r '.data[0].id // ""')
if [ "$ACTUAL" != "$EXPECTED" ]; then
  echo "ERROR: /v1/models id='$ACTUAL' != expected='$EXPECTED'" >&2; exit 3
fi

# Gate C: a chat request using the override name must succeed (HTTP 200).
CODE=$(curl -s -o /tmp/resp.json -w "%{http_code}" \
  "http://localhost:$PORT/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{"model":"'"$EXPECTED"'",
       "messages":[{"role":"user","content":"hi"}]}')
if [ "$CODE" != "200" ]; then
  echo "ERROR: chat request with override name returned HTTP $CODE" >&2; exit 4
fi

echo "OK: flag exists, /v1/models id='$ACTUAL', chat accepted (HTTP 200)"
# Expected: OK line with all three gates passing.


# =============================================================================
# SECTION 6 — EXERCISES (EXACTLY 3) + SOLUTIONS
# =============================================================================

# ---------------------------------------------------------------------------
# EASY — "Discover the flag and apply an override"
# ---------------------------------------------------------------------------
# Problem: Use --help to find the model-name override flag for YOUR SGLang
# build, launch Llama-3.1-8B-Instruct with override id "acme-support-llm",
# and print the id returned by /v1/models.
# Acceptance: the printed id equals "acme-support-llm".

# Starter code:
# python3 -m sglang.launch_server --help | grep -i model-name
# TODO: launch with the override flag set to acme-support-llm
# TODO: curl /v1/models and print .data[0].id

# <details><summary>Hint</summary>
# The flag may be --model-name or --served-model-name depending on version;
# grep --help to find which one exists in your build.
# Read the id with: curl -s .../v1/models | jq -r '.data[0].id'
# </details>

# <details><summary>Show solution</summary>
# # Discover the flag on this build (could be --model-name or --served-model-name):
# python3 -m sglang.launch_server --help 2>/dev/null \
#   | grep -iE -- '--model-name|--served-model-name'
#
# # Use whichever flag your build exposes; here we assume --model-name:
# python -m sglang.launch_server \
#   --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
#   --model-name acme-support-llm \
#   --port 30000 > /home/z/my-project/download/sglang.log 2>&1 &
# sleep 60
# curl -s http://localhost:30000/v1/models | jq -r '.data[0].id'
#
# Explanation (line by line):
#  grep --help            -> find the flag for THIS build (it has been renamed)
#  --model-name ...       -> sets the public id advertised by /v1/models
#  > ... 2>&1 &           -> background the server, capture logs
#  sleep 60               -> wait for weights to load before querying
#  jq -r '.data[0].id'    -> read the public id from the OpenAI-style listing
#
# Expected output:
#   acme-support-llm
#
# Why this works: the override is a string substitution in the metadata layer;
# /v1/models reads it back as the "id" field with no other change.
# </details>


# ---------------------------------------------------------------------------
# MEDIUM — "Confirm the override is accepted as the request model field"
# ---------------------------------------------------------------------------
# Problem: Launch with override "acme-support-llm". Send TWO chat requests:
# (1) with "model":"acme-support-llm", (2) with "model":"wrong-name". Print
# the HTTP status code for each. Confirm (1) succeeds and (2) fails.
# Acceptance: code(1) == 200 and code(2) != 200.

# Starter code:
# python -m sglang.launch_server --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
#   --model-name acme-support-llm --port 30000 > sglang.log 2>&1 &
# sleep 60
# TODO: send request (1) with model=acme-support-llm, capture http_code
# TODO: send request (2) with model=wrong-name, capture http_code
# TODO: print both codes and assert the expected pattern

# <details><summary>Hint</summary>
# Capture the HTTP code with curl -s -o /dev/null -w "%{http_code}".
# A mismatched model field usually yields 400 or 404.
# </details>

# <details><summary>Show solution</summary>
# python -m sglang.launch_server --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
#   --model-name acme-support-llm --port 30000 > /home/z/my-project/download/sglang.log 2>&1 &
# PID=$!; sleep 60
#
# CODE_OK=$(curl -s -o /dev/null -w "%{http_code}" http://localhost:30000/v1/chat/completions \
#   -H "Content-Type: application/json" \
#   -d '{"model":"acme-support-llm","messages":[{"role":"user","content":"hi"}]}')
#
# CODE_BAD=$(curl -s -o /dev/null -w "%{http_code}" http://localhost:30000/v1/chat/completions \
#   -H "Content-Type: application/json" \
#   -d '{"model":"wrong-name","messages":[{"role":"user","content":"hi"}]}')
#
# kill $PID 2>/dev/null
# echo "code(override)=$CODE_OK  code(wrong)=$CODE_BAD"
# [ "$CODE_OK" = "200" ] && [ "$CODE_BAD" != "200" ] && echo PASS || echo FAIL
#
# Explanation:
#  -o /dev/null -w "%{http_code}"  -> capture ONLY the HTTP status, discard body
#  two requests, only the model field differs  -> isolates the variable
#  assert OK==200 and BAD!=200    -> confirms the override is the accepted name
#
# Expected output:
#   code(override)=200  code(wrong)=400
#   PASS
#
# Why this works: the override registers a name the server treats as valid;
# any other string is an unknown model and is rejected before generation.
# </details>


# ---------------------------------------------------------------------------
# CHALLENGING — "Version-drift guard: fail if the flag was renamed"
# ---------------------------------------------------------------------------
# Problem: Your CI runs on whatever SGLang version is installed. The model-name
# override flag has been --served-model-name in older builds and --model-name
# in newer ones. Write a Bash script that (1) detects WHICH flag exists, (2)
# launches with that flag set to "$EXPECTED", (3) asserts /v1/models reports
# "$EXPECTED", and (4) exits 6 if NO known override flag exists in --help.
# Acceptance: exits 0 on success, 6 on flag-absent, 3 on id mismatch.

# Starter code:
# EXPECTED="acme-support-llm"
# HELP=$(python3 -m sglang.launch_server --help 2>/dev/null)
# TODO: pick FLAG="--model-name" or FLAG="--served-model-name" by grepping $HELP
# TODO: if neither, exit 6
# TODO: launch with "$FLAG" "$EXPECTED"
# TODO: read /v1/models id, compare to EXPECTED, exit 3 on mismatch

# <details><summary>Hint</summary>
# Use a case/if on grep results to choose the flag.
# Remember to pass the flag as a single token: python ... "$FLAG" "$EXPECTED".
# </details>

# <details><summary>Show solution</summary>
# set -uo pipefail
# EXPECTED="acme-support-llm"
# MODEL_PATH="meta-llama/Meta-Llama-3.1-8B-Instruct"
# HELP=$(python3 -m sglang.launch_server --help 2>/dev/null)
#
# # Pick whichever flag this build exposes.
# if echo "$HELP" | grep -q -- '--model-name'; then
#   FLAG="--model-name"
# elif echo "$HELP" | grep -q -- '--served-model-name'; then
#   FLAG="--served-model-name"
# else
#   echo "ERROR: no model-name override flag in --help (version drift)" >&2
#   exit 6
# fi
#
# python -m sglang.launch_server --model-path "$MODEL_PATH" "$FLAG" "$EXPECTED" \
#   --port 30000 > /home/z/my-project/download/sglang.log 2>&1 &
# PID=$!; trap 'kill $PID 2>/dev/null' EXIT; sleep 60
#
# ACTUAL=$(curl -s http://localhost:30000/v1/models | jq -r '.data[0].id // ""')
# if [ "$ACTUAL" != "$EXPECTED" ]; then
#   echo "ERROR: id='$ACTUAL' != '$EXPECTED' (flag=$FLAG)" >&2; exit 3
# fi
# echo "OK: flag=$FLAG id=$ACTUAL"
# exit 0
#
# Explanation:
#  HELP=$(... --help)            -> cache help text so we grep it twice cleanly
#  if/elif/else on grep          -> pick the right flag for THIS build
#  "$FLAG" "$EXPECTED" unquoted  -> shell expands to two args: --model-name acme...
#  exit 6 vs exit 3              -> distinct codes for "flag absent" vs "id mismatch"
#  trap kill                     -> always tear down the server
#
# Expected output (build with --model-name):
#   OK: flag=--model-name id=acme-support-llm
#   (exit 0)
#
# Expected output (build with neither flag, e.g. very old SGLang):
#   ERROR: no model-name override flag in --help (version drift)
#   (exit 6)
#
# Why this works: by resolving the flag name from --help at runtime instead of
# hard-coding it, the script survives SGLang version drift; the distinct exit
# codes let CI tell "wrong flag guess" apart from "server ignored the flag".
# </details>


# =============================================================================
# SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
# =============================================================================
#
# Pitfall 1 — Hard-coding the flag name from memory
#   Symptom: launch fails with "unrecognized arguments: --served-model-name".
#   Cause:   the flag was renamed to --model-name (or vice-versa) in your build.
#   Fix:     discover at runtime:
#            python3 -m sglang.launch_server --help | grep -i model-name
#
# Pitfall 2 — Client still sends the raw model path
#   Symptom: override applied, /v1/models shows the new id, but client gets 400.
#   Cause:   the client's "model" field still equals the old raw path; while
#            some builds accept both, others accept ONLY the override name.
#   Fix:     update the client config to send the override name, OR keep the
#            override equal to the raw path the client already uses.
#
# Pitfall 3 — Expecting the override to load a different model
#   Symptom: operator sets --model-name bigmodel-v2 hoping to load bigger weights.
#   Cause:   the override is a LABEL only; weights come from --model-path.
#   Fix:     change --model-path to change the actual model; use --model-name
#            only to rename the public id:
#            --model-path <hf-path-or-local> --model-name <public-id>
#
# Pitfall 4 — Two aliases needed on one server
#   Symptom: client A wants "acme-support-llm", client B wants "legacy-v1" on
#            the SAME server.
#   Cause:   a single override flag takes one value.
#   Fix:     front the server with a small gateway that rewrites both incoming
#            names to the one override id SGLang advertises.
#
# Pitfall 5 — Overriding to a name that collides with another server
#   Symptom: a load balancer routes to the wrong backend.
#   Cause:   two SGLang servers behind one LB both advertise id "acme-llm".
#   Fix:     give each server a distinct override (acme-llm-a, acme-llm-b) and
#            let the LB route by override id, not by port.
#
# Debugging checklist (run in order):
#   [ ] 1. Does --help list a model-name override flag for THIS build?
#   [ ] 2. Did you pass that flag (with a value) in the launch command?
#   [ ] 3. Does /v1/models .data[0].id equal your expected override string?
#   [ ] 4. Does a chat request with model=<override> return HTTP 200?
#   [ ] 5. Does a chat request with model=<wrong> return a non-200 code?


# =============================================================================
# SECTION 8 — CHEAT SHEET
# =============================================================================
#
# Discover the flag (name varies by SGLang version):
#   python3 -m sglang.launch_server --help | grep -i model-name
#   # likely:  --model-name TEXT   (older builds: --served-model-name)
#
# Launch with override:
#   python -m sglang.launch_server \
#     --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
#     --model-name acme-support-llm
#
# Read the public id:
#   curl -s http://localhost:30000/v1/models | jq -r '.data[0].id'
#
# Confirm it is accepted as a request model field:
#   curl -s -o /dev/null -w "%{http_code}" http://localhost:30000/v1/chat/completions \
#     -H "Content-Type: application/json" \
#     -d '{"model":"acme-support-llm","messages":[{"role":"user","content":"hi"}]}'
#   # expect 200
#
# Confirm a wrong name is rejected (HTTP != 200):
#   ... -d '{"model":"wrong-name","messages":[{"role":"user","content":"hi"}]}'
#
# Version-drift guard (pick flag at runtime):
#   HELP=$(python3 -m sglang.launch_server --help 2>/dev/null)
#   echo "$HELP" | grep -q -- '--model-name' && FLAG=--model-name \
#     || { echo "$HELP" | grep -q -- '--served-model-name' && FLAG=--served-model-name; }
#
# What it does NOT do: change weights, load a different model, add aliases.


# =============================================================================
# SECTION 9 — WHAT TO LEARN NEXT
# =============================================================================
#
# 1. --model-path: the OTHER model flag — the one that actually selects the
#    weights. Understanding the path/override pair prevents the "I renamed it
#    but the model did not change" mistake.
# 2. OpenAI /v1/models schema: study the full response object (owned_by,
#    created, object) so your override integrates cleanly with clients that
#    validate more than just the id field.
# 3. Multi-model serving: when one override is not enough, SGLang can serve
#    several models on one server with distinct ids — the natural next step
#    past the single-name override this card covers.
# 4. API gateway patterns: an NGINX/Envoy rewrite layer in front of SGLang
#    lets you map many client-facing names to one override id without changing
#    the server.
# 5. --api-key: pair the override with authentication so a renamed public id
#    is not also an open door — clients must know BOTH the name and the key.
