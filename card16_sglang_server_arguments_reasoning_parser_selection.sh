#!/bin/bash
# =============================================================================
# CARD 16 — SGLang Server Arguments: Reasoning Parser Selection
# Category:    Reasoning - Configuration
# Skill Level: Beginner
# =============================================================================
#
# ELI5: For models that show their thinking, SGLang can use a reasoning parser
# to separate the thinking from the final answer.
#
# Reference: https://docs.sglang.io/docs/advanced_features/tool_parser
# =============================================================================


# =============================================================================
# SECTION 1 — WHAT IS A REASONING PARSER? (ELI5)
# =============================================================================
#
# Imagine a chef in a busy restaurant who, before plating your dish, writes out
# every step of how she plans to cook it on a sticky note. The note is her
# "thinking" — useful for the kitchen, but you only want the finished plate on
# your table. A reasoning parser is the waiter who peels the sticky note off
# the plate, hands the chef's notes to the manager (so you can review how the
# meal was made), and serves you only the clean dish.
#
# Some large language models (QwQ, DeepSeek-R1, Marco-o1) emit their chain of
# thought out loud before the final answer. Without a parser, that thinking is
# glued onto the front of the response like the sticky note on the plate. With
# a reasoning parser, SGLang splits the stream into two fields:
#   - reasoning_content  (the chef's sticky-note plan)
#   - content            (the finished dish you actually ordered)
#
# So in code, that means: --reasoning-parser is the flag that tells the server
# which model-specific "waiter" to hire, so the chef's thinking and the diner's
# answer arrive in separate, clearly labeled boxes instead of one messy plate.


# =============================================================================
# SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
# =============================================================================
#
# Without a reasoning parser, the model's chain-of-thought leaks into the final
# text field. Downstream code (chat UIs, RAG pipelines, JSON extractors) then
# has to guess where the thinking ends and the answer begins — and that boundary
# is different for every model.
#
# --- BEFORE: raw response, thinking glued onto the answer ------------------
# (No parser configured; the <think> block is just part of the text.)

# Launch the server WITHOUT a reasoning parser:
# python -m sglang.launch_server \
#   --model-path deepseek-ai/DeepSeek-R1
#
# Client then sees ONE blob, e.g.:
# {
#   "choices": [{
#     "message": {
#       "content": "<think>Let me reason about Acme Corp's refund policy...
#                   The user asked about a 30-day window...
#                   I should check the purchase date 2026-11-15...</think>
#                   Acme Corp allows refunds within 30 days of purchase."
#     }
#   }]
# }
#
# The UI now has to strip <think>...</think> by hand, which is fragile.

# --- AFTER: parser splits thinking from the answer -------------------------

# Launch WITH a reasoning parser matched to the model family:
python -m sglang.launch_server \
  --model-path deepseek-ai/DeepSeek-R1 \
  --reasoning-parser deepseek
# Now the OpenAI-style response carries two fields:
#   message.reasoning_content = "<think>...</think>"  (the chef's notes)
#   message.content           = "Acme Corp allows refunds..."  (the dish)
#
# What improved: the chat UI can render the reasoning in a collapsible panel,
# the RAG indexer can ignore it, and the JSON extractor reads only `content`.
# One flag replaced brittle per-model string slicing.


# =============================================================================
# SECTION 3 — CORE MENTAL MODEL
# =============================================================================
#
# - A reasoning parser is model-specific: it knows the exact delimiters
#   (<think>/<\x00think>, <|reasoning|>, etc.) each family uses. Pick the one
#   whose name matches your model family, or it silently does nothing.
# - Parsing happens at the tokenizer/streaming layer inside SGLang, BEFORE the
#   response is handed to the OpenAI-compatible API. It is not a post-process
#   hook you write yourself.
# - The output schema gains a `reasoning_content` field on each message. If the
#   model emits no thinking for a given turn, that field is present but empty.
# - Streaming works too: SGLang emits reasoning deltas first, then content
#   deltas, each tagged so the client can route them to the right UI panel.
#
# Internal flow:
#
#   model tokens
#        |
#        v
#   [ tokenizer stream ]
#        |
#        v
#   +-----------------------------+
#   | reasoning parser (deepseek) |  <-- knows "<think>" opens reasoning,
#   |   splits by model delimiter |      "</think>" closes it
#   +-----------------------------+
#        |              |
#        v              v
#   reasoning_content  content
#        |              |
#        v              v
#   OpenAI /v1/chat/completions response (two labeled fields)
#
# Common misconceptions:
#  1) "Any parser works with any model."  WRONG. `--reasoning-parser deepseek`
#     only understands DeepSeek-R1 / V3 thinking markers. Feeding it QwQ text
#     leaves the <think> block unsplit in `content`.
#  2) "The parser changes the model output."  WRONG. It only RE-LABELS existing
#     output into two fields; the tokens are identical.
#  3) "reasoning_content is always non-empty."  WRONG. Short factual turns may
#     produce no reasoning; the field exists but is "".


# =============================================================================
# SECTION 4 — APPLICATION SCENARIOS (AT LEAST 3)
# =============================================================================

# ---------------------------------------------------------------------------
# Scenario 4A — Customer support triage dashboard (data-processing + UI)
# ---------------------------------------------------------------------------
# Problem: Acme Corp's support agents use DeepSeek-R1 to draft replies. The
# drafting chain-of-thought is valuable for QA review but must NOT be shown to
# the customer. Without splitting, the agent had to regex-strip <think> blocks,
# which occasionally leaked internal reasoning into customer-facing email.
#
# Fit: --reasoning-parser deepseek cleanly separates the two streams, so the
# support UI renders reasoning in a "QA notes" tab and sends only `content`
# to the ticketing system.

python -m sglang.launch_server \
  --model-path deepseek-ai/DeepSeek-R1 \
  --reasoning-parser deepseek \
  --port 30000

# Client (support triage worker) — fetch a draft reply for ticket #4821:
# curl -s http://localhost:30000/v1/chat/completions \
#   -H "Content-Type: application/json" \
#   -d '{
#     "model": "deepseek-ai/DeepSeek-R1",
#     "messages": [
#       {"role": "user",
#        "content": "Customer #4821 wants a refund on order placed 2026-11-15.
#                    Draft a polite reply citing Acme's 30-day policy."}
#     ]
#   }'
#
# Expected output (abbreviated JSON):
# {
#   "choices": [{
#     "message": {
#       "reasoning_content": "Order date 2026-11-15, today 2026-12-08 = 23 days.
#                            Under 30-day window, refund eligible. Keep tone
#                            professional, cite policy section 4.2.",
#       "content": "Dear customer, your order from November 15 is within our
#                   30-day refund window (see policy section 4.2). I have
#                   initiated refund #R-9912. Expect 3-5 business days."
#     }
#   }]
# }
# The ticketing system stores ONLY `content`; QA stores `reasoning_content`.


# ---------------------------------------------------------------------------
# Scenario 4B — API gateway that bills only for the answer (web/API)
# ---------------------------------------------------------------------------
# Problem: MedLogix runs a medical-records summarizer on QwQ. The chain of
# thought is long (sometimes 2000+ tokens) and is NOT the billable deliverable
# — the deliverable is the concise summary. The billing service was counting
# reasoning tokens against the client's quota.
#
# Fit: With the parser enabled, the gateway reads `.content` for billing and
# `.reasoning_content` for internal audit, so clients are billed for summary
# tokens only.

python -m sglang.launch_server \
  --model-path Qwen/QwQ-32B-Preview \
  --reasoning-parser qwen \
  --port 30000

# Gateway forwards the request, then meters only `content`:
# RAW=$(curl -s http://localhost:30000/v1/chat/completions \
#   -H "Content-Type: application/json" \
#   -d '{"model":"Qwen/QwQ-32B-Preview",
#        "messages":[{"role":"user",
#        "content":"Summarize patient intake record for visit 2026-12-01.
#                   Chief complaint: persistent cough x3 weeks."}]}')
# CONTENT=$(echo "$RAW" | jq -r '.choices[0].message.content')
# REASONING=$(echo "$RAW" | jq -r '.choices[0].message.reasoning_content')
# BILLABLE_TOKENS=$(echo -n "$CONTENT" | wc -w)        # bill the client for these
# AUDIT_TOKENS=$(echo -n "$REASONING" | wc -w)         # internal only, not billed
# echo "billable_words=$BILLABLE_TOKENS audit_words=$AUDIT_TOKENS"
#
# Expected output:
# billable_words=42 audit_words=612
# Client invoice reflects 42 words; MedLogix keeps the 612-word audit trail.


# ---------------------------------------------------------------------------
# Scenario 4C — CLI dev tool that pretty-prints thinking while coding (CLI)
# ---------------------------------------------------------------------------
# Problem: A solo dev at Northwind Logistics is prototyping a route-optimizer
# prompt and wants to watch the model's reasoning live in the terminal to
# debug prompt quality, but does not want it mixed into the copyable answer.
#
# Fit: Streaming + parser lets a small Bash+JQ script route reasoning deltas to
# a dimmed stderr panel and the final answer to stdout, ready to pipe onward.

python -m sglang.launch_server \
  --model-path deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
  --reasoning-parser deepseek \
  --port 30000

# stream and split in the terminal:
# curl -N http://localhost:30000/v1/chat/completions \
#   -H "Content-Type: application/json" \
#   -d '{"model":"deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
#        "stream":true,
#        "messages":[{"role":"user",
#        "content":"Optimize a delivery route for 3 warehouses serving
#                   Seattle, Portland, Vancouver. Minimize total km."}]}' \
#   | jq --unbuffered -c '
#       if .choices[0].delta.reasoning_content
#       then "REASONING: " + .choices[0].delta.reasoning_content
#       elif .choices[0].delta.content
#       then "ANSWER: " + .choices[0].delta.content
#       else empty end'
#
# Expected output (interleaved live lines):
# REASONING: There are 3 warehouses and 3 cities. Pair each city to nearest...
# REASONING: Seattle-Portland ~280km, Portland-Vancouver ~260km...
# ANSWER: Route: Seattle warehouse -> Portland warehouse -> Vancouver...
# The dev copies only the ANSWER: lines; reasoning stays visible for debugging.


# =============================================================================
# SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
# =============================================================================
# We build a small Bash client that drafts a refund email for Acme Corp and
# cleanly separates reasoning from the answer, growing it in 4 steps.

# ---------------------------------------------------------------------------
# Step 1 — Minimal: launch server with the parser and fetch one response
# ---------------------------------------------------------------------------
# What changed: nothing yet — this is the bare baseline. We confirm the
# `reasoning_content` field actually appears.
# Run:    bash card16_...sh   (the launch lines are no-ops if server already up)
# Predict before running: will `reasoning_content` be present even if empty?

python -m sglang.launch_server \
  --model-path deepseek-ai/DeepSeek-R1 \
  --reasoning-parser deepseek \
  --port 30000 &
SERVER_PID=$!
sleep 60  # give the weights time to load

curl -s http://localhost:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"deepseek-ai/DeepSeek-R1",
       "messages":[{"role":"user",
       "content":"Draft a one-line refund reply for Acme ticket #4821."}]}' \
  | jq '.choices[0].message | {reasoning_content, content}'
# Expected: both keys present; reasoning_content non-empty, content short.
kill $SERVER_PID


# ---------------------------------------------------------------------------
# Step 2 — Add edge case A: model that emits NO thinking for a trivial turn
# ---------------------------------------------------------------------------
# What changed & why: a "hi" turn often produces no <think> block. We must NOT
# crash when `reasoning_content` is empty or missing. We default it to "".
# Predict before running: will jq error on a missing key, or return null?

python -m sglang.launch_server \
  --model-path deepseek-ai/DeepSeek-R1 \
  --reasoning-parser deepseek \
  --port 30000 &
SERVER_PID=$!
sleep 60

RESP=$(curl -s http://localhost:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"deepseek-ai/DeepSeek-R1",
       "messages":[{"role":"user","content":"Say hello."}]}')
CONTENT=$(echo "$RESP" | jq -r '.choices[0].message.content // ""')
REASONING=$(echo "$RESP" | jq -r '.choices[0].message.reasoning_content // ""')
echo "content=[$CONTENT]"
echo "reasoning=[$REASONING]"   # likely empty for a trivial greeting
kill $SERVER_PID


# ---------------------------------------------------------------------------
# Step 3 — Add feature B: route reasoning to QA file, content to ticket system
# ---------------------------------------------------------------------------
# What changed & why: now we actually USE the split — QA gets the audit trail,
# the ticket system gets only the answer. This is the production shape.
# Predict before running: what happens if the ticket API rejects the content
# — does our QA file still get written? (Yes, it does, because order matters.)

python -m sglang.launch_server \
  --model-path deepseek-ai/DeepSeek-R1 \
  --reasoning-parser deepseek \
  --port 30000 &
SERVER_PID=$!
sleep 60

RESP=$(curl -s http://localhost:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"deepseek-ai/DeepSeek-R1",
       "messages":[{"role":"user",
       "content":"Draft refund reply for Acme ticket #4821, order 2026-11-15."}]}')
CONTENT=$(echo "$RESP" | jq -r '.choices[0].message.content // ""')
REASONING=$(echo "$RESP" | jq -r '.choices[0].message.reasoning_content // ""')

# Write QA audit FIRST so it survives even if the ticket post fails:
echo "{\"ticket\":4821,\"reasoning\":$(echo "$REASONING" | jq -Rs .)}" \
  >> /home/z/my-project/download/qa_audit.jsonl

# Then post the clean answer to the ticket system:
# curl -s -X POST https://api.acme-helpdesk.internal/tickets/4821/reply \
#   -H "Authorization: Bearer $ACME_TOKEN" \
#   -d "{\"body\":$(echo "$CONTENT" | jq -Rs .)}"
echo "posted content to ticket #4821; audit appended."
kill $SERVER_PID


# ---------------------------------------------------------------------------
# Step 4 — Harden: validate parser name, guard the curl, surface errors
# ---------------------------------------------------------------------------
# What changed & why: production hardening. We (a) reject an unknown parser
# early, (b) check the curl exit code, (c) validate JSON shape, (d) fail loud
# if `content` is empty. Each guard turns a silent corruption into a visible
# error.
# Predict before running: if the server is down, which guard fires first?

set -euo pipefail   # fail on unset vars, errors, pipe breaks

MODEL_PATH="${MODEL_PATH:-deepseek-ai/DeepSeek-R1}"
PARSER="${REASONING_PARSER:-deepseek}"

# Guard A: only allow parsers we actually support.
case "$PARSER" in
  deepseek|qwen|marco) : ;;   # known model-family parsers
  *) echo "ERROR: unsupported parser '$PARSER'" >&2; exit 2 ;;
esac

python -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --reasoning-parser "$PARSER" \
  --port 30000 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT
sleep 60

# Guard B: check curl itself succeeded.
if ! RESP=$(curl -fsS http://localhost:30000/v1/chat/completions \
              -H "Content-Type: application/json" \
              -d '{"model":"'"$MODEL_PATH"'",
                   "messages":[{"role":"user",
                   "content":"Draft refund reply for Acme ticket #4821."}]}'); then
  echo "ERROR: request to SGLang failed (curl exit $?)" >&2; exit 3
fi

# Guard C: validate JSON shape before slicing.
if ! echo "$RESP" | jq -e '.choices[0].message' >/dev/null; then
  echo "ERROR: malformed response: $RESP" >&2; exit 4
fi

CONTENT=$(echo "$RESP" | jq -r '.choices[0].message.content // ""')
REASONING=$(echo "$RESP" | jq -r '.choices[0].message.reasoning_content // ""')

# Guard D: empty content means the parser likely mismatched the model.
if [ -z "$CONTENT" ]; then
  echo "ERROR: empty content — does parser '$PARSER' match model '$MODEL_PATH'?" >&2
  exit 5
fi

printf 'answer:\n%s\n\nreasoning (%d chars):\n%s\n' \
  "$CONTENT" "${#REASONING}" "$REASONING"
# Expected: non-empty answer, reasoning char count > 0 (for DeepSeek-R1).


# =============================================================================
# SECTION 6 — EXERCISES (EXACTLY 3) + SOLUTIONS
# =============================================================================

# ---------------------------------------------------------------------------
# EASY — "Enable the parser and print both fields"
# ---------------------------------------------------------------------------
# Problem: Launch DeepSeek-R1 with the correct reasoning parser, ask it to
# draft a one-paragraph refund reply for Acme ticket #4821, and print
# `reasoning_content` and `content` on separate labeled lines.
# Acceptance: both labels appear; reasoning is non-empty; content is <= 1 para.

# Starter code:
# python -m sglang.launch_server --model-path deepseek-ai/DeepSeek-R1 --port 30000 &
# sleep 60
# TODO: add the reasoning-parser flag above
# TODO: curl /v1/chat/completions and print both fields with labels

# <details><summary>Hint</summary>
# The parser name matches the model family: deepseek-ai/* -> "deepseek".
# Use jq:  jq -r '.choices[0].message.reasoning_content // ""'
# </details>

# <details><summary>Show solution</summary>
# python -m sglang.launch_server \
#   --model-path deepseek-ai/DeepSeek-R1 \
#   --reasoning-parser deepseek \
#   --port 30000 &
# sleep 60
# RESP=$(curl -s http://localhost:30000/v1/chat/completions \
#   -H "Content-Type: application/json" \
#   -d '{"model":"deepseek-ai/DeepSeek-R1",
#        "messages":[{"role":"user",
#        "content":"Draft a one-paragraph refund reply for Acme ticket #4821."}]}')
# echo "REASONING: $(echo "$RESP" | jq -r '.choices[0].message.reasoning_content // ""')"
# echo "CONTENT:   $(echo "$RESP" | jq -r '.choices[0].message.content // ""')"
#
# Explanation (line by line):
#  --reasoning-parser deepseek  -> tells SGLang to split <think> blocks
#  sleep 60                     -> wait for weights to load before curl
#  jq ... // ""                 -> default to empty if a field is absent
#  two labeled echo lines       -> keeps the two streams visually separate
#
# Expected output:
#  REASONING: Order 2026-11-15 is 23 days old; under 30-day window...
#  CONTENT:   Dear customer, your refund for ticket #4821 has been initiated...
#
# Why this works: the parser runs server-side, so the OpenAI-compatible API
# already returns two fields; the client only reads them.
# </details>


# ---------------------------------------------------------------------------
# MEDIUM — "Bill clients for answer tokens only, audit reasoning separately"
# ---------------------------------------------------------------------------
# Problem: MedLogix summarizes patient intake records with QwQ. Write a Bash
# client that (1) launches QwQ with the right parser, (2) requests a summary,
# (3) counts words in `content` as billable and words in `reasoning_content`
# as audit, (4) prints `billable_words=N audit_words=N`.
# Acceptance: billable < audit for a non-trivial prompt; no reasoning tokens
# are counted as billable.

# Starter code:
# python -m sglang.launch_server --model-path Qwen/QwQ-32B-Preview --port 30000 &
# sleep 60
# TODO: add parser flag for Qwen family
# TODO: curl, split fields, count words, print both counts

# <details><summary>Hint</summary>
# Qwen reasoning parser is named "qwen".
# Word count: echo -n "$TEXT" | wc -w
# </details>

# <details><summary>Show solution</summary>
# python -m sglang.launch_server \
#   --model-path Qwen/QwQ-32B-Preview \
#   --reasoning-parser qwen \
#   --port 30000 &
# sleep 60
# RESP=$(curl -s http://localhost:30000/v1/chat/completions \
#   -H "Content-Type: application/json" \
#   -d '{"model":"Qwen/QwQ-32B-Preview",
#        "messages":[{"role":"user",
#        "content":"Summarize patient intake: 54yo, persistent cough x3 weeks,
#                   no fever, smoker, visit 2026-12-01."}]}')
# CONTENT=$(echo "$RESP"  | jq -r '.choices[0].message.content // ""')
# REASONING=$(echo "$RESP" | jq -r '.choices[0].message.reasoning_content // ""')
# BILL=$(echo -n "$CONTENT"  | wc -w)
# AUDIT=$(echo -n "$REASONING" | wc -w)
# echo "billable_words=$BILL audit_words=$AUDIT"
#
# Explanation:
#  --reasoning-parser qwen   -> matches the Qwen/QwQ family delimiters
#  jq ... // ""              -> safe defaults avoid null-wordcount bugs
#  wc -w on each field       -> token proxy for billing; reasoning excluded
#  print both counts         -> auditor can reconcile billable vs internal
#
# Expected output:
#  billable_words=38 audit_words=540
#
# Why this works: the parser guarantees `content` contains ONLY the summary,
# so billing it cannot accidentally charge for the model's thinking.
# </details>


# ---------------------------------------------------------------------------
# CHALLENGING — "Detect a parser/model mismatch and fail loud"
# ---------------------------------------------------------------------------
# Problem: An operator launches deepseek-ai/DeepSeek-R1 but accidentally sets
# --reasoning-parser qwen. The model's <think> blocks will NOT be split, so
# `reasoning_content` is empty AND `content` still contains the raw <think>...
# </think> text. Write a Bash client that (1) detects this condition
# (reasoning empty + content contains "<think>"), (2) prints a clear error
# naming both the parser and the model, (3) exits non-zero.
# Acceptance: exit 0 on a correct pairing; exit 7 on a mismatch; no false
# positive when the model simply produced no reasoning for a trivial turn.

# Starter code:
# python -m sglang.launch_server --model-path deepseek-ai/DeepSeek-R1 \
#   --reasoning-parser "$BAD_PARSER" --port 30000 &
# sleep 60
# TODO: curl, get fields
# TODO: detect mismatch: reasoning empty AND content matches /<think>/
# TODO: but do NOT flag a trivial turn where reasoning is empty and content
#       has no <think>
# TODO: exit 7 on mismatch, 0 otherwise

# <details><summary>Hint</summary>
# Use grep -q '<think>' to test for unstripped markers in content.
# A "no reasoning, no markers" turn is fine — only flag when BOTH conditions
# hold: empty reasoning AND <think> present in content.
# </details>

# <details><summary>Show solution</summary>
# set -uo pipefail
# MODEL="deepseek-ai/DeepSeek-R1"
# PARSER="${1:-qwen}"   # pass "deepseek" for the correct pairing
# python -m sglang.launch_server --model-path "$MODEL" \
#   --reasoning-parser "$PARSER" --port 30000 &
# PID=$!; trap 'kill $PID 2>/dev/null' EXIT; sleep 60
# RESP=$(curl -s http://localhost:30000/v1/chat/completions \
#   -H "Content-Type: application/json" \
#   -d '{"model":"'"$MODEL"'",
#        "messages":[{"role":"user",
#        "content":"Draft a refund reply for Acme ticket #4821."}]}')
# CONTENT=$(echo "$RESP"   | jq -r '.choices[0].message.content // ""')
# REASONING=$(echo "$RESP" | jq -r '.choices[0].message.reasoning_content // ""')
# if [ -z "$REASONING" ] && echo "$CONTENT" | grep -q '<think>'; then
#   echo "ERROR: parser '$PARSER' did not split model '$MODEL'." >&2
#   echo "reasoning_content is empty but content still has <think> markers." >&2
#   exit 7
# fi
# echo "OK: parser '$PARSER' matches model '$MODEL'."
# exit 0
#
# Explanation:
#  PARSER="${1:-qwen}"        -> lets you run both pairings from one script
#  grep -q '<think>'          -> detects unstripped thinking markers
#  BOTH conditions required   -> avoids false positive on trivial turns
#  exit 7                     -> distinct code so CI can flag mismatches
#
# Expected output (mismatch):
#  ERROR: parser 'qwen' did not split model 'deepseek-ai/DeepSeek-R1'.
#  reasoning_content is empty but content still has <think> markers.
#  (exit status 7)
#
# Expected output (correct pairing, pass "deepseek"):
#  OK: parser 'deepseek' matches model 'deepseek-ai/DeepSeek-R1'.
#  (exit status 0)
#
# Why this works: a working parser strips <think> out of `content` into
# `reasoning_content`; the ONLY way both "empty reasoning" and "<think> in
# content" coexist is a parser/model family mismatch.
# </details>


# =============================================================================
# SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
# =============================================================================
#
# Pitfall 1 — Wrong parser for the model family
#   Symptom: `reasoning_content` is always empty; `content` still has <think>.
#   Cause:   parser name does not match the model's delimiter format.
#   Fix:     match family to parser:
#            --reasoning-parser deepseek   # DeepSeek-R1 / R1-Distill / V3-thinking
#            --reasoning-parser qwen       # Qwen QwQ family
#            --reasoning-parser marco      # Marco-o1 family
#
# Pitfall 2 — Reading only `content` and assuming reasoning was stripped
#   Symptom: customer-facing UI occasionally shows <think> blocks.
#   Cause:   client code reads `.choices[0].message.content` but a non-stream
#            parser path left markers in place on an older SGLang build.
#   Fix:     assert the field split explicitly:
#            CONTENT=$(echo "$RESP" | jq -r '.choices[0].message.content // ""')
#            echo "$CONTENT" | grep -q '<think>' && { echo "unstripped!"; exit 1; }
#
# Pitfall 3 — Treating empty `reasoning_content` as an error
#   Symptom: script crashes on trivial turns like "Say hello."
#   Cause:   the model produced no chain-of-thought, so the field is "".
#   Fix:     default with `// ""` and treat empty as valid:
#            REASONING=$(echo "$RESP" | jq -r '.choices[0].message.reasoning_content // ""')
#
# Pitfall 4 — Streaming deltas not routed to the right UI panel
#   Symptom: reasoning text bleeds into the answer panel during streaming.
#   Cause:   client concatenates all `.delta.content` without checking
#            `.delta.reasoning_content` separately.
#   Fix:     branch per delta type:
#            jq -c 'if .choices[0].delta.reasoning_content then "R:"+.choices[0].delta.reasoning_content
#                    elif .choices[0].delta.content then "A:"+.choices[0].delta.content else empty end'
#
# Pitfall 5 — Forgetting the parser is a no-op on non-reasoning models
#   Symptom: enable --reasoning-parser on Llama-3 and see no change.
#   Cause:   the model never emits <think> blocks, so there is nothing to split.
#   Fix:     only enable the parser for models that actually emit reasoning;
#            it is harmless but useless otherwise.
#
# Debugging checklist (run in order):
#   [ ] 1. Server log line shows `--reasoning-parser <name>` actually applied?
#   [ ] 2. Parser name matches the model family table above?
#   [ ] 3. Response JSON contains a `reasoning_content` key at all?
#   [ ] 4. For streaming: are deltas tagged with the right field name?
#   [ ] 5. Does `content` still contain `<think>`? (mismatch if yes)


# =============================================================================
# SECTION 8 — CHEAT SHEET
# =============================================================================
#
# Flag:        --reasoning-parser <name>
# Parsers:     deepseek  | qwen  | marco      (model-family specific)
# Models:      DeepSeek-R1 / R1-Distill-* / V3-thinking -> deepseek
#              Qwen/QwQ-*                              -> qwen
#              Marco-o1                                -> marco
#
# Response shape (OpenAI-compatible, non-stream):
#   .choices[0].message.reasoning_content   # the chain-of-thought (may be "")
#   .choices[0].message.content             # the final answer
#
# Streaming delta shape:
#   .choices[0].delta.reasoning_content     # route to "thinking" panel
#   .choices[0].delta.content               # route to "answer" panel
#
# Safe field read (jq, default to empty string):
#   jq -r '.choices[0].message.reasoning_content // ""'
#
# Mismatch detection:
#   reasoning empty  AND  content contains "<think>"  =>  parser/family wrong
#
# No-op safety:
#   enabling on a non-reasoning model (Llama, Mistral) is harmless, not an error
#
# Where it runs:
#   server-side, at the tokenizer layer — NOT a client-side post-process


# =============================================================================
# SECTION 9 — WHAT TO LEARN NEXT
# =============================================================================
#
# 1. --tool-call-parser: same mechanism, but for splitting tool/function-call
#    JSON out of the response instead of reasoning — natural sibling for
#    agents that both think and call tools.
# 2. Streaming with SSE: learn how Server-Sent Events deltas are tagged so you
#    can build the live two-panel UI this card's CLI scenario hints at.
# 3. --reasoning-effort (where supported): controls HOW MUCH the model thinks
#    before answering — pairs with the parser to trade latency for quality.
# 4. OpenAI Chat Completions schema extensions: study how `reasoning_content`
#    differs from OpenAI's own `reasoning` field so your client stays portable.
# 5. SGLang server_arguments reference: the broader flag surface
#    (dtype, api-key, log-requests) that every parser-using deployment also
#    needs to set correctly.
