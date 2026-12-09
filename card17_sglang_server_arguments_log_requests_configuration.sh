#!/bin/bash
# =============================================================================
# CARD 17 — SGLang Server Arguments: Log Requests Configuration
# Category:    Configuration - Logging
# Skill Level: Beginner
# =============================================================================
#
# ELI5: You can make the server log every request it receives, which is helpful
# for debugging.
#
# Reference: https://docs.sglang.io/docs/advanced_features/server_arguments
# =============================================================================


# =============================================================================
# SECTION 1 — WHAT IS REQUEST LOGGING? (ELI5)
# =============================================================================
#
# Picture a post office where every letter passes through a sorting room. The
# sorter can either quietly slide each envelope into its slot, or pause and
# write down on a clipboard: who sent it, when it arrived, how heavy it was,
# and where it went. That clipboard is the request log.
#
# SGLang is the post office; incoming HTTP requests are the letters. By
# default it works silently — fast and quiet. When you turn on request logging
# with --log-requests, the server starts writing a clipboard entry for every
# request: the timestamp, the prompt (or a slice of it), the generated tokens,
# and how long the whole thing took. --log-requests-level is the pen you pick:
# level 0 jots the bare minimum, level 2 writes a full transcript.
#
# The clipboard is great while you are figuring out why mail is going missing,
# but in a busy post office it slows everyone down and fills the room with
# paper — so you turn it off once things run smoothly.
#
# So in code, that means: --log-requests flips logging on, --log-requests-level
# chooses how much detail each clipboard entry gets, and you leave both off in
# production to keep the post office fast.


# =============================================================================
# SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
# =============================================================================
#
# Without request logging, a misbehaving client is invisible. You see high GPU
# usage and slow responses but you cannot tell WHICH request caused it, what
# the prompt was, or whether the model returned garbage. Debugging becomes
# archaeology on metrics dashboards instead of reading a transcript.
#
# --- BEFORE: no logging, debugging in the dark -----------------------------

# Launch silently:
# python -m sglang.launch_server \
#   --model-path meta-llama/Meta-Llama-3.1-8B-Instruct
#
# Operator sees only:
#   [2026-12-08 10:14:02] INFO: Started server process [4213]
#   [2026-12-08 10:14:02] INFO: Uvicorn running on http://0.0.0.0:30000
#
# Then a client sends a malformed prompt and the server hangs / returns empty.
# Operator has no idea what the prompt was, only that "something" is slow.
# Reproducing the bug requires guessing the exact request payload.

# --- AFTER: request logging shows the actual payloads ----------------------

python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
  --log-requests \
  --log-requests-level 2
# Now each request produces a structured log entry:
#   [2026-12-08 10:15:11] req_id=42 prompt="Summarize Acme ticket #4821..."
#   [2026-12-08 10:15:11] req_id=42 gen="Refund initiated..." t=0.82s
# The operator can grep req_id=42 and see exactly what the client sent.
#
# What improved: bugs become reproducible from the log alone, slow prompts are
# visible by their generation time, and a single request can be replayed by
# copying its logged prompt back into a curl call.


# =============================================================================
# SECTION 3 — CORE MENTAL MODEL
# =============================================================================
#
# - --log-requests is a boolean on/off switch; without it, no per-request
#   entries are written regardless of the level flag.
# - --log-requests-level controls DETAIL, not whether logging happens:
#       0 = minimal (req id, timing, token counts — no text)
#       1 = moderate (adds a short prompt/answer preview)
#       2 = full (entire prompt and generation text, per-token where relevant)
# - Log lines go to the server's stdout/stderr, the same stream uvicorn uses,
#   so `2>&1 | tee server.log` captures everything.
# - Logging happens AFTER the request completes; you do not see a half-finished
#   generation until it is done (streaming logs deltas at higher levels).
# - Cost is real: at level 2 on a busy server, log I/O competes with GPU I/O.
#
# Internal flow:
#
#   HTTP request
#        |
#        v
#   [ SGLang scheduler / engine ]
#        |
#        v
#   ... generation completes ...
#        |
#        +--> [ log-requests formatter ]  -- picks fields by --log-requests-level
#        |              |
#        |              v
#        |       server stdout/stderr  (grep, tee, rotate here)
#        v
#   HTTP response to client
#
# Common misconceptions:
#  1) "--log-requests-level 0 means logging is off."  WRONG. It means MINIMAL
#     detail; logging is still ON. Use no --log-requests at all to turn off.
#  2) "Logs are written to a file you configure."  WRONG. They go to the
#     server's stdout/stderr; redirect with shell redirection if you want a file.
#  3) "Logging is free at level 0."  WRONG. Even minimal logging on thousands
#     of QPS adds formatting + I/O cost; disable entirely in production.


# =============================================================================
# SECTION 4 — APPLICATION SCENARIOS (AT LEAST 3)
# =============================================================================

# ---------------------------------------------------------------------------
# Scenario 4A — Debugging a flaky RAG pipeline (data-processing)
# ---------------------------------------------------------------------------
# Problem: Acme Corp's internal docs assistant occasionally returns empty
# answers. The retrieved context looks fine in the retrieval logs, but the
# generation step is a black box. Engineers cannot tell whether the model got
# a bad prompt or returned an empty string.
#
# Fit: --log-requests-level 2 captures the full prompt (including the injected
# context) and the full generation, so engineers can grep the failing req_id
# and see the exact input/output pair.

python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
  --log-requests \
  --log-requests-level 2 \
  --port 30000 \
  > /home/z/my-project/download/sglang_debug.log 2>&1 &
SERVER_PID=$!
sleep 60

# Simulate a RAG request that returns empty:
curl -s http://localhost:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"meta-llama/Meta-Llama-3.1-8B-Instruct",
       "messages":[{"role":"user",
       "content":"Answer using only the context. Context: [empty].
                  Question: What is the Acme refund window?"}]}' >/dev/null

# Find the offending request and its full transcript:
# grep -n "req_id" /home/z/my-project/download/sglang_debug.log | tail -5
# grep -A2 "prompt=" /home/z/my-project/download/sglang_debug.log | tail -20
#
# Expected output (abbreviated log lines):
#   [10:22:01] req_id=7 prompt="Answer using only the context. Context: [empty].
#              Question: What is Acme's refund window?"
#   [10:22:01] req_id=7 gen="" t=0.21s
# The empty `gen=""` proves the model returned nothing given empty context.
kill $SERVER_PID


# ---------------------------------------------------------------------------
# Scenario 4B — API gateway audit trail (web/API)
# ---------------------------------------------------------------------------
# Problem: MedLogix must satisfy HIPAA audit requirements: every prompt sent to
# the clinical summarizer must be attributable to a clinician and reconstructable
# for at least 90 days. The gateway forwards requests but needs the server to
# emit the payload.
#
# Fit: --log-requests-level 1 logs a moderate preview + timing without dumping
# full PHI to stdout at level 2 (which would bloat logs). The gateway tags
# each request with a clinician id via a custom header before forwarding.

python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
  --log-requests \
  --log-requests-level 1 \
  --port 30000 \
  2>&1 | tee -a /home/z/my-project/download/medlogix_audit.log &
SERVER_PID=$!
sleep 60

# Gateway forwards with an audit header:
# curl -s http://localhost:30000/v1/chat/completions \
#   -H "Content-Type: application/json" \
#   -H "X-Clinician-Id: dr-ames-7741" \
#   -d '{"model":"meta-llama/Meta-Llama-3.1-8B-Instruct",
#        "messages":[{"role":"user",
#        "content":"Summarize intake for patient 4471, visit 2026-12-01."}]}'
#
# Expected output (audit log lines, level 1 keeps PHI preview short):
#   [10:31:55] req_id=12 prompt_preview="Summarize intake for patient..."
#   [10:31:55] req_id=12 gen_preview="54yo male, persistent cough x3w..."
#              t=0.74s in=18 out=42
# The audit log is rotated and retained for 90 days by the log shipper.
kill $SERVER_PID


# ---------------------------------------------------------------------------
# Scenario 4C — CLI load-test harness that finds slow prompts (CLI/automation)
# ---------------------------------------------------------------------------
# Problem: Northwind Logistics wants to find which of 20 prompts in their
# route-optimizer suite take the longest, so they can shorten them. They have
# no metrics pipeline yet — only the server log.
#
# Fit: --log-requests (level 0 is enough — timing only) emits per-request `t=`
# values; a tiny awk script ranks prompts by latency without any extra tooling.

python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
  --log-requests \
  --log-requests-level 0 \
  --port 30000 \
  > /home/z/my-project/download/northwind_bench.log 2>&1 &
SERVER_PID=$!
sleep 60

# Fire the prompt suite:
# for P in "route Seattle Portland Vancouver" \
#          "optimize 3 warehouse drops Seattle area" \
#          "minimize km 5 stops Bellevue Redmond Kirkland"; do
#   curl -s http://localhost:30000/v1/chat/completions \
#     -H "Content-Type: application/json" \
#     -d "{\"model\":\"meta-llama/Meta-Llama-3.1-8B-Instruct\",
#          \"messages\":[{\"role\":\"user\",\"content\":\"$P\"}]}" >/dev/null
# done
#
# Rank by generation time parsed from the log:
# grep "req_id" /home/z/my-project/download/northwind_bench.log \
#   | grep -oP 'req_id=\d+.*?t=\K[0-9.]+' \
#   | sort -rn | head -3
#
# Expected output (top 3 slowest, seconds):
#   1.83
#   1.21
#   0.74
# The 1.83s prompt is the candidate to shorten.
kill $SERVER_PID


# =============================================================================
# SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
# =============================================================================
# We build a small debugging harness that captures a flaky request and replays
# it, growing in 4 steps.

# ---------------------------------------------------------------------------
# Step 1 — Minimal: launch with logging and capture one request
# ---------------------------------------------------------------------------
# What changed: baseline only. Confirm a log file appears with req_id lines.
# Predict before running: will the log file exist before any request arrives?

python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
  --log-requests \
  --port 30000 \
  > /home/z/my-project/download/sglang.log 2>&1 &
SERVER_PID=$!
sleep 60

curl -s http://localhost:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"meta-llama/Meta-Llama-3.1-8B-Instruct",
       "messages":[{"role":"user","content":"Acme refund policy in 5 words."}]}' \
  >/dev/null
# Confirm we captured something:
wc -l /home/z/my-project/download/sglang.log
kill $SERVER_PID


# ---------------------------------------------------------------------------
# Step 2 — Edge case A: choose a level and verify detail changes
# ---------------------------------------------------------------------------
# What changed & why: add --log-requests-level 2 and confirm the FULL prompt
# appears in the log (level 0 would only show timing). This is what you need
# to reproduce a bug from the log alone.
# Predict: at level 2, will the log contain the literal string "Acme refund"?

python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
  --log-requests \
  --log-requests-level 2 \
  --port 30000 \
  > /home/z/my-project/download/sglang.log 2>&1 &
SERVER_PID=$!
sleep 60

curl -s http://localhost:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"meta-llama/Meta-Llama-3.1-8B-Instruct",
       "messages":[{"role":"user","content":"Acme refund policy in 5 words."}]}' \
  >/dev/null

# Verify the full prompt is logged:
grep -c "Acme refund policy" /home/z/my-project/download/sglang.log
# Expected: 1 (or more) — the level-2 log contains the literal prompt text.
kill $SERVER_PID


# ---------------------------------------------------------------------------
# Step 3 — Feature B: extract the failing req_id and replay it
# ---------------------------------------------------------------------------
# What changed & why: now we USE the log. We find the req_id whose generation
# was empty, pull its prompt back out, and re-send it. This is the debugging
# payoff — reproduction from the log.
# Predict: if the original request had empty output, will the replay also be
# empty? (Often yes — that proves it is a prompt problem, not a transient one.)

python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
  --log-requests \
  --log-requests-level 2 \
  --port 30000 \
  > /home/z/my-project/download/sglang.log 2>&1 &
SERVER_PID=$!
sleep 60

# Send a deliberately bad request:
curl -s http://localhost:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"meta-llama/Meta-Llama-3.1-8B-Instruct",
       "messages":[{"role":"user","content":""}]}' >/dev/null

# Find the req_id whose prompt was empty and pull the prompt back out:
FAIL_ID=$(grep -oP 'req_id=\K\d+' /home/z/my-project/download/sglang.log | tail -1)
echo "replaying req_id=$FAIL_ID"
REPLAY_PROMPT=$(grep "req_id=$FAIL_ID" /home/z/my-project/download/sglang.log \
                | grep -oP 'prompt="\K[^"]*' | head -1)
echo "replay prompt: [$REPLAY_PROMPT]"
kill $SERVER_PID


# ---------------------------------------------------------------------------
# Step 4 — Harden: rotate, validate, and disable in production
# ---------------------------------------------------------------------------
# What changed & why: production hardening. We (a) fail if the log file is
# missing or empty, (b) cap the log size with logrotate-style truncation,
# (c) provide a separate "production" launch with logging OFF.
# Predict: which guard fires if the server failed to start?

set -uo pipefail
LOG=/home/z/my-project/download/sglang.log
MAX_BYTES=$((10 * 1024 * 1024))   # 10 MB cap

# Guard A: log path must be writable before we even start.
if ! : > "$LOG"; then
  echo "ERROR: cannot write to $LOG" >&2; exit 2
fi

# Guard B: truncate if the existing log exceeds the cap (poor-man's rotation).
if [ -f "$LOG" ] && [ "$(stat -c%s "$LOG")" -gt "$MAX_BYTES" ]; then
  tail -c "$((MAX_BYTES / 2))" "$LOG" > "$LOG.tmp" && mv "$LOG.tmp" "$LOG"
fi

# Debug launch — logging ON, level 2:
python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
  --log-requests \
  --log-requests-level 2 \
  --port 30000 \
  > "$LOG" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT
sleep 60

# Guard C: confirm the log actually grew (server is alive + logging).
if [ "$(wc -l < "$LOG")" -lt 1 ]; then
  echo "ERROR: server did not start or log is empty" >&2; exit 3
fi
echo "debug log live at $LOG ($(wc -l < "$LOG") lines)"

# Production launch (separate, logging OFF for throughput):
# python -m sglang.launch_server \
#   --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
#   --port 30000
# No --log-requests => no per-request entries, max throughput.


# =============================================================================
# SECTION 6 — EXERCISES (EXACTLY 3) + SOLUTIONS
# =============================================================================

# ---------------------------------------------------------------------------
# EASY — "Turn on logging and confirm a request appears"
# ---------------------------------------------------------------------------
# Problem: Launch Llama-3.1-8B-Instruct WITH request logging, send one chat
# request, and confirm the log file contains at least one req_id line.
# Acceptance: a grep for "req_id" in the log file returns >= 1 line.

# Starter code:
# python -m sglang.launch_server \
#   --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
#   --port 30000 > /home/z/my-project/download/sglang.log 2>&1 &
# sleep 60
# TODO: add the logging flag(s) above
# TODO: send a chat request
# TODO: grep the log for req_id and assert >= 1 line

# <details><summary>Hint</summary>
# The on/off switch is --log-requests (no value).
# Confirm with: grep -c "req_id" /home/z/my-project/download/sglang.log
# </details>

# <details><summary>Show solution</summary>
# python -m sglang.launch_server \
#   --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
#   --log-requests \
#   --port 30000 > /home/z/my-project/download/sglang.log 2>&1 &
# sleep 60
# curl -s http://localhost:30000/v1/chat/completions \
#   -H "Content-Type: application/json" \
#   -d '{"model":"meta-llama/Meta-Llama-3.1-8B-Instruct",
#        "messages":[{"role":"user","content":"Hello from Acme."}]}' >/dev/null
# LINES=$(grep -c "req_id" /home/z/my-project/download/sglang.log)
# echo "req_id lines: $LINES"
# [ "$LINES" -ge 1 ] || { echo "FAIL"; exit 1; }
#
# Explanation (line by line):
#  --log-requests            -> boolean on switch, no value needed
#  > ... 2>&1                -> capture stdout+stderr into the log file
#  sleep 60                  -> wait for model weights to load before curl
#  grep -c "req_id"          -> count request entries; >= 1 means logging works
#
# Expected output:
#   req_id lines: 1
#
# Why this works: --log-requests emits one req_id entry per completed request;
# a single curl guarantees at least one line.
# </details>


# ---------------------------------------------------------------------------
# MEDIUM — "Compare levels 0 and 2 on the same prompt"
# ---------------------------------------------------------------------------
# Problem: Send the SAME prompt to a server launched at --log-requests-level 0,
# then to one launched at --log-requests-level 2. Show that level 2 contains
# the literal prompt text and level 0 does not.
# Acceptance: level-2 log contains the literal string "Acme refund window";
# level-0 log does NOT contain that string.

# Starter code:
# python -m sglang.launch_server --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
#   --log-requests --log-requests-level 0 --port 30000 > level0.log 2>&1 &
# sleep 60
# TODO: send the prompt "Acme refund window?" to level-0 server
# TODO: kill it, launch a level-2 server on the same port, send the same prompt
# TODO: assert level2.log contains the string, level0.log does not

# <details><summary>Hint</summary>
# Reuse the same port by killing the first server before starting the second.
# Test with: grep -q "Acme refund window" file.log && echo found || echo missing
# </details>

# <details><summary>Show solution</summary>
# PROMPT="Acme refund window?"
# kill_server() { pkill -f "sglang.launch_server" 2>/dev/null; sleep 5; }
#
# # Level 0 run
# kill_server
# python -m sglang.launch_server --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
#   --log-requests --log-requests-level 0 --port 30000 > /home/z/my-project/download/level0.log 2>&1 &
# sleep 60
# curl -s http://localhost:30000/v1/chat/completions -H "Content-Type: application/json" \
#   -d "{\"model\":\"meta-llama/Meta-Llama-3.1-8B-Instruct\",
#        \"messages\":[{\"role\":\"user\",\"content\":\"$PROMPT\"}]}" >/dev/null
#
# # Level 2 run
# kill_server
# python -m sglang.launch_server --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
#   --log-requests --log-requests-level 2 --port 30000 > /home/z/my-project/download/level2.log 2>&1 &
# sleep 60
# curl -s http://localhost:30000/v1/chat/completions -H "Content-Type: application/json" \
#   -d "{\"model\":\"meta-llama/Meta-Llama-3.1-8B-Instruct\",
#        \"messages\":[{\"role\":\"user\",\"content\":\"$PROMPT\"}]}" >/dev/null
# kill_server
#
# grep -q "$PROMPT" /home/z/my-project/download/level2.log && echo "level2: found" || echo "level2: MISSING"
# grep -q "$PROMPT" /home/z/my-project/download/level0.log && echo "level0: found" || echo "level0: missing (expected)"
#
# Explanation:
#  two server runs, same port, same prompt   -> isolates the level variable
#  grep -q ... && echo found || echo MISSING -> boolean assertion per file
#  level 0 logs timing only, not prompt text  -> expected to be missing
#
# Expected output:
#   level2: found
#   level0: missing (expected)
#
# Why this works: the level flag controls which formatter fields are emitted;
# prompt text is a level-2-only field, so level 0 omits it by design.
# </details>


# ---------------------------------------------------------------------------
# CHALLENGING — "Find the slowest prompt in a log and replay it"
# ---------------------------------------------------------------------------
# Problem: Given a sglang.log produced with --log-requests (any level, since
# timing `t=` is always present), write a Bash script that (1) finds the
# request with the MAX generation time, (2) extracts that request's req_id,
# (3) prints the timing, and (4) handles the error case where NO `t=` lines
# exist (logging was off) by exiting non-zero with a clear message.
# Acceptance: prints `slowest req_id=N t=X.XXs`; exits 8 if no timing lines.

# Starter code:
# LOG=/home/z/my-project/download/sglang.log
# TODO: extract all "req_id=...t=X.XXs" pairs
# TODO: find the max t, print its req_id
# TODO: if no t= lines exist, echo error and exit 8

# <details><summary>Hint</summary>
# Use grep -oP to pull req_id and t= from the same line, then sort -t= -k3 -rn.
# Test the empty case by pointing LOG at a file with no req_id lines.
# </details>

# <details><summary>Show solution</summary>
# set -uo pipefail
# LOG="${1:-/home/z/my-project/download/sglang.log}"
# if [ ! -f "$LOG" ]; then echo "ERROR: log $LOG missing" >&2; exit 2; fi
#
# # Pull lines that have BOTH req_id and t= (timing is logged at every level).
# TIMING=$(grep -oP 'req_id=\K\d+.*?t=\K[0-9.]+' "$LOG")
# if [ -z "$TIMING" ]; then
#   echo "ERROR: no timing lines in $LOG — was --log-requests set?" >&2
#   exit 8
# fi
#
# # Re-pull req_id and t= as paired columns so we can sort by t= descending.
# # Each log line has the form: ... req_id=12 ... t=1.83 ...
# PAIRS=$(grep -oP 'req_id=\K\d+' "$LOG" | paste - <(grep -oP 't=\K[0-9.]+' "$LOG"))
# SLOWEST=$(echo "$PAIRS" | sort -k2 -rn | head -1)
# SLOW_ID=$(echo "$SLOWEST" | cut -f1)
# SLOW_T=$(echo "$SLOWEST"  | cut -f2)
# echo "slowest req_id=$SLOW_ID t=${SLOW_T}s"
# exit 0
#
# Explanation:
#  grep -oP 'req_id=\K\d+'     -> extract just the digits of each req_id
#  paste - <(grep ... t=)      -> pair req_id column with t= column line-by-line
#  sort -k2 -rn | head -1      -> rank by t descending, take the top row
#  empty TIMING guard          -> distinct exit code 8 for "logging was off"
#
# Expected output:
#   slowest req_id=12 t=1.83s
#
# Empty-log case:
#   ERROR: no timing lines in .../sglang.log — was --log-requests set?
#   (exit status 8)
#
# Why this works: timing (t=) is emitted at every log level, so the slowest
# prompt is recoverable even from a level-0 log; the guard turns "logging was
# off" from a silent empty result into a loud, distinct failure code.
# </details>


# =============================================================================
# SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
# =============================================================================
#
# Pitfall 1 — Forgetting --log-requests and setting only the level
#   Symptom: no per-request lines at all, despite --log-requests-level 2.
#   Cause:   the level flag does NOTHING without the on/off switch.
#   Fix:     always include both:
#            --log-requests --log-requests-level 2
#
# Pitfall 2 — Expecting logs in a configured file
#   Symptom: "where did my logs go?" — no file appears.
#   Cause:   SGLang writes to stdout/stderr; there is no --log-file flag.
#   Fix:     redirect with the shell:
#            python -m sglang.launch_server ... > server.log 2>&1
#
# Pitfall 3 — Running level 2 in production
#   Symptom: throughput drops and the log file grows by GB/hour.
#   Cause:   full prompt+generation text per request is expensive to format
#            and write.
#   Fix:     production = no --log-requests at all; debug = level 2 briefly.
#            Remove the flag entirely rather than lowering to level 0.
#
# Pitfall 4 — Logging PHI / secrets to stdout
#   Symptom: audit review finds patient data in /var/log/sglang.log.
#   Cause:   level 2 dumps full prompts; prompts contain PHI or API keys.
#   Fix:     use level 0 or 1 in regulated environments, and restrict the log
#            file's filesystem permissions to the operator group only.
#
# Pitfall 5 — Log grows unbounded and fills the disk
#   Symptom: server crashes with "No space left on device".
#   Cause:   no rotation on the redirected log file.
#   Fix:     pipe through logrotate, or cap inline:
#            tail -c 5242880 sglang.log > tmp && mv tmp sglang.log
#
# Debugging checklist (run in order):
#   [ ] 1. Is --log-requests (the on/off switch) actually present in the launch?
#   [ ] 2. Is stdout/stderr redirected to a file you can read?
#   [ ] 3. Does the log contain ANY "req_id" lines after a test request?
#   [ ] 4. At your chosen level, does the log contain the fields you expect?
#   [ ] 5. Is logging OFF (no flag) on the production deployment?


# =============================================================================
# SECTION 8 — CHEAT SHEET
# =============================================================================
#
# On/off:      --log-requests            (boolean, no value)
# Detail:      --log-requests-level N    (0 minimal | 1 preview | 2 full)
#
# Level fields:
#   0 -> req_id, timing (t=), token counts (in/out)
#   1 -> + short prompt_preview / gen_preview
#   2 -> + full prompt text and full generation text
#
# Output sink: server stdout/stderr (redirect with > file 2>&1)
#
# Capture + rotate:
#   python -m sglang.launch_server ... --log-requests --log-requests-level 2 \
#     > server.log 2>&1 &
#   tail -c 5242880 server.log > tmp && mv tmp server.log   # 5MB cap
#
# Find a request:           grep "req_id=42" server.log
# Find slowest request:     grep -oP 't=\K[0-9.]+' server.log | sort -rn | head -1
# Confirm logging is live:  grep -c "req_id" server.log  # >= 1 after a request
#
# Production rule:          OMIT --log-requests entirely (not level 0)
# Regulated-data rule:      use level 0 or 1, never 2, for PHI/PII prompts


# =============================================================================
# SECTION 9 — WHAT TO LEARN NEXT
# =============================================================================
#
# 1. --stream and SSE logging: how streaming requests log per-delta vs the
#    single end-of-request entry this card shows — needed to debug live UIs.
# 2. Structured logging / JSON log shipping: piping SGLang's text logs into
#    Loki, ELK, or Datadog so req_id becomes a queryable field, not grep text.
# 3. --api-key: pair request logging with auth so each log line is
#    attributable to a known client, not an anonymous caller.
# 4. Metrics vs logs: SGLang also exposes /metrics (Prometheus) for throughput
#    and latency histograms — logs answer "which request", metrics answer "how
#    many and how slow on average".
# 5. Server_arguments reference broadly: --dtype, --reasoning-parser,
#    --api-key are the other beginner flags every logging-enabled deployment
#    also needs to set correctly.
