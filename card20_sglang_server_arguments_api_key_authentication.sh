#!/bin/bash
# =============================================================================
# CARD 20 — SGLang Server Arguments: API Key Authentication
# Category:    Security - Authentication
# Skill Level: Beginner
# =============================================================================
#
# ELI5: You can set an API key so only clients with the key can use your server.
#
# Reference: https://docs.sglang.io/docs/advanced_features/server_arguments
# =============================================================================


# =============================================================================
# SECTION 1 — WHAT IS API KEY AUTHENTICATION? (ELI5)
# =============================================================================
#
# Think of an apartment building with a front desk. Anyone walking up can
# ring the bell, but the concierge only lets you in if you show a key card
# that matches the one registered at the desk. Without the card, the door
# stays shut no matter how nicely you ask.
#
# SGLang is the building, and the chat/completions endpoint is the front desk.
# By default the door is wide open: any client on the network can send prompts
# and burn your GPU budget. Setting --api-key <secret> registers a key card at
# the desk. From then on, every request must carry that secret in an
# "Authorization: Bearer <secret>" header (or an "api-key" header). Requests
# missing the key, or carrying the wrong one, get a 401 and never reach the
# model.
#
# The key does not encrypt traffic and does not identify WHICH client called —
# it is the same card for everyone who knows it. So you keep it secret, you
# rotate it when staff leave, and you put HTTPS in front of it for the
# encryption it does not provide.
#
# So in code, that means: --api-key <secret> turns on a bearer-token check at
# the API layer; clients must send the matching secret in a header or they are
# rejected before any GPU work happens.


# =============================================================================
# SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
# =============================================================================
#
# Without an API key, a server bound to 0.0.0.0 on a reachable network is an
# open GPU. Anyone who can reach the port can send prompts — accidental
# exposure, scrapers, or a coworker pointing a test script at the wrong host
# can rack up cost and exfiltrate model behavior. There is no "who called this"
# and no "should this caller be allowed".
#
# --- BEFORE: open server, anyone can call it -------------------------------

# No auth:
# python -m sglang.launch_server \
#   --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
#   --host 0.0.0.0 --port 30000
#
# From anywhere on the network:
# curl http://10.0.0.5:30000/v1/chat/completions \
#   -H "Content-Type: application/json" \
#   -d '{"messages":[{"role":"user","content":"Write me 5000 lines of spam."}]}'
# -> 200 OK, GPU burns for minutes, no audit trail of who asked.

# --- AFTER: API key gates every request ------------------------------------

python -m sglang.launch_server \
  --api-key my-secret-key
# Now the same request without the header:
# curl http://10.0.0.5:30000/v1/chat/completions \
#   -H "Content-Type: application/json" \
#   -d '{"messages":[{"role":"user","content":"hi"}]}'
# -> 401 Unauthorized (the model is never touched)
#
# And with the header:
# curl http://10.0.0.5:30000/v1/chat/completions \
#   -H "Authorization: Bearer my-secret-key" \
#   -H "Content-Type: application/json" \
#   -d '{"messages":[{"role":"user","content":"hi"}]}'
# -> 200 OK
#
# What improved: every caller must prove they know the secret before any GPU
# runs; accidental exposure and drive-by scrapers are stopped at the door; the
# 401 in the access log tells you someone tried without a key.


# =============================================================================
# SECTION 3 — CORE MENTAL MODEL
# =============================================================================
#
# - --api-key <secret> enables a single shared-secret check on every HTTP
#   request to the OpenAI-compatible endpoints. It is ONE secret shared by ALL
#   authorized clients, not per-user credentials.
# - The client presents the secret in EITHER of two headers:
#       Authorization: Bearer <secret>
#       api-key: <secret>
#   SGLang accepts both; pick one and be consistent across your clients.
# - The check happens in the API layer BEFORE the scheduler, so a rejected
#   request costs zero GPU time.
# - The key is sent in cleartext over HTTP unless you terminate TLS in front
#   of SGLang. --api-key is AUTHENTICATION, not ENCRYPTION.
# - Removing the flag (or restarting without it) disables auth entirely.
#
# Internal flow:
#
#   client request
#        |
#        v
#   [ SGLang API layer: header check ]
#        |
#        +-- no/wrong header --> 401 Unauthorized (GPU untouched)
#        |
#        +-- valid header   --> [ scheduler / engine ] --> 200 OK
#
# Common misconceptions:
#  1) "--api-key encrypts traffic."  WRONG. It only authenticates; wrap in
#     HTTPS (a reverse proxy or --ssl-cert) for confidentiality.
#  2) "Each client gets its own key."  WRONG out of the box. --api-key takes
#     one value; per-client keys require a gateway in front.
#  3) "The key is checked after generation."  WRONG. It is checked BEFORE the
#     scheduler, so a bad key never costs GPU time.


# =============================================================================
# SECTION 4 — APPLICATION SCENARIOS (AT LEAST 3)
# =============================================================================

# ---------------------------------------------------------------------------
# Scenario 4A — Lock down a team-shared dev server (CLI/automation)
# ---------------------------------------------------------------------------
# Problem: Acme Corp's ML team shares one dev GPU on an internal network.
# Without auth, a teammate's misconfigured script pointed at the wrong host
# once spent 40 GPU-minutes before anyone noticed. They want a single shared
# key so only team members who know it can call the server.
#
# Fit: --api-key gives one shared secret the whole team configures once; the
# 401 in the log surfaces any unauthorized caller immediately.

python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
  --api-key acme-dev-shared-2026 \
  --host 0.0.0.0 --port 30000 \
  > /home/z/my-project/download/sglang.log 2>&1 &
SERVER_PID=$!
sleep 60

# Authorized call (team member who knows the key):
# curl -s http://localhost:30000/v1/chat/completions \
#   -H "Authorization: Bearer acme-dev-shared-2026" \
#   -H "Content-Type: application/json" \
#   -d '{"model":"meta-llama/Meta-Llama-3.1-8B-Instruct",
#        "messages":[{"role":"user","content":"Acme refund window in 4 words."}]}' \
#   | jq -r '.choices[0].message.content'
# Expected output:
#   Refund within thirty days.
#
# Unauthorized call (no header):
# curl -s -o /dev/null -w "%{http_code}\n" http://localhost:30000/v1/chat/completions \
#   -H "Content-Type: application/json" \
#   -d '{"messages":[{"role":"user","content":"hi"}]}'
# Expected output:
#   401
kill $SERVER_PID


# ---------------------------------------------------------------------------
# Scenario 4B — Public-facing chat API behind a reverse proxy (web/API)
# ---------------------------------------------------------------------------
# Problem: MedLogix wants clinicians to call a summarizer from a web app over
# the public internet. The key must NEVER travel in cleartext, and the server
# must reject every caller that lacks it. They terminate TLS at NGINX and let
# SGLang enforce the bearer check.
#
# Fit: --api-key enforces authentication at the app layer; NGINX adds the
# encryption the key itself does not provide. The client uses the same
# Authorization header an OpenAI SDK would send.

python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
  --api-key medlogix-clinical-secret \
  --host 127.0.0.1 --port 30000 \
  > /home/z/my-project/download/sglang.log 2>&1 &
SERVER_PID=$!
sleep 60

# NGINX in front terminates TLS and forwards to 127.0.0.1:30000.
# Client call over HTTPS (header passes through unchanged):
# curl -s https://api.medlogix.internal/v1/chat/completions \
#   -H "Authorization: Bearer medlogix-clinical-secret" \
#   -H "Content-Type: application/json" \
#   -d '{"model":"meta-llama/Meta-Llama-3.1-8B-Instruct",
#        "messages":[{"role":"user",
#        "content":"One-line summary: 54yo male, cough x3w, smoker."}]}' \
#   | jq -r '.choices[0].message.content'
# Expected output:
#   Smoking 54yo male with 3-week cough needs chest imaging.
# The secret traveled encrypted (HTTPS) and was enforced by SGLang (401 without it).
kill $SERVER_PID


# ---------------------------------------------------------------------------
# Scenario 4C — CI gate that the server actually enforces the key (testing)
# ---------------------------------------------------------------------------
# Problem: Northwind Logistics' deploy sets --api-key, but an operator once
# forgot the flag on a staging box and the server ran open for a week. CI
# should fail if a no-header request does NOT return 401.
#
# Fit: A tiny Bash assertion: launch with the key, send a request WITHOUT the
# header, and require a 401. If the server returns 200, the key was not
# enforced — fail the deploy.

python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
  --api-key northwind-prod-2026 \
  --port 30000 \
  > /home/z/my-project/download/sglang.log 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT
sleep 60

# Send a request with NO Authorization header:
CODE=$(curl -s -o /dev/null -w "%{http_code}" \
  http://localhost:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"meta-llama/Meta-Llama-3.1-8B-Instruct",
       "messages":[{"role":"user","content":"hi"}]}')
echo "no-header http_code=$CODE"
if [ "$CODE" != "401" ]; then
  echo "ERROR: server accepted a request with no key (auth NOT enforced)" >&2; exit 8
fi
echo "OK: unauthenticated requests rejected with 401"
# Expected output:
#   no-header http_code=401
#   OK: unauthenticated requests rejected with 401
# CI catches an open server before it reaches users.


# =============================================================================
# SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
# =============================================================================
# We build a deploy-and-verify script for API key auth in 4 steps.

# ---------------------------------------------------------------------------
# Step 1 — Minimal: launch with a key and confirm a missing header is rejected
# ---------------------------------------------------------------------------
# What changed: baseline. We add --api-key and observe the 401 on a bare
# request.
# Predict before running: will a request with no header return 401 or 403?

python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
  --api-key acme-secret \
  --port 30000 \
  > /home/z/my-project/download/sglang.log 2>&1 &
SERVER_PID=$!
sleep 60

CODE=$(curl -s -o /dev/null -w "%{http_code}" \
  http://localhost:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"hi"}]}')
echo "no-header -> $CODE"   # expect 401
kill $SERVER_PID


# ---------------------------------------------------------------------------
# Step 2 — Edge case A: confirm BOTH accepted headers work
# ---------------------------------------------------------------------------
# What changed & why: SGLang accepts "Authorization: Bearer" AND "api-key".
# Confirm both return 200 so your clients can use whichever an SDK prefers.
# Predict: will the "api-key" header be accepted, or only "Authorization"?

python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
  --api-key acme-secret \
  --port 30000 \
  > /home/z/my-project/download/sglang.log 2>&1 &
SERVER_PID=$!
sleep 60

CODE_BEARER=$(curl -s -o /dev/null -w "%{http_code}" \
  http://localhost:30000/v1/chat/completions \
  -H "Authorization: Bearer acme-secret" \
  -H "Content-Type: application/json" \
  -d '{"model":"meta-llama/Meta-Llama-3.1-8B-Instruct",
       "messages":[{"role":"user","content":"hi"}]}')
CODE_APIKEY=$(curl -s -o /dev/null -w "%{http_code}" \
  http://localhost:30000/v1/chat/completions \
  -H "api-key: acme-secret" \
  -H "Content-Type: application/json" \
  -d '{"model":"meta-llama/Meta-Llama-3.1-8B-Instruct",
       "messages":[{"role":"user","content":"hi"}]}')
echo "bearer=$CODE_BEARER api-key=$CODE_APIKEY"   # expect 200 200
kill $SERVER_PID


# ---------------------------------------------------------------------------
# Step 3 — Feature B: confirm a WRONG key is rejected too
# ---------------------------------------------------------------------------
# What changed & why: a missing key returning 401 is necessary but not
# sufficient — a WRONG key must also be rejected, or a typo becomes an open
# door. This guard catches "the header is present but the value is stale".
# Predict: will a wrong key return 401 or 403?

python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
  --api-key acme-secret \
  --port 30000 \
  > /home/z/my-project/download/sglang.log 2>&1 &
SERVER_PID=$!
sleep 60

CODE_WRONG=$(curl -s -o /dev/null -w "%{http_code}" \
  http://localhost:30000/v1/chat/completions \
  -H "Authorization: Bearer not-the-right-key" \
  -H "Content-Type: application/json" \
  -d '{"model":"meta-llama/Meta-Llama-3.1-8B-Instruct",
       "messages":[{"role":"user","content":"hi"}]}')
echo "wrong-key=$CODE_WRONG"   # expect 401
kill $SERVER_PID


# ---------------------------------------------------------------------------
# Step 4 — Harden: load key from env, validate all three auth states
# ---------------------------------------------------------------------------
# What changed & why: production shape. We (a) refuse to hard-code the secret
# by reading it from an env var and failing if unset, (b) assert the missing-
# header case returns 401, (c) assert the valid-header case returns 200,
# (d) assert the wrong-key case returns 401. Four independent gates.
# Predict: which gate fails first if the operator forgets to export the env var?

set -uo pipefail
MODEL_PATH="meta-llama/Meta-Llama-3.1-8B-Instruct"

# Guard A: never hard-code; require the secret from the environment.
if [ -z "${SGLANG_API_KEY:-}" ]; then
  echo "ERROR: SGLANG_API_KEY env var is not set; refusing to launch" >&2; exit 2
fi

python -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --api-key "$SGLANG_API_KEY" \
  --port 30000 \
  > /home/z/my-project/download/sglang.log 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT
sleep 60

URL="http://localhost:30000/v1/chat/completions"
BODY='{"model":"'"$MODEL_PATH"'","messages":[{"role":"user","content":"hi"}]}'

# Guard B: missing header -> 401.
NO_HDR=$(curl -s -o /dev/null -w "%{http_code}" -H "Content-Type: application/json" \
         -d "$BODY" "$URL")
# Guard C: valid header -> 200.
OK_HDR=$(curl -s -o /dev/null -w "%{http_code}" -H "Content-Type: application/json" \
         -H "Authorization: Bearer $SGLANG_API_KEY" -d "$BODY" "$URL")
# Guard D: wrong key -> 401.
BAD_HDR=$(curl -s -o /dev/null -w "%{http_code}" -H "Content-Type: application/json" \
          -H "Authorization: Bearer wrong" -d "$BODY" "$URL")

echo "no-header=$NO_HDR valid=$OK_HDR wrong=$BAD_HDR"
[ "$NO_HDR" = "401" ] && [ "$OK_HDR" = "200" ] && [ "$BAD_HDR" = "401" ] \
  && echo "OK: auth enforced on all three states" \
  || { echo "ERROR: auth gates did not all pass" >&2; exit 3; }
# Expected: no-header=401 valid=200 wrong=401, then the OK line.


# =============================================================================
# SECTION 6 — EXERCISES (EXACTLY 3) + SOLUTIONS
# =============================================================================

# ---------------------------------------------------------------------------
# EASY — "Launch with a key and confirm a missing header returns 401"
# ---------------------------------------------------------------------------
# Problem: Launch Llama-3.1-8B-Instruct with --api-key acme-secret, send a
# chat request with NO Authorization header, and print the HTTP status code.
# Acceptance: the printed code is 401.

# Starter code:
# python -m sglang.launch_server \
#   --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
#   --port 30000 > /home/z/my-project/download/sglang.log 2>&1 &
# sleep 60
# TODO: add --api-key acme-secret above
# TODO: curl with NO auth header and print the http_code

# <details><summary>Hint</summary>
# Capture only the status: curl -s -o /dev/null -w "%{http_code}" URL.
# Send a minimal body so the request shape is valid even though it will be rejected.
# </details>

# <details><summary>Show solution</summary>
# python -m sglang.launch_server \
#   --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
#   --api-key acme-secret \
#   --port 30000 > /home/z/my-project/download/sglang.log 2>&1 &
# sleep 60
# CODE=$(curl -s -o /dev/null -w "%{http_code}" \
#   http://localhost:30000/v1/chat/completions \
#   -H "Content-Type: application/json" \
#   -d '{"model":"meta-llama/Meta-Llama-3.1-8B-Instruct",
#        "messages":[{"role":"user","content":"hi"}]}')
# echo "http_code=$CODE"
#
# Explanation (line by line):
#  --api-key acme-secret   -> registers the shared secret at the API layer
#  -o /dev/null            -> discard the body; we only want the status
#  -w "%{http_code}"       -> print just the HTTP status code
#  no Authorization header -> SGLang rejects before any GPU work
#
# Expected output:
#   http_code=401
#
# Why this works: with --api-key set, the API layer requires the bearer header;
# its absence yields 401 from the auth middleware, not from the model.
# </details>


# ---------------------------------------------------------------------------
# MEDIUM — "Confirm BOTH accepted headers work, and a wrong key is rejected"
# ---------------------------------------------------------------------------
# Problem: Launch with --api-key acme-secret. Send THREE requests:
#   (1) Authorization: Bearer acme-secret
#   (2) api-key: acme-secret
#   (3) Authorization: Bearer wrong
# Print the HTTP code for each and assert the pattern 200, 200, 401.
# Acceptance: code(1)==200 AND code(2)==200 AND code(3)==401.

# Starter code:
# python -m sglang.launch_server --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
#   --api-key acme-secret --port 30000 > sglang.log 2>&1 &
# sleep 60
# TODO: send (1) with Authorization: Bearer acme-secret
# TODO: send (2) with api-key: acme-secret
# TODO: send (3) with Authorization: Bearer wrong
# TODO: print all three codes and assert 200/200/401

# <details><summary>Hint</summary>
# Use two -H flags to send both Content-Type and the auth header in one curl.
# Assert with: [ "$C1" = 200 ] && [ "$C2" = 200 ] && [ "$C3" = 401 ] && echo PASS
# </details>

# <details><summary>Show solution</summary>
# python -m sglang.launch_server --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
#   --api-key acme-secret --port 30000 > /home/z/my-project/download/sglang.log 2>&1 &
# PID=$!; sleep 60
# URL=http://localhost:30000/v1/chat/completions
# BODY='{"model":"meta-llama/Meta-Llama-3.1-8B-Instruct","messages":[{"role":"user","content":"hi"}]}'
# C1=$(curl -s -o /dev/null -w "%{http_code}" -H "Content-Type: application/json" \
#      -H "Authorization: Bearer acme-secret" -d "$BODY" "$URL")
# C2=$(curl -s -o /dev/null -w "%{http_code}" -H "Content-Type: application/json" \
#      -H "api-key: acme-secret" -d "$BODY" "$URL")
# C3=$(curl -s -o /dev/null -w "%{http_code}" -H "Content-Type: application/json" \
#      -H "Authorization: Bearer wrong" -d "$BODY" "$URL")
# kill $PID 2>/dev/null
# echo "bearer=$C1 api-key=$C2 wrong=$C3"
# [ "$C1" = 200 ] && [ "$C2" = 200 ] && [ "$C3" = 401 ] && echo PASS || echo FAIL
#
# Explanation:
#  three curls, only the auth header/value differs  -> isolates the variable
#  both accepted headers tested      -> proves SDKs using either form work
#  wrong-key tested                  -> proves a stale/typo'd key is rejected
#  combined assertion                -> one PASS/FAIL verdict for CI
#
# Expected output:
#   bearer=200 api-key=200 wrong=401
#   PASS
#
# Why this works: SGLang's auth middleware accepts either header form but
# requires the VALUE to match the registered secret exactly; a wrong value is
# indistinguishable from no key and yields the same 401.
# </details>


# ---------------------------------------------------------------------------
# CHALLENGING — "Rotate the key with zero downtime and verify both old+new"
# ---------------------------------------------------------------------------
# Problem: You must rotate the API key from acme-old to acme-new WITHOUT
# rejecting valid clients during the swap. Since --api-key takes ONE value,
# the rotation strategy is: (1) stand up a second server with the NEW key on a
# different port, (2) verify the new key works on the new port AND the old key
# still works on the old port, (3) cut traffic to the new port, (4) tear down
# the old server. Write a Bash script that performs steps 1, 2, and 4 and
# prints the four HTTP codes (old-port-old-key, new-port-new-key,
# old-port-new-key [expect 401], new-port-old-key [expect 401]).
# Acceptance: prints 200, 200, 401, 401 in that order.

# Starter code:
# OLD=acme-old; NEW=acme-new
# TODO: launch server A on port 30000 with --api-key $OLD
# TODO: launch server B on port 30001 with --api-key $NEW
# TODO: probe:  A+OLD, B+NEW, A+NEW (expect 401), B+OLD (expect 401)
# TODO: print four codes; assert 200,200,401,401
# TODO: tear down both servers

# <details><summary>Hint</summary>
# Run both servers in the background and remember both PIDs.
# A wrong-key probe against a server returns 401, which is what you WANT for
# the cross-checks — that proves the two servers enforce DIFFERENT keys.
# </details>

# <details><summary>Show solution</summary>
# set -uo pipefail
# OLD=acme-old; NEW=acme-new
# MODEL=meta-llama/Meta-Llama-3.1-8B-Instruct
# BODY='{"model":"'"$MODEL"'","messages":[{"role":"user","content":"hi"}]}'
#
# # Stand up the OLD server on 30000 and the NEW server on 30001.
# python -m sglang.launch_server --model-path "$MODEL" --api-key "$OLD" \
#   --port 30000 > /home/z/my-project/download/sglang_old.log 2>&1 &
# PID_OLD=$!
# python -m sglang.launch_server --model-path "$MODEL" --api-key "$NEW" \
#   --port 30001 > /home/z/my-project/download/sglang_new.log 2>&1 &
# PID_NEW=$!
# trap 'kill $PID_OLD $PID_NEW 2>/dev/null' EXIT
# sleep 60
#
# probe() {  # $1=port $2=key  -> prints http_code
#   curl -s -o /dev/null -w "%{http_code}" \
#     -H "Content-Type: application/json" \
#     -H "Authorization: Bearer $2" -d "$BODY" \
#     "http://localhost:$1/v1/chat/completions"
# }
#
# C1=$(probe 30000 "$OLD")   # old port, old key -> 200
# C2=$(probe 30001 "$NEW")   # new port, new key -> 200
# C3=$(probe 30000 "$NEW")   # old port, new key -> 401 (old server rejects NEW)
# C4=$(probe 30001 "$OLD")   # new port, old key -> 401 (new server rejects OLD)
# echo "$C1 $C2 $C3 $C4"
# [ "$C1" = 200 ] && [ "$C2" = 200 ] && [ "$C3" = 401 ] && [ "$C4" = 401 ] \
#   && echo PASS || echo FAIL
#
# Explanation:
#  two servers, two ports, two keys     -> lets both run during the cutover
#  probe() helper                       -> one curl shape, parameterized by port+key
#  cross-checks (C3, C4) expect 401     -> proves the servers enforce DIFFERENT keys
#  trap kill both PIDs                  -> always tear down, even on failure
#
# Expected output:
#   200 200 401 401
#   PASS
#
# Why this works: because --api-key is single-valued, zero-downtime rotation
# needs a second server with the new key while the old one keeps serving;
# the 401 cross-checks prove clients cannot use the old key against the new
# server (and vice versa), so the cutover is clean once traffic moves to 30001.
# </details>


# =============================================================================
# SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
# =============================================================================
#
# Pitfall 1 — Hard-coding the key in the launch script
#   Symptom: the secret ends up in git or in `ps aux` output.
#   Cause:   --api-key my-secret is visible in the process table and scripts.
#   Fix:     read from an env var:
#            --api-key "$SGLANG_API_KEY"   (and export it from a secrets manager)
#
# Pitfall 2 — Assuming --api-key encrypts traffic
#   Symptom: key enforced, but a network sniffer still reads prompts in clear.
#   Cause:   --api-key authenticates; HTTP itself is cleartext.
#   Fix:     terminate TLS in front (NGINX/Envoy) or use --ssl-cert/--ssl-key.
#
# Pitfall 3 — Client sends the key in the wrong header
#   Symptom: client gets 401 even though it "has the key".
#   Cause:   sent as "X-API-Key" or "key" instead of "Authorization: Bearer"
#            or "api-key".
#   Fix:     use one of the two accepted headers:
#            -H "Authorization: Bearer $SGLANG_API_KEY"
#            -H "api-key: $SGLANG_API_KEY"
#
# Pitfall 4 — Restarting without the flag silently disables auth
#   Symptom: after a restart the server is suddenly open.
#   Cause:   the new launch omitted --api-key (it is not persisted anywhere).
#   Fix:     wrap launch in a script that ALWAYS injects the env-var key, and
#            add the CI gate from Scenario 4C to fail on a non-401 no-header probe.
#
# Pitfall 5 — Needing per-client keys
#   Symptom: "I want to revoke just one client's access" but revoking rotates
#            the secret for everyone.
#   Cause:   --api-key is a single shared secret.
#   Fix:     put a gateway in front that issues and validates per-client keys,
#            then forwards a single shared key to SGLang.
#
# Debugging checklist (run in order):
#   [ ] 1. Is --api-key actually present in the launch command (and in `ps`)?
#   [ ] 2. Does a no-header request return 401 (not 200)?
#   [ ] 3. Does the client use "Authorization: Bearer" OR "api-key" exactly?
#   [ ] 4. Is the secret read from an env var, not hard-coded in the script?
#   [ ] 5. Is TLS terminated in front of SGLang for any network-facing deploy?


# =============================================================================
# SECTION 8 — CHEAT SHEET
# =============================================================================
#
# Flag:        --api-key <secret>
# Accepted client headers (either one):
#   Authorization: Bearer <secret>
#   api-key: <secret>
#
# Launch (env-var, never hard-code):
#   export SGLANG_API_KEY=acme-secret
#   python -m sglang.launch_server \
#     --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
#     --api-key "$SGLANG_API_KEY"
#
# Authenticated request:
#   curl -s http://localhost:30000/v1/chat/completions \
#     -H "Authorization: Bearer $SGLANG_API_KEY" \
#     -H "Content-Type: application/json" \
#     -d '{"model":"...","messages":[{"role":"user","content":"hi"}]}'
#
# Verify auth is enforced (expect 401):
#   curl -s -o /dev/null -w "%{http_code}" http://localhost:30000/v1/chat/completions \
#     -H "Content-Type: application/json" -d '{...}'
#   # -> 401
#
# Verify wrong key is rejected (expect 401):
#   ... -H "Authorization: Bearer wrong" -d '{...}'   # -> 401
#
# What it is NOT:
#   - not encryption -> add TLS (reverse proxy or --ssl-cert/--ssl-key)
#   - not per-client -> one shared secret; use a gateway for per-client keys
#   - not persisted -> a restart without the flag reopens the server
#
# CI gate (fail if auth is off):
#   CODE=$(curl -s -o /dev/null -w "%{http_code}" ... -d '{...}')
#   [ "$CODE" = "401" ] || { echo "auth NOT enforced"; exit 1; }


# =============================================================================
# SECTION 9 — WHAT TO LEARN NEXT
# =============================================================================
#
# 1. TLS termination (--ssl-cert / --ssl-key, or a reverse proxy): --api-key
#    only authenticates; the natural next step is encrypting the secret in
#    transit so a sniffer cannot read it off the wire.
# 2. Per-client key gateways: when one shared secret is not enough, an Envoy /
#    NGINX / Kong layer in front issues and validates individual keys, then
#    forwards one shared key to SGLang.
# 3. --host binding: pair --api-key with binding to 127.0.0.1 or a private
#    interface so the server is not even reachable from the public network.
# 4. OAuth / JWT patterns: for multi-tenant deploys, study how a gateway can
#    validate JWTs upstream and map them to the single SGLang shared key.
# 5. Server_arguments reference broadly: --dtype, --log-requests, --model-name
#    are the other beginner flags every authenticated deployment also needs to
#    set correctly alongside --api-key.
