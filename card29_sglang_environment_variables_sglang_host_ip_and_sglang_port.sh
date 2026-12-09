#!/bin/bash
# =============================================================================
# CARD 29 — SGLang Environment Variables: SGLANG_HOST_IP and SGLANG_PORT
# Category: Environment Variables - Server Binding (the host/port pair)
# Skill Level: Beginner
# Reference: https://docs.sglang.io/docs/references/environment_variables
# =============================================================================
# This file is documentation-as-code. The export/echo/ip/ss blocks run safely
# and print useful state. Blocks that launch `python -m sglang.launch_server`
# or call curl require a GPU node and a running server; read and copy them in
# a GPU terminal rather than executing the whole file top to bottom.

# =============================================================================
# SECTION 1 — WHAT IS SGLANG_HOST_IP AND SGLANG_PORT? (ELI5)
# =============================================================================
#
# Think of the server as a house where visitors come to ask questions. The
# house has a street address and an apartment number.
#
# - SGLANG_HOST_IP is the street address. It decides which doorbells on the
#   block can ring. The default is 0.0.0.0, a special address that means
#   "every door on this block" — every network interface on the machine can
#   be reached. If you want only the door inside your own home (loopback),
#   you set the address to 127.0.0.1.
# - SGLANG_PORT is the apartment number. If you write a specific number on
#   the door, visitors go straight there. If you leave it blank, the building
#   manager picks the first empty apartment for you (that is auto-detection:
#   the server selects an available port on its own).
#
# So the pair (SGLANG_HOST_IP, SGLANG_PORT) is the full address visitors use:
# which doorbell can ring, and which apartment to walk up to. The defaults are
# "every doorbell" (0.0.0.0) and "pick any empty apartment" (auto-detected).
#
# So in code, that means you set these two environment variables to choose the
# server's listen address; leaving them unset gives you the all-interfaces host
# and an auto-detected port.

# =============================================================================
# SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
# =============================================================================
#
# The pain: not knowing the defaults and the auto-detect behavior causes two
# surprises. First, an operator who assumes the default host is loopback
# (safe, private) is shocked to find the server bound to 0.0.0.0 — reachable
# from every network the machine sits on, with no authentication added.
# Second, an operator who leaves SGLANG_PORT unset expects a fixed port and
# instead gets an auto-detected high port that changes every launch, so
# clients cannot find the server without scraping the log.
#
# BEFORE — relying on defaults without understanding them:

# export SGLANG_HOST_IP=          # unset -> defaults to 0.0.0.0 (ALL interfaces)
# export SGLANG_PORT=             # unset -> auto-detected (a random free port)
# python -m sglang.launch_server --model-path Qwen/Qwen2.5-0.5B-Instruct
# # Surprise 1: ss shows 0.0.0.0:<port> -> the server is on the network, open.
# # Surprise 2: the port differs each launch -> clients cannot hardcode it.

# AFTER — set the pair deliberately, knowing the defaults:

# export SGLANG_HOST_IP=127.0.0.1   # loopback only (override the 0.0.0.0 default)
# export SGLANG_PORT=8000           # fixed port (override auto-detection)
# python -m sglang.launch_server --model-path Qwen/Qwen2.5-0.5B-Instruct
# # Now: ss shows 127.0.0.1:8000 -> private, fixed, and predictable.

# What improved: the operator controls reachability (loopback vs all
# interfaces) and predictability (fixed port vs auto-detected), instead of
# being surprised by the defaults.

# =============================================================================
# SECTION 3 — CORE MENTAL MODEL
# =============================================================================
#
# - SGLANG_HOST_IP selects the network interface the listening socket binds
#   to. Default: 0.0.0.0, meaning "all IPv4 interfaces on this host".
# - SGLANG_PORT selects the TCP port. When unset (and no --port flag given),
#   the port is auto-detected: the server picks an available port, so the
#   bound port is not fixed across launches.
# - Together the pair is the listen endpoint: clients connect to
#   http://<host>:<port>. The host the CLIENT uses must be a routable address
#   on the server machine (0.0.0.0 is fine for the server bind, but a client
#   must use a real IP or hostname).
# - Because the default host is 0.0.0.0, a server launched with the env pair
#   unset is network-reachable by default; pair it with --api-key and a
#   firewall when you do not want that.
# - Both variables are read at startup; export them BEFORE launching.
#
# The pair as one endpoint:
#
#   SGLANG_HOST_IP (default 0.0.0.0)  +  SGLANG_PORT (auto-detected)
#                  \                    /
#                   \                  /
#                    v                v
#                 bind TCP socket (host, port)
#                              |
#                              v
#              client -> http://<routable host>:<port>
#
# Common misconceptions:
# - "The default host is loopback for safety." No. The default is 0.0.0.0, all
#   interfaces; the server is network-reachable unless you set 127.0.0.1.
# - "An unset SGLANG_PORT defaults to 30000." No. It is auto-detected — the
#   server selects an available port, which can change every launch.
# - "Clients connect to 0.0.0.0." 0.0.0.0 is a bind-side wildcard, not a
#   routable connect target; clients must use a real IP or hostname.

# =============================================================================
# SECTION 4 — APPLICATION SCENARIOS
# =============================================================================

# ---------------------------------------------------------------------------
# Scenario 4A — Auto-detect a free port on a shared dev box (CLI/testing)
# Problem: Five engineers share one GPU dev box and each launches an SGLang
# server for their own model. Hardcoding a fixed port causes collisions.
# Why this fits: leaving SGLANG_PORT unset lets each server auto-detect a free
# port; the launch script then reads the bound port so the owner can connect.
# ---------------------------------------------------------------------------

# Set the host to loopback for privacy; leave SGLANG_PORT unset for auto-detect.
export SGLANG_HOST_IP=127.0.0.1
unset SGLANG_PORT

LOG=/tmp/sglang_dev_$$.log
python -m sglang.launch_server --model-path Qwen/Qwen2.5-0.5B-Instruct >"$LOG" 2>&1 &
PID=$!

# The server logs the port it bound; extract the first port-looking number.
BOUND_PORT=""
for _ in $(seq 1 120); do
  BOUND_PORT=$(grep -oE 'port[: ]+[0-9]{4,5}' "$LOG" 2>/dev/null | head -1 | grep -oE '[0-9]{4,5}')
  curl -fs "http://127.0.0.1:${BOUND_PORT}/health" >/dev/null 2>&1 && break
  sleep 1
done

echo "Dev server bound to auto-detected port: ${BOUND_PORT} (pid ${PID})"
curl -s "http://127.0.0.1:${BOUND_PORT}/v1/models" | head -c 120
kill "$PID" 2>/dev/null || true
# Expected output (port varies by run):
# Dev server bound to auto-detected port: 43217 (pid 88142)
# {"object":"list","data":[{"id":"Qwen/Qwen2.5-0.5B-Instruct", ...}]}

# ---------------------------------------------------------------------------
# Scenario 4B — Bind to a specific NIC IP for a private network (API/data)
# Problem: Acme has a GPU box with two NICs: eth0 on the office LAN and eth1
# on a private model-serving VLAN (10.0.20.15). The chat app must reach the
# server ONLY over the private VLAN, never the office LAN.
# Why this fits: overriding the 0.0.0.0 default with a specific NIC IP binds
# the socket to that interface alone, so the office LAN doorbell never rings.
# ---------------------------------------------------------------------------

# List the host interfaces and IPs to pick the private NIC.
ip -br addr | awk '{print $1, $3}'
# Expected output (example):
# lo   UNKNOWN
# eth0 UP   10.0.10.7/24        # office LAN
# eth1 UP   10.0.20.15/24       # private model VLAN

# Bind to the private NIC IP, not the 0.0.0.0 default; fix the port too.
export SGLANG_HOST_IP=10.0.20.15
export SGLANG_PORT=8000
export ACME_MODEL=meta-llama/Llama-3.2-1B-Instruct

python -m sglang.launch_server --model-path "${ACME_MODEL}" --api-key acme-vlan-key &

# The chat app on the VLAN reaches the server; the office LAN does not.
curl -s "http://${SGLANG_HOST_IP}:${SGLANG_PORT}/v1/chat/completions" \
  -H "Authorization: Bearer acme-vlan-key" \
  -H "Content-Type: application/json" \
  -d '{"model":"meta-llama/Llama-3.2-1B-Instruct","messages":[{"role":"user","content":"Draft a reply to Acme ticket 4821"}]}'
# Expected output (truncated):
# {"id":"...","object":"chat.completion","choices":[{"message":{"role":"assistant","content":"Reply to ticket 4821: ..."}}]}

# ---------------------------------------------------------------------------
# Scenario 4C — Two server instances side by side with distinct pair values (data)
# Problem: A logistics route planner runs a small tagger and a larger
# summarizer on one box. Each needs its own (host, port) pair so they coexist.
# Why this fits: each instance gets its own SGLANG_HOST_IP/SGLANG_PORT values
# via per-instance env, so the two listen sockets never collide.
# ---------------------------------------------------------------------------

# Instance A: tagger on loopback, port 9001.
SGLANG_HOST_IP=127.0.0.1 SGLANG_PORT=9001 \
  python -m sglang.launch_server --model-path Qwen/Qwen2.5-0.5B-Instruct \
  --api-key logistics-tagger &
PID_A=$!

# Instance B: summarizer on loopback, port 9002 (distinct port in the pair).
SGLANG_HOST_IP=127.0.0.1 SGLANG_PORT=9002 \
  python -m sglang.launch_server --model-path Qwen/Qwen2.5-3B-Instruct \
  --api-key logistics-summarizer &
PID_B=$!

# Confirm both pairs are listening on their own (host, port).
ss -ltnp 2>/dev/null | grep -E ':(9001|9002)\b' || true
curl -s http://127.0.0.1:9001/v1/models -H "Authorization: Bearer logistics-tagger" | head -c 80
curl -s http://127.0.0.1:9002/v1/models -H "Authorization: Bearer logistics-summarizer" | head -c 80
kill "$PID_A" "$PID_B" 2>/dev/null || true
# Expected output (truncated):
# LISTEN ... 127.0.0.1:9001 ...
# LISTEN ... 127.0.0.1:9002 ...
# {"object":"list","data":[{"id":"Qwen/Qwen2.5-0.5B-Instruct", ...}]}
# {"object":"list","data":[{"id":"Qwen/Qwen2.5-3B-Instruct", ...}]}

# =============================================================================
# SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
# =============================================================================
#
# We build a launcher that uses the pair deliberately: explicit values first,
# then auto-detect for the port, then a specific NIC IP, then hardening.

# STEP 1 — minimal: set both pair values explicitly (the stable pattern)
# ---------------------------------------------------------------------------

# launch_pair.sh — step 1
export SGLANG_HOST_IP=127.0.0.1
export SGLANG_PORT=8000
python -m sglang.launch_server --model-path Qwen/Qwen2.5-0.5B-Instruct
# What changed: both pair members set explicitly; no flags, no defaults relied on.
# Why: the stable, predictable configuration — fixed host and fixed port.
# Run: bash launch_pair.sh
# Expected: server binds 127.0.0.1:8000.
# Predict before you run: if you swap SGLANG_HOST_IP to 0.0.0.0, who can reach
# it? Every local interface (network-reachable), not loopback alone.

# STEP 2 — edge A: rely on auto-detect for SGLANG_PORT, discover the bound port
# ---------------------------------------------------------------------------

# launch_pair.sh — step 2
export SGLANG_HOST_IP=127.0.0.1
unset SGLANG_PORT          # let the server auto-detect an available port
LOG=/tmp/sglang_pair.log
python -m sglang.launch_server --model-path Qwen/Qwen2.5-0.5B-Instruct >"$LOG" 2>&1 &
PID=$!
BOUND_PORT=""
for _ in $(seq 1 120); do
  BOUND_PORT=$(grep -oE 'port[: ]+[0-9]{4,5}' "$LOG" 2>/dev/null | head -1 | grep -oE '[0-9]{4,5}')
  curl -fs "http://${SGLANG_HOST_IP}:${BOUND_PORT}/health" >/dev/null 2>&1 && break
  sleep 1
done
echo "Auto-detected port: ${BOUND_PORT}"
kill "$PID" 2>/dev/null || true
# What changed: SGLANG_PORT unset -> auto-detect; the script reads the bound
# port from the log so the client can still connect.
# Why: on a shared box, auto-detect avoids collisions; discovery keeps the
# client in sync with whichever port was chosen.
# Run: bash launch_pair.sh
# Expected: "Auto-detected port: <some 4-5 digit number>".
# Predict: run it twice — is the port the same? Usually no; auto-detect picks
# an available port, which can differ each launch.

# STEP 3 — edge B: bind to a specific NIC IP instead of the 0.0.0.0 default
# ---------------------------------------------------------------------------

# launch_pair.sh — step 3
export SGLANG_HOST_IP="${ACME_NIC_IP:-127.0.0.1}"   # override the 0.0.0.0 default
export SGLANG_PORT=8000
python -m sglang.launch_server --model-path Qwen/Qwen2.5-0.5B-Instruct &
PID=$!
for _ in $(seq 1 120); do
  curl -fs "http://${SGLANG_HOST_IP}:${SGLANG_PORT}/health" >/dev/null 2>&1 && break
  sleep 1
done
ss -ltnp 2>/dev/null | grep -E ":${SGLANG_PORT}\b" || true
kill "$PID" 2>/dev/null || true
# What changed: SGLANG_HOST_IP now points at a specific NIC IP, so the socket
# binds to one interface instead of the 0.0.0.0 wildcard.
# Why: restrict reachability to one network (e.g., a private VLAN).
# Run: ACME_NIC_IP=10.0.20.15 bash launch_pair.sh
# Expected: ss shows the socket on 10.0.20.15:8000, not 0.0.0.0:8000.
# Predict: can a client on the office LAN (10.0.10.x) reach 10.0.20.15:8000?
# Only if the host routes between those networks; binding to one NIC does not
# create a route, it restricts the bind.

# STEP 4 — harden: validate the pair, pre-flight port-free, health gate, cleanup
# ---------------------------------------------------------------------------

# launch_pair.sh — step 4 (final)
set -uo pipefail
export SGLANG_HOST_IP="${ACME_NIC_IP:-127.0.0.1}"
export SGLANG_PORT="${ACME_PORT:-8000}"
export ACME_MODEL="${ACME_MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"

# Validate the port range.
if ! [[ "${SGLANG_PORT}" =~ ^[0-9]+$ ]] || [ "${SGLANG_PORT}" -lt 1 ] || [ "${SGLANG_PORT}" -gt 65535 ]; then
  echo "Invalid SGLANG_PORT: ${SGLANG_PORT}" >&2; exit 2
fi
# Validate the host IP looks like an IPv4 address on this host (or the wildcard).
if [ "${SGLANG_HOST_IP}" != "0.0.0.0" ] && ! ip -br addr 2>/dev/null | grep -qw "${SGLANG_HOST_IP}"; then
  echo "SGLANG_HOST_IP ${SGLANG_HOST_IP} is not assigned to any local interface" >&2; exit 3
fi
# Fail fast if the pair is already taken.
if nc -z "${SGLANG_HOST_IP}" "${SGLANG_PORT}" 2>/dev/null; then
  echo "Port ${SGLANG_PORT} on ${SGLANG_HOST_IP} already in use" >&2; exit 4
fi

SERVER_PID=""
cleanup() { [ -n "${SERVER_PID}" ] && kill "${SERVER_PID}" 2>/dev/null || true; }
trap cleanup EXIT INT TERM

python -m sglang.launch_server --model-path "${ACME_MODEL}" &
SERVER_PID=$!

for _ in $(seq 1 120); do
  if curl -fs "http://${SGLANG_HOST_IP}:${SGLANG_PORT}/health" >/dev/null 2>&1; then
    echo "Ready at http://${SGLANG_HOST_IP}:${SGLANG_PORT} (pid ${SERVER_PID})"
    wait "${SERVER_PID}"; exit 0
  fi
  sleep 1
done
echo "Server not ready in 120s" >&2; exit 1
# What changed: range check, local-IP check, free-port check, and a cleanup trap.
# Why: catch a bad pair (out-of-range port, non-local IP, taken port) before the
# server wastes a model load, and never orphan the process.
# Run: ACME_PORT=8000 bash launch_pair.sh
# Expected: "Ready at http://127.0.0.1:8000 (pid <N>)".
# Predict: what happens if ACME_NIC_IP is 10.0.99.99 (not on this host)? Exit 3
# with "is not assigned to any local interface" — no server started.

# =============================================================================
# SECTION 6 — EXERCISES (EXACTLY 3) + SOLUTIONS
# =============================================================================

# ---------------------------------------------------------------------------
# EXERCISE 1 (EASY) — Set the pair and launch with no flags
# ---------------------------------------------------------------------------
# Title: Bind to 127.0.0.1:8000 using SGLANG_HOST_IP and SGLANG_PORT
# Problem: Launch the server for Qwen/Qwen2.5-0.5B-Instruct so it binds
# 127.0.0.1:8000, using ONLY the two environment variables (no --host/--port
# flags). Confirm with /v1/models.
# Acceptance criteria: /health returns 200 and /v1/models lists the model;
# `ss` shows the socket on 127.0.0.1:8000.
#
# Starter code:

# # TODO: export SGLANG_HOST_IP and SGLANG_PORT
# # TODO: launch with NO --host/--port flags
# # TODO: curl /health and /v1/models
#
# # <details><summary>Hint</summary>
# # export SGLANG_HOST_IP=127.0.0.1 and SGLANG_PORT=8000 before the python
# # command. Poll http://${SGLANG_HOST_IP}:${SGLANG_PORT}/health.
# # </details>
#
# # <details><summary>Show solution</summary>
# export SGLANG_HOST_IP=127.0.0.1
# export SGLANG_PORT=8000
# python -m sglang.launch_server --model-path Qwen/Qwen2.5-0.5B-Instruct &
# PID=$!
# for _ in $(seq 1 120); do
#   curl -fs "http://${SGLANG_HOST_IP}:${SGLANG_PORT}/health" >/dev/null 2>&1 && break
#   sleep 1
# done
# ss -ltnp 2>/dev/null | grep ":${SGLANG_PORT}\b"
# curl -s "http://${SGLANG_HOST_IP}:${SGLANG_PORT}/v1/models"
# kill "$PID" 2>/dev/null || true
# # Why this works: the server reads the pair at startup (no flags override
# # them), binds exactly 127.0.0.1:8000, and curl uses the same pair. Expected:
# # an ss line on 127.0.0.1:8000 and a JSON model list.
# # </details>

# ---------------------------------------------------------------------------
# EXERCISE 2 (MEDIUM) — Bind to a specific NIC IP and verify reachability
# ---------------------------------------------------------------------------
# Title: Restrict the server to one interface, prove another cannot reach it
# Problem: A box has eth0 (10.0.10.7, office LAN) and eth1 (10.0.20.15,
# private VLAN). Launch the server bound to the VLAN IP only, with a fixed
# port and an API key. Show a curl from the VLAN succeeds and a curl to the
# office-LAN IP on the same port fails (connection refused / timeout).
# Acceptance criteria: VLAN curl returns a model list; office-LAN curl does
# not return 200 (the socket is not bound there).
#
# Starter code:

# # TODO: export SGLANG_HOST_IP=10.0.20.15 and SGLANG_PORT=8000, add --api-key
# # TODO: curl from the VLAN IP -> expect 200 + model list
# # TODO: curl the office-LAN IP 10.0.10.7:8000 -> expect NOT 200
#
# # <details><summary>Hint</summary>
# # Bind to the specific NIC IP (not 0.0.0.0). The VLAN curl uses
# # http://10.0.20.15:8000; the office-LAN curl uses http://10.0.10.7:8000.
# # Use `-o /dev/null -w "%{http_code}"` to capture only the status.
# # </details>
#
# # <details><summary>Show solution</summary>
# export SGLANG_HOST_IP=10.0.20.15
# export SGLANG_PORT=8000
# KEY="acme-vlan-key"
# python -m sglang.launch_server --model-path Qwen/Qwen2.5-0.5B-Instruct --api-key "$KEY" &
# PID=$!
# for _ in $(seq 1 120); do
#   curl -fs "http://${SGLANG_HOST_IP}:${SGLANG_PORT}/health" >/dev/null 2>&1 && break
#   sleep 1
# done
# # VLAN -> success:
# curl -s "http://${SGLANG_HOST_IP}:${SGLANG_PORT}/v1/models" -H "Authorization: Bearer $KEY" | head -c 80
# # Office LAN -> not bound:
# curl -s -o /dev/null -w "office-lan status: %{http_code}\n" --max-time 3 \
#   "http://10.0.10.7:${SGLANG_PORT}/v1/models" -H "Authorization: Bearer $KEY"
# kill "$PID" 2>/dev/null || true
# # Why this works: binding to a specific NIC IP opens the socket on that
# # interface only, so the office-LAN IP has no listener and the curl fails or
# # times out. Expected: a JSON model list from the VLAN; a non-200 (000/000)
# # status from the office LAN.
# # </details>

# ---------------------------------------------------------------------------
# EXERCISE 3 (CHALLENGING) — Two instances with distinct ports + collision guard
# ---------------------------------------------------------------------------
# Title: Launch two models with distinct SGLANG_PORT values, guarding collisions
# Problem: Write a script that launches two models side by side, each with
# SGLANG_HOST_IP=127.0.0.1 and a DISTINCT SGLANG_PORT (9001 and 9002), waits
# for both to be healthy, prints both endpoints, and cleans up both on exit.
# Add a pre-flight guard that REFUSES to launch an instance if its
# SGLANG_PORT is already in use (so a collision is caught before launch, not
# after). Edge case: a third caller tries to reuse 9001 while the first
# instance is still up; the guard must exit non-zero for that instance only,
# leaving the two healthy ones running.
# Acceptance criteria: two endpoints printed and healthy; Ctrl-C kills both;
# a port already in use exits non-zero for that one instance without disturbing
# the running ones.
#
# Starter code:

# PAIRS="127.0.0.1:9001 127.0.0.1:9002"
# MODELS="Qwen/Qwen2.5-0.5B-Instruct Qwen/Qwen2.5-3B-Instruct"
# # TODO: function launch_one(host, port, model) with a port-in-use guard
# # TODO: launch both, wait for both /health, print endpoints
# # TODO: trap to kill all live PIDs
#
# # <details><summary>Hint</summary>
# # Use nc -z to guard each port before launch. Track PIDs in an array and
# # `trap 'for p in ${PIDS[@]}; do kill $p; done' EXIT INT TERM`. A port-in-use
# # returns non-zero from launch_one without touching the running servers.
# # </details>
#
# # <details><summary>Show solution</summary>
# set -uo pipefail
# HOSTS=(127.0.0.1 127.0.0.1)
# PORTS=(9001 9002)
# MODELS=(Qwen/Qwen2.5-0.5B-Instruct Qwen/Qwen2.5-3B-Instruct)
# PIDS=(); EPS=()
# cleanup() { for p in "${PIDS[@]:-}"; do kill "$p" 2>/dev/null || true; done; }
# trap cleanup EXIT INT TERM
# launch_one() {
#   local host="$1" port="$2" model="$3"
#   if nc -z "$host" "$port" 2>/dev/null; then
#     echo "Port $port on $host already in use; skipping this instance" >&2
#     return 1
#   fi
#   SGLANG_HOST_IP="$host" SGLANG_PORT="$port" \
#     python -m sglang.launch_server --model-path "$model" &
#   PIDS+=("$!"); EPS+=("http://$host:$port")
# }
# for i in "${!MODELS[@]}"; do
#   launch_one "${HOSTS[$i]}" "${PORTS[$i]}" "${MODELS[$i]}" || \
#     echo "instance $i skipped (collision guard)" >&2
# done
# for ep in "${EPS[@]:-}"; do
#   host=${ep#http://}; host=${host%:*}; port=${ep##*:}
#   for _ in $(seq 1 120); do
#     curl -fs "$ep/health" >/dev/null 2>&1 && break
#     sleep 1
#   done
#   echo "Healthy: $ep"
# done
# wait
# # Why this works: each instance gets a distinct port in the pair; the nc -z
# # guard refuses to launch on a taken port, so a third caller reusing 9001 is
# # rejected without disturbing the running servers; the trap cleans up every
# # live PID on exit. Expected: two "Healthy: http://127.0.0.1:90XX" lines, and
# # a collision attempt prints "already in use" and skips.
# # </details>

# =============================================================================
# SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
# =============================================================================
#
# PITFALL 1 — Surprised that the default host is 0.0.0.0, not loopback
# Symptom: the server is reachable from the network with no auth added.
# Cause: SGLANG_HOST_IP defaults to 0.0.0.0 (all interfaces).
# Fix: set 127.0.0.1 for private use, or add --api-key + a firewall for 0.0.0.0.
#   export SGLANG_HOST_IP=127.0.0.1
#
# PITFALL 2 — Unset SGLANG_PORT yields a different port each launch
# Symptom: clients cannot find the server; the port keeps changing.
# Cause: SGLANG_PORT is auto-detected when unset, so the bound port is not fixed.
# Fix: set SGLANG_PORT explicitly for any stable service.
#   export SGLANG_PORT=8000
#
# PITFALL 3 — Binding to a non-local IP
# Symptom: server fails to start with EADDRNOTAVAIL / "cannot assign requested
# address".
# Cause: SGLANG_HOST_IP is an IP not assigned to any local interface.
# Fix: pick an IP from `ip -br addr`, or use 0.0.0.0 for all interfaces.
#   ip -br addr   # then export SGLANG_HOST_IP=<a listed IP>
#
# PITFALL 4 — Two instances, same port
# Symptom: the second instance crashes with "address already in use".
# Cause: both used the same SGLANG_PORT.
# Fix: give each instance a distinct SGLANG_PORT.
#   # instance A: SGLANG_PORT=9001 ; instance B: SGLANG_PORT=9002
#
# PITFALL 5 — Client connects to 0.0.0.0
# Symptom: curl http://0.0.0.0:8000 fails or behaves oddly.
# Cause: 0.0.0.0 is a bind-side wildcard, not a routable connect target.
# Fix: have the client use a real IP or hostname (127.0.0.1, a NIC IP, a DNS).
#   curl http://127.0.0.1:8000/v1/models
#
# DEBUGGING CHECKLIST:
# 1. Confirm the pair: `echo $SGLANG_HOST_IP $SGLANG_PORT`.
# 2. Confirm the bind: `ss -ltnp | grep <port>` shows the real (host, port).
# 3. Confirm the host is local: `ip -br addr | grep -w $SGLANG_HOST_IP`.
# 4. Confirm health: `curl -fs http://<host>:<port>/health`.
# 5. Confirm the client target is routable (not 0.0.0.0): use a real IP/host.

# =============================================================================
# SECTION 8 — CHEAT SHEET
# =============================================================================
#
# SGLANG_HOST_IP   -> bind address (default 0.0.0.0 = all IPv4 interfaces)
# SGLANG_PORT      -> bind port   (auto-detected when unset)
#
# The pair = the listen endpoint:  (SGLANG_HOST_IP, SGLANG_PORT)
#   client connects to: http://<routable host>:<port>
#
# Defaults to remember:
#   host unset  -> 0.0.0.0 (network-reachable; add auth + firewall)
#   port unset  -> auto-detected (varies per launch; set it for stable services)
#
# Common patterns:
#   private dev:   SGLANG_HOST_IP=127.0.0.1 SGLANG_PORT=8000
#   one NIC only:  SGLANG_HOST_IP=10.0.20.15 SGLANG_PORT=8000
#   two instances: ports 9001 and 9002 on the same host
#   auto-detect:   unset SGLANG_PORT; read bound port from the server log
#
# Verify:
#   echo $SGLANG_HOST_IP $SGLANG_PORT
#   ss -ltnp | grep <port>            # real bind
#   ip -br addr | grep -w <host>      # host is local
#   curl -fs http://<host>:<port>/health
#
# Gotchas:
#   0.0.0.0 is bind-only; clients must use a real IP/host.
#   an unset port is NOT a fixed default; it is auto-detected.

# =============================================================================
# SECTION 9 — WHAT TO LEARN NEXT
# =============================================================================
#
# - Server Arguments alternative via env vars (Card 26): the broader framing of
#   using SGLANG_HOST_IP/SGLANG_PORT instead of --host/--port across containers
#   and CI.
# - SGLANG_ prefix convention (Card 27): why these names are SGLANG_ and what
#   replaced the legacy SGL_HOST_IP / SGL_PORT.
# - Host and port binding with CLI flags (Card 21): the --host/--port side of
#   the same endpoint, useful for one-off overrides of the env pair.
# - SGLANG_CACHE_DIR (Card 28): once the endpoint is set, place the kernel and
#   weights cache on persistent storage.
# - --api-key and network security: because the default host is 0.0.0.0, learn
#   the auth and firewall layer that should accompany an exposed bind.
