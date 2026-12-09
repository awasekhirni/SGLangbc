#!/bin/bash
# =============================================================================
# CARD 28 — SGLang Environment Variables: SGLANG_CACHE_DIR Kernel Compilation Cache Directory
# Category: Environment Variables - Cache Placement
# Skill Level: Beginner
# Reference: https://docs.sglang.io/docs/references/environment_variables
# =============================================================================
# This file is documentation-as-code. The export/df/find/du blocks run safely
# and print useful state. Blocks that launch `python -m sglang.launch_server`
# require a GPU node with SGLang installed; read and copy them in a GPU
# terminal rather than executing the whole file top to bottom.

# =============================================================================
# SECTION 1 — WHAT IS SGLANG_CACHE_DIR? (ELI5)
# =============================================================================
#
# Imagine a carpenter workshop. The carpenter pre-cuts jigs and templates
# (those are compiled kernels — fast little programs the GPU runs) and also
# stores bulk lumber (that is the model weights). By default the workshop
# piles both in a small closet inside the carpenter house (the home directory,
# ~/.cache/sglang). The closet is tiny, and the jigs take a long time to cut,
# so once the closet is full or gets emptied, the carpenter has to recut every
# jig from scratch before any real work starts.
#
# SGLANG_CACHE_DIR is the address of a bigger rented storeroom you own
# somewhere else. You point the carpenter at it, and from then on every jig
# and every stack of lumber goes into that storeroom instead of the house
# closet. The closet at home never overflows, and because the storeroom is
# permanent, the jigs survive between jobs — no recutting.
#
# The storeroom holds several kinds of pre-cut jigs from different tool
# brands: Triton, Inductor, FlashInfer, the CUDA driver cache, and DeepGEMM,
# plus the model weights themselves. One address, all of them.
#
# So in code, that means you `export SGLANG_CACHE_DIR=/path/to/cache` before
# launching, and SGLang writes its kernel caches and weights there instead of
# filling up your home directory.

# =============================================================================
# SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
# =============================================================================
#
# The pain: compiled GPU kernels are large and slow to produce. A first launch
# compiles Triton, Inductor, FlashInfer, CUDA driver artifacts and DeepGEMM
# kernels into ~/.cache/sglang. On a workstation with a small home partition,
# that directory fills the disk and the server crashes mid-compile. On a
# container with an ephemeral home (an overlay fs that resets each restart),
# the cache is wiped on every pod restart, so each cold start pays the full
# compile cost again — minutes of GPU time burned before the first token.
#
# BEFORE — default cache in the home directory, fills disk / wiped on restart:

# python -m sglang.launch_server --model-path Qwen/Qwen2.5-0.5B-Instruct
# # Kernels compile into ~/.cache/sglang ...
# # du -sh ~/.cache/sglang  -> 12G (and growing)
# # df -h ~                -> "Use 98%" -> disk full, server crashes.
# # Container restarts -> home overlay resets -> next launch recompiles all.

# AFTER — cache on a large persistent volume, survives restarts:

# export SGLANG_CACHE_DIR=/data/sglang-cache
# python -m sglang.launch_server --model-path Qwen/Qwen2.5-0.5B-Instruct
# # Kernels compile into /data/sglang-cache (a mounted SSD).
# # df -h /data            -> plenty of headroom.
# # Pod restarts -> /data persists -> next launch reuses kernels, fast boot.

# What improved: the cache lives on large, persistent storage, so the home
# directory never fills and kernel compilation is paid once, not every boot.

# =============================================================================
# SECTION 3 — CORE MENTAL MODEL
# =============================================================================
#
# - SGLANG_CACHE_DIR is a path-valued environment variable. Default:
#   ~/.cache/sglang. Set it to any writable path you want the caches to live.
# - It holds TWO broad categories: the model weights cache AND compiled kernel
#   caches from several backends — Triton, Inductor, FlashInfer, the CUDA
#   driver cache, and DeepGEMM.
# - It is read at process startup, before kernels are compiled. Export it
#   BEFORE launching the server.
# - Persistence depends on the underlying storage: a mounted disk or volume
#   persists across restarts; an ephemeral container overlay does not.
# - Caching is ON by default. This variable chooses WHERE caches land, not
#   WHETHER they are used.
#
# Where things land:
#
#   export SGLANG_CACHE_DIR=/data/sglang-cache
#                   |
#                   v
#   /data/sglang-cache/
#        +-- <model weights snapshot>
#        +-- triton/        (compiled Triton kernels)
#        +-- inductor/      (torch.compile / Inductor artifacts)
#        +-- flashinfer/    (FlashInfer kernels)
#        +-- cuda-driver/   (CUDA driver compilation cache)
#        +-- deepgemm/      (DeepGEMM kernels)
#
# Common misconceptions:
# - "It only stores model weights." No. It also stores compiled kernel caches
#   from Triton, Inductor, FlashInfer, the CUDA driver, and DeepGEMM.
# - "Deleting the cache speeds up the server." No. Deleting it forces a full
#   recompile on the next launch, which is slow; keep it warm.
# - "It must live under the home directory." No. Any writable path works, and
#   a mounted volume is usually the better choice for size and persistence.

# =============================================================================
# SECTION 4 — APPLICATION SCENARIOS
# =============================================================================

# ---------------------------------------------------------------------------
# Scenario 4A — Move the cache off a filling home partition (data/disk)
# Problem: Acme GPU box "gpu-prod-07" has a 50 GB home partition that is now
# 98% full because SGLang compiled kernels into ~/.cache/sglang. Ops needs to
# relocate the cache to a 2 TB SSD mounted at /data without losing the
# already-compiled kernels.
# Why this fits: SGLANG_CACHE_DIR redirects all cache writes to /data; moving
# the existing directory first preserves the warm kernels.
# ---------------------------------------------------------------------------

# 1) Inspect the current cache size and the disk it lives on.
du -sh ~/.cache/sglang 2>/dev/null || echo "no default cache yet"
df -h ~ | tail -1
# Expected output (example):
# 12G   /home/z/.cache/sglang
# /dev/mapper/home  50G   49G   1G  98% /home

# 2) Ensure the target SSD is mounted and has headroom.
df -h /data | tail -1
# Expected output (example):
# /dev/sdb1  2.0T  120G  1.8T   7% /data

# 3) Move the existing warm cache so kernels are not recompiled, then point
#    SGLANG_CACHE_DIR at the new location.
mkdir -p /data/sglang-cache
# Move existing artifacts if present; skip if there is nothing yet.
if [ -d ~/.cache/sglang ]; then
  cp -a ~/.cache/sglang/. /data/sglang-cache/ && rm -rf ~/.cache/sglang
fi

# 4) Export and launch from the new cache location.
export SGLANG_CACHE_DIR=/data/sglang-cache
python -m sglang.launch_server --model-path Qwen/Qwen2.5-0.5B-Instruct --host 0.0.0.0 --port 8000
# Expected output:
# [launch_server] The server is fired up and ready to get rolling.
# (no recompile lines, because the warm cache was moved with the server)
# du -sh /data/sglang-cache -> 12G on the SSD; df -h ~ now shows headroom.

# ---------------------------------------------------------------------------
# Scenario 4B — Persistent cache for an ephemeral-home container (API service)
# Problem: Acme serves a chat API from a Kubernetes pod whose home directory
# is an overlay fs that resets on every restart. Each pod restart recompiles
# all kernels, adding minutes to cold starts.
# Why this fits: bind-mount a persistent volume at /cache and set
# SGLANG_CACHE_DIR=/cache, so compiled kernels survive pod restarts.
# ---------------------------------------------------------------------------

# Pod spec excerpt (conceptual) -> mounts a PVC at /cache.
#   volumeMounts:
#     - name: sglang-cache
#       mountPath: /cache
# Container env points the cache at the mounted volume:
export SGLANG_CACHE_DIR=/cache
export ACME_MODEL=meta-llama/Llama-3.2-1B-Instruct

python -m sglang.launch_server --model-path "${ACME_MODEL}" --host 0.0.0.0 --port 8000 &
for _ in $(seq 1 180); do
  curl -fs http://0.0.0.0:8000/health >/dev/null 2>&1 && break
  sleep 1
done

# First pod boot: kernels compile into /cache (slow).
# Pod restart (same PVC): kernels already in /cache -> fast boot, no recompile.
du -sh /cache 2>/dev/null
find /cache -maxdepth 2 -type d 2>/dev/null | head
# Expected output (after first boot):
# 11G   /cache
# /cache/triton
# /cache/flashinfer
# /cache/<model snapshot>
# (on restart, launch logs show no compile lines and /health responds quickly)

# ---------------------------------------------------------------------------
# Scenario 4C — Pre-flight cache validation + cold/warm measurement (CLI/testing)
# Problem: QA wants to PROVE the cache is on writable storage with enough free
# space, and to MEASURE that a warm cache skips recompilation on the second run.
# Why this fits: a pre-flight check (exists, writable, free space) plus a
# two-run timing comparison quantifies the cache benefit.
# ---------------------------------------------------------------------------

# sglang_cache_preflight: ensure the cache dir is usable before launch.
sglang_cache_preflight() {
  local dir="${SGLANG_CACHE_DIR:-$HOME/.cache/sglang}"
  local min_gb="${1:-20}"
  # Create it if missing.
  mkdir -p "$dir" 2>/dev/null || { echo "cannot create $dir" >&2; return 1; }
  # Must be writable.
  [ -w "$dir" ] || { echo "$dir not writable" >&2; return 2; }
  # Must have at least min_gb free space.
  local avail_kb free_gb
  avail_kb=$(df -P "$dir" | awk 'NR==2{print $4}')
  free_gb=$(( avail_kb / 1024 / 1024 ))
  [ "$free_gb" -ge "$min_gb" ] || {
    echo "low disk: ${free_gb}G free on $dir (need ${min_gb}G)" >&2; return 3; }
  echo "cache OK: $dir (${free_gb}G free)"
  return 0
}

export SGLANG_CACHE_DIR=/data/sglang-cache
sglang_cache_preflight 20

# Measure cold (empty cache) vs warm (populated cache) boot time.
rm -rf "${SGLANG_CACHE_DIR:?}"/* 2>/dev/null   # cold start
echo "COLD start:"; time python -m sglang.launch_server --model-path Qwen/Qwen2.5-0.5B-Instruct --port 9100 &
P1=$!; sleep 45; kill "$P1" 2>/dev/null || true; wait "$P1" 2>/dev/null

echo "WARM start:"; time python -m sglang.launch_server --model-path Qwen/Qwen2.5-0.5B-Instruct --port 9101 &
P2=$!; sleep 20; kill "$P2" 2>/dev/null || true; wait "$P2" 2>/dev/null
# Expected output:
# cache OK: /data/sglang-cache (1800G free)
# COLD start:
# real    3m12s   <- kernels compiled from scratch
# WARM start:
# real    0m22s   <- kernels reused from the cache

# =============================================================================
# SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
# =============================================================================
#
# We build a cache-aware launcher for the Acme analytics model: set the cache,
# verify it is used, pre-flight it, then measure the warm-cache benefit.

# STEP 1 — minimal: set the cache dir and launch
# ---------------------------------------------------------------------------

# launch_cached.sh — step 1
export SGLANG_CACHE_DIR=/data/sglang-cache
python -m sglang.launch_server --model-path Qwen/Qwen2.5-0.5B-Instruct
# What changed: one env var redirects all cache writes off the home directory.
# Why: establish that the cache lands at the chosen path before adding checks.
# Run: bash launch_cached.sh
# Expected: server boots; cache files appear under /data/sglang-cache.
# Predict before you run: if /data/sglang-cache does not exist, what happens?
# SGLang creates it if the parent is writable; if not, kernel compile fails.

# STEP 2 — add feature A: verify the cache is actually being populated
# ---------------------------------------------------------------------------

# launch_cached.sh — step 2
export SGLANG_CACHE_DIR=/data/sglang-cache
python -m sglang.launch_server --model-path Qwen/Qwen2.5-0.5B-Instruct &
PID=$!
# Give it time to compile and write caches.
for _ in $(seq 1 120); do
  curl -fs http://127.0.0.1:30000/health >/dev/null 2>&1 && break
  sleep 1
done
# Prove kernels and weights landed under the configured path (not the home dir).
du -sh "${SGLANG_CACHE_DIR}" 2>/dev/null
find "${SGLANG_CACHE_DIR}" -maxdepth 2 -type d 2>/dev/null | head
kill "$PID" 2>/dev/null || true
# What changed: a post-launch inspection confirms the cache dir is populated.
# Why: trust but verify — the env var only helps if files actually land there.
# Run: bash launch_cached.sh
# Expected: a size line and directory names under /data/sglang-cache.
# Predict: will ~/.cache/sglang also grow? No; all writes go to SGLANG_CACHE_DIR.

# STEP 3 — add feature B: pre-flight (exists, writable, free space)
# ---------------------------------------------------------------------------

# launch_cached.sh — step 3
set -uo pipefail
export SGLANG_CACHE_DIR="${ACME_CACHE_DIR:-/data/sglang-cache}"

sglang_cache_preflight() {
  local dir="$SGLANG_CACHE_DIR" min_gb="${1:-20}"
  mkdir -p "$dir" 2>/dev/null || { echo "cannot create $dir" >&2; return 1; }
  [ -w "$dir" ] || { echo "$dir not writable" >&2; return 2; }
  local avail_kb free_gb
  avail_kb=$(df -P "$dir" | awk 'NR==2{print $4}')
  free_gb=$(( avail_kb / 1024 / 1024 ))
  [ "$free_gb" -ge "$min_gb" ] || {
    echo "low disk: ${free_gb}G free (need ${min_gb}G)" >&2; return 3; }
  echo "cache OK: $dir (${free_gb}G free)"
}
sglang_cache_preflight 20 || exit 2

python -m sglang.launch_server --model-path Qwen/Qwen2.5-0.5B-Instruct
# What changed: the launcher refuses to start unless the cache dir is creatable,
# writable, and has enough free space.
# Why: a full or read-only cache dir turns into a slow or failed compile deep
# into boot; fail fast instead.
# Run: ACME_CACHE_DIR=/read-only-x bash launch_cached.sh
# Expected: "<dir> not writable" and exit 2.
# Predict: what free-space value does the check enforce by default? 20 GB.

# STEP 4 — harden: background launch, health gate, cleanup, warm-vs-cold report
# ---------------------------------------------------------------------------

# launch_cached.sh — step 4 (final)
set -uo pipefail
export SGLANG_CACHE_DIR="${ACME_CACHE_DIR:-/data/sglang-cache}"
export SGLANG_HOST_IP="${ACME_HOST_IP:-127.0.0.1}"
export SGLANG_PORT="${ACME_PORT:-8000}"
MODEL="${ACME_MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"

sglang_cache_preflight() {
  local dir="$SGLANG_CACHE_DIR" min_gb="${1:-20}"
  mkdir -p "$dir" 2>/dev/null || { echo "cannot create $dir" >&2; return 1; }
  [ -w "$dir" ] || { echo "$dir not writable" >&2; return 2; }
  local avail_kb free_gb
  avail_kb=$(df -P "$dir" | awk 'NR==2{print $4}')
  free_gb=$(( avail_kb / 1024 / 1024 ))
  [ "$free_gb" -ge "$min_gb" ] || {
    echo "low disk: ${free_gb}G free (need ${min_gb}G)" >&2; return 3; }
  echo "cache OK: $dir (${free_gb}G free)"
}
sglang_cache_preflight 20 || exit 2

SERVER_PID=""
cleanup() { [ -n "$SERVER_PID" ] && kill "$SERVER_PID" 2>/dev/null || true; }
trap cleanup EXIT INT TERM

# Detect whether this boot recompiled kernels by scanning the log for compile
# messages; a warm cache produces none.
LOG=$(mktemp)
python -m sglang.launch_server --model-path "$MODEL" >"$LOG" 2>&1 &
SERVER_PID=$!

READY=0
for _ in $(seq 1 180); do
  curl -fs "http://${SGLANG_HOST_IP}:${SGLANG_PORT}/health" >/dev/null 2>&1 && { READY=1; break; }
  sleep 1
done
if [ "$READY" -eq 1 ]; then
  if grep -qiE 'compil|generating kernel|triton.compile' "$LOG"; then
    echo "Ready (COLD boot, kernels compiled) at http://${SGLANG_HOST_IP}:${SGLANG_PORT}"
  else
    echo "Ready (WARM boot, cache reused) at http://${SGLANG_HOST_IP}:${SGLANG_PORT}"
  fi
  du -sh "$SGLANG_CACHE_DIR" 2>/dev/null
  wait "$SERVER_PID"
else
  echo "Server not ready in 180s" >&2; exit 1
fi
rm -f "$LOG"
# What changed: env-driven host/port, pre-flight, cleanup trap, and a cold/warm
# detector that reads the boot log.
# Why: the launcher now proves the cache is healthy AND reports whether this
# boot paid the compile cost.
# Run: bash launch_cached.sh   (first run -> COLD; second run -> WARM)
# Expected: "cache OK: ...", then "Ready (WARM boot, cache reused) at ...".
# Predict: after `rm -rf $SGLANG_CACHE_DIR/*`, which line prints on next boot?
# "Ready (COLD boot, kernels compiled) ..." — the cache was emptied.

# =============================================================================
# SECTION 6 — EXERCISES (EXACTLY 3) + SOLUTIONS
# =============================================================================

# ---------------------------------------------------------------------------
# EXERCISE 1 (EASY) — Move the cache to /data and confirm kernels land there
# ---------------------------------------------------------------------------
# Title: Relocate the SGLang cache off the home directory
# Problem: Set SGLANG_CACHE_DIR=/data/sglang-cache, launch the server for
# Qwen/Qwen2.5-0.5B-Instruct, and confirm the cache directory is populated
# with kernel artifacts (not the home directory).
# Acceptance criteria: `du -sh /data/sglang-cache` is non-zero and
# `du -sh ~/.cache/sglang` is zero or absent after the launch.
#
# Starter code:

# # TODO: export SGLANG_CACHE_DIR
# # TODO: launch the server
# # TODO: du both paths to prove the cache moved
#
# # <details><summary>Hint</summary>
# # export SGLANG_CACHE_DIR=/data/sglang-cache BEFORE the python command. After
# # health is green, run `du -sh /data/sglang-cache` and `du -sh ~/.cache/sglang`.
# # </details>
#
# # <details><summary>Show solution</summary>
# export SGLANG_CACHE_DIR=/data/sglang-cache
# mkdir -p "$SGLANG_CACHE_DIR"
# python -m sglang.launch_server --model-path Qwen/Qwen2.5-0.5B-Instruct --port 8000 &
# PID=$!
# for _ in $(seq 1 180); do
#   curl -fs http://127.0.0.1:8000/health >/dev/null 2>&1 && break
#   sleep 1
# done
# du -sh "$SGLANG_CACHE_DIR" 2>/dev/null
# du -sh ~/.cache/sglang 2>/dev/null || echo "no home cache (good)"
# kill "$PID" 2>/dev/null || true
# # Why this works: the env var redirects every cache write to /data, so the
# # home cache stays empty and the chosen path grows. Expected: a non-zero size
# # under /data/sglang-cache and "no home cache (good)".
# # </details>

# ---------------------------------------------------------------------------
# EXERCISE 2 (MEDIUM) — Persistent volume cache that survives a restart
# ---------------------------------------------------------------------------
# Title: Make two consecutive launches reuse the same kernel cache
# Problem: On a container with an ephemeral home, mount a volume at /cache and
# set SGLANG_CACHE_DIR=/cache. Launch the server twice in a row and prove the
# second launch reuses the cache (no recompile, faster readiness).
# Acceptance criteria: the first launch shows compile messages; the second
# launch shows none and reaches /health faster; the cache dir size is stable.
#
# Starter code:

# # TODO: export SGLANG_CACHE_DIR=/cache; mkdir -p /cache
# # TODO: run #1: launch, capture log, wait for health, kill, save size+log
# # TODO: run #2: launch, capture log, wait for health, kill, save size+log
# # TODO: compare: does log #2 lack compile messages? is size stable?
#
# # <details><summary>Hint</summary>
# # Capture each launch's stderr to a file with `2>runN.log`. Grep the logs for
# # a compile marker (e.g. 'compil' or 'triton'). Time how long each /health
# # loop takes. Do NOT delete /cache between runs.
# # </details>
#
# # <details><summary>Show solution</summary>
# export SGLANG_CACHE_DIR=/cache
# mkdir -p /cache
# MODEL=Qwen/Qwen2.5-0.5B-Instruct
# run_once() {
#   local tag="$1" port="$2"
#   : > "/tmp/run_${tag}.log"
#   python -m sglang.launch_server --model-path "$MODEL" --port "$port" 2>/tmp/run_${tag}.log &
#   local pid=$! start=$SECONDS
#   for _ in $(seq 1 180); do curl -fs http://127.0.0.1:$port/health >/dev/null 2>&1 && break; sleep 1; done
#   echo "$tag ready in $((SECONDS-start))s"
#   kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null
# }
# run_once first 9100
# SIZE_AFTER_FIRST=$(du -sb /cache | awk '{print $1}')
# run_once second 9101
# SIZE_AFTER_SECOND=$(du -sb /cache | awk '{print $1}')
# echo "compile lines first:  $(grep -ciE 'compil|triton' /tmp/run_first.log)"
# echo "compile lines second: $(grep -ciE 'compil|triton' /tmp/run_second.log)"
# echo "size stable: $([ "$SIZE_AFTER_FIRST" = "$SIZE_AFTER_SECOND" ] && echo yes || echo grew)"
# # Why this works: the volume persists /cache across the two launches, so the
# # second launch finds the warm kernels and skips compilation. Expected:
# # second ready-in time < first; compile lines second == 0; size stable (yes).
# # </details>

# ---------------------------------------------------------------------------
# EXERCISE 3 (CHALLENGING) — Validating launcher with compile-hit detection
# ---------------------------------------------------------------------------
# Title: Fail fast on a bad cache dir, then report COLD vs WARM
# Problem: Write launch_cached.sh that (1) validates SGLANG_CACHE_DIR is
# writable and has at least a configurable minimum free space (default 20 GB),
# (2) on a read-only or full cache dir exits non-zero with a clear message,
# (3) launches the server in the background, (4) scans the boot log to report
# whether kernels were compiled (COLD) or reused (WARM), and (5) cleans up on
# exit. Edge case: SGLANG_CACHE_DIR points at a read-only mount; the script
# must exit 2 BEFORE launching and never start the server.
# Acceptance criteria: read-only cache dir exits 2 with no server started; a
# healthy dir launches and prints "COLD" on first run and "WARM" on second.
#
# Starter code:

# # TODO: sglang_cache_preflight(dir, min_gb) -> create/writable/space checks
# # TODO: fail non-zero (exit 2) if preflight fails, before launching
# # TODO: launch in background, capture log, health-gate
# # TODO: grep log for compile markers -> print COLD or WARM
# # TODO: trap cleanup of SERVER_PID
#
# # <details><summary>Hint</summary>
# # Test writability with `[ -w "$dir" ]` after `mkdir -p`. Free space via
# # `df -P "$dir"`. Capture stderr with `2>"$LOG"`. Grep for 'compil' or
# # 'triton' to decide COLD vs WARM. Use a trap on EXIT INT TERM.
# # </details>
#
# # <details><summary>Show solution</summary>
# set -uo pipefail
# export SGLANG_CACHE_DIR="${ACME_CACHE_DIR:-/data/sglang-cache}"
# export SGLANG_PORT="${ACME_PORT:-8000}"
# MODEL="${ACME_MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"
# MIN_GB="${ACME_CACHE_MIN_GB:-20}"
#
# sglang_cache_preflight() {
#   local dir="$SGLANG_CACHE_DIR" min_gb="$MIN_GB"
#   mkdir -p "$dir" 2>/dev/null || { echo "cannot create $dir" >&2; return 1; }
#   [ -w "$dir" ] || { echo "$dir not writable" >&2; return 2; }
#   local avail_kb free_gb
#   avail_kb=$(df -P "$dir" | awk 'NR==2{print $4}')
#   free_gb=$(( avail_kb / 1024 / 1024 ))
#   [ "$free_gb" -ge "$min_gb" ] || {
#     echo "low disk: ${free_gb}G free (need ${min_gb}G)" >&2; return 3; }
#   echo "cache OK: $dir (${free_gb}G free)"
# }
# sglang_cache_preflight || { echo "Launch aborted by cache preflight." >&2; exit 2; }
#
# SERVER_PID=""; LOG=$(mktemp)
# cleanup() { [ -n "$SERVER_PID" ] && kill "$SERVER_PID" 2>/dev/null || true; rm -f "$LOG"; }
# trap cleanup EXIT INT TERM
#
# python -m sglang.launch_server --model-path "$MODEL" >"$LOG" 2>&1 &
# SERVER_PID=$!
# READY=0
# for _ in $(seq 1 180); do
#   curl -fs "http://127.0.0.1:${SGLANG_PORT}/health" >/dev/null 2>&1 && { READY=1; break; }
#   sleep 1
# done
# if [ "$READY" -ne 1 ]; then echo "Server not ready in 180s" >&2; exit 1; fi
# if grep -qiE 'compil|triton|generating kernel' "$LOG"; then
#   echo "Ready (COLD boot, kernels compiled) at port ${SGLANG_PORT}"
# else
#   echo "Ready (WARM boot, cache reused) at port ${SGLANG_PORT}"
# fi
# du -sh "$SGLANG_CACHE_DIR" 2>/dev/null
# wait "$SERVER_PID"
# # Why this works: preflight gates launch on a usable cache dir (read-only or
# # full -> exit 2, no server); the log scan classifies the boot as COLD/WARM so
# # the operator knows whether the compile cost was paid; the trap guarantees
# # cleanup. Expected: on a read-only dir, exit 2 with "not writable" and no
# # server; otherwise "COLD" then "WARM" across two runs.
# # </details>

# =============================================================================
# SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
# =============================================================================
#
# PITFALL 1 — Cache dir not writable or missing parent
# Symptom: server crashes during kernel compilation with a permission error.
# Cause: SGLANG_CACHE_DIR points at a path the process cannot create/write.
# Fix: mkdir -p the path and chown it to the user that runs the server.
#   mkdir -p /data/sglang-cache && chown "$USER" /data/sglang-cache
#
# PITFALL 2 — Ephemeral home in a container wipes the cache each restart
# Symptom: every pod restart pays the full kernel compile cost (minutes).
# Cause: SGLANG_CACHE_DIR was not set, so caches went to the overlay home.
# Fix: mount a PVC and point SGLANG_CACHE_DIR at it.
#   export SGLANG_CACHE_DIR=/cache   # /cache is a mounted persistent volume
#
# PITFALL 3 — Disk fills mid-compile
# Symptom: server dies partway through boot; partial files in the cache.
# Cause: the cache volume ran out of space during kernel compilation.
# Fix: pre-flight free space and use a larger volume; clean partials.
#   df -h /data; rm -rf /data/sglang-cache/*  # then relaunch on bigger disk
#
# PITFALL 4 — Deleting the cache to "save space" causes slow recompiles
# Symptom: the next launch is suddenly minutes slower.
# Cause: removing the compiled kernels forces a full recompile.
# Fix: keep the cache warm; archive it instead of deleting if you need space.
#
# PITFALL 5 — Setting SGLANG_CACHE_DIR after launch
# Symptom: caches still land in ~/.cache/sglang.
# Cause: the variable was exported in a different shell or after the process
# started, so the server never saw it.
# Fix: export it BEFORE the python command, in the same shell.
#   export SGLANG_CACHE_DIR=/data/sglang-cache
#   python -m sglang.launch_server ...
#
# DEBUGGING CHECKLIST:
# 1. Confirm the value: `echo $SGLANG_CACHE_DIR` prints the intended path.
# 2. Confirm writability: `[ -w "$SGLANG_CACHE_DIR" ] && echo ok || echo no`.
# 3. Confirm free space: `df -h "$SGLANG_CACHE_DIR"`.
# 4. Confirm it is used: `du -sh "$SGLANG_CACHE_DIR"` grows after launch.
# 5. Confirm the home cache is empty: `du -sh ~/.cache/sglang` is zero/absent.

# =============================================================================
# SECTION 8 — CHEAT SHEET
# =============================================================================
#
# SGLANG_CACHE_DIR=/data/sglang-cache   -> where caches land
# default                                -> ~/.cache/sglang
#
# What it stores:
#   - model weights cache
#   - compiled kernel caches: Triton, Inductor, FlashInfer, CUDA driver, DeepGEMM
#
# Read at: process startup, before kernels are compiled.
# Requirement: path must be creatable and writable; prefer persistent storage.
#
# Minimal:
#   export SGLANG_CACHE_DIR=/data/sglang-cache
#   mkdir -p /data/sglang-cache
#   python -m sglang.launch_server --model-path Qwen/Qwen2.5-0.5B-Instruct
#
# Container (persistent):
#   export SGLANG_CACHE_DIR=/cache   # mounted PVC
#
# Verify:
#   echo $SGLANG_CACHE_DIR
#   [ -w "$SGLANG_CACHE_DIR" ] && echo writable
#   df -h "$SGLANG_CACHE_DIR"
#   du -sh "$SGLANG_CACHE_DIR"      # grows after launch
#   du -sh ~/.cache/sglang          # zero/absent when redirected
#
# Warm vs cold:
#   first launch  -> COLD (kernels compiled, minutes)
#   later launch  -> WARM (cache reused, seconds)

# =============================================================================
# SECTION 9 — WHAT TO LEARN NEXT
# =============================================================================
#
# - SGLANG_HOST_IP and SGLANG_PORT (Cards 26, 29): once the cache is placed,
#   configure how clients reach the server over the network.
# - SGLANG_USE_MODELSCOPE (Card 30): choose where model weights are DOWNLOADED
#   from; pairs with SGLANG_CACHE_DIR for where they are STORED.
# - SGLANG_ prefix convention (Card 27): the naming rule behind this variable
#   and the legacy SGL_CACHE_DIR it replaced.
# - torch.compile / Inductor caching: the upstream mechanism behind part of
#   this cache, useful for tuning compile time on new GPUs.
# - Pre-warming a cache image: bake a populated SGLANG_CACHE_DIR into a
#   container image so cold starts are fast even on a fresh volume.
