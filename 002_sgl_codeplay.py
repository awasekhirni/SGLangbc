#!/usr/bin/env bash
# =============================================================================
# SGLang Docker Installation — Learn-by-Coding Technical Card
# =============================================================================
# Concept ............ Running SGLang inside a Docker container using
#                       lmsysorg/sglang
# Stack .............. Docker Engine, NVIDIA Container Toolkit, SGLang
# Audience ........... Beginner (terminal, basic docker pull / run / ps)
# Tools .............. Linux host, NVIDIA GPU with a CUDA 13-compatible driver,
#                       Docker Engine, NVIDIA Container Toolkit
# Estimated time ..... 45-60 minutes
#
# HOW TO USE THIS FILE
#   Every documentation section is written as English comments.
#   Every code example is a shell function defined further down.
#   Running the file with no arguments prints the usage menu and does nothing
#   else. Running it with an argument executes that one example:
#
#       chmod +x sglang_docker_installation.sh
#       ./sglang_docker_installation.sh                # print the menu
#       ./sglang_docker_installation.sh scenario1      # run scenario 1
#       ./sglang_docker_installation.sh step4          # run step 4
#       ./sglang_docker_installation.sh exercise3      # run exercise 3
# =============================================================================

set -euo pipefail

# -----------------------------------------------------------------------------
# Shared defaults used by every function below
# -----------------------------------------------------------------------------
# Pin a tag in production. ":latest" moves; SGLang changed defaults across
# v0.5.20 -> v0.5.22, so a bare ":latest" restart can change behaviour
# without any change on your side.
SGLANG_IMAGE="${SGLANG_IMAGE:-lmsysorg/sglang:v0.5.22}"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-7B-Instruct}"
PORT="${PORT:-30000}"
# Host directory that caches downloaded Hugging Face weights across runs
HF_CACHE_DIR="${HF_CACHE_DIR:-$HOME/.cache/huggingface}"

# =============================================================================
# SECTION 1 — WHAT IS SGLANG DOCKER INSTALLATION? (ELI5)
# =============================================================================
# Imagine you want to bake a cake, but instead of buying flour, eggs, sugar and
# a mixer separately and hoping they work together, someone hands you a sealed
# cake-mix box that already contains every ingredient in the right amount.
# You only need an oven.
#
# SGLang Docker installation is that cake-mix box. The Docker image
# (lmsysorg/sglang) already contains Python, CUDA 13, SGLang and all its
# dependencies. Your host machine only needs the oven: an NVIDIA GPU, the
# NVIDIA driver, Docker Engine, and the NVIDIA Container Toolkit that lets
# Docker "see" the GPU. You do not install CUDA or Python on the host.
#
# The container also needs shared memory - like giving the cake-mix box a big
# enough countertop for all the bowls to sit on. Docker's default /dev/shm is
# only 64 MB, too small for SGLang's multi-process communication, so you pass
# --shm-size 32g to give it room.
#
# So in code, that means:
#   docker run --gpus all --shm-size 32g ... lmsysorg/sglang:latest \
#     python -m sglang.launch_server ...
# =============================================================================

# =============================================================================
# SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
# =============================================================================
# Without a container, installing SGLang means matching CUDA toolkit versions,
# Python headers, compilers and GPU drivers on every machine. A pip install can
# succeed while the first "sglang serve" fails four times for four different
# missing system pieces: missing Python.h, missing nvcc, JIT mismatches, ...
#
# BEFORE - host install pain (pseudo-code, do NOT run):
#
#     sudo apt-get install -y build-essential cuda-toolkit-13-0  # must match driver
#     pip install sglang==0.5.22                                 # may succeed
#     sglang serve --model-path Qwen/Qwen2.5-7B-Instruct         # may still fail
#     # four different failures can appear before the server starts
#
# AFTER - Docker path (this is what scenario1 below executes):
#
#     docker pull lmsysorg/sglang:latest
#     docker run --gpus all \
#       --shm-size 32g \
#       -p 30000:30000 \
#       -v ~/.cache/huggingface:/root/.cache/huggingface \
#       --ipc=host \
#       lmsysorg/sglang:latest \
#       python -m sglang.launch_server \
#         --model-path Qwen/Qwen2.5-7B-Instruct \
#         --host 0.0.0.0 --port 30000
#
# The container version is reproducible (the same image works across hosts),
# isolated (no host Python or CUDA toolkit changes), and faster to evaluate
# because the image is already built.
# =============================================================================

# =============================================================================
# SECTION 3 — CORE MENTAL MODEL
# =============================================================================
# - The image is the environment. lmsysorg/sglang ships Python, CUDA 13 and
#   SGLang. The host only supplies the GPU driver, Docker Engine and the
#   NVIDIA Container Toolkit.
# - The GPU must be passed through. --gpus all works only when the NVIDIA
#   Container Toolkit is configured. Without it, --gpus all can silently fall
#   back to CPU inference at a fraction of the speed.
# - Shared memory is not optional for multi-process work. Docker's default
#   /dev/shm is 64 MB. SGLang's tensor-parallel workers and NCCL need more;
#   use --shm-size 32g (or 64g for large TP) and --ipc=host for multi-GPU.
# - Model weights should live outside the container. Mount a host Hugging
#   Face cache directory so a model download survives container replacement.
#
# ASCII diagram:
#
#   +----------------------------------------------+
#   |  HOST                                        |
#   |  NVIDIA driver + Docker Engine + NV Toolkit  |
#   |         |                                    |
#   |         v  --gpus all                        |
#   |  +--------------------------------------+    |
#   |  |  CONTAINER  lmsysorg/sglang:latest   |    |
#   |  |  Python + CUDA 13 + SGLang           |    |
#   |  |  /dev/shm enlarged via --shm-size    |    |
#   |  |  port 30000 exposed with -p          |    |
#   |  |  HF cache mounted with -v            |    |
#   |  +--------------------------------------+    |
#   +----------------------------------------------+
#
# Common misconceptions (explicitly corrected):
#   1) "Docker replaces the NVIDIA driver." FALSE. The host still needs a
#      compatible NVIDIA driver. The image supplies CUDA 13, not the driver.
#   2) "--gpus all alone guarantees GPU use." FALSE. Without the NVIDIA
#      Container Toolkit, --gpus all may silently fail and SGLang runs on CPU.
#   3) "--ipc=host is always the best choice." PARTLY FALSE. It works around
#      the 64 MB default, but it can leak shared-memory buffers into the
#      host's /dev/shm; a private --shm-size=64g is often safer in production.
# =============================================================================

# =============================================================================
# SECTION 4 — APPLICATION SCENARIOS
# =============================================================================

# -----------------------------------------------------------------------------
# Scenario 1 — Reproducible evaluation on a cloud VM
# -----------------------------------------------------------------------------
# Problem: you need to test SGLang on a cloud VM where you cannot install a
#          full CUDA toolkit or modify the system Python.
# Why Docker fits: the image brings CUDA 13 and Python; only the driver and
#          the Container Toolkit are host-side.
# -----------------------------------------------------------------------------
scenario_1_evaluate() {
  echo "[scenario1] Pulling ${SGLANG_IMAGE} ..."
  docker pull "$SGLANG_IMAGE"

  echo "[scenario1] Launching detached SGLang server ..."
  docker run -d \
    --name sglang-eval \
    --gpus all \
    --shm-size 32g \
    -p "${PORT}:${PORT}" \
    -v "${HF_CACHE_DIR}:/root/.cache/huggingface" \
    "$SGLANG_IMAGE" \
    python -m sglang.launch_server \
      --model-path "$MODEL_PATH" \
      --host 0.0.0.0 \
      --port "$PORT"

  echo "[scenario1] Waiting 20s for the server to boot ..."
  sleep 20

  echo "[scenario1] Probing /health on the host-mapped port ..."
  curl -f "http://localhost:${PORT}/health" && echo "Server is healthy"
}
# Expected output:
#   Unable to find image 'lmsysorg/sglang:v0.5.22' locally
#   ... pull layers ...
#   Server is healthy

# -----------------------------------------------------------------------------
# Scenario 2 — Multi-GPU tensor parallelism with large shared memory
# -----------------------------------------------------------------------------
# Problem: a 70B model requires tensor parallelism across 4 GPUs, and NCCL
#          fails with "Insufficient space in /dev/shm" when the default
#          64 MB is used.
# Why Docker fits: --shm-size and --ipc=host let all TP ranks communicate
#          through a large shared-memory segment.
# -----------------------------------------------------------------------------
scenario_2_multi_gpu() {
  # A 70B model on 4 GPUs needs a bigger private /dev/shm.
  # Note: --ipc=host shares the host IPC namespace as well; if you do not
  # need that, drop --ipc=host and keep the private --shm-size.
  docker run -d \
    --name sglang-70b \
    --gpus all \
    --shm-size 64g \
    --ipc=host \
    -p "${PORT}:${PORT}" \
    -v "/data/hf-cache:/root/.cache/huggingface" \
    "$SGLANG_IMAGE" \
    python -m sglang.launch_server \
      --model-path meta-llama/Llama-3.1-70B-Instruct \
      --tp 4 \
      --host 0.0.0.0 \
      --port "$PORT"

  echo "[scenario2] Polling /health (model may take minutes to load) ..."
  curl -s "http://localhost:${PORT}/health"
}
# Expected output:
#   {"status":"ok"}

# -----------------------------------------------------------------------------
# Scenario 3 — Health-checked Docker Compose service
# -----------------------------------------------------------------------------
# Problem: you want a declarative, restart-safe service with a health check
#          that fails when the server is unhealthy, not a probe that quietly
#          passes while external clients get connection resets.
# Why Docker fits: Compose captures --shm-size, --ipc, volumes and ports in a
#          single file, and the health check targets the mapped host port.
#
# Note: the healthcheck below runs INSIDE the container, so it detects a
# crashed server. It cannot detect a bind to 127.0.0.1-only; pair it with the
# host-side probe in debug_checklist for that case.
# -----------------------------------------------------------------------------
scenario_3_compose() {
  local compose_file="${COMPOSE_FILE:-scenario-3-compose.yaml}"

  # Quoted heredoc: ${...} placeholders stay literal so Compose can expand
  # them at `up` time.
  cat > "$compose_file" <<'YAML'
services:
  sglang:
    image: lmsysorg/sglang:v0.5.22            # pin a tag in production
    container_name: sglang-compose
    ports:
      - "30000:30000"                         # host:container
    shm_size: "32gb"                          # replaces --shm-size 32g
    ipc: host                                 # replaces --ipc=host
    volumes:
      - "${HF_CACHE_DIR:-$HOME/.cache/huggingface}:/root/.cache/huggingface"
    command: >
      python -m sglang.launch_server
      --model-path Qwen/Qwen2.5-7B-Instruct
      --host 0.0.0.0
      --port 30000
    healthcheck:
      # Runs inside the container; detects a crashed server.
      # It cannot detect a 127.0.0.1-only bind - see debug_checklist.
      test: ["CMD-SHELL", "curl -sf http://localhost:30000/health || exit 1"]
      interval: 30s
      timeout: 10s
      retries: 3
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
YAML

  echo "[scenario3] Wrote ${compose_file}; starting service ..."
  HF_CACHE_DIR="$HF_CACHE_DIR" docker compose -f "$compose_file" up -d

  echo "[scenario3] Service status:"
  docker compose -f "$compose_file" ps
}
# Expected output:
#   NAME               SERVICE   STATUS    PORTS
#   sglang-compose     sglang    running   0.0.0.0:30000->30000/tcp

# =============================================================================
# SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
# =============================================================================

# -----------------------------------------------------------------------------
# Step 1 — Minimal working version
# The smallest command that pulls the image and starts an SGLang server with
# GPU access. Shared memory and caching are not tuned yet.
# Predict before you run: will this command work on a host with the NVIDIA
# Container Toolkit but no host CUDA toolkit?
# Answer: yes - the container supplies CUDA 13.
# -----------------------------------------------------------------------------
step_1_minimal() {
  docker run --gpus all -p "${PORT}:${PORT}" \
    "$SGLANG_IMAGE" \
    python -m sglang.launch_server \
      --model-path "$MODEL_PATH" \
      --host 0.0.0.0 --port "$PORT"
}
# Expected output: model-loading logs, then
#   Uvicorn running on http://0.0.0.0:30000

# -----------------------------------------------------------------------------
# Step 2 — Add shared memory for multi-process communication
# Docker's 64 MB default /dev/shm is too small for SGLang's worker processes.
# What changed: added --shm-size 32g and --ipc=host.
# Why: without a larger /dev/shm, NCCL and TP workers can fail with
# "Insufficient space in /dev/shm" or fail silently on multi-GPU setups.
# Predict before you run: does --ipc=host make the container use the host's
# IPC namespace?
# Answer: yes - and orphaned buffers can leak onto the host. A private
# --shm-size without --ipc=host is often safer.
# -----------------------------------------------------------------------------
step_2_shm() {
  docker run --gpus all \
    --shm-size 32g \
    --ipc=host \
    -p "${PORT}:${PORT}" \
    "$SGLANG_IMAGE" \
    python -m sglang.launch_server \
      --model-path "$MODEL_PATH" \
      --host 0.0.0.0 --port "$PORT"
}
# Expected output: the server starts and remains stable; no /dev/shm errors.

# -----------------------------------------------------------------------------
# Step 3 — Add a Hugging Face cache volume and pin the image
# What changed: added -v HF_CACHE_DIR:/root/.cache/huggingface and replaced
# the moving tag with a pinned one (v0.5.22 in the default SGLANG_IMAGE).
# Why: the volume avoids re-downloading multi-gigabyte weights. Pinning the
# tag prevents a restart from silently changing SGLang defaults - v0.5.20,
# v0.5.21 and v0.5.22 were released within four weeks, and each changed
# defaults.
# Predict before you run: if you delete the container with `docker rm`, do
# the model weights disappear?
# Answer: no - they live in HF_CACHE_DIR on the host.
# -----------------------------------------------------------------------------
step_3_cache_pin() {
  mkdir -p "$HF_CACHE_DIR"
  docker run --gpus all \
    --shm-size 32g \
    --ipc=host \
    -p "${PORT}:${PORT}" \
    -v "${HF_CACHE_DIR}:/root/.cache/huggingface" \
    "$SGLANG_IMAGE" \
    python -m sglang.launch_server \
      --model-path "$MODEL_PATH" \
      --host 0.0.0.0 --port "$PORT"
}
# Expected output: model loading is faster on the second run because the
# weights come from the host cache.

# -----------------------------------------------------------------------------
# Step 4 — Harden: detached mode, health check, clean shutdown
# What changed: added -d (detached), --name, a health-check loop, and a
# graceful stop.
# Why: a detached container survives terminal disconnects. The health-check
# loop avoids docker stop firing before the server is ready. Note that
# `docker stop` does NOT drain servers started inside an interactive shell
# in the container; the process-group signal must reach the main server
# process.
# Predict before you run: if `curl -f` succeeds, what HTTP status does
# /health return?
# Answer: 200 - SGLang's health endpoint returns 200 when the engine is
# responsive.
# -----------------------------------------------------------------------------
step_4_hardened() {
  docker run -d \
    --name sglang-hardened \
    --gpus all \
    --shm-size 32g \
    --ipc=host \
    -p "${PORT}:${PORT}" \
    -v "${HF_CACHE_DIR}:/root/.cache/huggingface" \
    "$SGLANG_IMAGE" \
    python -m sglang.launch_server \
      --model-path "$MODEL_PATH" \
      --host 0.0.0.0 --port "$PORT"

  # Wait for the server to become healthy (max ~150s)
  local i
  for i in $(seq 1 30); do
    if curl -sf "http://localhost:${PORT}/health" > /dev/null 2>&1; then
      echo "Health check passed after ${i} attempts"
      break
    fi
    sleep 5
  done

  docker stop sglang-hardened
}
# Expected output:
#   Health check passed after N attempts
#   sglang-hardened

# =============================================================================
# SECTION 6 — EXERCISES (EXACTLY 3) + SOLUTIONS
# =============================================================================

# -----------------------------------------------------------------------------
# Exercise 1 — EASY: Pull the image and list its labels
# Problem: pull lmsysorg/sglang:latest and inspect its Docker labels without
#          starting a container.
# Acceptance criteria: the image is pulled locally, and `docker inspect`
#          prints at least one label (or explicitly `null`).
# Hint: use `docker pull` and `docker inspect --format '{{json .Config.Labels}}'`.
# -----------------------------------------------------------------------------
exercise_1() {
  # Pull the latest stable SGLang image
  docker pull lmsysorg/sglang:latest

  # Print labels (may be empty, but the image metadata is visible)
  docker inspect --format '{{json .Config.Labels}}' lmsysorg/sglang:latest
}
# Explanation: docker pull downloads the image layers. docker inspect reads
# image metadata without creating a container.
# Why this works: you verify the image is present before running a GPU
# container, saving time when debugging.

# -----------------------------------------------------------------------------
# Exercise 2 — MEDIUM: Launch a server and verify GPU usage inside the container
# Problem: start an SGLang container in detached mode, then confirm the
#          container can see the GPU with nvidia-smi.
# Acceptance criteria: the container is running, and `docker exec` into the
#          container shows an NVIDIA GPU.
# Hint: use `sleep infinity` as the container command so the container stays
#       alive without starting the server.
# -----------------------------------------------------------------------------
exercise_2() {
  # Start a container that stays alive for inspection
  docker run -d \
    --name sglang-gpu-check \
    --gpus all \
    --shm-size 32g \
    "$SGLANG_IMAGE" \
    sleep infinity

  # Verify that the container sees the GPU
  docker exec sglang-gpu-check nvidia-smi

  # Clean up
  docker rm -f sglang-gpu-check
}
# Explanation: sleep infinity keeps the container running without launching
# the server, so you can debug GPU visibility. docker exec runs nvidia-smi
# inside the container's namespace.
# Why this works: if nvidia-smi succeeds inside the container, the NVIDIA
# Container Toolkit and --gpus all are configured correctly. If it fails,
# install or configure the toolkit before launching SGLang.

# -----------------------------------------------------------------------------
# Exercise 3 — CHALLENGING: Detect the silent CPU-fallback condition
# Problem: write a script that fails fast if --gpus all is NOT actually
#          exposing the GPU. Docker can silently ignore --gpus all when the
#          NVIDIA Container Toolkit is missing, causing SGLang to run on CPU
#          at a fraction of the speed.
# Acceptance criteria: the script exits with a non-zero status and a clear
#          error message when the GPU is not visible inside the container.
# Hint: run `docker run --rm --gpus all ... nvidia-smi` and capture its exit
#       status with `if ! ...; then`.
# -----------------------------------------------------------------------------
exercise_3() {
  if ! docker run --rm --gpus all "$SGLANG_IMAGE" nvidia-smi > /dev/null 2>&1; then
    echo "ERROR: nvidia-smi failed inside the container." >&2
    echo "Check that the NVIDIA Container Toolkit is installed and configured." >&2
    echo "Reference: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/" >&2
    exit 1
  fi

  echo "GPU is visible inside the container. Safe to launch SGLang."
}
# Explanation: docker run --rm removes the container after the command
# finishes. nvidia-smi is the minimal GPU-visibility probe. set -euo pipefail
# at the top of this file ensures the script stops on unexpected errors.
# Why this works: the guard catches the most dangerous Docker/SGLang failure
# mode - a container that starts successfully but silently uses the CPU
# instead of the GPU.

# =============================================================================
# SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
# =============================================================================
# Pitfall 1 — --gpus all silently falls back to CPU.
#   Symptom: SGLang starts but inference is extremely slow.
#   Cause:   NVIDIA Container Toolkit is missing or misconfigured, so Docker
#            ignores --gpus all.
#   Fix:     run the guard from Exercise 3 before launching the server:
#              docker run --rm --gpus all lmsysorg/sglang:latest nvidia-smi \
#                || echo "GPU not visible"
#
# Pitfall 2 — /dev/shm too small (64 MB default).
#   Symptom: RuntimeError: Insufficient space in /dev/shm, or NCCL failures
#            during multi-GPU startup.
#   Cause:   Docker's default shared-memory segment is 64 MB.
#   Fix:     add --shm-size 32g (or 64g for large TP). In Compose use
#            shm_size: "32gb".
#
# Pitfall 3 — --ipc=host leaks shared memory onto the host.
#   Symptom: host /dev/shm fills over time; later containers crash with SIGBUS.
#   Cause:   with --ipc=host the container shares the host IPC namespace and
#            orphaned buffers are not reclaimed.
#   Fix:     prefer a private --shm-size=64g WITHOUT --ipc=host when host IPC
#            is not required.
#
# Pitfall 4 — Health check passes inside the container but external clients fail.
#   Symptom: curl localhost:30000/health works inside the container, but
#            external requests get connection resets.
#   Cause:   the server is bound to 127.0.0.1 inside the container instead of
#            0.0.0.0.
#   Fix:     always pass --host 0.0.0.0 to sglang.launch_server.
#
# Pitfall 5 — Using :latest in production.
#   Symptom: a restart changes behaviour with no change on your side.
#   Cause:   :latest moves; SGLang changed defaults across v0.5.20 -> v0.5.22.
#   Fix:     pin a specific tag, e.g. lmsysorg/sglang:v0.5.22.
#
# Pitfall 6 — Re-downloading multi-GB weights on every run.
#   Symptom: model loading starts from scratch even after a warm cache.
#   Cause:   missing -v mount for ~/.cache/huggingface.
#   Fix:     -v "$HOME/.cache/huggingface:/root/.cache/huggingface".
#
# Debugging checklist (reusable, 5 steps):
#   1) nvidia-smi on the host - does the driver see the GPU?
#   2) docker run --rm --gpus all lmsysorg/sglang:latest nvidia-smi
#      - does the container see the GPU?
#   3) docker inspect <container> --format '{{.HostConfig.ShmSize}}'
#      - is --shm-size set?
#   4) curl -f http://localhost:30000/health - does the mapped port respond?
#   5) docker logs <container> - read the last error line before assuming
#      a hardware problem.
# =============================================================================

# Helper that walks the checklist above in one shot
debug_checklist() {
  echo "[1/5] Host GPU:"
  nvidia-smi -L || echo "  host driver cannot see a GPU"

  echo "[2/5] GPU inside a container:"
  docker run --rm --gpus all "$SGLANG_IMAGE" nvidia-smi \
    || echo "  container cannot see a GPU - check NV Container Toolkit"

  echo "[3/5] Shared memory of running sglang containers:"
  docker ps -q --filter "ancestor=$SGLANG_IMAGE" \
    | xargs -r -n1 docker inspect --format \
        '  {{.Name}} ShmSize={{.HostConfig.ShmSize}}'

  echo "[4/5] Host-mapped /health:"
  curl -fsS "http://localhost:${PORT}/health" || echo "  /health not reachable"

  echo "[5/5] Recent logs of the newest sglang container:"
  docker ps -q --filter "ancestor=$SGLANG_IMAGE" | head -n1 \
    | xargs -r docker logs --tail 20
}

# =============================================================================
# SECTION 8 — CHEAT SHEET
# =============================================================================
# | Item                    | Value / Command                                 |
# |-------------------------|-------------------------------------------------|
# | Stable image            | lmsysorg/sglang:latest  (CUDA 13)               |
# | Smaller runtime image   | lmsysorg/sglang:latest-runtime                  |
# | Nightly image           | lmsysorg/sglang:nightly-*  (follows main)       |
# | Pull                    | docker pull lmsysorg/sglang:latest              |
# | GPU passthrough         | --gpus all  (requires NV Container Toolkit)     |
# | Shared memory           | --shm-size 32g  (multi-GPU: 64g)                |
# | IPC namespace           | --ipc=host  (alternative: private --shm-size)   |
# | Port mapping            | -p 30000:30000                                  |
# | HF cache mount          | -v ~/.cache/huggingface:/root/.cache/huggingface|
# | Launch server           | python -m sglang.launch_server                  |
# |                         |   --model-path <id> --host 0.0.0.0 --port 30000 |
# | Health endpoint         | GET /health  ->  200 OK                         |
# | Detached mode           | docker run -d --name sglang ...                 |
# | Stop gracefully         | docker stop sglang                              |
# | GPU guard               | docker run --rm --gpus all lmsysorg/sglang:latest nvidia-smi |
# =============================================================================

# =============================================================================
# SECTION 9 — WHAT TO LEARN NEXT
# =============================================================================
# 1) Docker Compose for GPU services
#    Compose captures shm_size, ipc, volumes and health checks in one file,
#    making the run command reproducible for a team.
# 2) Kubernetes GPU scheduling
#    SGLang scales beyond one host via Kubernetes; the /dev/shm lesson
#    reappears as a memory-backed emptyDir mounted at /dev/shm.
# 3) SGLang performance tuning
#    Once the container runs, the next bottleneck is --mem-fraction-static,
#    CUDA graphs and --served-model-name routing.
# 4) NVIDIA Container Toolkit internals
#    Understanding how the toolkit exposes GPUs explains why --gpus all
#    sometimes fails silently and how to fix it permanently.
# 5) Health-check design for inference servers
#    /health is not a load test; learning when to use /health_generate
#    versus /health prevents false-positive probes.
# =============================================================================

# =============================================================================
# USAGE DISPATCHER
# =============================================================================
usage() {
  cat <<'EOF'
SGLang Docker Installation — technical card examples

Usage:
  ./sglang_docker_installation.sh <target>

Targets:
  scenario1      Reproducible evaluation on a cloud VM (detached run)
  scenario2      4-GPU tensor parallelism with 64 GB private /dev/shm
  scenario3      Docker Compose service with health check
  step1          Minimal working version
  step2          Add --shm-size 32g and --ipc=host
  step3          Add HF cache volume, pin the image tag
  step4          Detached + health-check loop + graceful stop
  exercise1      Pull the image and print its labels
  exercise2      Verify GPU visibility inside the container
  exercise3      Fail fast on silent CPU fallback
  debug          Run the 5-step debugging checklist

Environment overrides:
  SGLANG_IMAGE   default lmsysorg/sglang:v0.5.22
  MODEL_PATH     default Qwen/Qwen2.5-7B-Instruct
  PORT           default 30000
  HF_CACHE_DIR   default $HOME/.cache/huggingface
  COMPOSE_FILE   default scenario-3-compose.yaml (scenario3 only)
EOF
}

main() {
  if [ "$#" -eq 0 ]; then
    usage
    exit 0
  fi

  case "$1" in
    scenario1) scenario_1_evaluate    ;;
    scenario2) scenario_2_multi_gpu   ;;
    scenario3) scenario_3_compose     ;;
    step1)     step_1_minimal         ;;
    step2)     step_2_shm             ;;
    step3)     step_3_cache_pin       ;;
    step4)     step_4_hardened        ;;
    exercise1) exercise_1             ;;
    exercise2) exercise_2             ;;
    exercise3) exercise_3             ;;
    debug)     debug_checklist        ;;
    -h|--help) usage                  ;;
    *)
      echo "Unknown target: $1" >&2
      usage
      exit 1
      ;;
  esac
}

main "$@"


# running the file
# chmod +x sglang_docker_installation.sh
# ./sglang_docker_installation.sh                 # prints the menu, launches nothing
# ./sglang_docker_installation.sh exercise3       # safe GPU-visibility probe
# SGLANG_IMAGE=lmsysorg/sglang:latest ./sglang_docker_installation.sh scenario1
