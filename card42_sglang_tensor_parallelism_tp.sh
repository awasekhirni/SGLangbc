#!/bin/bash
# =============================================================================
# CARD 42 — SGLang Tensor Parallelism (TP)
# Category: Distributed Serving - Tensor Parallelism
# Skill Level: Intermediate
# Reference: https://docs.sglang.io/docs/advanced_features/distributed_serving
# =============================================================================
# Purpose: Use Tensor Parallelism (--tp-size) to split model weights across
# multiple GPUs so each GPU handles a slice of EVERY layer. This enables
# models larger than a single GPU and increases throughput for models that
# already fit.

# =============================================================================
# SECTION 1 — WHAT IS TENSOR PARALLELISM? (ELI5)
# =============================================================================
# Imagine a giant Lego castle so big that no single kid can build it in time.
# You do not give each kid a different castle to build (that would be Data
# Parallelism). Instead, ALL the kids work on the SAME castle at the same
# time: kid 1 snaps on the left wall, kid 2 the right wall, kid 3 the roof, and
# so on for every section. Every section of the castle has every kid helping.
#
# Tensor Parallelism (TP) is that. The model is a stack of layers; each layer
# is a pile of matrices (weights). TP slices each weight matrix into N vertical
# shards and hands one shard to each of N GPUs. When a token flows through a
# layer, every GPU computes its shard of the matrix multiply in parallel, the
# partial results are summed with a quick all-reduce, and the layer output is
# ready. Every layer, every token: all N GPUs cooperate.
#
# Why this matters: a 70B model in FP16 needs ~140 GB of weights — far more
# than one 80 GB GPU holds. Sharded across 8 GPUs, each holds only ~18 GB and
# the model fits. Because the shards compute in parallel, you also get more
# raw throughput than one GPU could deliver alone.
#
# So in code, that means: pass --tp-size 8 to launch_server, and SGLang shards
# every weight matrix across 8 GPUs, with an all-reduce stitching each layer.

# =============================================================================
# SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
# =============================================================================
#
# Without TP, the model must live entirely inside one GPU's memory. Anything
# bigger than that GPU simply cannot be served, no matter how many idle GPUs
# sit in the node. You also cannot use the aggregate compute of multiple GPUs
# for a model that does fit, so a 13B model on one GPU leaves 7 GPUs idle.
#
# BEFORE — a 70B model on a single GPU OOMs at load time:

# python -m sglang.launch_server \
#   --model-path meta-llama/Meta-Llama-3.1-70B-Instruct
# # Result at startup:
# #   ValueError: The model (... 70B ...) requires ~140 GB of memory,
# #   but CUDA device 0 has only 80 GB free. Try --tp-size.
# # The server never accepts a single request.

# AFTER — the same 70B model sharded across 8 GPUs, loads and serves:

# python -m sglang.launch_server \
#   --model-path meta-llama/Meta-Llama-3.1-70B-Instruct \
#   --tp-size 8
# # Startup log:
# #   [rank0]: Loading weights into 8 GPUs (tp_size=8)...
# #   [rank0]: Each GPU holds ~17.5 GB of weights.
# #   The server is fired up and ready to get requests.

# What improved: the 70B model now fits because each GPU only holds 1/8 of the
# weights, and inference runs faster because 8 GPUs compute each layer's
# matrix multiply in parallel. The previously-impossible model is now servable.

# =============================================================================
# SECTION 3 — CORE MENTAL MODEL
# =============================================================================
#
# - TP shards WEIGHTS, not requests. The same request flows through all N GPUs;
#   each GPU computes a slice of every layer and the slices are stitched by an
#   all-reduce. Contrast with Data Parallelism (Card 43), where each replica
#   serves a DIFFERENT request and GPUs do not communicate mid-forward.
# - --tp-size must divide the model's hidden dimension cleanly (most modern
#   models are designed for tp sizes 1/2/4/8). A mismatched tp_size fails fast
#   at load with a shape error.
# - TP raises communication cost: one all-reduce per layer per token. On a
#   single node with fast NVLink this is cheap; across nodes (slower NICs) it
#   dominates latency — that is why pure TP stays within one node and multi-
#   node adds Pipeline Parallelism (PP) instead.
# - TP multiplies effective memory by tp_size (each GPU holds 1/tp_size of the
#   weights) and roughly multiplies weight-bandwidth-bound throughput too.
# - For a model that already fits on one GPU, TP still helps when you are
#   weight-bandwidth bound: more GPUs = more aggregate HBM bandwidth per layer.
#
# Internal flow (one layer, one token, tp_size = 8):
#
#   input vector x
#        │
#        ├──> GPU0: x @ W[:,0]   ┐
#        ├──> GPU1: x @ W[:,1]   │  all compute in parallel
#        ├──> ...                 ├─> all-reduce(SUM) ──> layer output
#        └──> GPU7: x @ W[:,7]   ┘
#
# Common misconceptions:
# - "TP = each GPU runs a different request." No. That is Data Parallelism. In
#   TP every GPU works on the SAME request; they share the work inside a layer.
# - "Bigger tp_size is always better." No. Each extra GPU adds an all-reduce
#   per layer; past the point where weights fit, more TP can REDUCE throughput
#   because communication starts to dominate. Size TP to fit the model (and a
#   little headroom), then scale out with DP.
# - "TP works across nodes." In principle yes, but cross-node all-reduce is
#   slow; in practice TP stays in-node and you combine with --pp-size for
#   multi-node.

# =============================================================================
# SECTION 4 — APPLICATION SCENARIOS
# =============================================================================
# Each scenario is a launch command you can run verbatim (replace the model
# path with one you have access to). Comments document the expected startup
# behaviour and the memory math.

# ---- Scenario A: Serve a 70B model on an 8-GPU node (the canonical TP case) -

# A 70B FP16 model needs ~140 GB of weights. One 80 GB GPU cannot hold it, but
# 8 GPUs (8 * 80 = 640 GB) hold it easily with headroom for KV cache.

# python -m sglang.launch_server \
#   --model-path meta-llama/Meta-Llama-3.1-70B-Instruct \
#   --tp-size 8 \
#   --host 0.0.0.0 --port 30000
# # Expected startup log:
# #   Mem usage. CPU: ... GB, GPU0: ~18 GB, GPU1: ~18 GB, ... GPU7: ~18 GB
# #   The server is fired up and ready to get requests.
# # Per-GPU weight footprint ~= 140 GB / 8 = 17.5 GB, leaving ~62 GB per GPU
# # for KV cache and activations, so long-context and high-batch fit.

# ---- Scenario B: Increase throughput for a model that fits on one GPU ------

# A 13B model (~26 GB FP16) fits on one 80 GB GPU, but a single GPU's HBM
# bandwidth caps how fast weights can be streamed. Sharding across 4 GPUs gives
# 4x the aggregate bandwidth for the weight matrix multiplies, raising token
# throughput for high-QPS serving.

# python -m sglang.launch_server \
#   --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
#   --tp-size 4 \
#   --host 0.0.0.0 --port 30000
# # Expected: per-GPU memory ~2 GB weights (small model, sharded 4 ways), and
# # benchmark throughput (req/s or tok/s) roughly 3-4x the --tp-size 1 baseline
# # for large-batch generation. Verify with:
# #   python -m sglang.bench_serving --backend sglang \
# #     --base-url http://127.0.0.1:30000 --model meta-llama/Meta-Llama-3.1-8B-Instruct

# ---- Scenario C: Reduce per-GPU memory to leave room for a large KV cache ---

# Even a small model can starve the KV cache under long-context or huge-batch
# workloads because the KV cache competes with weights for the same HBM.
# Sharding the weights across 2 GPUs halves their per-GPU footprint and frees
# HBM for many more concurrent long-context requests.

# python -m sglang.launch_server \
#   --model-path Qwen/Qwen2.5-7B-Instruct \
#   --tp-size 2 \
#   --mem-fraction-static 0.88 \
#   --host 0.0.0.0 --port 30000
# # Expected: each of the 2 GPUs holds ~7 GB of weights (was ~14 GB on 1 GPU),
# # so the static memory fraction available to the KV cache doubles in absolute
# # terms. Result: more concurrent long-context requests before eviction.

# =============================================================================
# SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
# =============================================================================
# Four incremental steps. Each is a full launch command. After each: what
# changed, expected startup/behaviour, and a predict-before-you-run question.

# ---- Step 1: minimal single-GPU baseline (no TP) -------------------------

# python -m sglang.launch_server \
#   --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
#   --host 0.0.0.0 --port 30000
# # Expected: "GPU0: ~16 GB" (8B FP16 ~ 16 GB). Serves fine on one 80 GB GPU.
# # This is the baseline; no --tp-size means tp_size defaults to 1.
# # Predict before you run: with tp_size=1, how many GPUs does SGLang see?
# # Answer: exactly one (cuda:0). The other GPUs in the node sit idle.

# ---- Step 2: edge A — shard across 2 GPUs (--tp-size 2) ------------------

# python -m sglang.launch_server \
#   --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
#   --tp-size 2 \
#   --host 0.0.0.0 --port 30000
# # Expected: "GPU0: ~8 GB, GPU1: ~8 GB". Each GPU holds half the weights.
# # All-reduce stitches each layer across GPU0 and GPU1.
# # What changed: weights are now split 50/50; per-GPU memory halved.
# # Predict before you run: will total throughput double? Answer: not quite.
# # The all-reduce adds a small per-layer cost, so expect ~1.6-1.9x, not 2.0x,
# # for an 8B model that was not heavily bandwidth-bound at tp_size=1.

# ---- Step 3: edge B — 70B that REQUIRES tp_size 8 to fit -----------------

# python -m sglang.launch_server \
#   --model-path meta-llama/Meta-Llama-3.1-70B-Instruct \
#   --tp-size 8 \
#   --host 0.0.0.0 --port 30000
# # Expected: loads across 8 GPUs, each ~17.5 GB weights; server ready.
# # Without --tp-size 8 the same command OOMs at load (see Section 2).
# # What changed: tp_size 8 is not a throughput optimization here, it is a
# # hard requirement — the model cannot fit any other way on 80 GB GPUs.
# # Predict before you run: would tp_size 4 work? Answer: no. 140 GB / 4 =
# # 35 GB of weights per GPU, plus KV cache and activations would exceed 80 GB
# # under any real load. tp_size must be large enough that weights+KV fit.

# ---- Step 4: harden — add the peer-access check for flaky multi-GPU nodes -

# On some nodes the GPUs cannot do P2P (peer-to-peer) memory access, and the
# all-reduce falls back to host memory, which is correct but slow. Or worse,
# the launch errors with "peer access is not supported". --enable-p2p-check
# makes SGLang detect and handle this explicitly.

# python -m sglang.launch_server \
#   --model-path meta-llama/Meta-Llama-3.1-70B-Instruct \
#   --tp-size 8 \
#   --enable-p2p-check \
#   --host 0.0.0.0 --port 30000
# # Expected on a healthy NVLink node: P2P enabled, all-reduce fast.
# # Expected on a no-P2P node: a warning, then a slower-but-correct fallback.
# # What changed: we hardened against a class of multi-GPU failure modes that
# # otherwise surface as cryptic CUDA errors mid-serving.
# # Predict before you run: if P2P is unavailable, will answers be wrong?
# # Answer: no. The fallback is correct, only slower. Outputs are identical.

# =============================================================================
# SECTION 6 — EXERCISES (EXACTLY 3) + SOLUTIONS
# =============================================================================
# Difficulty rises Easy -> Medium -> Challenging. Each gives acceptance
# criteria, a starter command with TODO, hints, and a full solution with a
# line-by-line explanation, expected output, and "why this works."

# ----------------------------------------------------------------------------
# EXERCISE 1 (Easy) — Pick the minimum tp_size that fits a 13B model
# ----------------------------------------------------------------------------
# Acceptance criteria:
#   - A 13B FP16 model needs ~26 GB of weights. You have 80 GB GPUs.
#   - Choose the SMALLEST --tp-size that lets weights + a 40 GB KV cache fit
#     per GPU with a safe margin, and launch the server.
#
# Starter:
#   python -m sglang.launch_server \
#     --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
#     --tp-size TODO \
#     --host 0.0.0.0 --port 30000
#
# # <details><summary>Hint</summary>
# # Per-GPU weight footprint = total_weights / tp_size. For an 8B FP16 model
# # total ~ 16 GB. KV cache target ~ 40 GB. Budget per GPU <= 80 GB.
# # </details>
#
# # <details><summary>Hint</summary>
# # tp_size must be 1, 2, 4, or 8 (powers of two that divide hidden size).
# # Pick the smallest that satisfies the budget.
# # </details>
#
# # <details><summary>Show solution</summary>
# python -m sglang.launch_server \
#   --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
#   --tp-size 1 \
#   --host 0.0.0.0 --port 30000
# # Expected: "GPU0: ~16 GB" weights, ~40 GB KV cache, well under 80 GB.
# #
# # Why this works: the 8B model is ~16 GB of weights; with a 40 GB KV cache
# # target the total per-GPU need is ~56 GB, comfortably below the 80 GB
# # budget, so tp_size 1 already fits and is the minimum. Scaling to tp_size 2
# # would halve weights to 8 GB but add an all-reduce, lowering efficiency for
# # no benefit. Line by line: (1) compute total weights (~16 GB for 8B FP16),
# # (2) add the KV cache target (40 GB), (3) compare to per-GPU budget (80 GB),
# # (4) since 16 + 40 = 56 < 80, tp_size 1 suffices, (5) launch with the
# # smallest valid tp_size that fits to avoid needless all-reduce overhead.
# # </details>

# ----------------------------------------------------------------------------
# EXERCISE 2 (Medium) — Combine TP with a memory fraction for a 70B model
# ----------------------------------------------------------------------------
# Acceptance criteria:
#   - Serve a 70B FP16 model (~140 GB) on 8x 80 GB GPUs.
#   - Reserve 88% of each GPU for static use (weights + KV cache).
#   - Launch and confirm each GPU holds roughly 17.5 GB of weights.
#
# Starter:
#   python -m sglang.launch_server \
#     --model-path meta-llama/Meta-Llama-3.1-70B-Instruct \
#     --tp-size TODO \
#     --mem-fraction-static TODO \
#     --host 0.0.0.0 --port 30000
#
# # <details><summary>Hint</summary>
# # 140 GB / 8 GPUs = 17.5 GB weights per GPU. tp_size must be 8 for a 70B
# # model on 80 GB GPUs (4 would be 35 GB/GPU and leave no room for KV cache).
# # </details>
#
# # <details><summary>Hint</summary>
# # --mem-fraction-static takes a fraction in [0,1], e.g. 0.88 for 88%.
# # </details>
#
# # <details><summary>Show solution</summary>
# python -m sglang.launch_server \
#   --model-path meta-llama/Meta-Llama-3.1-70B-Instruct \
#   --tp-size 8 \
#   --mem-fraction-static 0.88 \
#   --host 0.0.0.0 --port 30000
# # Expected startup log:
# #   Mem usage. GPU0: ~17.5 GB weights + KV cache within 0.88*80 = ~70 GB.
# #   The server is fired up and ready to get requests.
# #
# # Why this works: tp_size 8 cuts the 140 GB of weights into 17.5 GB slices
# # that each fit on an 80 GB GPU with ~62 GB left over. Setting the static
# # memory fraction to 0.88 tells SGLang to reserve 88% of each GPU (~70 GB)
# # for weights + KV cache combined, leaving 12% as a safety buffer for
# # activations and framework overhead. Line by line: (1) choose tp_size 8
# # because 140/8 = 17.5 GB/GPU fits, (2) set mem-fraction-static 0.88 to use
# # most of each GPU while keeping a buffer, (3) SGLang loads one weight shard
# # per GPU and pre-allocates the KV cache pool inside the 70 GB budget, (4)
# # the server reports per-GPU memory and becomes ready.
# # </details>

# ----------------------------------------------------------------------------
# EXERCISE 3 (Challenging) — Diagnose a peer-access failure and recover
# ----------------------------------------------------------------------------
# Acceptance criteria:
#   - You launch a 70B model with --tp-size 8 on a new node and the server
#     crashes with "peer access is not supported between GPU0 and GPU3".
#   - Re-launch so the model still serves correctly on 8 GPUs, AND write a
#     short pre-flight check (a bash snippet using nvidia-smi / torch) that
#     would have caught the missing P2P BEFORE the launch attempt.
#
# Starter:
#   python -m sglang.launch_server \
#     --model-path meta-llama/Meta-Llama-3.1-70B-Instruct \
#     --tp-size 8 \
#     --host 0.0.0.0 --port 30000
#   # TODO: which flag fixes the crash?
#   # TODO: pre-flight check that prints "P2P OK" or "P2P MISSING".
#
# # <details><summary>Hint</summary>
# # The flag is --enable-p2p-check. It makes SGLang probe P2P capability and
# # fall back to a correct (slower) path instead of crashing.
# # </details>
#
# # <details><summary>Hint</summary>
# # PyTorch exposes peer access via torch.cuda.can_device_access_peer(src, dst).
# # Loop over all GPU pairs and report any pair that returns False.
# # </details>
#
# # <details><summary>Show solution</summary>
# # Pre-flight check (run before launch):
# python - <<'PY'
# import torch
# n = torch.cuda.device_count()
# missing = []
# for src in range(n):
#     for dst in range(n):
#         if src == dst:
#             continue
#         ok = torch.cuda.can_device_access_peer(src, dst)
#         if not ok:
#             missing.append((src, dst))
# if missing:
#     print("P2P MISSING on pairs:", missing)
# else:
#     print("P2P OK across all", n, "GPUs")
# PY
# # Then launch with the guard enabled:
# python -m sglang.launch_server \
#   --model-path meta-llama/Meta-Llama-3.1-70B-Instruct \
#   --tp-size 8 \
#   --enable-p2p-check \
#   --host 0.0.0.0 --port 30000
# # Expected:
# #   Pre-flight prints "P2P MISSING on pairs: [(0, 3), (3, 0)]" (example).
# #   Launch log: "peer access not supported for some pairs; using fallback."
# #   The server is fired up and ready to get requests.   (slower, but correct)
# #
# # Why this works: --enable-p2p-check converts a hard crash into a graceful
# # fallback. SGLang probes each GPU pair; where P2P is missing it routes the
# # all-reduce through host memory, which is always correct, only slower. The
# # pre-flight check uses torch.cuda.can_device_access_peer to surface the
# # same fact BEFORE launch, so you know in advance whether to expect the
# # fallback and whether the node itself is misconfigured (e.g., IOMMU
# # isolation blocking P2P). Line by line: (1) the pre-flight loops over every
# # ordered GPU pair, (2) it asks PyTorch whether src can peer-access dst,
# # (3) any False is recorded, (4) the script prints a clear verdict, (5) the
# # launch adds --enable-p2p-check so a missing pair is handled, not fatal,
# # (6) outputs remain correct because the fallback only changes speed.
# # </details>

# =============================================================================
# SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
# =============================================================================
#
# PITFALL 1 — tp_size does not divide the hidden dimension.
#   Symptom: load fails with a shape/concatenation error at startup.
#   Cause: the model hidden size is not divisible by tp_size (e.g., tp_size 3
#          on a model with hidden 4096).
#   Fix: use a power-of-two tp_size (1, 2, 4, 8) that the model was designed
#        for. Most HF models support tp_size in {1,2,4,8}.
#        python -m sglang.launch_server --model-path MODEL --tp-size 8   # not 3 or 6
#
# PITFALL 2 — tp_size larger than the number of visible GPUs.
#   Symptom: "CUDA error: invalid device ordinal" at launch.
#   Cause: --tp-size 8 on a node with only 4 GPUs visible to the process.
#   Fix: match tp_size to visible GPUs, or export CUDA_VISIBLE_DEVICES first:
#        export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
#        python -m sglang.launch_server --model-path MODEL --tp-size 8
#
# PITFALL 3 — "peer access is not supported" crash mid-launch.
#   Symptom: hard error during distributed init on some GPU pairs.
#   Cause: P2P disabled (IOMMU, no NVLink, partitioned GPU topology).
#   Fix: add --enable-p2p-check to fall back to a correct, slower path:
#        python -m sglang.launch_server --model-path MODEL --tp-size 8 --enable-p2p-check
#
# PITFALL 4 — TP across nodes is slow.
#   Symptom: high latency, low throughput, network becomes the bottleneck.
#   Cause: all-reduce runs over the node interconnect (slower than NVLink).
#   Fix: keep TP within a single node; for multi-node use Pipeline Parallelism
#        (--pp-size) so communication is point-to-point between stages, not an
#        all-reduce across every node.
#
# PITFALL 5 — Using tp_size to scale throughput past the point of fit.
#   Symptom: throughput goes DOWN as tp_size increases beyond a point.
#   Cause: each extra GPU adds an all-reduce per layer; once weights are not
#          the bottleneck, communication dominates.
#   Fix: size TP to fit the model (plus headroom), then scale throughput with
#        Data Parallelism (--dp-size, Card 43) instead of more TP.
#
# DEBUGGING CHECKLIST:
#   1. Does nvidia-smi show >= tp_size GPUs visible to the process?
#   2. Does the model hidden size divide cleanly by tp_size?
#   3. Did you add --enable-p2p-check if the node is not NVLink-fully-connected?
#   4. Are you staying within one node (TP) and using --pp-size for multi-node?
#   5. Have you benchmarked to confirm more TP actually raises throughput, or
#      would --dp-size be the better next step?

# =============================================================================
# SECTION 8 — CHEAT SHEET
# =============================================================================
#
# Launch with TP:
#   python -m sglang.launch_server --model-path MODEL --tp-size N
#
# Choose tp_size:
#   weights_GB / tp_size + kv_cache_GB + activations_GB <= gpu_mem_GB
#   tp_size in {1, 2, 4, 8} (must divide hidden size).
#
# Peer-access guard:
#   --enable-p2p-check            # correct fallback when P2P is missing
#
# Multi-node (do NOT extend TP across nodes):
#   add --pp-size K               # pipeline-parallel stages across nodes
#   total GPUs = tp_size * pp_size * dp_size
#
# Quick checks:
#   nvidia-smi                    # count visible GPUs
#   python -c "import torch; print(torch.cuda.device_count())"
#   python -m sglang.bench_serving --backend sglang --base-url http://127.0.0.1:30000 --model MODEL
#
# TP shards WEIGHTS per layer (all GPUs serve the SAME request).
# DP replicates the WHOLE model (each replica serves a DIFFERENT request).
# PP splits the model into STAGES along the layer axis (each stage = some layers).

# =============================================================================
# SECTION 9 — WHAT TO LEARN NEXT
# =============================================================================
#
# - Data Parallelism (Card 43): replicate the whole model so each replica
#   serves a different request; the right way to scale throughput once TP has
#   made the model fit.
# - Pipeline Parallelism (--pp-size): split the model along the layer axis into
#   stages, the standard way to go beyond a single node without slow cross-node
#   all-reduces.
# - Combined TP + DP + PP: total GPUs = tp_size * dp_size * pp_size; learn the
#   decision tree for which axis to grow first for a given model and traffic.
# - SGLang router: the front-end load balancer that distributes requests across
#   DP replicas (and across nodes) with awareness of queue depth.
# - KV cache + mem-fraction-static tuning (Card 8): once the model fits via TP,
#   the next lever is how much HBM to give the KV cache for concurrency.
