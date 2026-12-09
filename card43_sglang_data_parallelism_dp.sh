#!/bin/bash
# =============================================================================
# CARD 43 — SGLang Data Parallelism (DP)
# Category: Distributed Serving - Data Parallelism
# Skill Level: Intermediate
# Reference: https://docs.sglang.io/docs/advanced_features/distributed_serving
# =============================================================================
# Purpose: Use Data Parallelism (--dp-size) to replicate the WHOLE model
# across multiple GPUs or servers and split the INCOMING REQUESTS among the
# replicas. Each replica serves a different request independently, multiplying
# aggregate throughput without any cross-GPU communication per request.

# =============================================================================
# SECTION 1 — WHAT IS DATA PARALLELISM? (ELI5)
# =============================================================================
# Imagine a popular bakery with one cashier. The line of customers grows long,
# and the single cashier cannot keep up. You have two ways to fix it.
#
# Option one (Tensor Parallelism, Card 42): teach the cashier to work faster by
# giving them eight arms, all attached to the same cashier, all serving the
# same customer at once. The customer leaves sooner, but there is still only
# one cashier, so the LINE still moves at one-cashier speed.
#
# Option two (Data Parallelism): hire a SECOND identical cashier and open a
# second register. Now two customers are served at the same time, each by
# their own cashier, and the line moves roughly twice as fast. The cashiers do
# not talk to each other mid-order; they just each grab the next customer.
#
# DP is option two. The model is copied in full onto each replica; each replica
# lives on its own GPU (or its own TP group). Incoming requests are spread
# across replicas by a load balancer. Because replicas never communicate during
# a forward pass, DP scales throughput almost linearly: 4 replicas gives you
# close to 4x the requests-per-second of one replica.
#
# So in code, that means: pass --dp-size 2 to launch_server, and SGLang stands
# up 2 full replicas, then distributes requests across them.

# =============================================================================
# SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
# =============================================================================
#
# TP (Card 42) makes a big model FIT and speeds up each individual request, but
# every request still flows through ALL the TP GPUs, so the whole TP group can
# only work on one (or one batch of) request at a time. When traffic spikes, a
# single TP group becomes the bottleneck: requests queue, latency rises.
#
# BEFORE — a single 8B replica saturates under load; queue grows:

# python -m sglang.launch_server \
#   --model-path meta-llama/Meta-Llama-3-8B-Instruct \
#   --host 0.0.0.0 --port 30000
# # Then fire 200 concurrent requests:
# #   for i in $(seq 1 200); do
# #     curl -s http://127.0.0.1:30000/generate -d '{"text":"hello"}' &
# #   done
# # Result: average latency climbs from ~50ms to ~1500ms; the single replica's
# # batching saturates; many requests time out. One replica is the ceiling.

# AFTER — two replicas share the traffic; latency stays flat:

# python -m sglang.launch_server \
#   --model-path meta-llama/Meta-Llama-3-8B-Instruct \
#   --dp-size 2 \
#   --host 0.0.0.0 --port 30000
# # The same 200 concurrent requests are split: ~100 to replica 0, ~100 to
# # replica 1. Average latency stays near ~80ms; throughput roughly doubles.

# What improved: aggregate throughput scaled with the number of replicas
# because each replica serves its OWN requests with no cross-replica
# communication. The single-replica ceiling is gone.

# =============================================================================
# SECTION 3 — CORE MENTAL MODEL
# =============================================================================
#
# - DP replicates the WHOLE model; each replica serves DIFFERENT requests.
#   This is the opposite of TP (Card 42), where all GPUs serve the SAME
#   request. In DP, replicas never talk to each other during a forward pass.
# - DP is the throughput axis; TP is the fit-and-per-request-speed axis. Grow
#   TP until the model fits comfortably, then grow DP to handle more traffic.
# - --dp-size and --tp-size compose: total GPUs = dp_size * tp_size. Each DP
#   replica is itself a TP group of tp_size GPUs.
# - The KV cache is NOT shared across DP replicas. Each replica has its own
#   cache, so a request routed to replica 0 cannot reuse prefix cached on
#   replica 1. Use a sticky or prefix-aware router (the SGLang router) to keep
#   cache-friendly traffic on the same replica.
# - DP scales almost linearly for independent requests because there is no
#   communication cost per request, unlike TP's per-layer all-reduce.
#
# Internal flow (dp_size = 2, tp_size = 1):
#
#                    ┌──> replica 0 (full model on GPU0) ──> answer for req A
#   req A, req B ───>│
#   (load balancer)  └──> replica 1 (full model on GPU1) ──> answer for req B
#
# Common misconceptions:
# - "DP makes big models fit." No. Each replica still holds the FULL model, so
#   DP alone cannot serve a model bigger than one GPU (or one TP group). Use
#   TP for fit, DP for throughput.
# - "DP shares the KV cache, so all replicas benefit from a cached prefix."
#   No. Each replica has its own cache. Cross-replica prefix reuse needs a
#   cache-aware router or a shared cache layer, not bare --dp-size.
# - "More DP replicas always helps." Only when traffic is independent and the
#   router balances well. With skewed traffic or a bad router, one replica
#   can still be the bottleneck.

# =============================================================================
# SECTION 4 — APPLICATION SCENARIOS
# =============================================================================
# Each scenario is a launch command plus the traffic pattern it suits. Run
# verbatim after swapping in a model path you can access.

# ---- Scenario A: Scale throughput for independent chat completions ---------

# A general chatbot serves many unrelated users. Requests share no prefix, so
# the lack of a shared KV cache across replicas costs nothing. Pure throughput
# win from replicating the model.

# python -m sglang.launch_server \
#   --model-path meta-llama/Meta-Llama-3-8B-Instruct \
#   --dp-size 4 \
#   --host 0.0.0.0 --port 30000
# # Expected startup log:
# #   Launching 4 data-parallel replicas on GPU0..GPU3.
# #   The server is fired up and ready to get requests.
# # Benchmark with concurrent load:
# #   python -m sglang.bench_serving --backend sglang \
# #     --base-url http://127.0.0.1:30000 \
# #     --model meta-llama/Meta-Llama-3-8B-Instruct \
# #     --num-prompts 1000
# # Expected: ~4x the req/s of the --dp-size 1 baseline (within ~10%).

# ---- Scenario B: Combine DP with TP for a 70B model at high traffic --------

# A 70B model needs TP to fit, and high traffic needs DP for throughput.
# Compose them: dp_size replicas, each a tp_size TP group. Total GPUs =
# dp_size * tp_size. On an 8-GPU node, 2 replicas * 4-way TP uses all 8 GPUs.

# python -m sglang.launch_server \
#   --model-path meta-llama/Meta-Llama-3.1-70B-Instruct \
#   --dp-size 2 --tp-size 4 \
#   --host 0.0.0.0 --port 30000
# # Expected: replica 0 on GPU0-3 (4-way TP, ~35 GB weights/GPU),
# #           replica 1 on GPU4-7 (4-way TP, ~35 GB weights/GPU).
# # Two requests can be in flight at once, each using a full 4-GPU TP group.
# # Throughput ~2x the dp_size 1 / tp_size 8 baseline for independent requests.

# ---- Scenario C: Spread replicas across nodes for fault isolation ----------

# For multi-node deployments you run one server process per node (or use the
# SGLang router over several single-node servers). Each node is one DP replica
# (or one DP replica group); traffic is balanced by the router, so a single
# node going down only drops its share, not all traffic.

# # Node A (GPU 0-3 of the cluster):
# python -m sglang.launch_server \
#   --model-path meta-llama/Meta-Llama-3-8B-Instruct \
#   --dp-size 1 --tp-size 4 \
#   --host 0.0.0.0 --port 30000
# # Node B (GPU 4-7 of the cluster):
# python -m sglang.launch_server \
#   --model-path meta-llama/Meta-Llama-3-8B-Instruct \
#   --dp-size 1 --tp-size 4 \
#   --host 0.0.0.0 --port 30001
# # Then a router in front balances across http://nodeA:30000 and http://nodeB:30001.
# # Expected: aggregate ~2x throughput of one node; if node B dies, node A still
# # serves half the traffic instead of the whole service going down.

# =============================================================================
# SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
# =============================================================================
# Four incremental steps. Each is a full launch command. After each: what
# changed, expected behaviour, and a predict-before-you-run question.

# ---- Step 1: minimal single-replica baseline (no DP) ---------------------

# python -m sglang.launch_server \
#   --model-path meta-llama/Meta-Llama-3-8B-Instruct \
#   --host 0.0.0.0 --port 30000
# # Expected: one replica on GPU0. Baseline throughput measured with bench_serving.
# # What changed: nothing yet; this is the single-replica starting point.
# # Predict before you run: with one replica, what is the max concurrent req/s?
# # Answer: bounded by one GPU's batching capacity. Beyond that, latency rises.

# ---- Step 2: edge A — replicate to 2 GPUs (--dp-size 2) ------------------

# python -m sglang.launch_server \
#   --model-path meta-llama/Meta-Llama-3-8B-Instruct \
#   --dp-size 2 \
#   --host 0.0.0.0 --port 30000
# # Expected: replica 0 on GPU0, replica 1 on GPU1. Requests auto-balanced.
# # What changed: 2 full replicas; traffic split across them.
# # Predict before you run: will a single long request run twice as fast?
# # Answer: no. A single request still goes to ONE replica and runs at
# # single-replica speed. DP helps AGGREGATE throughput, not single-request
# # latency (that is what TP and speculative decoding help with).

# ---- Step 3: edge B — combine DP with TP (dp=2, tp=2; 4 GPUs total) ------

# python -m sglang.launch_server \
#   --model-path meta-llama/Meta-Llama-3-8B-Instruct \
#   --dp-size 2 --tp-size 2 \
#   --host 0.0.0.0 --port 30000
# # Expected: replica 0 = GPU0+GPU1 (2-way TP), replica 1 = GPU2+GPU3 (2-way TP).
# # Two independent requests can be in flight, each using a 2-GPU TP group.
# # What changed: each replica is now a TP group, so a single request inside a
# # replica benefits from TP speedup AND the cluster handles 2 requests at once.
# # Predict before you run: is total GPU count dp*tp or dp+tp? Answer: dp*tp.
# # Here 2*2 = 4 GPUs, exactly what nvidia-smi will show busy.

# ---- Step 4: harden — put a router in front for cache-aware balancing -----

# Bare --dp-size round-robins requests, which can scatter a prefix across
# replicas and waste KV cache. A prefix-aware router sends requests that share
# a system prompt or long prefix to the SAME replica so the cache is reused.

# # Launch 2 replicas first (as in Step 2 or 3), then run the SGLang router:
# python -m sglang.router \
#   --worker http://127.0.0.1:30000 \
#   --worker http://127.0.0.1:30001 \
#   --port 8000 \
#   --policy cache_aware
# # Point clients at the router (port 8000), not at a replica directly:
# #   curl http://127.0.0.1:8000/generate -d '{"text":"hello"}'
# # Expected: requests with shared prefixes land on the same replica; cache hit
# # rate rises; effective throughput is HIGHER than naive round-robin DP.
# # What changed: we hardened against the DP weakness (no shared KV cache) by
# # adding a cache-aware router on top.
# # Predict before you run: will the router help if all requests are unrelated?
# # Answer: no measurable gain (no shared prefixes to cache). The router helps
# # when traffic has prefix structure (shared system prompts, few-shot examples).

# =============================================================================
# SECTION 6 — EXERCISES (EXACTLY 3) + SOLUTIONS
# =============================================================================
# Difficulty rises Easy -> Medium -> Challenging. Each gives acceptance
# criteria, a starter command with TODO, hints, and a full solution with a
# line-by-line explanation, expected output, and "why this works."

# ----------------------------------------------------------------------------
# EXERCISE 1 (Easy) — Double throughput for an 8B model on 2 GPUs
# ----------------------------------------------------------------------------
# Acceptance criteria:
#   - You have 2 GPUs and an 8B model that fits on one GPU.
#   - Launch with DP so the cluster handles roughly 2x the single-replica
#     throughput for independent requests.
#
# Starter:
#   python -m sglang.launch_server \
#     --model-path meta-llama/Meta-Llama-3-8B-Instruct \
#     --dp-size TODO \
#     --host 0.0.0.0 --port 30000
#
# # <details><summary>Hint</summary>
# # Each DP replica needs one GPU (for an 8B model that fits on one). You have
# # 2 GPUs, so dp_size = 2.
# # </details>
#
# # <details><summary>Hint</summary>
# # Do not add --tp-size; an 8B model fits on one GPU, so tp_size stays at the
# # default 1 and DP does the scaling.
# # </details>
#
# # <details><summary>Show solution</summary>
# python -m sglang.launch_server \
#   --model-path meta-llama/Meta-Llama-3-8B-Instruct \
#   --dp-size 2 \
#   --host 0.0.0.0 --port 30000
# # Expected startup log:
# #   Launching 2 data-parallel replicas on GPU0..GPU1.
# #   The server is fired up and ready to get requests.
# # Benchmark:
# #   python -m sglang.bench_serving --backend sglang \
# #     --base-url http://127.0.0.1:30000 \
# #     --model meta-llama/Meta-Llama-3-8B-Instruct --num-prompts 500
# # Expected: ~2x the req/s of the --dp-size 1 baseline (within ~10%).
# #
# # Why this works: dp_size 2 places one full 8B model on GPU0 and a second
# # identical copy on GPU1. Incoming requests are split across the two
# # replicas, each of which serves its own requests independently with no
# # cross-GPU communication. For independent requests the only overhead is the
# # request distribution, so throughput scales nearly linearly. Line by line:
# # (1) the 8B model fits on one GPU so tp_size defaults to 1, (2) dp_size 2
# # creates two replicas on the two available GPUs, (3) SGLang's built-in
# # balancer splits requests across replicas, (4) bench_serving confirms the
# # ~2x scaling by hammering the single endpoint.
# # </details>

# ----------------------------------------------------------------------------
# EXERCISE 2 (Medium) — Compose DP and TP for a 70B model on 8 GPUs
# ----------------------------------------------------------------------------
# Acceptance criteria:
#   - You have one 8-GPU node (8x 80 GB) and a 70B FP16 model.
#   - The 70B needs 4-way TP to fit with KV-cache headroom.
#   - Use the remaining GPUs for DP so two requests can be served at once.
#   - Launch with the correct dp_size and tp_size (total GPUs must be 8).
#
# Starter:
#   python -m sglang.launch_server \
#     --model-path meta-llama/Meta-Llama-3.1-70B-Instruct \
#     --dp-size TODO --tp-size TODO \
#     --host 0.0.0.0 --port 30000
#
# # <details><summary>Hint</summary>
# # Total GPUs = dp_size * tp_size = 8. The 70B needs tp_size 4 to fit
# # comfortably (140 GB / 4 = 35 GB weights per GPU, leaving room for KV cache).
# # </details>
#
# # <details><summary>Hint</summary>
# # Solve dp_size * 4 = 8 -> dp_size = 2. Two replicas, each a 4-way TP group.
# # </details>
#
# # <details><summary>Show solution</summary>
# python -m sglang.launch_server \
#   --model-path meta-llama/Meta-Llama-3.1-70B-Instruct \
#   --dp-size 2 --tp-size 4 \
#   --host 0.0.0.0 --port 30000
# # Expected startup log:
# #   replica 0: GPU0..GPU3 (tp_size=4, ~35 GB weights/GPU)
# #   replica 1: GPU4..GPU7 (tp_size=4, ~35 GB weights/GPU)
# #   The server is fired up and ready to get requests.
# #
# # Why this works: the 70B model needs ~140 GB, so a 4-way TP group (35 GB
# # per GPU) fits it with headroom for KV cache. With 8 GPUs total and
# # tp_size 4, dp_size = 8 / 4 = 2 gives two independent replicas. Each replica
# # is a full 4-GPU TP group capable of serving one (or one batch of) request,
# # so two requests can be in flight simultaneously, roughly doubling
# # throughput versus a single 8-way TP group (dp_size 1, tp_size 8) that can
# # only work on one batch at a time. Line by line: (1) choose tp_size 4 so the
# # 70B fits, (2) divide total GPUs by tp_size to get dp_size = 2, (3) SGLang
# # lays out two TP groups across the 8 GPUs, (4) the built-in balancer splits
# # requests across the two replicas, (5) two requests run concurrently.
# # </details>

# ----------------------------------------------------------------------------
# EXERCISE 3 (Challenging) — Cache-aware routing across DP replicas
# ----------------------------------------------------------------------------
# Acceptance criteria:
#   - You run 2 DP replicas of an 8B model on ports 30000 and 30001.
#   - A shared 1500-token system prompt precedes every user message, so naive
#     round-robin DP wastes the prefix on a different replica each time.
#   - Stand up the SGLang router with a cache-aware policy in front of the two
#     replicas and confirm the cache hit rate rises versus bare round-robin.
#   - Write a one-line curl that sends two requests with the SAME system prompt
#     and explain why the router sends the second to the same replica as the
#     first.
#
# Starter:
#   # Replicas already running on :30000 and :30001.
#   python -m sglang.router \
#     --worker http://127.0.0.1:30000 \
#     --worker http://127.0.0.1:30001 \
#     --port TODO \
#     --policy TODO
#
# # <details><summary>Hint</summary>
# # The SGLang router exposes a --policy flag; "cache_aware" hashes the request
# # prefix and routes to the replica that already cached it.
# # </details>
#
# # <details><summary>Hint</summary>
# # Two requests that share an identical leading prefix (the system prompt)
# # produce the same prefix hash, so the router maps both to the same replica.
# # </details>
#
# # <details><summary>Show solution</summary>
# # 1) Stand up the router in front of the two replicas:
# python -m sglang.router \
#   --worker http://127.0.0.1:30000 \
#   --worker http://127.0.0.1:30001 \
#   --port 8000 \
#   --policy cache_aware
# # 2) Send two requests with the SAME system prompt through the router:
# SYS='You are a meticulous legal assistant. Always cite the section number. '
# curl -s http://127.0.0.1:8000/v1/chat/completions \
#   -H 'Content-Type: application/json' \
#   -d '{"model":"meta-llama/Meta-Llama-3-8B-Instruct","messages":[{"role":"system","content":"'"$SYS"'"},{"role":"user","content":"Summarize clause 4."}]}'
# curl -s http://127.0.0.1:8000/v1/chat/completions \
#   -H 'Content-Type: application/json' \
#   -d '{"model":"meta-llama/Meta-Llama-3-8B-Instruct","messages":[{"role":"system","content":"'"$SYS"'"},{"role":"user","content":"Summarize clause 7."}]}'
# # Expected: both requests land on the SAME replica (e.g., replica 0). The
# # router log shows a cache hit for the second request. Effective prefill cost
# # for the second request drops sharply because the 1500-token system prompt
# # is reused from cache instead of recomputed.
# #
# # Why this works: the cache_aware policy hashes the request prefix (here the
# # system prompt) and uses the hash to pick a replica consistently. Both
# # requests share an identical system prompt, so their prefix hashes match,
# # and the router sends both to the same replica. The first request populates
# # that replica's KV cache with the system-prompt prefix; the second request
# # hits the cache and skips re-prefilling 1500 tokens. Bare round-robin would
# # have sent the second request to the OTHER replica, whose cache is empty,
# # forcing a full re-prefill. Line by line: (1) the router binds on :8000 in
# # front of the two replicas, (2) --policy cache_aware enables prefix-hash
# # routing, (3) the two curl calls share an identical system prompt, (4) the
# # router hashes that prefix and assigns both to the same replica, (5) the
# # second request reuses the cached prefix, cutting prefill compute.
# # </details>

# =============================================================================
# SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
# =============================================================================
#
# PITFALL 1 — Using DP to make a big model fit.
#   Symptom: OOM at load even with large --dp-size.
#   Cause: each DP replica holds the FULL model; DP does not shard weights.
#   Fix: add TP until the model fits, THEN add DP for throughput.
#        # WRONG: --dp-size 8 on a 70B model with 80 GB GPUs still OOMs per replica.
#        # RIGHT:
#        python -m sglang.launch_server --model-path 70B_MODEL --dp-size 2 --tp-size 4
#
# PITFALL 2 — dp_size * tp_size exceeds visible GPUs.
#   Symptom: "invalid device ordinal" at launch.
#   Cause: total GPUs requested (dp*tp) is more than the node has.
#   Fix: keep dp_size * tp_size <= visible GPU count, or export
#        CUDA_VISIBLE_DEVICES to expose exactly the GPUs you want.
#
# PITFALL 3 — Prefix cache wasted by naive round-robin.
#   Symptom: cache hit rate stays ~0% even though many requests share a system
#            prompt; latency does not improve with traffic.
#   Cause: bare --dp-size round-robins, so each request hits a fresh replica
#          whose cache is empty.
#   Fix: put the cache-aware SGLang router in front (Exercise 3) so requests
#        that share a prefix land on the same replica.
#
# PITFALL 4 — Expecting DP to speed up a single long request.
#   Symptom: one big generation is no faster with dp_size 4 than dp_size 1.
#   Cause: a single request goes to ONE replica; DP scales AGGREGATE
#          throughput across many requests, not per-request latency.
#   Fix: for per-request speed use TP (Card 42) or speculative decoding, not DP.
#
# PITFALL 5 — Imbalanced traffic starves one replica.
#   Symptom: one replica's GPU is pinned at 100% while another is idle.
#   Cause: a router sending skewed traffic (e.g., sticky sessions for one user)
#          or a benchmark client that opens too few connections to saturate
#          both replicas.
#   Fix: use a real load balancer / the SGLang router with enough concurrent
#        connections to keep both replicas fed; verify with per-replica metrics.
#
# DEBUGGING CHECKLIST:
#   1. Is dp_size * tp_size <= the number of visible GPUs?
#   2. Does each replica fit the model (weights + KV cache) on its TP group?
#   3. Are you routing through a cache-aware router if requests share prefixes?
#   4. Is the benchmark client opening enough concurrent connections to feed
#      every replica (otherwise DP cannot show its scaling)?
#   5. Are per-replica GPU utilizations balanced, or is one starved?

# =============================================================================
# SECTION 8 — CHEAT SHEET
# =============================================================================
#
# Launch with DP:
#   python -m sglang.launch_server --model-path MODEL --dp-size N
#
# Compose DP + TP (total GPUs = dp * tp):
#   python -m sglang.launch_server --model-path MODEL --dp-size 2 --tp-size 4
#
# Cache-aware router in front of N single-replica servers:
#   python -m sglang.router \
#     --worker http://host0:30000 --worker http://host1:30001 \
#     --port 8000 --policy cache_aware
#
# Decision rule:
#   model does not fit on one GPU? -> raise tp_size until it fits
#   traffic is the bottleneck?     -> raise dp_size to add replicas
#   requests share long prefixes?  -> add the cache-aware router
#
# TP shards WEIGHTS per layer (all GPUs serve the SAME request).
# DP replicates the WHOLE model (each replica serves a DIFFERENT request).
# KV cache is per-replica in DP; cross-replica reuse needs the router.
#
# Benchmark:
#   python -m sglang.bench_serving --backend sglang \
#     --base-url http://127.0.0.1:PORT --model MODEL --num-prompts 500

# =============================================================================
# SECTION 9 — WHAT TO LEARN NEXT
# =============================================================================
#
# - Tensor Parallelism (Card 42): the other axis of distributed serving; shard
#   weights so a big model fits and a single request runs faster.
# - SGLang router policies: cache_aware, round_robin, random, and
#   least-connections; pick the one that matches your traffic shape.
# - Pipeline Parallelism (--pp-size): the multi-node axis; split the model into
#   stages across nodes when one node is not enough.
# - Prefix caching / RadixAttention: the mechanism that makes cache-aware DP
#   routing pay off; understand what is cacheable and what is not.
# - Speculative decoding: the per-request speedup lever (unlike DP, which is
#   aggregate throughput), useful when one request must be as fast as possible.
