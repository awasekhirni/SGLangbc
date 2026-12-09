#!/bin/bash
# =============================================================================
# CARD 45 — SGLang AWQ Quantization
# Category: Quantization - AWQ
# Skill Level: Intermediate
# Reference: https://docs.sglang.io/docs/advanced_features/quantization
# =============================================================================
# Purpose: Serve AWQ-quantized models (4-bit, weight-only quantization) that
# are pre-quantized and distributed on Hugging Face. SGLang loads them
# directly; you must NOT pass --quantization because the checkpoint already
# stores 4-bit weights and their scales.

# =============================================================================
# SECTION 1 — WHAT IS AWQ QUANTIZATION? (ELI5)
# =============================================================================
# Think of packing a suitcase. Normally you fold each piece of clothing flat
# and lay it in: shirts take a lot of room, jeans take a lot of room, and
# before long the suitcase is full. AWQ is a clever packing trick: you roll
# every piece of clothing into a tight little bundle so four times as much
# fits in the same suitcase, and when you unpack, the clothes still look fine.
#
# The trick that makes AWQ better than naive rolling is that it does NOT treat
# every garment the same. Some garments matter a lot (a fancy jacket you must
# wear to the meeting) and some barely matter (a spare t-shirt). AWQ figures
# out which weights are the "fancy jacket" — the small fraction of weights
# that, if compressed carelessly, would ruin the outputs — and keeps those
# protected, while squishing the rest harder. This is why AWQ keeps most of a
# model's accuracy even at 4 bits: it spends its precision budget where it
# matters.
#
# AWQ is WEIGHT-ONLY and 4-bit. The weights (the model's stored knowledge)
# shrink from 16 bits to 4 bits, a 4x memory cut. Activations stay in FP16,
# so every multiply dequantizes the 4-bit weight back up to FP16 on the fly.
# That makes AWQ ideal for memory-bound, consumer-GPU serving (e.g. an RTX
# 4090 with 24 GB), where you want a 7B-13B model to fit with room to spare.
#
# So in code, that means: download an AWQ checkpoint from Hugging Face and
# launch SGLang with that path and NO --quantization flag — the 4-bit weights
# load automatically.

# =============================================================================
# SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
# =============================================================================
#
# A 13B model in FP16 needs ~26 GB of weights — more than a single 24 GB RTX
# 4090 holds, so on consumer hardware the model cannot be served at all
# without sharding across GPUs. Even on datacenter GPUs, 4-bit weights free
# HBM for KV cache and bigger batches.
#
# BEFORE — a 13B FP16 model OOMs on a single 24 GB consumer GPU:

# python -m sglang.launch_server \
#   --model-path meta-llama/Meta-Llama-2-13b-chat
# # Result at startup:
# #   ValueError: The model requires ~26 GB, but CUDA device 0 has 24 GB.
# # The server never starts; a single consumer GPU cannot serve this model.

# AFTER — the AWQ 4-bit checkpoint of the same model fits with headroom:

# python -m sglang.launch_server \
#   --model-path TheBloke/Llama-2-13B-chat-AWQ
# # Result: weights load as 4-bit (~7 GB), leaving ~17 GB on the 24 GB GPU
# # for KV cache and activations. The server is ready to serve on ONE GPU.
# # No --quantization flag: the checkpoint already stores 4-bit weights.

# What improved: the 13B model went from "does not fit" to "fits with room to
# spare" on a single consumer GPU, with quality close to FP16 because AWQ
# protected the important weights during compression.

# =============================================================================
# SECTION 3 — CORE MENTAL MODEL
# =============================================================================
#
# - AWQ is 4-bit, WEIGHT-ONLY. Weights shrink 16->4 bits (4x), activations
#   stay FP16. Every GEMM dequantizes the 4-bit weight to FP16, multiplies by
#   the FP16 activation, and accumulates in FP16/FP32.
# - AWQ protects "salient" weights. It analyzes a calibration set to find the
#   ~1% of weights that most affect outputs and scales them so they survive
#   the 4-bit rounding; the other ~99% are quantized aggressively. This is
#   why AWQ beats uniform 4-bit rounding on quality.
# - AWQ is a CHECKPOINT format, not a launch-time flag. You download an
#   AWQ-quantized model (e.g. TheBloke/Model-AWQ) and SGLang detects the AWQ
#   weights from the config. You must NOT pass --quantization; doing so tells
#   SGLang to quantize the (already 4-bit) weights, which fails or double-
#   applies quantization.
# - AWQ targets MEMORY-bound, consumer-GPU serving. On datacenter GPUs with
#   FP8 tensor cores (H100/B200), FP8 (Card 44) is usually faster; AWQ wins on
#   Ampere/Ada consumer GPUs where FP8 cores are absent and memory is tight.
# - Group size matters. AWQ checkpoints quantize weights in groups (commonly
#   128) and store one scale per group. Smaller groups = better quality,
#   slightly more memory for scales. The checkpoint author picks the group
#   size; you just load it.
#
# Internal flow (one GEMM with AWQ weights):
#
#   4-bit packed weights W4 + per-group scales s   (stored, ~4x smaller)
#         │
#         v
#   [dequantize on the fly: W_fp16 = W4 * s, per group of 128]
#         │
#   FP16 activation X ──> [FP16 GEMM] ──> FP32 accumulate ──> FP16 out
#
# Common misconceptions:
# - "I should pass --quantization awq to enable it." NO. AWQ checkpoints are
#   already quantized; --quantization is for ONLINE quantization (like FP8).
#   Loading an AWQ model needs NO --quantization flag at all.
# - "AWQ makes inference faster on H100." Usually no. AWQ dequantizes to FP16
#   and runs FP16 GEMMs, so on H100 (which has FP8 cores) FP8 (Card 44) is
#   faster. AWQ's win is MEMORY, especially on GPUs without FP8 cores.
# - "AWQ and FP8 are interchangeable." No. AWQ is 4-bit integer weight-only,
#   ~4x memory cut, offline checkpoint, consumer GPUs. FP8 is 8-bit float,
#   ~2x cut, online OR offline, Hopper/Blackwell. Different niches.

# =============================================================================
# SECTION 4 — APPLICATION SCENARIOS
# =============================================================================
# Each scenario is a launch command. Run verbatim after confirming the named
# AWQ checkpoint exists on Hugging Face (or swap in another *-AWQ model).

# ---- Scenario A: Run a 7B model on a single RTX 4090 (24 GB) ---------------

# A 7B FP16 model is ~14 GB; on a 24 GB RTX 4090 that leaves little for KV
# cache. The AWQ 4-bit version is ~4 GB, leaving ~20 GB for KV cache so the
# model serves long contexts with high concurrency on one consumer GPU.

# python -m sglang.launch_server \
#   --model-path TheBloke/Llama-2-7B-Chat-AWQ \
#   --host 0.0.0.0 --port 30000
# # Expected startup log:
# #   Loading AWQ weights ... done. (4-bit, group_size=128)
# #   GPU0: ~4 GB weights on the 24 GB RTX 4090.
# # No --quantization flag. KV cache has ~20 GB to work with.

# ---- Scenario B: Run a 13B model that otherwise would not fit on one GPU ---

# A 13B FP16 model (~26 GB) cannot fit on a single 24 GB GPU at all. The AWQ
# version (~7 GB) fits comfortably, turning an impossible deployment into a
# single-GPU one.

# python -m sglang.launch_server \
#   --model-path TheBloke/Llama-2-13B-chat-AWQ \
#   --mem-fraction-static 0.85 \
#   --host 0.0.0.0 --port 30000
# # Expected: ~7 GB weights, leaving ~17 GB for KV cache on a 24 GB GPU.
# # mem-fraction-static 0.85 reserves most of the GPU for weights+KV safely.

# ---- Scenario C: Use a community AWQ model from Hugging Face Hub -----------

# The HF Hub hosts thousands of AWQ checkpoints (TheBloke, casperhansen, etc.).
# Pick one whose base model fits your task, point SGLang at the repo id, and
# launch — SGLang auto-detects the AWQ format from the model config.

# python -m sglang.launch_server \
#   --model-path casperhansen/mistral-7b-instruct-v0.1-awq \
#   --host 0.0.0.0 --port 30000
# # Expected: SGLang reads config.json, sees quantization_config is "awq",
# # loads the 4-bit weights and scales, and serves. ~4 GB on a 24 GB GPU.
# # Verify the format before launching:
# #   curl -s https://huggingface.co/casperhansen/mistral-7b-instruct-v0.1-awq/raw/main/config.json \
# #     | grep -i awq
# #   "quantization_config": { "quant_method": "awq", ... }

# =============================================================================
# SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
# =============================================================================
# Four incremental steps. Each is a full launch command. After each: what
# changed, expected behaviour, and a predict-before-you-run question.

# ---- Step 1: minimal AWQ launch (no flags beyond the model path) ---------

# python -m sglang.launch_server \
#   --model-path TheBloke/Llama-2-7B-Chat-AWQ \
#   --host 0.0.0.0 --port 30000
# # Expected: ~4 GB weights on GPU0; server ready.
# # What changed: nothing extra — this is the baseline AWQ launch.
# # Predict before you run: will adding --quantization awq help? Answer: NO,
# # it will break or double-quantize. The checkpoint is already AWQ.

# ---- Step 2: edge A — set the memory fraction for a small GPU -----------

# python -m sglang.launch_server \
#   --model-path TheBloke/Llama-2-7B-Chat-AWQ \
#   --mem-fraction-static 0.90 \
#   --host 0.0.0.0 --port 30000
# # Expected: weights ~4 GB, KV cache pool sized to fill up to 90% of the GPU.
# # What changed: we told SGLang to use 90% of the GPU for weights+KV cache,
# # maximizing the KV pool (and thus concurrency) on a memory-tight GPU.
# # Predict before you run: is 0.90 always safe? Answer: no. On a 24 GB GPU
# # with a 7B AWQ model it usually fits, but on a smaller GPU (e.g. 16 GB) the
# # same fraction can OOM under activation spikes; start lower and raise.

# ---- Step 3: edge B — confirm AWQ was detected (no --quantization) ------

# python -m sglang.launch_server \
#   --model-path TheBloke/Llama-2-7B-Chat-AWQ \
#   --host 0.0.0.0 --port 30000 \
#   --log-level info
# # Expected startup log lines like:
# #   Detected quantization: awq
# #   Loading weights ... GPU0: ~4 GB
# # What changed: we raised log level to confirm AWQ was auto-detected.
# # Predict before you run: what if the log says "Detected quantization: none"?
# # Answer: the checkpoint is NOT actually AWQ (wrong repo, or a non-quantized
# # variant). You would then see ~14 GB (FP16), not ~4 GB.

# ---- Step 4: harden — validate AWQ quality against an FP16 baseline ------

# Before shipping AWQ, confirm its outputs stay close to the FP16 base model.
# Run both, send identical prompts, and compare. If AWQ drifts too far, pick a
# different AWQ checkpoint (group size, calibration set) or fall back to FP16.

# # FP16 baseline on :30000, AWQ on :30001 (two GPUs, or two processes).
# python -m sglang.launch_server --model-path meta-llama/Llama-2-7b-chat-hf \
#   --host 0.0.0.0 --port 30000 &
# python -m sglang.launch_server --model-path TheBloke/Llama-2-7B-Chat-AWQ \
#   --host 0.0.0.0 --port 30001 &
# # Then compare (example, two prompts):
# for P in "Explain recursion in one sentence." "List three prime numbers over 50."; do
#   A=$(curl -s http://127.0.0.1:30000/generate -d "{\"text\":\"$P\"}" | python -c "import sys,json;print(json.load(sys.stdin)['text'])")
#   B=$(curl -s http://127.0.0.1:30001/generate -d "{\"text\":\"$P\"}" | python -c "import sys,json;print(json.load(sys.stdin)['text'])")
#   echo "FP16: $A"
#   echo "AWQ : $B"
#   echo "----"
# done
# # What changed: we hardened by requiring a quality diff before trusting AWQ.
# # Predict before you run: will AWQ tokens be identical to FP16? Answer: no.
# # AWQ introduces small weight error, so expect semantically-equivalent but
# # not byte-identical answers. Flag only large semantic drift, not tiny diffs.

# =============================================================================
# SECTION 6 — EXERCISES (EXACTLY 3) + SOLUTIONS
# =============================================================================
# Difficulty rises Easy -> Medium -> Challenging. Each gives acceptance
# criteria, a starter command with TODO, hints, and a full solution with a
# line-by-line explanation, expected output, and "why this works."

# ----------------------------------------------------------------------------
# EXERCISE 1 (Easy) — Load an AWQ model with the correct (empty) flag set
# ----------------------------------------------------------------------------
# Acceptance criteria:
#   - Launch TheBloke/Llama-2-7B-Chat-AWQ on a single GPU.
#   - Confirm the startup log reports ~4 GB of weights (4-bit AWQ detected).
#   - Critically, do NOT pass any --quantization flag.
#
# Starter:
#   python -m sglang.launch_server \
#     --model-path TheBloke/Llama-2-7B-Chat-AWQ \
#     --quantization TODO \
#     --host 0.0.0.0 --port 30000
#
# # <details><summary>Hint</summary>
# # AWQ checkpoints are already quantized. The correct value for --quantization
# # here is "do not pass it at all." Remove the flag entirely.
# # </details>
#
# # <details><summary>Hint</summary>
# # If you see ~14 GB instead of ~4 GB, the checkpoint was not detected as AWQ,
# # which usually means you accidentally loaded a non-AWQ repo.
# # </details>
#
# # <details><summary>Show solution</summary>
# python -m sglang.launch_server \
#   --model-path TheBloke/Llama-2-7B-Chat-AWQ \
#   --host 0.0.0.0 --port 30000
# # Expected startup log:
# #   Detected quantization: awq
# #   Loading weights ... GPU0: ~4 GB
# #   The server is fired up and ready to get requests.
# #
# # Why this works: the AWQ checkpoint stores 4-bit weights and per-group
# # scales plus a config.json whose "quantization_config.quant_method" is
# # "awq". SGLang reads that config at load, detects AWQ automatically, and
# # loads the 4-bit weights with their scales. Passing --quantization would be
# # wrong: --quantization is for ONLINE quantization of a full-precision model
# # (as with FP8 in Card 44), and applying it to an already-4-bit checkpoint
# # would double-quantize or error. Line by line: (1) point SGLang at the AWQ
# # repo id, (2) omit --quantization entirely, (3) SGLang reads config.json,
# # (4) detects quant_method "awq", (5) loads 4-bit weights + scales (~4 GB),
# # (6) serves with on-the-fly dequantization during each GEMM.
# # </details>

# ----------------------------------------------------------------------------
# EXERCISE 2 (Medium) — Fit a 13B model on a 24 GB GPU and size the KV cache
# ----------------------------------------------------------------------------
# Acceptance criteria:
#   - Serve TheBloke/Llama-2-13B-chat-AWQ on a single 24 GB GPU.
#   - Reserve 85% of the GPU for weights + KV cache combined.
#   - State roughly how many GB remain for activations and framework overhead.
#
# Starter:
#   python -m sglang.launch_server \
#     --model-path TheBloke/Llama-2-13B-chat-AWQ \
#     --mem-fraction-static TODO \
#     --host 0.0.0.0 --port 30000
#
# # <details><summary>Hint</summary>
# # A 13B AWQ model is ~7 GB of weights. On a 24 GB GPU, 0.85 * 24 = ~20.4 GB
# # is reserved for weights + KV cache, leaving ~3.6 GB for the rest.
# # </details>
#
# # <details><summary>Hint</summary>
# # If you OOM under load, lower the fraction first (more headroom for
# # activations), then raise it again once stable.
# # </details>
#
# # <details><summary>Show solution</summary>
# python -m sglang.launch_server \
#   --model-path TheBloke/Llama-2-13B-chat-AWQ \
#   --mem-fraction-static 0.85 \
#   --host 0.0.0.0 --port 30000
# # Expected startup log:
# #   Detected quantization: awq
# #   GPU0: ~7 GB weights (13B * 0.5 bytes/param = ~6.5 GB + scales)
# #   KV cache pool allocated within 0.85 * 24 GB = ~20.4 GB total budget.
# # Remaining for activations + framework: ~24 - 20.4 = ~3.6 GB.
# #
# # Why this works: the 13B model's weights shrink from ~26 GB (FP16) to ~7 GB
# # (4-bit AWQ), so they fit on a single 24 GB GPU with ~17 GB to spare for KV
# # cache. Setting mem-fraction-static 0.85 tells SGLang to reserve 85% of the
# # GPU (~20.4 GB) for the combined weights + KV cache pool, which after the
# # ~7 GB of weights leaves ~13.4 GB for KV cache — enough for many concurrent
# # long-context sessions. The remaining ~3.6 GB (15% of the GPU) is the
# # safety buffer for activations, CUDA context, and framework overhead; this
# # headroom is what prevents OOM under activation spikes. Line by line: (1)
# # the AWQ checkpoint cuts 13B weights to ~7 GB so they fit on 24 GB, (2)
# # mem-fraction-static 0.85 caps weights+KV at ~20.4 GB, (3) SGLang loads the
# # ~7 GB of weights, (4) the remaining ~13.4 GB inside the budget becomes the
# # KV cache pool, (5) ~3.6 GB outside the budget buffers activations, (6) the
# # server starts without OOM and can serve long contexts.
# # </details>

# ----------------------------------------------------------------------------
# EXERCISE 3 (Challenging) — Diagnose a mislabeled repo and recover
# ----------------------------------------------------------------------------
# Acceptance criteria:
#   - You launch what you THINK is an AWQ model, but the startup log shows
#     "GPU0: ~14 GB" and "Detected quantization: none" — the repo is actually
#     the FP16 base model, not the AWQ variant.
#   - Write a pre-launch check (bash + curl + python) that fetches the model's
#     config.json from Hugging Face and FAILS FAST with a clear message if
#     quant_method is not "awq".
#   - Then launch the correct AWQ repo and confirm ~4 GB.
#   - No word-internal apostrophes inside single-quoted curl -d payloads.
#
# Starter:
#   REPO=TheBloke/Llama-2-7B-Chat-AWQ     # may be mislabeled in the wild
#   # TODO: fetch config.json, check quant_method, fail fast if not awq.
#   python -m sglang.launch_server --model-path "$REPO" --host 0.0.0.0 --port 30000
#
# # <details><summary>Hint</summary>
# # The config lives at https://huggingface.co/<REPO>/raw/main/config.json and
# # contains a "quantization_config" block with "quant_method". Use python to
# # fetch and parse it; exit non-zero if the method is not awq.
# # </details>
#
# # <details><summary>Hint</summary>
# # In bash, call the check and gate the launch on its exit code:
# #   if python check_awq.py "$REPO"; then launch; else echo bad repo; fi
# # </details>
#
# # <details><summary>Show solution</summary>
# # 1) The pre-launch check:
# cat > /tmp/check_awq.py <<'PY'
# import sys, json, urllib.request
# repo = sys.argv[1]
# url = f"https://huggingface.co/{repo}/raw/main/config.json"
# try:
#     with urllib.request.urlopen(url, timeout=10) as r:
#         cfg = json.load(r)
# except Exception as e:
#     print(f"FAIL: could not fetch config for {repo}: {e}")
#     sys.exit(1)
# qc = cfg.get("quantization_config") or {}
# method = qc.get("quant_method")
# bits = qc.get("bits")
# if method != "awq":
#     print(f"FAIL: {repo} quant_method={method!r}, expected 'awq'.")
#     print("      This repo is likely the FP16 base model, not the AWQ variant.")
#     print("      Find a real AWQ repo, e.g. TheBloke/Llama-2-7B-Chat-AWQ.")
#     sys.exit(1)
# print(f"OK: {repo} is AWQ ({bits}-bit). Safe to launch without --quantization.")
# PY
# # 2) Gate the launch on the check:
# REPO=TheBloke/Llama-2-7B-Chat-AWQ
# if python /tmp/check_awq.py "$REPO"; then
#   python -m sglang.launch_server --model-path "$REPO" --host 0.0.0.0 --port 30000
# else
#   echo "Refusing to launch: repo is not AWQ. Aborting."
#   exit 1
# fi
# # Expected (correct AWQ repo):
# #   OK: TheBloke/Llama-2-7B-Chat-AWQ is AWQ (4-bit). Safe to launch ...
# #   Detected quantization: awq
# #   GPU0: ~4 GB
# # Expected (mislabeled FP16 repo):
# #   FAIL: <repo> quant_method=None, expected 'awq'.
# #         This repo is likely the FP16 base model, not the AWQ variant.
# #   Refusing to launch: repo is not AWQ. Aborting.
# #
# # Why this works: AWQ detection is driven entirely by the quantization_config
# # block in config.json. A repo that is actually the FP16 base model has no
# # such block (or quant_method is something else), so SGLang loads it as
# # full-precision (~14 GB for a 7B), wasting memory and defeating the purpose.
# # The check fetches config.json from the Hub before launch, parses the
# # quantization_config, and refuses to start the server unless quant_method is
# # exactly "awq". This turns a silent misconfiguration (loading 14 GB instead
# # of 4 GB) into a fast, explicit failure. Line by line: (1) the script takes
# # the repo id as argv[1], (2) it builds the raw config.json URL, (3) urllib
# # fetches and json parses it, (4) it reads quantization_config.quant_method,
# # (5) if the method is not awq it prints a clear remediation and exits 1,
# # (6) the bash wrapper runs the check and only launches on success, (7) a
# # genuine AWQ repo passes and loads at ~4 GB, (8) a mislabeled repo fails
# # fast and never wastes GPU memory.
# # </details>

# =============================================================================
# SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
# =============================================================================
#
# PITFALL 1 — Passing --quantization awq (or --quantization fp8) on an AWQ
#   checkpoint.
#   Symptom: load error, or weights quantized twice and quality collapses.
#   Cause: AWQ checkpoints are already 4-bit; --quantization tells SGLang to
#          quantize the weights AGAIN online.
#   Fix: load an AWQ checkpoint with NO --quantization flag:
#        python -m sglang.launch_server --model-path TheBloke/Llama-2-7B-Chat-AWQ
#        # NO --quantization flag.
#
# PITFALL 2 — Loading a non-AWQ repo by mistake.
#   Symptom: startup shows ~14 GB (FP16) for a "7B" model you thought was AWQ.
#   Cause: the repo is the FP16 base model, not the AWQ variant (similar names).
#   Fix: pre-flight check the config (Exercise 3), or grep the startup log for
#        "Detected quantization: awq". If you see "none", you have the wrong repo.
#
# PITFALL 3 — Expecting AWQ to be faster than FP8 on H100.
#   Symptom: AWQ throughput is lower than FP8 on a Hopper GPU.
#   Cause: AWQ dequantizes to FP16 and runs FP16 GEMMs; it does not use the
#          FP8 tensor cores. On H100/B200, FP8 (Card 44) is faster.
#   Fix: on Hopper/Blackwell use FP8 for speed; reserve AWQ for consumer GPUs
#        (Ampere/Ada) or for memory-bound cases where FP8 is unavailable.
#
# PITFALL 4 — OOM on a small GPU because mem-fraction-static is too high.
#   Symptom: server OOMs mid-serving even though weights fit at launch.
#   Cause: with a high static fraction, the KV cache pool eats the GPU and
#          leaves no room for activation spikes under large batches.
#   Fix: lower --mem-fraction-static (e.g. 0.85 -> 0.80) to leave headroom:
#        python -m sglang.launch_server --model-path MODEL-AWQ --mem-fraction-static 0.80
#
# PITFALL 5 — Quality drop on outlier-heavy models.
#   Symptom: AWQ answers drift more than expected on a specific model.
#   Cause: AWQ calibration protects salient weights, but some models have
#          unusual weight distributions that a given checkpoint's calibration
#          did not capture well.
#   Fix: try a different AWQ checkpoint (different author, group size, or
#        calibration set), or fall back to FP16/FP8 for that model.
#
# DEBUGGING CHECKLIST:
#   1. Did you pass NO --quantization flag? (AWQ loads itself.)
#   2. Does the startup log say "Detected quantization: awq"?
#   3. Is the weight memory ~1/4 of the FP16 size (4-bit)?
#   4. Is the GPU Ampere/Ada (AWQ fits) or Hopper/Blackwell (consider FP8)?
#   5. Have you validated AWQ quality against the FP16 base on your prompts?

# =============================================================================
# SECTION 8 — CHEAT SHEET
# =============================================================================
#
# Launch an AWQ model (NO --quantization flag):
#   python -m sglang.launch_server --model-path TheBloke/Llama-2-7B-Chat-AWQ
#
# Size the KV cache on a small GPU:
#   --mem-fraction-static 0.85     # tune down if OOM under load
#
# Verify the repo is actually AWQ before launch:
#   curl -s https://huggingface.co/<REPO>/raw/main/config.json | grep -i awq
#   "quantization_config": { "quant_method": "awq", "bits": 4, ... }
#
# Memory math:
#   FP16 weights ~ 2 bytes/param
#   AWQ weights  ~ 0.5 bytes/param + small scales  (~4x reduction)
#   Activations stay FP16 (dequantized per GEMM).
#
# AWQ vs FP8 (Card 44):
#   AWQ = 4-bit INT weight-only, ~4x, offline checkpoint, consumer GPUs,
#         NO --quantization flag.
#   FP8 = 8-bit FLOAT, ~2x, online OR offline, Hopper/Blackwell tensor cores,
#         --quantization fp8 (online) or load a -FP8 checkpoint (offline).
#
# Do NOT: pass --quantization on an AWQ checkpoint; expect speedups on H100;
#         trust a repo name without checking config.json.

# =============================================================================
# SECTION 9 — WHAT TO LEARN NEXT
# =============================================================================
#
# - FP8 Quantization (Card 44): the 8-bit float counterpart for Hopper/Blackwell;
#   understand when FP8 (datacenter) vs AWQ (consumer) is the right pick.
# - GPTQ Quantization: another 4-bit weight-only method with a different
#   calibration procedure; compare quality and speed versus AWQ on the same model.
# - Group size and scales: how AWQ's per-group quantization trades memory for
#   quality, and how to read group_size from a checkpoint's config.
# - KV cache quantization (FP8 / INT8): once weights are 4-bit, the KV cache
#   often becomes the next memory bottleneck; quantize it too for more concurrency.
# - TP + AWQ (Card 42): combine 4-bit weights with tensor parallelism to fit
#   even larger AWQ models across several consumer GPUs.
