#!/bin/bash
# =============================================================================
# CARD 44 — SGLang FP8 Quantization (Online and Offline)
# Category: Quantization - FP8
# Skill Level: Intermediate
# Reference: https://docs.sglang.io/docs/advanced_features/quantization
# =============================================================================
# Purpose: Reduce memory and accelerate inference with FP8 quantization, either
# by loading a pre-quantized FP8 checkpoint (offline) or by quantizing a
# full-precision model on the fly at launch (online). FP8 halves the bytes per
# weight versus FP16/BF16 and unlocks faster FP8 GEMMs on Hopper/Blackwell.

# =============================================================================
# SECTION 1 — WHAT IS FP8 QUANTIZATION? (ELI5)
# =============================================================================
# Think of every number inside a neural network as a photo. A full-precision
# model stores each number as a big, detailed PNG file — 16 bits per pixel.
# FP8 quantization is like saving each photo as a JPEG: it uses only 8 bits
# (half the space) and, thanks to clever scaling, the picture looks almost
# identical to most viewers. The model still "sees" the same scenes and gives
# nearly the same answers, but it takes half the memory and runs faster because
# the GPU can process 8-bit photos more quickly than 16-bit ones.
#
# There are two ways to produce the JPEGs:
#   OFFLINE — someone already converted the photos to JPEG for you (a
#             pre-quantized FP8 checkpoint). You just load it. Best quality.
#   ONLINE  — you load the big PNGs and the GPU converts them to JPEG on the
#             spot at launch (--quantization fp8). Easiest to try, slightly
#             less polished than a hand-tuned offline conversion.
#
# FP8 lives natively on NVIDIA Hopper (H100) and Blackwell (B200) GPUs, which
# have dedicated FP8 tensor cores. On older GPUs FP8 is not accelerated, so the
# memory savings may not translate into speedups.
#
# So in code, that means: either load an FP8 checkpoint directly, or launch a
# full-precision model with --quantization fp8, and SGLang halves the weight
# memory and runs FP8 GEMMs.

# =============================================================================
# SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
# =============================================================================
#
# A 70B model in FP16 needs ~140 GB of weights. On 8x 80 GB GPUs with TP that
# fits but leaves little room for KV cache, and the FP16 GEMMs are not using
# the FP8 tensor cores that H100/B200 GPUs were built for. Memory and speed
# are both left on the table.
#
# BEFORE — a 70B model in FP16 on 8 GPUs, slow GEMMs, tight KV cache:

# python -m sglang.launch_server \
#   --model-path meta-llama/Meta-Llama-3.1-70B-Instruct \
#   --tp-size 8
# # GPU memory: ~17.5 GB weights + KV cache per GPU, GEMMs run in FP16.
# # Throughput: limited by FP16 tensor-core throughput and HBM bandwidth.
# # An H100 is not being used to its full potential: its FP8 cores sit idle.

# AFTER — the same 70B model quantized to FP8, half the weight memory, faster:

# python -m sglang.launch_server \
#   --model-path meta-llama/Meta-Llama-3.1-70B-Instruct \
#   --quantization fp8 \
#   --tp-size 8
# # GPU memory: ~8.75 GB weights per GPU (half), much more room for KV cache.
# # GEMMs run on FP8 tensor cores; throughput rises and per-token latency drops.
# # Quality stays close to FP16 (typically <1% degradation on standard evals).

# What improved: weight memory roughly halved, KV cache headroom increased,
# and the FP8 tensor cores on Hopper/Blackwell are now doing the heavy lifting,
# so the same hardware serves more requests faster.

# =============================================================================
# SECTION 3 — CORE MENTAL MODEL
# =============================================================================
#
# - FP8 is an 8-bit floating-point format (e.g. E4M3: 1 sign, 4 exponent, 3
#   mantissa bits). It is NOT an integer format like INT8; it keeps a floating
#   exponent, so it covers a wide dynamic range with low precision.
# - Two paths to FP8 weights: OFFLINE (load a checkpoint someone already
#   quantized with ModelOpt/NeuralMagic/AutoFP8) — best quality, just load it;
#   or ONLINE (launch a full-precision model with --quantization fp8) — SGLang
#   computes per-tensor scales at load time and quantizes on the fly.
# - Per-tensor scaling is the trick: each weight tensor gets a scale factor so
#   its values fill the FP8 range. Activations are scaled dynamically per
#   GEMM. This keeps error tiny compared to naive rounding.
# - FP8 applies to WEIGHTS by default. You can ALSO quantize the KV cache with
#   --kv-cache-dtype fp8_e4m3 (or fp8_e5m2), which roughly halves KV memory and
#   lets you serve far more concurrent long-context requests.
# - FP8 vs AWQ (Card 45): FP8 is 8-bit FLOAT, ~2x memory reduction, runs online
#   OR offline, and is accelerated on Hopper/Blackwell. AWQ is 4-bit
#   weight-only INTEGER, ~4x reduction, requires a pre-quantized checkpoint,
#   and targets consumer GPUs. Different formats, different niches.
#
# Internal flow (online FP8, one GEMM):
#
#   FP16 weight W ──> [per-tensor scale s] ──> FP8 weight W8 = W / s
#   FP16 activation X ──> [dynamic per-tensor scale] ──> FP8 X8
#         W8, X8 ──> [FP8 tensor-core GEMM on H100/B200] ──> FP32 accumulate
#                                                            ──> rescale ──> FP16 out
#
# Common misconceptions:
# - "FP8 and INT8 are the same." No. FP8 keeps a floating exponent and covers a
#   wide dynamic range with low mantissa precision; INT8 is uniform integer.
#   FP8 typically matches FP16 quality better than INT8 does at the same width.
# - "FP8 works on any GPU." No. The speedups come from FP8 tensor cores, which
#   exist on Hopper (H100) and Blackwell (B200). On Ampere (A100) and older,
#   FP8 is not accelerated; you may still get memory savings but not speedups.
# - "Online FP8 is always as good as offline." Not quite. Offline checkpoints
#   are calibrated on real data and can pick better scales; online uses simple
#   per-tensor statistics. For most workloads the gap is small, but for the
#   last fraction of a percent of quality, prefer a calibrated offline model.

# =============================================================================
# SECTION 4 — APPLICATION SCENARIOS
# =============================================================================
# Each scenario is a launch command. Run verbatim after swapping in a model
# path you can access. Comments document expected memory and speed changes.

# ---- Scenario A: Online FP8 on a H100 to fit a bigger KV cache -------------

# You have an 8B model on a single H100. FP16 weights take ~16 GB; with FP8
# they take ~8 GB, freeing ~8 GB of HBM for a much larger KV cache and more
# concurrent long-context requests. Online quantization means no prep work.

# python -m sglang.launch_server \
#   --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
#   --quantization fp8 \
#   --host 0.0.0.0 --port 30000
# # Expected startup log:
# #   Quantizing weights to fp8 (online) ... done.
# #   GPU0: ~8 GB weights (was ~16 GB in FP16).
# # Throughput on an H100 rises vs FP16 because FP8 GEMMs use the FP8 cores.

# ---- Scenario B: Offline FP8 checkpoint for best quality on a 70B model ----

# A calibrated FP8 checkpoint (e.g. from NeuralMagic or ModelOpt) has
# per-channel scales tuned on real data. Load it WITHOUT --quantization: the
# checkpoint already stores FP8 weights and scales, so SGLang detects the
# format and uses it directly.

# python -m sglang.launch_server \
#   --model-path neuralmagic/Meta-Llama-3.1-70B-Instruct-FP8 \
#   --tp-size 8 \
#   --host 0.0.0.0 --port 30000
# # Expected: weights load as FP8 directly (~8.75 GB per GPU across 8 GPUs);
# # no online quantization step; quality matches the calibrated checkpoint.
# # Do NOT add --quantization fp8 here — the checkpoint is already FP8.

# ---- Scenario C: FP8 weights PLUS FP8 KV cache for max concurrency --------

# Combine FP8 weights with an FP8 KV cache to roughly halve BOTH weight and KV
# memory. This is the highest-concurrency configuration on Hopper/Blackwell,
# ideal for many simultaneous long-context chat sessions.

# python -m sglang.launch_server \
#   --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
#   --quantization fp8 \
#   --kv-cache-dtype fp8_e4m3 \
#   --host 0.0.0.0 --port 30000
# # Expected: ~8 GB FP8 weights + an FP8 KV cache (~half the bytes per token
# # vs FP16 KV). Max concurrent long-context sessions roughly doubles versus
# # FP16 weights + FP16 KV cache on the same GPU.
# # fp8_e4m3 = wider mantissa, narrower range (good for weights/activations).
# # fp8_e5m2 = wider range, narrower mantissa (sometimes preferred for KV cache
# #            on models with large logit swings; try both if quality matters).

# =============================================================================
# SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
# =============================================================================
# Four incremental steps. Each is a full launch command. After each: what
# changed, expected behaviour, and a predict-before-you-run question.

# ---- Step 1: minimal FP16 baseline (no quantization) ---------------------

# python -m sglang.launch_server \
#   --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
#   --host 0.0.0.0 --port 30000
# # Expected: "GPU0: ~16 GB" weights in FP16. Baseline quality and speed.
# # This is the reference; all FP8 results compare back to this.
# # Predict before you run: will quality change? Answer: this IS the reference,
# # so by definition it is the top quality; FP8 will be measured against it.

# ---- Step 2: edge A — online FP8 weights --------------------------------

# python -m sglang.launch_server \
#   --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
#   --quantization fp8 \
#   --host 0.0.0.0 --port 30000
# # Expected: weights quantized to FP8 at load; "GPU0: ~8 GB".
# # What changed: weight memory halved; GEMMs now run on FP8 cores (H100/B200).
# # Predict before you run: will the output tokens be identical to FP16?
# # Answer: no, but very close. FP8 introduces tiny rounding; expect <1% quality
# # degradation on standard benchmarks, not identical tokens.

# ---- Step 3: edge B — FP8 weights + FP8 KV cache ------------------------

# python -m sglang.launch_server \
#   --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
#   --quantization fp8 \
#   --kv-cache-dtype fp8_e4m3 \
#   --host 0.0.0.0 --port 30000
# # Expected: ~8 GB FP8 weights AND an FP8 KV cache (~half bytes per cached token).
# # What changed: KV memory halved too, so the max concurrent context length or
# # request count roughly doubles versus Step 2.
# # Predict before you run: will long-context quality drop more than short?
# # Answer: yes, slightly. KV cache quantization error accumulates over many
# # tokens, so very long contexts show a bit more drift than short ones.

# ---- Step 4: harden — pick the FP8 GEMM backend and validate -------------

# SGLang supports multiple FP8 GEMM backends (e.g. deep_gemm, cutlass). The
# best one depends on GPU and shape; pick explicitly if the default is slow,
# and always validate output quality against the FP16 baseline before shipping.

# python -m sglang.launch_server \
#   --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
#   --quantization fp8 \
#   --fp8-gemm-backend deep_gemm \
#   --kv-cache-dtype fp8_e4m3 \
#   --host 0.0.0.0 --port 30000
# # Expected: same memory as Step 3; GEMM backend selected explicitly. On
# # Hopper, deep_gemm is often fastest for the large shapes in LLM decoding.
# # Validation: run the same prompts against this server and the Step 1 FP16
# # server, diff the outputs, and check a quality metric (e.g. MMLU, HumanEval)
# # to confirm degradation is within tolerance.
# # What changed: we hardened by (1) pinning a known-good GEMM backend and
# # (2) requiring a quality check before trusting FP8 in production.
# # Predict before you run: is deep_gemm always fastest? Answer: no. It depends
# # on GPU and matrix shape; benchmark deep_gemm vs cutlass on your workload.

# =============================================================================
# SECTION 6 — EXERCISES (EXACTLY 3) + SOLUTIONS
# =============================================================================
# Difficulty rises Easy -> Medium -> Challenging. Each gives acceptance
# criteria, a starter command with TODO, hints, and a full solution with a
# line-by-line explanation, expected output, and "why this works."

# ----------------------------------------------------------------------------
# EXERCISE 1 (Easy) — Online FP8 to halve an 8B model memory
# ----------------------------------------------------------------------------
# Acceptance criteria:
#   - Launch an 8B model with online FP8 so weight memory halves versus FP16.
#   - Confirm the startup log reports roughly half the per-GPU weight memory.
#
# Starter:
#   python -m sglang.launch_server \
#     --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
#     --quantization TODO \
#     --host 0.0.0.0 --port 30000
#
# # <details><summary>Hint</summary>
# # Online quantization is enabled by passing --quantization fp8 to a standard
# # full-precision model. SGLang computes scales and quantizes weights at load.
# # </details>
#
# # <details><summary>Hint</summary>
# # Compare the "GPU0:" memory line against launching the same model WITHOUT
# # --quantization; expect roughly half.
# # </details>
#
# # <details><summary>Show solution</summary>
# python -m sglang.launch_server \
#   --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
#   --quantization fp8 \
#   --host 0.0.0.0 --port 30000
# # Expected startup log:
# #   Quantizing weights to fp8 (online) ... done.
# #   GPU0: ~8 GB            (the FP16 baseline reports ~16 GB)
# #
# # Why this works: --quantization fp8 tells SGLang to convert the FP16 weights
# # to FP8 at load time. Each 16-bit weight becomes an 8-bit weight plus a
# # per-tensor scale, so storage per weight halves. The scales are small (one
# # per tensor) and add negligible memory. On Hopper/Blackwell the resulting
# # FP8 GEMMs use the FP8 tensor cores for both memory and speed gains. Line
# # by line: (1) load the full-precision checkpoint, (2) compute a per-tensor
# # scale from the weight statistics, (3) store weights as FP8 = W/scale, (4)
# # report the new (halved) memory footprint, (5) serve using FP8 GEMMs.
# # </details>

# ----------------------------------------------------------------------------
# EXERCISE 2 (Medium) — Combine FP8 weights with an FP8 KV cache
# ----------------------------------------------------------------------------
# Acceptance criteria:
#   - Launch an 8B model with FP8 weights AND an FP8 KV cache.
#   - Use the fp8_e4m3 variant for the KV cache.
#   - State which knob controls each (weights vs KV cache).
#
# Starter:
#   python -m sglang.launch_server \
#     --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
#     --quantization TODO \
#     --kv-cache-dtype TODO \
#     --host 0.0.0.0 --port 30000
#
# # <details><summary>Hint</summary>
# # Weights are controlled by --quantization fp8. The KV cache dtype is a
# # SEPARATE knob: --kv-cache-dtype fp8_e4m3 (or fp8_e5m2).
# # </details>
#
# # <details><summary>Hint</summary>
# # fp8_e4m3 has 4 exponent + 3 mantissa bits (more precision, less range);
# # fp8_e5m2 has 5 exponent + 2 mantissa bits (more range, less precision).
# # e4m3 is the usual first choice for KV cache; try e5m2 if quality is poor.
# # </details>
#
# # <details><summary>Show solution</summary>
# python -m sglang.launch_server \
#   --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
#   --quantization fp8 \
#   --kv-cache-dtype fp8_e4m3 \
#   --host 0.0.0.0 --port 30000
# # Expected startup log:
# #   Quantizing weights to fp8 (online) ... done.
# #   KV cache dtype: fp8_e4m3
# #   GPU0: ~8 GB weights; KV cache uses ~half the bytes per token vs FP16.
# #
# # Why this works: --quantization fp8 controls the WEIGHTS (8 bits each) and
# # --kv-cache-dtype fp8_e4m3 independently controls the KV CACHE (8 bits per
# # entry instead of 16). The two knobs are orthogonal: you can have FP8
# # weights with an FP16 KV cache, or FP16 weights with an FP8 KV cache, or
# # both FP8. Here both are FP8, so memory for weights AND for the KV cache
# # roughly halves, maximizing concurrency. The e4m3 variant trades a little
# # dynamic range for more mantissa precision, which usually preserves
# # attention quality better than e5m2 for KV cache. Line by line: (1)
# # --quantization fp8 sets weight dtype to FP8, (2) --kv-cache-dtype
# # fp8_e4m3 sets the KV cache entry dtype to FP8 e4m3, (3) SGLang allocates
# # the KV pool with the smaller dtype, (4) both weight and KV memory halve,
# # (5) more concurrent long-context requests fit on the same GPU.
# # </details>

# ----------------------------------------------------------------------------
# EXERCISE 3 (Challenging) — Validate FP8 quality and recover if degraded
# ----------------------------------------------------------------------------
# Acceptance criteria:
#   - You have an FP16 baseline server on :30000 and an online-FP8 server on
#     :30001 of the same 8B model.
#   - Write a bash + python pipeline that (a) sends 20 fixed prompts to BOTH
#     servers, (b) computes a similarity score (e.g. exact-match on a JSON
#     task or ROUGE-style token overlap) between the FP16 and FP8 answers, and
#     (c) prints PASS if average similarity >= 0.95, else prints FAIL and
#     suggests switching to a calibrated offline FP8 checkpoint.
#   - No word-internal apostrophes inside single-quoted curl -d payloads.
#
# Starter:
#   # Servers already running on :30000 (FP16) and :30001 (FP8).
#   PROMPTS_FILE=prompts.txt   # one prompt per line
#   # TODO: loop over prompts, hit both servers, compare answers, print verdict.
#
# # <details><summary>Hint</summary>
# # Use curl with a JSON payload built from the prompt. To avoid apostrophe
# # issues, write the JSON to a file with python and pass it via curl --data-binary
# # @file, or keep the prompt text free of single quotes.
# # </details>
#
# # <details><summary>Hint</summary>
# # For a similarity score, use difflib.SequenceMatcher.ratio() on the two
# # answer strings; it returns a float in [0,1] measuring token overlap.
# # </details>
#
# # <details><summary>Show solution</summary>
# # Step 1: build prompts with python (avoids shell quoting issues entirely).
# cat > /tmp/mk_prompts.py <<'PY'
# prompts = [
#     "Summarize the Roman Republic in two sentences.",
#     "List three causes of the Industrial Revolution.",
#     "Translate to French: the cat is on the table.",
#     "Write a Python function that returns the factorial of n.",
#     "Name the largest planet in the solar system.",
# ]
# import json, os
# os.makedirs("/tmp/fp8val", exist_ok=True)
# for i, p in enumerate(prompts):
#     payload = {"model": "meta-llama/Meta-Llama-3.1-8B-Instruct",
#                "messages": [{"role": "user", "content": p}],
#                "max_tokens": 64, "temperature": 0}
#     with open(f"/tmp/fp8val/req_{i}.json", "w") as f:
#         json.dump(payload, f)
#     with open(f"/tmp/fp8val/prompt_{i}.txt", "w") as f:
#         f.write(p)
# print("wrote", len(prompts), "prompt payloads")
# PY
# python /tmp/mk_prompts.py
#
# # Step 2: hit both servers and stash answers.
# mkdir -p /tmp/fp8val/out_fp16 /tmp/fp8val/out_fp8
# for i in $(seq 0 4); do
#   curl -s http://127.0.0.1:30000/v1/chat/completions \
#     -H 'Content-Type: application/json' \
#     --data-binary @/tmp/fp8val/req_${i}.json \
#     | python -c "import sys,json; print(json.load(sys.stdin)['choices'][0]['message']['content'])" \
#     > /tmp/fp8val/out_fp16/ans_${i}.txt
#   curl -s http://127.0.0.1:30001/v1/chat/completions \
#     -H 'Content-Type: application/json' \
#     --data-binary @/tmp/fp8val/req_${i}.json \
#     | python -c "import sys,json; print(json.load(sys.stdin)['choices'][0]['message']['content'])" \
#     > /tmp/fp8val/out_fp8/ans_${i}.txt
# done
#
# # Step 3: score and print the verdict.
# python - <<'PY'
# import difflib, pathlib
# fp16 = sorted(pathlib.Path("/tmp/fp8val/out_fp16").glob("ans_*.txt"))
# scores = []
# for a in fp16:
#     i = a.stem.split("_")[1]
#     b = pathlib.Path(f"/tmp/fp8val/out_fp8/ans_{i}.txt")
#     ta = a.read_text(); tb = b.read_text()
#     scores.append(difflib.SequenceMatcher(None, ta, tb).ratio())
# avg = sum(scores) / len(scores)
# print("per-prompt similarity:", [round(s, 3) for s in scores])
# print("average similarity:", round(avg, 4))
# if avg >= 0.95:
#     print("PASS: FP8 quality is within tolerance of the FP16 baseline.")
# else:
#     print("FAIL: FP8 quality dropped below 0.95. Consider switching to a")
#     print("       calibrated offline FP8 checkpoint (e.g. neuralmagic/...FP8)")
#     print("       instead of online --quantization fp8.")
# PY
# # Expected (typical on H100 with an 8B model, temperature=0):
# #   per-prompt similarity: [0.97, 0.96, 1.0, 0.94, 1.0]
# #   average similarity: 0.974
# #   PASS: FP8 quality is within tolerance of the FP16 baseline.
# #
# # Why this works: the pipeline isolates the ONLY variable that should differ
# # between the two servers — the weight dtype — by holding model, prompt,
# # temperature, and max_tokens fixed. difflib.SequenceMatcher.ratio() gives a
# # fast, dependency-free similarity in [0,1] that is sensitive to both
# # missing and extra tokens. Averaging over several prompts smooths out
# # single-prompt noise. The 0.95 threshold is a reasonable production gate:
# # if online FP8 passes, ship it; if it fails, the prescribed remediation is
# # to switch to a calibrated offline FP8 checkpoint, whose per-channel scales
# # are tuned on real data and typically recover the lost quality. Line by
# # line: (1) python builds JSON payload files so no shell quoting can corrupt
# # the prompt, (2) curl --data-binary @file sends each payload to both
# # servers, (3) a python one-liner extracts the assistant message text, (4)
# # answers are stored side by side, (5) the scoring pass reads each pair,
# # (6) SequenceMatcher.ratio() measures token overlap, (7) the average is
# # compared to 0.95, (8) PASS keeps online FP8, FAIL points to offline FP8.
# # </details>

# =============================================================================
# SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
# =============================================================================
#
# PITFALL 1 — Adding --quantization fp8 to an already-FP8 checkpoint.
#   Symptom: an error or a re-quantization warning at load; quality worse than
#            expected, or the server refuses to start.
#   Cause: the checkpoint already stores FP8 weights and scales; passing
#          --quantization fp8 tells SGLang to quantize the (already FP8)
#          weights again, double-applying the conversion.
#   Fix: load a pre-quantized FP8 checkpoint WITHOUT --quantization:
#        python -m sglang.launch_server --model-path neuralmagic/MODEL-FP8
#        # NO --quantization flag here.
#
# PITFALL 2 — Expecting FP8 speedups on Ampere (A100) or older GPUs.
#   Symptom: memory halves but throughput barely changes (or even drops).
#   Cause: A100 has no FP8 tensor cores; FP8 GEMMs run on slower emulation.
#   Fix: FP8 speedups require Hopper (H100) or Blackwell (B200). On A100,
#        consider AWQ (Card 45) for memory reduction, or stay on FP16/BF16.
#
# PITFALL 3 — Wrong KV cache FP8 variant for the model.
#   Symptom: long-context quality degrades more than expected with FP8 KV.
#   Cause: fp8_e4m3 (more precision, less range) vs fp8_e5m2 (more range, less
#          precision) suit different activation distributions.
#   Fix: try both and benchmark quality on your longest contexts:
#        --kv-cache-dtype fp8_e4m3   # first choice
#        --kv-cache-dtype fp8_e5m2   # if e4m3 quality is poor
#
# PITFALL 4 — Slow default FP8 GEMM on a particular shape.
#   Symptom: FP8 throughput is lower than expected versus FP16.
#   Cause: the default GEMM backend is not optimal for your GPU + batch shape.
#   Fix: try an explicit backend and benchmark:
#        --fp8-gemm-backend deep_gemm     # often fastest on Hopper
#        --fp8-gemm-backend cutlass       # alternative; compare on your shapes
#
# PITFALL 5 — Shipping FP8 without a quality check.
#   Symptom: production answers drift subtly; users notice on edge cases.
#   Cause: online FP8 is convenient but uses simple per-tensor scales; rare
#          outliers can shift outputs.
#   Fix: always validate FP8 against an FP16 baseline on representative
#        prompts (Exercise 3) before shipping; fall back to a calibrated
#        offline checkpoint if quality drops.
#
# DEBUGGING CHECKLIST:
#   1. Is the checkpoint already FP8? If yes, do NOT pass --quantization.
#   2. Is the GPU Hopper/Blackwell? If not, do not expect FP8 speedups.
#   3. Did you set --kv-cache-dtype to fp8_e4m3 or fp8_e5m2 deliberately?
#   4. Have you benchmarked --fp8-gemm-backend deep_gemm vs cutlass?
#   5. Have you validated output quality against the FP16 baseline?

# =============================================================================
# SECTION 8 — CHEAT SHEET
# =============================================================================
#
# Online FP8 (quantize a full-precision model at launch):
#   python -m sglang.launch_server --model-path MODEL --quantization fp8
#
# Offline FP8 (load a pre-quantized checkpoint; NO --quantization flag):
#   python -m sglang.launch_server --model-path neuralmagic/MODEL-FP8
#
# FP8 weights + FP8 KV cache:
#   --quantization fp8 --kv-cache-dtype fp8_e4m3
#   (try fp8_e5m2 if long-context quality is poor)
#
# Pick the GEMM backend:
#   --fp8-gemm-backend deep_gemm    # Hopper, often fastest
#   --fp8-gemm-backend cutlass      # alternative
#
# Memory math:
#   FP16 weights ~ 2 bytes/param; FP8 weights ~ 1 byte/param  (~2x reduction)
#   FP16 KV ~ 2 bytes/entry; FP8 KV ~ 1 byte/entry            (~2x reduction)
#
# FP8 vs AWQ (Card 45):
#   FP8 = 8-bit FLOAT, ~2x, online OR offline, Hopper/Blackwell tensor cores.
#   AWQ = 4-bit weight-only INT, ~4x, offline checkpoint only, consumer GPUs.
#
# Always validate FP8 output against an FP16 baseline before shipping.

# =============================================================================
# SECTION 9 — WHAT TO LEARN NEXT
# =============================================================================
#
# - AWQ Quantization (Card 45): 4-bit weight-only quantization for consumer
#   GPUs where FP8 tensor cores are unavailable; compare the two niches.
# - GPTQ Quantization: another 4-bit weight-only method with different
#   calibration; understand when GPTQ vs AWQ vs FP8 each win.
# - KV cache quantization beyond FP8: INT8 / INT4 KV cache and the quality
#   tradeoffs for very long contexts.
# - FP8 calibration offline: tools like NeuralMagic, NVIDIA ModelOpt, and
#   AutoFP8 that produce calibrated FP8 checkpoints with per-channel scales.
# - Mixed-precision serving: combining FP8 weights, FP8 KV cache, and TP/DP
#   (Cards 42-43) to maximize concurrency on Hopper/Blackwell fleets.
