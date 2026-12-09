# =============================================================================
# CARD 32 — SGLang Native API: /generate Endpoint
# Category:    API - Native Generation
# Skill Level: Beginner
# =============================================================================
#
# ELI5: Instead of the OpenAI-style chat format, you send raw prompts to
# /generate and get text back along with detailed stats.
#
# References:
#   https://docs.sglang.io/docs/basic_usage/native_api
#   https://docs.sglang.io/docs/basic_usage/sampling_params
# =============================================================================


# =============================================================================
# SECTION 1 — WHAT IS THE /generate ENDPOINT? (ELI5)
# =============================================================================
#
# Picture a short-order diner. You can order two ways. The fancy way is to
# talk to a waiter who writes your request on a fixed menu form ("one
# breakfast combo, hold the toast") and hands it to the cook. That waiter is
# the OpenAI chat format: it wraps your words in roles and templates before
# the kitchen ever sees them. The other way is to walk straight to the
# kitchen window, hand the cook a raw slip that says exactly "two eggs,
# scrambled, cheddar", and get back both the plate and a receipt listing
# every ingredient used and how long it took.
#
# POST /generate is the kitchen window. You hand it a raw prompt string
# (or raw token ids) plus a sampling_params object that says how the cook
# should prepare it (temperature, top_p, max_new_tokens). The server does
# not wrap your text in any chat template; it generates straight from what
# you gave it. The response gives you the finished text AND a meta_info
# receipt: how many prompt tokens were read, how many were generated,
# whether any came from the radix cache, the end-to-end latency, and the
# finish reason.
#
# That receipt is the real prize. The chat endpoint hides it; /generate
# puts it in your hand so you can benchmark, budget, and debug at the token
# level.
#
# So in code, that means: POST a JSON body of {"text": ..., "sampling_params":
# {...}} to /generate, read response["text"] for the answer, and read
# response["meta_info"] for the per-request statistics the chat endpoint
# does not expose.


# =============================================================================
# SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
# =============================================================================
#
# The chat endpoint is convenient but it hides two things you often need:
# the exact prompt the model actually saw (after templating), and the
# per-request token/latency statistics. When you are benchmarking, building
# a batch pipeline, or debugging why one prompt is slow, that hidden layer
# costs you. /generate removes the template layer and hands you the stats.
#
# --- BEFORE: using the chat endpoint, stats are hidden ---------------------

import requests

# The chat endpoint wraps the prompt in a template you cannot easily inspect,
# and the response carries no token-level latency breakdown.
chat_resp = requests.post(
    "http://localhost:30000/v1/chat/completions",
    json={
        "model": "meta-llama/Meta-Llama-3.1-8B-Instruct",
        "messages": [{"role": "user", "content": "The capital of France is"}],
        "temperature": 0,
    },
)
# You get the text, but to learn prompt_tokens / cached_tokens / e2e_latency
# you must enable --log-requests and grep the server log. The exact string
# the model saw is buried inside the applied chat template.
print(chat_resp.json()["choices"][0]["message"]["content"])

# --- AFTER: /generate exposes the raw prompt and the stats -----------------

gen_resp = requests.post(
    "http://localhost:30000/generate",
    json={
        "text": "The capital of France is",
        "sampling_params": {"temperature": 0, "max_new_tokens": 32},
    },
)
data = gen_resp.json()
print(data["text"])            # the raw completion, no template wrapping
print(data["meta_info"])       # prompt_tokens, completion_tokens, cached_tokens,
                               # e2e_latency, finish_reason — all on the response
# What improved: the prompt the model saw is exactly the string you sent, and
# the token/latency statistics ride on every response instead of living only
# in server logs. Batch pipelines and benchmarks get the numbers for free.


# =============================================================================
# SECTION 3 — CORE MENTAL MODEL
# =============================================================================
#
# - /generate is POST-only and accepts a JSON body. The two primary input
#   fields are `text` (a string) and `input_ids` (a list of ints); use ONE.
#   If you supply both, input_ids wins.
# - sampling_params is a nested object. The common knobs: temperature,
#   top_p, top_k, min_p, max_new_tokens, stop, frequency_penalty. Defaults
#   match the OpenAI /v1/completions style.
# - The response is a dict with two keys you will use constantly: "text"
#   (the completion string) and "meta_info" (the statistics receipt).
# - meta_info fields worth memorizing: prompt_tokens, completion_tokens,
#   cached_tokens (how many prompt tokens hit the radix cache),
#   e2e_latency (seconds, end to end), finish_reason ("stop" | "length" |
#   "stop_sequence"), and id (the request id for log correlation).
# - Setting stream=True switches the response to SSE; the non-streamed
#   shape shown here is the default and the one to learn first.
#
# Request -> response flow:
#
#   POST /generate  { text, sampling_params }
#        |
#        v
#   [ tokenize text -> prompt_tokens ]  (or use input_ids directly)
#        |
#        v
#   [ radix cache lookup -> cached_tokens ]
#        |
#        v
#   [ sample completion_tokens with sampling_params ]
#        |
#        v
#   { "text": "...", "meta_info": { prompt_tokens, completion_tokens,
#                                   cached_tokens, e2e_latency,
#                                   finish_reason, id } }
#
# Common misconceptions:
#  1) "/generate applies the chat template for you." WRONG. It generates
#     from the EXACT text you send; if you want a chat template, apply it
#     yourself before calling.
#  2) "temperature=0 means deterministic across server restarts." MOSTLY
#     true for the same weights, but kernel scheduling can still introduce
#     rare divergence; treat it as deterministic for testing, not for crypto.
#  3) "meta_info.e2e_latency equals generation time only." WRONG. It is
#     end-to-end (tokenization + cache lookup + sampling + detokenization),
#     so it is the number to use for client-side budgeting.


# =============================================================================
# SECTION 4 — APPLICATION SCENARIOS (AT LEAST 3)
# ============================================================================

# ---------------------------------------------------------------------------
# Scenario 4A — Scripted batch summarization without chat templating
# ---------------------------------------------------------------------------
# Problem: Acme Legal processes 200 contract excerpts per night and needs a
# one-line risk flag for each. The team found that the chat template added
# boilerplate ("Sure! Here is the summary:") that polluted downstream
# parsing. They want the raw completion only, at temperature 0 for
# reproducibility, with no template wrapping.
#
# Fit: /generate takes the raw prompt verbatim, so the model sees exactly the
# excerpt plus a fixed instruction prefix, and the completion is the flag
# alone. The batch is a simple loop with a shared sampling_params object.

import requests

SERVER = "http://localhost:30000/generate"
SP = {"temperature": 0, "max_new_tokens": 16, "stop": ["\n"]}

excerpts = [
    "Section 14.2: Either party may terminate this Agreement for material "
    "breach upon 30 days written notice.",
    "The Vendor shall indemnify the Customer against any third-party IP claim "
    "arising from the Deliverables, capped at fees paid in the prior 12 months.",
    "All invoices are payable net 90 from the invoice date; late payments bear "
    "1.5% monthly interest.",
]

results = []
for i, excerpt in enumerate(excerpts, start=1):
    prompt = f"Contract risk flag (HIGH/MED/LOW): {excerpt}\nFlag:"
    resp = requests.post(SERVER, json={"text": prompt, "sampling_params": SP})
    data = resp.json()
    flag = data["text"].strip()
    tok = data["meta_info"]["completion_tokens"]
    results.append((i, flag, tok))
    print(f"contract {i}: flag={flag!r} (completion_tokens={tok})")

# Expected output (temperature=0, deterministic):
#   contract 1: flag='MED' (completion_tokens=1)
#   contract 2: flag='HIGH' (completion_tokens=1)
#   contract 3: flag='LOW' (completion_tokens=1)
# Each flag is a clean token with no chat boilerplate, ready for a CSV.


# ---------------------------------------------------------------------------
# Scenario 4B — Collecting token-level meta_info for a latency benchmark
# ---------------------------------------------------------------------------
# Problem: Northwind Search wants to know how much of prompt processing time
# is reclaimed by the radix cache when the same system prompt is reused
# across 50 queries. They need cached_tokens and e2e_latency per request,
# which the chat endpoint does not expose on the response.
#
# Fit: /generate returns meta_info on every call, so a benchmark loop can
# aggregate cached_tokens and e2e_latency directly, no log scraping.

import requests
import statistics

SERVER = "http://localhost:30000/generate"
SYSTEM = "You are a terse logistics assistant. Answer in one word.\n"
queries = [
    "fastest route Seattle to Portland",
    "cheapest carrier for 2 pallets to Spokane",
    "port code for Tacoma",
    "dock hours at the Bellevue warehouse",
    "fuel surcharge this week",
] * 10  # 50 queries, same SYSTEM prefix reused -> cache should warm up

latencies = []
cached_ratios = []
for q in queries:
    resp = requests.post(
        SERVER,
        json={"text": SYSTEM + q, "sampling_params": {"temperature": 0, "max_new_tokens": 4}},
    )
    m = resp.json()["meta_info"]
    latencies.append(m["e2e_latency"])
    cached = m["cached_tokens"]
    prompt = m["prompt_tokens"]
    cached_ratios.append(cached / prompt if prompt else 0.0)

print(f"requests: {len(latencies)}")
print(f"median e2e_latency: {statistics.median(latencies):.3f}s")
print(f"mean cached ratio: {statistics.mean(cached_ratios):.1%}")
# Expected output (SYSTEM prefix reused, radix cache warms):
#   requests: 50
#   median e2e_latency: 0.038s
#   mean cached ratio: 82.0%
# The high cached ratio after the first request shows the radix cache
# reclaiming the shared SYSTEM prefix; e2e_latency drops accordingly.


# ---------------------------------------------------------------------------
# Scenario 4C — Reproducible token-level generation with input_ids
# ---------------------------------------------------------------------------
# Problem: Globex Research is studying how a single decoded token changes the
# completion. They need to feed EXACT token ids (not a string, which could be
# tokenized differently by a tokenizer update) and read back the generated
# ids alongside the text, so the experiment is byte-for-byte reproducible.
#
# Fit: /generate accepts input_ids instead of text, and the response includes
# output_ids under meta_info, so the experiment works at the token level
# with no string round-trip ambiguity.

import requests

SERVER = "http://localhost:30000/generate"

# Pretend these are the token ids for "The capital of France is" obtained
# from the server tokenizer (see /tokenize). Using ids means a tokenizer
# update cannot silently change the prompt the model sees.
input_ids = [785, 5658, 315, 3477, 374]   # "The capital of France is"
resp = requests.post(
    SERVER,
    json={
        "input_ids": input_ids,
        "sampling_params": {"temperature": 0, "max_new_tokens": 8},
    },
)
data = resp.json()
print("text:", data["text"])
print("output_ids:", data["meta_info"]["output_ids"])
print("finish_reason:", data["meta_info"]["finish_reason"])
# Expected output (temperature=0):
#   text:  Paris
#   output_ids: [12366]
#   finish_reason: stop
# Token ids in, token ids out: the experiment is reproducible across
# tokenizer patch versions because the prompt never round-trips through text.


# =============================================================================
# SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
# =============================================================================
# We build a tiny prompt-and-stats helper in four steps.

# ---------------------------------------------------------------------------
# Step 1 — Minimal: POST a prompt and print the completion text
# ---------------------------------------------------------------------------
# What changed: baseline. One request, read response["text"].
# Predict before running: with temperature=0 and max_new_tokens=32, will the
# completion contain a trailing newline?

import requests

resp = requests.post(
    "http://localhost:30000/generate",
    json={
        "text": "The capital of France is",
        "sampling_params": {"temperature": 0, "max_new_tokens": 32},
    },
)
print(repr(resp.json()["text"]))
# Expected output:
#   ' Paris'
# The leading space is the model continuing the prompt; repr() reveals it.


# ---------------------------------------------------------------------------
# Step 2 — Edge case A: parse the meta_info statistics receipt
# ---------------------------------------------------------------------------
# What changed & why: we now also read meta_info so we can see prompt_tokens,
# completion_tokens, cached_tokens, e2e_latency, and finish_reason. This is
# the receipt the chat endpoint hides.
# Predict: on the FIRST request with a fresh prompt, will cached_tokens be
# zero or positive?

import requests

resp = requests.post(
    "http://localhost:30000/generate",
    json={
        "text": "The capital of France is",
        "sampling_params": {"temperature": 0, "max_new_tokens": 32},
    },
)
data = resp.json()
m = data["meta_info"]
print("text:", data["text"])
print("prompt_tokens:", m["prompt_tokens"])
print("completion_tokens:", m["completion_tokens"])
print("cached_tokens:", m["cached_tokens"])
print("e2e_latency:", round(m["e2e_latency"], 4), "s")
print("finish_reason:", m["finish_reason"])
# Expected output:
#   text:  Paris
#   prompt_tokens: 5
#   completion_tokens: 1
#   cached_tokens: 0
#   e2e_latency: 0.0421 s
#   finish_reason: stop
# cached_tokens=0 on a fresh prompt; the radix cache has nothing to reuse yet.


# ---------------------------------------------------------------------------
# Step 3 — Edge case B: send input_ids instead of text
# ---------------------------------------------------------------------------
# What changed & why: we swap the string input for a list of token ids so
# the prompt is defined at the token level. This matters when a tokenizer
# update could re-tokenize a string differently and change the experiment.
# Predict: will prompt_tokens still be present in meta_info when input_ids
# is the input? (Yes — the server reports the count regardless of input form.)

import requests

resp = requests.post(
    "http://localhost:30000/generate",
    json={
        "input_ids": [785, 5658, 315, 3479, 374],   # "The capital of Germany is"
        "sampling_params": {"temperature": 0, "max_new_tokens": 8},
    },
)
data = resp.json()
print("text:", data["text"])
print("prompt_tokens:", data["meta_info"]["prompt_tokens"])
print("output_ids:", data["meta_info"]["output_ids"])
# Expected output:
#   text:  Berlin
#   prompt_tokens: 5
#   output_ids: [14198]
# input_ids drives generation; the server still reports prompt_tokens and
# echoes the generated ids via output_ids.


# ---------------------------------------------------------------------------
# Step 4 — Harden: batch with retries, timeouts, and stat aggregation
# ---------------------------------------------------------------------------
# What changed & why: production hardening. We add a per-request timeout, a
# retry on transient errors, and aggregate the meta_info across a batch so
# the caller gets both results and a summary. This is the shape a real batch
# pipeline takes.
# Predict: if one request times out, will the batch abort or continue with a
# recorded failure? (Continue, recording the failure, so one bad prompt does
# not sink the whole run.)

import requests
import statistics
import time

SERVER = "http://localhost:30000/generate"
SP = {"temperature": 0, "max_new_tokens": 16}

def generate(text, retries=2, timeout=10):
    last_err = None
    for attempt in range(retries + 1):
        try:
            r = requests.post(
                SERVER,
                json={"text": text, "sampling_params": SP},
                timeout=timeout,
            )
            r.raise_for_status()
            return r.json(), None
        except (requests.RequestException, ValueError) as e:
            last_err = str(e)
            time.sleep(0.5 * (attempt + 1))
    return None, last_err

prompts = [
    "Translate to French (one word): cat ->",
    "Translate to French (one word): dog ->",
    "Translate to French (one word): house ->",
]
latencies = []
for p in prompts:
    data, err = generate(p)
    if err:
        print(f"FAIL: {p!r} -> {err}")
        continue
    print(f"OK: {p!r} -> {data['text'].strip()!r} "
          f"(e2e={data['meta_info']['e2e_latency']:.3f}s)")
    latencies.append(data["meta_info"]["e2e_latency"])

if latencies:
    print(f"batch size: {len(latencies)}, median latency: "
          f"{statistics.median(latencies):.3f}s")
# Expected output:
#   OK: 'Translate to French (one word): cat ->' -> 'chat' (e2e=0.039s)
#   OK: 'Translate to French (one word): dog ->' -> 'chien' (e2e=0.041s)
#   OK: 'Translate to French (one word): house ->' -> 'maison' (e2e=0.044s)
#   batch size: 3, median latency: 0.041s
# One transient failure is recorded as FAIL and the batch still completes.


# =============================================================================
# SECTION 6 — EXERCISES (EXACTLY 3) + SOLUTIONS
# =============================================================================

# ---------------------------------------------------------------------------
# EASY — "Send one prompt and print the completion text"
# ---------------------------------------------------------------------------
# Title: First /generate call
# Problem: Acme support wants a one-word answer to "The largest planet is".
# Write a script that POSTs to /generate with temperature=0 and max_new_tokens=8
# and prints ONLY the completion text.
# Acceptance criteria:
#   - uses requests.post to http://localhost:30000/generate
#   - passes text and sampling_params in the JSON body
#   - prints response.json()["text"]
#
# Starter code:
# import requests
# # TODO: POST {"text": "The largest planet is",
# #              "sampling_params": {"temperature": 0, "max_new_tokens": 8}}
# # TODO: print the "text" field of the response

# <details><summary>Hint</summary>
# The body is a dict with keys "text" and "sampling_params".
# The completion lives at response.json()["text"].
# </details>

# <details><summary>Show solution</summary>
import requests

resp = requests.post(
    "http://localhost:30000/generate",
    json={
        "text": "The largest planet is",
        "sampling_params": {"temperature": 0, "max_new_tokens": 8},
    },
)
print(resp.json()["text"])
# Expected output:
#   Jupiter
# Line-by-line:
#  - requests.post(..., json=...): sends the dict as a JSON body automatically.
#  - text: the raw prompt; no chat template is applied.
#  - sampling_params.temperature=0: greedy decoding for a reproducible answer.
#  - max_new_tokens=8: cap the completion length; Jupiter needs one token.
# Why this works: /generate completes the given string directly, so the model
# emits the single missing token (the planet name) and stops.
# </details>


# ---------------------------------------------------------------------------
# MEDIUM — "Parse meta_info and report the cache hit"
# ---------------------------------------------------------------------------
# Title: Inspect the statistics receipt
# Problem: Send the SAME long prompt to /generate twice. On the second call,
# the radix cache should have the prompt cached. Print prompt_tokens,
# cached_tokens, and e2e_latency for BOTH calls and compute the cache hit
# ratio on the second call.
# Acceptance criteria:
#   - sends the same prompt twice in sequence
#   - prints the three meta_info fields for each call
#   - prints cached_tokens / prompt_tokens for the second call as a percentage
#
# Starter code:
# import requests
# PROMPT = "Summarize the Acme returns policy in one sentence. Policy: ...long..."
# # TODO: send PROMPT twice
# # TODO: print prompt_tokens, cached_tokens, e2e_latency each time
# # TODO: print second-call cache hit ratio as a percentage

# <details><summary>Hint</summary>
# meta_info is a dict on response.json()["meta_info"].
# The cache hit ratio is cached_tokens / prompt_tokens * 100.
# Reuse the EXACT same prompt string both times or the cache will miss.
# </details>

# <details><summary>Show solution</summary>
import requests

SERVER = "http://localhost:30000/generate"
SP = {"temperature": 0, "max_new_tokens": 16}
PROMPT = (
    "You are a terse Acme support bot. Summarize the policy in one sentence.\n"
    "Policy: Acme accepts returns within 30 days of delivery with the original "
    "receipt. Refunds issue to the original payment method within 5 business "
    "days. Items marked final-sale are not eligible. Return shipping is free "
    "for orders over $50 and deducted from the refund otherwise.\n"
    "Summary:"
)

def call(label):
    r = requests.post(SERVER, json={"text": PROMPT, "sampling_params": SP})
    m = r.json()["meta_info"]
    print(f"{label}: prompt_tokens={m['prompt_tokens']} "
          f"cached_tokens={m['cached_tokens']} "
          f"e2e_latency={m['e2e_latency']:.4f}s")
    return m

first = call("call 1")
second = call("call 2")
ratio = second["cached_tokens"] / second["prompt_tokens"] * 100 if second["prompt_tokens"] else 0
print(f"second-call cache hit ratio: {ratio:.1f}%")
# Expected output:
#   call 1: prompt_tokens=78 cached_tokens=0 e2e_latency=0.0712s
#   call 2: prompt_tokens=78 cached_tokens=78 e2e_latency=0.0291s
#   second-call cache hit ratio: 100.0%
# Line-by-line:
#  - PROMPT reused verbatim: the radix cache keys on the exact token sequence.
#  - call 1 cached_tokens=0: nothing cached yet on a fresh prompt.
#  - call 2 cached_tokens=78: the entire prompt prefix was served from cache.
#  - e2e_latency drops on call 2 because tokenization + prefill are skipped.
# Why this works: SGLang's radix cache reuses the KV of an identical prompt;
# the second call's prompt_tokens equal cached_tokens, so the ratio is 100%.
# </details>


# ---------------------------------------------------------------------------
# CHALLENGING — "Batch with input_ids, retries, and aggregated stats"
# ---------------------------------------------------------------------------
# Title: Reproducible token-level batch with error handling
# Problem: Run a batch of prompts supplied as input_ids (so tokenizer updates
# cannot change them). For each prompt, retry up to 2 times on
# requests.RequestException. Collect (prompt_tokens, completion_tokens,
# e2e_latency) for every success and record failures separately. At the end,
# print total successes, total failures, and the median e2e_latency. Handle
# the edge case where ALL requests fail by printing a clear message and
# exiting non-zero instead of crashing on statistics.median of an empty list.
# Acceptance criteria:
#   - input is a list of input_ids lists, not strings
#   - failures are recorded, not raised
#   - median computed only when at least one success exists
#   - all-fail path prints a message and exits non-zero
#
# Starter code:
# import requests, statistics, sys
# SERVER = "http://localhost:30000/generate"
# BATCH = [[785,5658,315,3477,374], [785,5658,315,3479,374]]  # France, Germany
# # TODO: for each input_ids, retry on RequestException up to 2 times
# # TODO: collect meta_info on success, record error on failure
# # TODO: print successes, failures, median e2e_latency; exit 1 if all failed

# <details><summary>Hint</summary>
# Use try/except requests.RequestException around requests.post with timeout.
# Keep successes and failures in two lists; median needs len(successes) >= 1.
# Use input_ids (not text) in the JSON body so the prompt is token-level fixed.
# </details>

# <details><summary>Show solution</summary>
import requests
import statistics
import sys

SERVER = "http://localhost:30000/generate"
SP = {"temperature": 0, "max_new_tokens": 8}
# Token ids for "The capital of France is" and "The capital of Germany is".
BATCH = [[785, 5658, 315, 3477, 374], [785, 5658, 315, 3479, 374]]

def call_with_retry(input_ids, retries=2, timeout=10):
    err = None
    for attempt in range(retries + 1):
        try:
            r = requests.post(
                SERVER,
                json={"input_ids": input_ids, "sampling_params": SP},
                timeout=timeout,
            )
            r.raise_for_status()
            return r.json(), None
        except (requests.RequestException, ValueError) as e:
            err = str(e)
    return None, err

successes = []
failures = []
for ids in BATCH:
    data, err = call_with_retry(ids)
    if err:
        failures.append((ids, err))
        print(f"FAIL: input_ids={ids} -> {err}")
        continue
    m = data["meta_info"]
    print(f"OK: input_ids={ids} -> text={data['text'].strip()!r} "
          f"prompt_tokens={m['prompt_tokens']} "
          f"completion_tokens={m['completion_tokens']} "
          f"e2e_latency={m['e2e_latency']:.4f}s")
    successes.append((m["prompt_tokens"], m["completion_tokens"], m["e2e_latency"]))

print(f"successes: {len(successes)}, failures: {len(failures)}")
if successes:
    latencies = [s[2] for s in successes]
    print(f"median e2e_latency: {statistics.median(latencies):.4f}s")
else:
    print("ERROR: all requests failed; no stats to report")
    sys.exit(1)
# Expected output:
#   OK: input_ids=[785, 5658, 315, 3477, 374] -> text='Paris' prompt_tokens=5 completion_tokens=1 e2e_latency=0.0387s
#   OK: input_ids=[785, 5658, 315, 3479, 374] -> text='Berlin' prompt_tokens=5 completion_tokens=1 e2e_latency=0.0402s
#   successes: 2, failures: 0
#   median e2e_latency: 0.0395s
# Line-by-line:
#  - BATCH of input_ids lists: prompts fixed at the token level, reproducible.
#  - call_with_retry: wraps post in try/except, retries on transient errors.
#  - failures recorded, not raised: one bad prompt does not sink the batch.
#  - median guarded by `if successes`: avoids statistics.median([]) crash.
#  - sys.exit(1) on all-fail: loud, distinct failure instead of a silent empty summary.
# Why this works: input_ids removes tokenizer ambiguity, retries absorb
# transient network errors, and the all-fail guard turns an empty result into
# a non-zero exit a pipeline can detect.
# </details>


# =============================================================================
# SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
# =============================================================================
#
# Pitfall 1 — Expecting the chat template to be applied
#   Symptom: the model output is off-brand or "wrong" compared to the chat
#   endpoint, even with the same prompt text.
#   Cause:   /generate does NOT apply any chat template; it completes the raw
#            string you send.
#   Fix:     apply the template yourself before calling, or switch to
#            /v1/chat/completions:
#            prompt = apply_chat_template(messages)
#            requests.post(..., json={"text": prompt, ...})
#
# Pitfall 2 — Sending BOTH text and input_ids
#   Symptom: the model sees token ids you did not expect; the string is ignored.
#   Cause:   when both are present, input_ids takes precedence.
#   Fix:     send exactly one of text or input_ids per request.
#
# Pitfall 3 — Ignoring finish_reason
#   Symptom: completions look truncated mid-sentence.
#   Cause:   max_new_tokens was hit; finish_reason is "length", not "stop".
#   Fix:     check meta_info["finish_reason"]; raise max_new_tokens or add a
#            stop sequence:
#            if data["meta_info"]["finish_reason"] == "length": ...
#
# Pitfall 4 — Comparing e2e_latency to bare generation time
#   Symptom: latency numbers look 2x higher than a kernel benchmark.
#   Cause:   e2e_latency includes tokenize + cache lookup + sample + detokenize.
#   Fix:     treat e2e_latency as the client-visible budget number, and use
#            server-side /metrics for kernel-only timings.
#
# Pitfall 5 — Forgetting a request timeout
#   Symptom: a hung request blocks the whole batch forever.
#   Cause:   requests.post with no timeout waits indefinitely.
#   Fix:     always pass timeout= and retry:
#            requests.post(..., timeout=10)
#
# Debugging checklist (run in order):
#   [ ] 1. Is the server up? curl -s http://localhost:30000/health -> 200.
#   [ ] 2. Did you send exactly one of text / input_ids?
#   [ ] 3. Is response.status_code 200? If not, print response.text for the
#          error message.
#   [ ] 4. Does meta_info["finish_reason"] explain a short completion?
#   [ ] 5. Did you set timeout= and a retry on requests.post?


# =============================================================================
# SECTION 8 — CHEAT SHEET
# =============================================================================
#
# Endpoint:     POST http://localhost:30000/generate
# Body:         {"text": "...", "sampling_params": {...}}
#   or:         {"input_ids": [int, ...], "sampling_params": {...}}
# Input rule:   send exactly ONE of text / input_ids (input_ids wins if both).
#
# sampling_params knobs:
#   temperature        0 = greedy; 0.7 typical
#   top_p              1.0 = off; 0.9 typical
#   top_k              -1 = off
#   min_p              0.0 = off
#   max_new_tokens     cap on completion length
#   stop               list of stop strings
#
# Response (non-stream):
#   resp.json()["text"]                 -> completion string
#   resp.json()["meta_info"]["prompt_tokens"]
#   resp.json()["meta_info"]["completion_tokens"]
#   resp.json()["meta_info"]["cached_tokens"]    -> radix cache hit count
#   resp.json()["meta_info"]["e2e_latency"]      -> seconds, end to end
#   resp.json()["meta_info"]["finish_reason"]    -> "stop" | "length" | "stop_sequence"
#   resp.json()["meta_info"]["output_ids"]       -> generated token ids
#   resp.json()["meta_info"]["id"]               -> request id
#
# One-liner:
#   r = requests.post(URL, json={"text": P, "sampling_params": {"temperature":0,"max_new_tokens":16}}, timeout=10)
#
# Streaming: set "stream": True in the body; parse SSE chunks (learn last).
#
# References:
#   https://docs.sglang.io/docs/basic_usage/native_api
#   https://docs.sglang.io/docs/basic_usage/sampling_params


# =============================================================================
# SECTION 9 — WHAT TO LEARN NEXT
# =============================================================================
#
# 1. sampling_params in depth (top_p vs top_k vs min_p): when each truncates
#    the candidate set and how they combine for sharper or wilder outputs.
# 2. /generate with stream=True: SSE parsing for live token streaming, which
#    this card intentionally leaves for last.
# 3. Radix cache and cached_tokens: how repeated prompt prefixes are reused,
#    and how /flush_cache (Card 34) invalidates it between benchmark phases.
# 4. /v1/completions (OpenAI compat): the same generation exposed through the
#    OpenAI completions contract, useful when you need tooling compatibility.
# 5. /tokenize and /detokenize (Card 34): the companion endpoints for turning
#    text into the input_ids this card consumes and back again.
