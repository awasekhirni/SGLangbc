# =============================================================================
# CARD 36 — SGLang Tokenization Endpoints: /tokenize and /detokenize
# Category:    API - Tokenization
# Skill Level: Beginner
# =============================================================================
#
# ELI5: Convert text to token IDs and back through the server, so clients can
# count tokens or build token-level inputs without a local tokenizer.
#
# References:
#   https://docs.sglang.io/docs/basic_usage/native_api
# =============================================================================
#
# This file is a CODE documentation card. All explanatory text lives as Python
# comments. The code blocks are runnable Python using the `requests` library
# against a running SGLang server (default http://localhost:30000).


# =============================================================================
# SECTION 1 — WHAT IS TOKENIZATION? (ELI5)
# =============================================================================
#
# Imagine you write a long letter, but the mail carrier only accepts envelopes
# labeled with little numbered tags instead of whole words. Before sending the
# letter you cut it into pieces, look each piece up in a dictionary, and write
# the matching number on a tag. When the reply comes back, it is a pile of
# numbered tags, and you use the dictionary in reverse to glue the words back
# together.
#
# A language model is that mail carrier. It does not read characters or words
# directly; it reads integer token IDs. "Tokenization" is the cutting-and-
# tagging step (text -> IDs). "Detokenization" is the gluing back (IDs -> text).
# SGLang exposes both as HTTP endpoints: POST /tokenize and POST /detokenize.
#
# So in code, that means: instead of loading a heavy tokenizer library into
# every client, you send text to the server's /tokenize and get back a list of
# integers; you send integers to /detokenize and get back text. The server owns
# the dictionary, so client and model can never disagree about how text is cut.


# =============================================================================
# SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
# =============================================================================
#
# Pain point: a client wants to know how many tokens a prompt will cost before
# sending it, or wants to feed precomputed token IDs (e.g. for RL rollouts).
# Without the server endpoints, every client must load the same tokenizer the
# server uses, pin the exact revision, and stay in sync after every model
# upgrade. Mismatches silently corrupt prompts.
#
# --- BEFORE: client loads its own tokenizer -----------------------------

# from transformers import AutoTokenizer
# tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
# ids = tok("Acme Corp invoice #1042", add_special_tokens=True).input_ids
# print(len(ids))        # works, but only if this exact tokenizer revision matches
# print(ids[:5])         # the server. A mismatch means a different prompt than intended.
#
# "After" — ask the server that actually runs the model:

import requests

BASE_URL = "http://localhost:30000"

r = requests.post(f"{BASE_URL}/tokenize",
                  json={"prompt": "Acme Corp invoice #1042"},
                  timeout=10)
r.raise_for_status()
ids = r.json()["tokens"]
print(len(ids), ids[:5])   # guaranteed to match what the server will actually use
#
# What improved: the source of truth (the server) is also the tokenizer. No
# client-side dependency, no revision drift, no silent prompt corruption. The
# same endpoint also accepts chat messages with tools, so chat-template token
# counts are exact, not estimates.


# =============================================================================
# SECTION 3 — CORE MENTAL MODEL
# =============================================================================
#
# - The server is the only tokenizer that matters; /tokenize and /detokenize
#   expose it over HTTP.
# - /tokenize accepts either a raw `prompt` string OR structured `messages`
#   (chat format), and applies the chat template + special tokens accordingly.
# - /detokenize accepts a list of integer `tokens` and returns the decoded
#   text; `skip_special_tokens` controls whether template markers appear.
# - Token IDs are model-specific: Qwen2.5 IDs are not Llama IDs. Always
#   tokenize and detokenize against the same model/server.
# - Counting tokens before a request lets you budget context windows, estimate
#   cost, and truncate prompts precisely.
#
#   Text -> /tokenize -> [id, id, id, ...] -> model -> [id, id, ...] -> /detokenize -> Text
#   Client            Server (owns the tokenizer + chat template)
#
# Misconceptions corrected:
# 1. "One token == one word." False. Tokens are subword pieces; "unbelievable"
#    may be 3 tokens, "!" is usually 1, and whitespace attaches to the next
#    token. Count tokens, do not estimate from word count.
# 2. "I can reuse Llama token IDs on a Qwen server." False. IDs differ across
#    models; detokenizing Llama IDs on a Qwen server yields garbage text.
# 3. "add_generation_prompt has no effect on token count." False. When true,
#    the chat template appends the assistant header tokens, changing the count.


# =============================================================================
# SECTION 4 — APPLICATION SCENARIOS (AT LEAST 3)
# =============================================================================

# -----------------------------------------------------------------------------
# Scenario 4.1 — Counting prompt tokens before sending a request (Acme billing)
# Problem: Acme Corp's billing bot truncates long invoices to fit a 4096-token
# context window. Guessing the token count from characters causes either silent
# truncation mid-field or wasted headroom.
# Why it fits: /tokenize returns the exact IDs the server would consume, so the
# client can decide how much to keep with no model dependency.
# -----------------------------------------------------------------------------
def count_prompt_tokens(prompt: str) -> int:
    """Return the exact token count the server will use for `prompt`."""
    resp = requests.post(
        f"{BASE_URL}/tokenize",
        json={"prompt": prompt, "add_special_tokens": True},
        timeout=10,
    )
    resp.raise_for_status()
    return len(resp.json()["tokens"])

invoice_text = (
    "Acme Corp invoice #1042, dated 2026-12-08. "
    "Line items: 12x widget @ $4.50, 3x gadget @ $22.00, freight $18.75. "
    "Subtotal $126.75, tax $10.14, total due $136.89. Terms: net 30."
)
n_tokens = count_prompt_tokens(invoice_text)
print(f"invoice token count = {n_tokens}")
# Expected output (model-dependent, illustrative):
# invoice token count = 64

budget = 2048
if n_tokens > budget:
    print("prompt exceeds budget, need to summarize invoice lines first")
else:
    print(f"safe to send; {budget - n_tokens} tokens of headroom remain")
# Expected output:
# safe to send; 1984 tokens of headroom remain

# -----------------------------------------------------------------------------
# Scenario 4.2 — Building token-level inputs for RL code (logistics rollout)
# Problem: A reinforcement-learning trainer needs `input_ids` arrays for offline
# rollouts over a logistics dataset, without instantiating a tokenizer in every
# worker process.
# Why it fits: /tokenize returns the raw IDs the model consumes, so workers
# call one HTTP endpoint instead of loading a multi-gigabyte tokenizer.
# -----------------------------------------------------------------------------
def tokenize_batch(prompts):
    """Tokenize several prompts in one call each (server is the source of truth)."""
    all_ids = []
    for prompt in prompts:
        resp = requests.post(
            f"{BASE_URL}/tokenize",
            json={"prompt": prompt, "add_special_tokens": True},
            timeout=10,
        )
        resp.raise_for_status()
        all_ids.append(resp.json()["tokens"])
    return all_ids

logistics_prompts = [
    "Route 12 packages from warehouse DC-East to ZIP 30303 by 2026-12-10.",
    "Allocate driver A-7 to load L-5531; ETA 14:30; fuel budget $62.00.",
    "Reschedule shipment S-9182: weather delay, new window 2026-12-09.",
]
rollout_input_ids = tokenize_batch(logistics_prompts)
for prompt, ids in zip(logistics_prompts, rollout_input_ids):
    print(f"{len(ids):4d} tokens  | {prompt[:40]}...")
# Expected output (illustrative):
#   23 tokens  | Route 12 packages from warehouse DC-Eas...
#   21 tokens  | Allocate driver A-7 to load L-5531; ETA...
#   22 tokens  | Reschedule shipment S-9182: weather del...

# -----------------------------------------------------------------------------
# Scenario 4.3 — Verifying chat template application (medical intake)
# Problem: A clinic's intake assistant wraps patient messages in a chat template
# before generation. The team needs to confirm the template renders the system,
# user, and assistant-header tokens exactly as expected.
# Why it fits: /tokenize accepts `messages`, `add_generation_prompt`, and
# `chat_template_kwargs`, so it returns the literal IDs the chat-formatted
# request would use — exposing template mistakes (missing role tags, doubled
# headers) before any generation runs.
# -----------------------------------------------------------------------------
def verify_chat_template(messages, add_generation_prompt=True):
    """Tokenize a chat-formatted request and show the detokenized round-trip."""
    tok_resp = requests.post(
        f"{BASE_URL}/tokenize",
        json={
            "messages": messages,
            "add_generation_prompt": add_generation_prompt,
        },
        timeout=10,
    )
    tok_resp.raise_for_status()
    tokens = tok_resp.json()["tokens"]

    det_resp = requests.post(
        f"{BASE_URL}/detokenize",
        json={"tokens": tokens, "skip_special_tokens": False},
        timeout=10,
    )
    det_resp.raise_for_status()
    round_trip = det_resp.json()["text"]
    return tokens, round_trip

intake_messages = [
    {"role": "system", "content": "You are a triage assistant for Riverside Clinic."},
    {"role": "user", "content": "Patient: 54yo, chest tightness, onset 2h ago."},
]
tokens, rendered = verify_chat_template(intake_messages, add_generation_prompt=True)
print(f"chat-formatted token count = {len(tokens)}")
print("--- rendered template (special tokens visible) ---")
print(rendered)
# Expected output (Qwen-style template, illustrative):
# chat-formatted token count = 35
# --- rendered template (special tokens visible) ---
# <|im_start|>system
# You are a triage assistant for Riverside Clinic.<|im_end|>
# <|im_start|>user
# Patient: 54yo, chest tightness, onset 2h ago.<|im_end|>
# <|im_start|>assistant


# =============================================================================
# SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
# =============================================================================

# Step 1 — Minimal: tokenize a plain prompt and print the IDs.
def step1_minimal():
    resp = requests.post(f"{BASE_URL}/tokenize", json={"prompt": "Hello world"})
    print(resp.json())
# What changed: nothing extra — the bare minimum call. This establishes the
# contract: a JSON body with `prompt`, a JSON response with `tokens`.
# Run: step1_minimal()
# Expected output: {'tokens': [9707, 1917], ...}   # IDs are model-specific
# Predict before you run: will "Hello world" be 2 tokens or 3? (Whitespace
# usually attaches to the following token, so typically 2 for many BPE models.)

# Step 2 — Edge A: count tokens and guard against a context-budget overflow.
def step2_budget_guard(prompt, budget=2048):
    resp = requests.post(f"{BASE_URL}/tokenize", json={"prompt": prompt})
    resp.raise_for_status()
    n = len(resp.json()["tokens"])
    if n > budget:
        raise ValueError(f"prompt {n} tokens exceeds budget {budget}")
    return n
# What changed: added error handling, raise_for_status, and a budget check.
# Why: production callers must fail loudly instead of silently truncating.
# Run: step2_budget_guard("Acme Corp invoice #1042 ...", budget=32)
# Expected output: ValueError: prompt 64 tokens exceeds budget 32
# Predict before you run: if the server is down, does raise_for_status fire?
# (Yes — a ConnectionError is raised first; raise_for_status only covers 4xx/5xx.)

# Step 3 — Edge B: round-trip detokenize with skip_special_tokens toggled.
def step3_round_trip(text):
    t = requests.post(f"{BASE_URL}/tokenize", json={"prompt": text}).json()["tokens"]
    with_special = requests.post(
        f"{BASE_URL}/detokenize", json={"tokens": t, "skip_special_tokens": False}
    ).json()["text"]
    without_special = requests.post(
        f"{BASE_URL}/detokenize", json={"tokens": t, "skip_special_tokens": True}
    ).json()["text"]
    return with_special, without_special
# What changed: added the reverse direction and the skip_special_tokens flag.
# Why: detokenizing model output usually wants special tokens stripped; round-
# tripping raw prompts should preserve them so you can audit the template.
# Run: print(step3_round_trip("Acme Corp invoice #1042"))
# Expected output: ('Acme Corp invoice #1042', 'Acme Corp invoice #1042')
# Predict before you run: will the two strings ever differ for a plain prompt?
# (No — special tokens only appear when the prompt or template adds them.)

# Step 4 — Harden: full helper with retries, timeouts, and typed result.
import time

def tokenize(prompt, add_special_tokens=True, retries=3, timeout=10):
    last_error = None
    for attempt in range(retries):
        try:
            resp = requests.post(
                f"{BASE_URL}/tokenize",
                json={"prompt": prompt, "add_special_tokens": add_special_tokens},
                timeout=timeout,
            )
            resp.raise_for_status()
            return resp.json()["tokens"]
        except requests.RequestException as err:
            last_error = err
            time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"tokenize failed after {retries} attempts: {last_error}")
# What changed: retries with backoff, a single timeout, a typed list return.
# Why: network blips and brief server restarts should not crash the client.
# Run: print(len(tokenize("Acme Corp invoice #1042")))
# Expected output: 64
# Predict before you run: with retries=3 and a 0.5s backoff, what is the
# worst-case added latency before failure? (0.5 + 1.0 + 1.5 = 3.0s.)


# =============================================================================
# SECTION 6 — EXERCISES (EXACTLY 3) + SOLUTIONS
# =============================================================================

# ---- Exercise 1 (Easy) ----
# Title: Token budget reporter
# Acceptance criteria: write `report_budget(text, budget)` that returns a dict
# {"tokens": n, "within_budget": bool, "headroom": budget - n} using /tokenize.
# Starter code:
# def report_budget(text, budget):
#     # TODO: call /tokenize, compute the three fields, return the dict
#     pass
#
# # <details><summary>Hint</summary>
# # Use requests.post(BASE_URL + "/tokenize", json={"prompt": text}) and read
# # resp.json()["tokens"]; len() gives the count.
# # </details>
#
# # <details><summary>Hint</summary>
# # Always call resp.raise_for_status() before reading json, so a 500 turns into
# # a clear exception instead of a KeyError on the missing "tokens" key.
# # </details>
#
# # <details><summary>Show solution</summary>
# def report_budget(text, budget):
#     resp = requests.post(f"{BASE_URL}/tokenize", json={"prompt": text}, timeout=10)
#     resp.raise_for_status()
#     n = len(resp.json()["tokens"])
#     return {"tokens": n, "within_budget": n <= budget, "headroom": budget - n}
#
# result = report_budget("Acme Corp invoice #1042 dated 2026-12-08.", budget=32)
# print(result)
# # Expected output: {'tokens': 14, 'within_budget': False, 'headroom': 18}
# # Why this works: the server returns the exact IDs the model would consume;
# # len() is the authoritative count; the boolean and headroom are pure
# # arithmetic on that count. No client-side tokenizer needed.
# # </details>

# ---- Exercise 2 (Medium) ----
# Title: Chat-template token delta
# Acceptance criteria: write `chat_template_delta(messages)` that returns the
# token count with add_generation_prompt=True minus the count with it False,
# for the same messages. This quantifies the cost of the assistant header.
# Starter code:
# def chat_template_delta(messages):
#     # TODO: POST /tokenize twice with add_generation_prompt True then False,
#     #       return the difference of the token counts.
#     pass
#
# # <details><summary>Hint</summary>
# # The body is {"messages": messages, "add_generation_prompt": True} (then False).
# # Both calls share everything else.
# # </details>
#
# # <details><summary>Hint</summary>
# # The delta is usually a small positive number (the "<|im_start|>assistant"
# # header tokens). If it is zero or negative, the template likely has no
# # generation prompt, which is itself useful information.
# # </details>
#
# # <details><summary>Show solution</summary>
# def chat_template_delta(messages):
#     def count(add_gen):
#         resp = requests.post(
#             f"{BASE_URL}/tokenize",
#             json={"messages": messages, "add_generation_prompt": add_gen},
#             timeout=10,
#         )
#         resp.raise_for_status()
#         return len(resp.json()["tokens"])
#     return count(True) - count(False)
#
# msgs = [{"role": "user", "content": "Summarize Acme Corp's Q3 results."}]
# print(chat_template_delta(msgs))
# # Expected output: 2   (the "<|im_start|>assistant" header is typically 2 tokens)
# # Why this works: the only variable between the two calls is the flag, so the
# # difference isolates exactly the tokens the chat template appends for the
# # generation prompt. Useful for budgeting assistant-prefix overhead.
# # </details>

# ---- Exercise 3 (Challenging) ----
# Title: Safe detokenize with model-mismatch guard
# Acceptance criteria: write `safe_detokenize(tokens, expected_prefix)` that
# detokenizes `tokens` and raises ValueError unless the decoded text starts with
# `expected_prefix`. This guards against feeding IDs from the wrong model.
# Starter code:
# def safe_detokenize(tokens, expected_prefix):
#     # TODO: POST /detokenize, check the result starts with expected_prefix,
#     #       raise ValueError on mismatch, otherwise return the text.
#     pass
#
# # <details><summary>Hint</summary>
# # Use skip_special_tokens=True so template markers do not prefix the text and
# # confuse the startswith check.
# # </details>
#
# # <details><summary>Hint</summary>
# # A model mismatch often produces unreadable text or the wrong language very
# # early, so an expected_prefix check on the first few words catches it fast.
# # </details>
#
# # <details><summary>Show solution</summary>
# def safe_detokenize(tokens, expected_prefix):
#     resp = requests.post(
#         f"{BASE_URL}/detokenize",
#         json={"tokens": tokens, "skip_special_tokens": True},
#         timeout=10,
#     )
#     resp.raise_for_status()
#     text = resp.json()["text"]
#     if not text.startswith(expected_prefix):
#         raise ValueError(
#             f"detokenized text does not start with {expected_prefix!r}: {text[:40]!r}"
#         )
#     return text
#
# # First tokenize a known string on the correct server, then detokenize safely.
# known = "Acme Corp invoice #1042"
# ids = requests.post(f"{BASE_URL}/tokenize", json={"prompt": known}).json()["tokens"]
# print(safe_detokenize(ids, expected_prefix="Acme Corp"))
# # Expected output: Acme Corp invoice #1042
# # Why this works: round-tripping through the same server guarantees the prefix
# # matches. If `ids` came from a different model, the decoded text would not
# # start with "Acme Corp" and the ValueError would surface the mismatch before
# # the bad text reached downstream logic.
# # </details>


# =============================================================================
# SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
# =============================================================================
#
# Pitfall 1 — Symptom: KeyError 'tokens' when reading resp.json().
#            Cause: server returned an error JSON (e.g. {"error": "..."}).
#            Fix: call resp.raise_for_status() first.
#   resp = requests.post(f"{BASE_URL}/tokenize", json={"prompt": text})
#   resp.raise_for_status()
#   tokens = resp.json()["tokens"]
#
# Pitfall 2 — Symptom: detokenized text is garbage / wrong language.
#            Cause: token IDs came from a different model than this server.
#            Fix: tokenize and detokenize on the same server; never hardcode IDs.
#
# Pitfall 3 — Symptom: chat token count lower than expected.
#            Cause: add_generation_prompt defaulted to False, omitting the
#                   assistant header.
#            Fix: pass add_generation_prompt=True when you want generation.
#   requests.post(f"{BASE_URL}/tokenize",
#                 json={"messages": msgs, "add_generation_prompt": True})
#
# Pitfall 4 — Symptom: round-trip text has stray <|im_start|> markers.
#            Cause: skip_special_tokens=False on a detokenize meant for display.
#            Fix: set skip_special_tokens=True for user-facing output.
#
# Pitfall 5 — Symptom: client hangs forever on a cold-starting server.
#            Cause: no timeout on requests.post.
#            Fix: always pass timeout=10 (or your SLA).
#
# Debugging checklist:
# 1. curl -s http://localhost:30000/health returns ok?
# 2. resp.status_code is 200 and resp.raise_for_status() does not raise?
# 3. The prompt field is named exactly "prompt" (not "text" or "input")?
# 4. For chat, messages is a list of {"role","content"} dicts?
# 5. The same server/model tokenized and detokenized the IDs?


# =============================================================================
# SECTION 8 — CHEAT SHEET
# =============================================================================
#
# POST /tokenize
#   {"prompt": str}                                  -> {"tokens": [int]}
#   {"prompt": str, "add_special_tokens": bool}      -> {"tokens": [int]}
#   {"messages": [...], "add_generation_prompt": bool,
#    "chat_template_kwargs": {...}}                  -> {"tokens": [int]}
# POST /detokenize
#   {"tokens": [int], "skip_special_tokens": bool}   -> {"text": str}
# Always: resp.raise_for_status(); pass timeout=; reuse the same server.
# Token count = len(resp.json()["tokens"]).
# add_generation_prompt=True appends the assistant header (chat format only).
# skip_special_tokens=True strips <|im_start|>/<|im_end|> for display.


# =============================================================================
# SECTION 9 — WHAT TO LEARN NEXT
# =============================================================================
#
# - /generate and /v1/chat/completions: feed the tokenized IDs back as
#   input_ids for full control over prompt construction.
# - RadixAttention prefix caching: tokenized prefixes are reused across
#   requests, so identical prompt prefixes cost one tokenization, not many.
# - Chat templates and chat_template_kwargs: customize how messages become
#   tokens (e.g., tool-call formatting, system-prompt overrides).
# - Constrained decoding (regex / JSON / choices): constrain the tokens the
#   model emits after your tokenized prompt, guaranteeing structured output.
# - Streaming /v1/chat/completions: detokenize incrementally as tokens arrive
#   for low-latency UIs.
