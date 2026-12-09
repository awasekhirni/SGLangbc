# =============================================================================
# CARD 6 — SGLang OpenAI-Compatible API (Chat Completions)
# Category: API - Compatibility
# Skill Level: Beginner
# Reference: https://docs.sglang.io/docs/get-started/quickstart
# =============================================================================
# Purpose: Use SGLang through the OpenAI Chat Completions API, including
# streaming, temperature control, and multiple messages.

# =============================================================================
# SECTION 1 — WHAT IS THE OPENAI-COMPATIBLE API? (ELI5)
# =============================================================================
# Imagine you always order coffee the same way: "one large latte with oat
# milk." You know the menu, the cup sizes, and the exact words to use. Now a
# new shop opens on your street — SGLang Coffee — and you worry you must
# learn a whole new menu and a new way to order.
#
# Good news: SGLang Coffee prints its menu in the EXACT same format as your
# usual shop. Same cup sizes, same words, same order pad. The only thing that
# changes is the address above the door. You walk to the new address, say the
# same words, and a different machine in the back brews your coffee.
#
# The OpenAI-compatible API is that shared menu format. SGLang speaks the same
# "Chat Completions" language as OpenAI, so the Python code you already wrote
# for OpenAI keeps working — you change only the address (base_url) and the
# key (api_key, which SGLang ignores by default but the client library
# requires to be present).
#
# Streaming, temperature, multiple messages, even tool calls — all the menu
# items you already know — work the same way, because the request and the
# response follow the same shape on both sides of the counter.
#
# So in code, that means: reuse your existing OpenAI client code, point
# base_url at your SGLang server, and the rest of your application stays
# untouched.

# =============================================================================
# SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
# =============================================================================
# Without an OpenAI-compatible surface, every model server invents its own
# request shape. Teams that built dashboards, support bots, and RAG pipelines
# against the OpenAI SDK would have to rewrite every HTTP call, every response
# parser, and every streaming loop to switch to a self-hosted open model, and
# the new code would share none of the ecosystem's tooling.
#
# BEFORE — a hand-rolled SGLang-native client that breaks the moment the
# internal payload schema shifts, and that shares none of the middleware built
# for the OpenAI ecosystem:

# import requests
# resp = requests.post(
#     "http://localhost:30000/generate",
#     json={
#         "text": "Explain quantum computing in one sentence.",
#         "sampling_params": {"temperature": 0.7},
#     },
# )
# data = resp.json()
# print(data["text"])  # field name is SGLang-specific, not portable

# AFTER — the same goal through the OpenAI Chat Completions API, which works
# against both OpenAI's hosted service and your SGLang server with a one-line
# base_url change:

from openai import OpenAI

# Point the standard OpenAI client at the SGLang server. api_key is required
# by the client library but SGLang ignores its value; "EMPTY" is the common
# placeholder used in the SGLang docs.
client = OpenAI(base_url="http://localhost:30000/v1", api_key="EMPTY")

completion = client.chat.completions.create(
    model="Qwen/Qwen2.5-7B-Instruct",  # must match the --model-path SGLang loaded
    messages=[{"role": "user", "content": "Explain quantum computing in one sentence."}],
)
print(completion.choices[0].message.content)

# What improved: the request and response shapes are now a widely supported
# standard, so the same client code targets either backend, streaming works
# out of the box, and existing middleware (logging, retry, cost tracking)
# written for the OpenAI SDK keeps working without modification.

# =============================================================================
# SECTION 3 — CORE MENTAL MODEL
# =============================================================================
# - The OpenAI Chat Completions API is a contract: a JSON request with
#   `model`, `messages`, and optional parameters, and a JSON response with a
#   `choices` array. SGLang implements the server side of that contract.
# - `base_url` selects the backend. Point it at "https://api.openai.com/v1"
#   for OpenAI, or "http://localhost:30000/v1" for your SGLang server. The
#   client code is identical otherwise.
# - `api_key` is required by the client library, but SGLang ignores its value
#   unless you launched the server with --api-key; "EMPTY" is a safe default.
# - `model` names the model SGLang loaded at launch (the --model-path
#   argument). It is a string match against what is already in memory, not a
#   download trigger.
# - Streaming (stream=True) returns an iterator of delta chunks; each chunk
#   carries only the NEW tokens since the last chunk, not the full message.
#
# Internal flow:
#
#   your app  -->  OpenAI Python SDK  -->  HTTP POST /v1/chat/completions
#                                                     |
#                                                     v
#                                     SGLang HTTP server (port 30000)
#                                                     |
#                                                     v
#                                       scheduler + KV cache + model
#                                                     |
#                                                     v
#                              JSON response (or SSE chunks if streaming)
#
# Common misconceptions:
# 1) "I need to install a special SGLang client." Wrong — the standard `openai`
#    PyPI package is the client. SGLang only ships the server.
# 2) "model must be a HuggingFace ID the server downloads at request time."
#    Wrong — it must match what SGLang already loaded at launch; nothing is
#    downloaded when the request arrives.
# 3) "Streaming needs a different endpoint." Wrong — same /v1/chat/completions
#    endpoint, just pass stream=True and iterate the returned object.

# =============================================================================
# SECTION 4 — APPLICATION SCENARIOS
# =============================================================================

# -----------------------------------------------------------------------------
# Scenario 1 — Web/API: migrate Acme Corp's support chatbot to self-hosted
# -----------------------------------------------------------------------------
# Problem: Acme's helpdesk chatbot was built against the OpenAI SDK and is now
# expensive to run. The team wants to move it to a self-hosted Qwen model on a
# GPU box they already own, without rewriting the chat logic or the multi-turn
# message handling.
# Why this concept fits: the OpenAI-compatible surface means the existing
# client.chat.completions.create call works unchanged after a base_url swap,
# including multi-turn messages and temperature control.

from openai import OpenAI

# Reuse the existing client constructor; only base_url and api_key change.
acme_client = OpenAI(base_url="http://localhost:30000/v1", api_key="EMPTY")

# A multi-turn support conversation: system persona + prior user/assistant
# turns + the new user message. The shape is identical to the OpenAI version.
messages = [
    {"role": "system", "content": "You are Acme's helpdesk bot. Answer in under 40 words."},
    {"role": "user", "content": "My invoice INV-22047 was charged twice."},
    {"role": "assistant", "content": "I see a duplicate charge on INV-22047. I can open a refund ticket."},
    {"role": "user", "content": "Yes please, how long will the refund take?"},
]

reply = acme_client.chat.completions.create(
    model="Qwen/Qwen2.5-7B-Instruct",
    messages=messages,
    temperature=0.4,   # lower temperature => steadier, more predictable answers
    max_tokens=80,
)
print(reply.choices[0].message.content)

# Expected output (illustrative):
# Refunds on duplicate charges typically post within 3-5 business days once
# the ticket is approved. I have opened ticket REF-9912 for you.

# -----------------------------------------------------------------------------
# Scenario 2 — Data processing: streaming summarizer for patient intake records
# -----------------------------------------------------------------------------
# Problem: A clinic batches 200 patient intake notes per night into one-line
# summaries for the morning handover. Each note is long, so the team wants the
# summary to start printing as soon as the first tokens arrive rather than
# waiting for the whole response, to keep the operator engaged during the run.
# Why this concept fits: stream=True yields delta chunks through the same
# OpenAI client, so the data pipeline gets live output with no extra library.

from openai import OpenAI

clinic_client = OpenAI(base_url="http://localhost:30000/v1", api_key="EMPTY")

def stream_summary(note: str) -> str:
    """Summarize one intake note, printing tokens as they arrive."""
    stream = clinic_client.chat.completions.create(
        model="Qwen/Qwen2.5-7B-Instruct",
        messages=[
            {"role": "system", "content": "Summarize the intake note in one sentence for the handover."},
            {"role": "user", "content": note},
        ],
        temperature=0.2,
        stream=True,  # request a streaming response (SSE chunks)
    )
    collected = []
    for chunk in stream:
        # delta.content is None on the first/last chunk; guard with `or ""`.
        delta = chunk.choices[0].delta.content or ""
        print(delta, end="", flush=True)  # live output
        collected.append(delta)
    print()  # newline after the streamed line
    return "".join(collected)

intake_notes = [
    "Patient: J. Rivera, 54. Reports chest tightness starting at 08:00, no "
    "radiation, denies diaphoresis. BP 146/92, HR 88, SpO2 97% on room air.",
    "Patient: M. Okafor, 31. Twisted right ankle playing football, unable to "
    "bear weight. Swelling over lateral malleolus, no deformity, pulses intact.",
]

for note in intake_notes:
    stream_summary(note)

# Expected output (illustrative, streamed token-by-token):
# 54-year-old Rivera reports morning chest tightness with elevated BP; cardiac
# 31-year-old Okafor presents with a non-weight-bearing right ankle sprain.

# -----------------------------------------------------------------------------
# Scenario 3 — CLI/automation: draft release notes from the git log
# -----------------------------------------------------------------------------
# Problem: The platform team releases weekly and wants a draft of release notes
# generated from the merged commit messages of the week, runnable as a CLI one
# liner in the deploy script. They already have the OpenAI SDK installed.
# Why this concept fits: a non-streaming completion against the SGLang server
# fits straight into a shell pipeline with no new dependencies.

import subprocess
from openai import OpenAI

cli_client = OpenAI(base_url="http://localhost:30000/v1", api_key="EMPTY")

def draft_release_notes(since: str = "HEAD~10") -> str:
    # Collect the merged commit subjects since the given ref.
    log = subprocess.run(
        ["git", "log", "--pretty=format:%s", since],
        capture_output=True, text=True, check=True,
    ).stdout
    completion = cli_client.chat.completions.create(
        model="Qwen/Qwen2.5-7B-Instruct",
        messages=[
            {"role": "system", "content": "Write concise release notes grouped by Features, Fixes, Chores."},
            {"role": "user", "content": f"Merged commits this week:\n{log}"},
        ],
        temperature=0.3,
        max_tokens=300,
    )
    return completion.choices[0].message.content

print(draft_release_notes("HEAD~10"))

# Expected output (illustrative):
# Features
#  - Added CSV export for the inventory dashboard.
# Fixes
#  - Resolved the 10k-row export timeout.
# Chores
#  - Bumped auth library to 2.4.1.

# =============================================================================
# SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
# =============================================================================
# We build an Acme support-bot helper incrementally: single reply, then system
# persona + temperature, then streaming, then retry on transient errors.

# -----------------------------------------------------------------------------
# Step 1 — minimal working version
# -----------------------------------------------------------------------------
# Goal: send one user message and print the reply.
from openai import OpenAI

client = OpenAI(base_url="http://localhost:30000/v1", api_key="EMPTY")

resp = client.chat.completions.create(
    model="Qwen/Qwen2.5-7B-Instruct",
    messages=[{"role": "user", "content": "How do I reset my Acme password?"}],
)
print(resp.choices[0].message.content)
# What changed: minimal wiring — one client, one create call, one print.
# Why: establish the baseline request/response cycle before adding features.
# Run: python card06_*.py   Expected: a short paragraph answering the question.
# Predict before you run: what happens if base_url omits the trailing /v1?
# (Answered in Step 4 / Section 7: the request 404s against the wrong path.)

# -----------------------------------------------------------------------------
# Step 2 — add feature A: system persona + temperature
# -----------------------------------------------------------------------------
# Goal: steer tone with a system message and make answers steadier.
client = OpenAI(base_url="http://localhost:30000/v1", api_key="EMPTY")

messages = [
    {"role": "system", "content": "You are Acme's helpdesk bot. Be concise and friendly, under 40 words."},
    {"role": "user", "content": "How do I reset my Acme password?"},
]
resp = client.chat.completions.create(
    model="Qwen/Qwen2.5-7B-Instruct",
    messages=messages,
    temperature=0.4,   # 0.0 deterministic-ish; 0.4 steadier but still natural
    max_tokens=80,
)
print(resp.choices[0].message.content)
# What changed: added a system message and temperature/max_tokens.
# Why: persona and sampling params are the most common production knobs.
# Run: same command. Expected: a concise, friendly answer in under 40 words.
# Predict: will temperature=0.0 make every run byte-identical? Almost — greedy
# decoding is deterministic, but tiny numerical differences can still flip a
# token at a tie, so treat it as "very stable", not "guaranteed identical".

# -----------------------------------------------------------------------------
# Step 3 — add feature B: streaming
# -----------------------------------------------------------------------------
# Goal: print tokens as they arrive instead of waiting for the full reply.
client = OpenAI(base_url="http://localhost:30000/v1", api_key="EMPTY")

messages = [
    {"role": "system", "content": "You are Acme's helpdesk bot. Be concise and friendly, under 40 words."},
    {"role": "user", "content": "How do I reset my Acme password?"},
]
stream = client.chat.completions.create(
    model="Qwen/Qwen2.5-7B-Instruct",
    messages=messages,
    temperature=0.4,
    stream=True,  # switch to Server-Sent Events streaming
)
for chunk in stream:
    # The first and last chunks often carry no text (role/finish metadata),
    # so coerce None to "" to avoid printing the string "None".
    print(chunk.choices[0].delta.content or "", end="", flush=True)
print()
# What changed: stream=True and a per-chunk print loop.
# Why: live output improves perceived latency for long answers.
# Run: same command. Expected: the answer typed out token-by-token, then a newline.
# Predict: is chunk.choices[0].delta.content ever None mid-stream? Yes — the
# first chunk usually carries only the role, and the last carries finish_reason.

# -----------------------------------------------------------------------------
# Step 4 — refactor / harden: retry on transient errors + input validation
# -----------------------------------------------------------------------------
# Goal: validate the message list, retry once on a connection error, and keep
# a running conversation history.
import time
from openai import OpenAI, APIConnectionError

client = OpenAI(base_url="http://localhost:30000/v1", api_key="EMPTY")

def chat(history: list[dict], user_text: str, retries: int = 2) -> str:
    # Validate inputs before any network call.
    if not user_text.strip():
        raise ValueError("user_text must not be empty")
    if not isinstance(history, list):
        raise TypeError("history must be a list of message dicts")
    history = [*history, {"role": "user", "content": user_text}]
    last_err = None
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model="Qwen/Qwen2.5-7B-Instruct",
                messages=history,
                temperature=0.4,
                max_tokens=80,
            )
            answer = resp.choices[0].message.content
            history.append({"role": "assistant", "content": answer})  # keep turn
            return answer
        except APIConnectionError as exc:  # server down / network blip
            last_err = exc
            time.sleep(0.5 * (attempt + 1))  # tiny linear backoff
    raise RuntimeError(f"SGLang unreachable after {retries} attempts: {last_err}")

conversation = [{"role": "system", "content": "You are Acme's helpdesk bot. Be concise and friendly, under 40 words."}]
print(chat(conversation, "How do I reset my Acme password?"))
print(chat(conversation, "Will that log me out of other devices?"))
# What changed: validation, retry with backoff, and an appended assistant turn
# so the history stays coherent across calls.
# Why: production callers must not crash on a transient network blip, and a
# coherent history is required for real multi-turn chat.
# Answer to the Step-1 prediction: a missing /v1 in base_url sends the request
# to the wrong path and the server returns 404; the trailing /v1 is required.
# Run: python card06_*.py   Expected: two coherent answers, second referencing
# the first, or a clear RuntimeError if the server is down.

# =============================================================================
# SECTION 6 — EXERCISES (EXACTLY 3) + SOLUTIONS
# =============================================================================

# -----------------------------------------------------------------------------
# Exercise 1 (EASY) — Single-turn completion with temperature control
# -----------------------------------------------------------------------------
# Title: Draft a one-line product tagline
# Problem: Acme's marketing team wants a one-line tagline for the "Acme
# Wireless Ergonomic Mouse". Write a script that calls the SGLang server through
# the OpenAI client with temperature=0.2 and prints exactly one tagline.
# Acceptance criteria:
#   - uses OpenAI(base_url="http://localhost:30000/v1", api_key="EMPTY")
#   - passes temperature=0.2 and a single user message
#   - prints only the model's reply text
#
# Starter code:
# from openai import OpenAI
# client = OpenAI(base_url="http://localhost:30000/v1", api_key="EMPTY")
# # TODO: call client.chat.completions.create with model, messages, temperature
# # TODO: print the reply text from choices[0].message.content
#
# # <details><summary>Hint</summary>
# # Hint 1: model must match the --model-path the server launched with.
# # Hint 2: messages is a list with one {"role":"user","content":...} dict.
# # Hint 3: the reply text lives at resp.choices[0].message.content.
# # </details>

# <details><summary>Show solution</summary>
from openai import OpenAI

client = OpenAI(base_url="http://localhost:30000/v1", api_key="EMPTY")
resp = client.chat.completions.create(
    model="Qwen/Qwen2.5-7B-Instruct",
    messages=[{"role": "user", "content": "Write a one-line tagline for the Acme Wireless Ergonomic Mouse."}],
    temperature=0.2,
    max_tokens=40,
)
print(resp.choices[0].message.content)
# Expected output: Comfort that clicks — all day, every day.
# Line-by-line:
#  - client = OpenAI(...): point the standard SDK at the SGLang server.
#  - model: must equal the --model-path the server loaded at launch.
#  - messages: a single user turn is enough for a one-shot tagline.
#  - temperature=0.2: low sampling keeps the tagline on-brand and repeatable.
#  - choices[0].message.content: the assistant's text from the first choice.
# Why this works: the SGLang server implements the Chat Completions contract,
# so the request and response shapes are identical to a hosted OpenAI call;
# only base_url and api_key differ.
# </details>

# -----------------------------------------------------------------------------
# Exercise 2 (MEDIUM) — Two-turn conversation with system + history
# -----------------------------------------------------------------------------
# Title: Continue a support conversation
# Problem: Build a two-turn Acme support conversation. Turn 1 asks how to
# invite teammates; turn 2 (given the assistant's turn-1 answer in history)
# asks whether invitees need an Acme account. Print only the turn-2 answer.
# Acceptance criteria:
#   - messages array contains: system, user, assistant, user (4 entries)
#   - the assistant turn-1 entry is a realistic answer you supply as a string
#   - only the turn-2 assistant reply is printed
#
# Starter code:
# from openai import OpenAI
# client = OpenAI(base_url="http://localhost:30000/v1", api_key="EMPTY")
# messages = [
#     {"role": "system", "content": "You are Acme's helpdesk bot. Be concise."},
#     {"role": "user", "content": "How do I invite teammates?"},
#     # TODO: add an assistant turn with a realistic answer
#     # TODO: add a second user turn asking if invitees need an Acme account
# ]
# # TODO: create the completion and print only choices[0].message.content
#
# # <details><summary>Hint</summary>
# # Hint 1: the assistant entry uses {"role":"assistant","content":"..."}.
# # Hint 2: keep the full 4-entry messages list in one create() call.
# # Hint 3: the model uses the prior assistant turn as context for turn 2.
# # </details>

# <details><summary>Show solution</summary>
from openai import OpenAI

client = OpenAI(base_url="http://localhost:30000/v1", api_key="EMPTY")
messages = [
    {"role": "system", "content": "You are Acme's helpdesk bot. Be concise and friendly, under 40 words."},
    {"role": "user", "content": "How do I invite teammates to my Acme workspace?"},
    {"role": "assistant", "content": "Go to Settings > Team > Invite Members, paste emails, and click Send."},
    {"role": "user", "content": "Do invitees need an Acme account before they can join?"},
]
resp = client.chat.completions.create(
    model="Qwen/Qwen2.5-7B-Instruct",
    messages=messages,
    temperature=0.4,
    max_tokens=60,
)
print(resp.choices[0].message.content)
# Expected output: No — invitees create an account when they accept the invite.
# Line-by-line:
#  - system: sets the persona and length budget.
#  - user/assistant/user: a real two-turn exchange with the prior answer inline.
#  - temperature=0.4: steady but natural.
#  - only choices[0].message.content is printed, per the acceptance criteria.
# Why this works: the Chat Completions API takes the whole message array as
# context, so the model reads its own prior answer and answers turn 2 coherently
# without any session state on the server.
# </details>

# -----------------------------------------------------------------------------
# Exercise 3 (CHALLENGING) — Streaming summarizer with empty-delta + error guard
# -----------------------------------------------------------------------------
# Title: Robust streaming summarizer for intake notes
# Problem: Write stream_summary(note) that streams a one-sentence summary of a
# patient intake note, handles empty delta.content chunks without printing
# "None", and falls back to a non-streaming retry on a connection error. Edge
# cases to handle: empty note (raise ValueError), and a server that drops the
# stream mid-way (retry once non-streaming).
# Acceptance criteria:
#   - empty note raises ValueError before any network call
#   - delta.content is None never prints "None"
#   - on APIConnectionError during streaming, retries once with stream=False
#   - returns the full joined text
#
# Starter code:
# from openai import OpenAI, APIConnectionError
# client = OpenAI(base_url="http://localhost:30000/v1", api_key="EMPTY")
# def stream_summary(note: str) -> str:
#     # TODO: raise ValueError if note is empty
#     # TODO: try a streaming create; guard delta None; join text
#     # TODO: on APIConnectionError, retry once with stream=False
#     ...
#
# # <details><summary>Hint</summary>
# # Hint 1: `delta = chunk.choices[0].delta.content or ""` coerces None to "".
# # Hint 2: wrap the streaming loop in try/except APIConnectionError.
# # Hint 3: in the except branch, call create again with stream=False and read
# # choices[0].message.content directly.
# # </details>

# <details><summary>Show solution</summary>
from openai import OpenAI, APIConnectionError

client = OpenAI(base_url="http://localhost:30000/v1", api_key="EMPTY")

def stream_summary(note: str) -> str:
    if not note or not note.strip():
        raise ValueError("note must not be empty")  # guard before any network call
    messages = [
        {"role": "system", "content": "Summarize the intake note in one sentence for the handover."},
        {"role": "user", "content": note},
    ]
    try:
        stream = client.chat.completions.create(
            model="Qwen/Qwen2.5-7B-Instruct",
            messages=messages,
            temperature=0.2,
            stream=True,
        )
        parts = []
        for chunk in stream:
            delta = chunk.choices[0].delta.content or ""  # None -> ""
            parts.append(delta)
        return "".join(parts)
    except APIConnectionError:
        # Server dropped the stream: retry once, non-streaming.
        resp = client.chat.completions.create(
            model="Qwen/Qwen2.5-7B-Instruct",
            messages=messages,
            temperature=0.2,
            stream=False,
        )
        return resp.choices[0].message.content or ""

print(stream_summary(
    "Patient: K. Novak, 47. Reports migraine with aura since 06:00, photophobic, "
    "no prior history. BP 128/80, HR 76, neuro exam grossly intact."
))
# Expected output: 47-year-old Novak presents with new-onset migraine with aura;
# neuro exam intact, vital signs stable.
# Line-by-line:
#  - ValueError guard: empty notes never reach the network.
#  - stream=True + or "": None deltas (first/last chunks) print as empty.
#  - parts.append/join: reconstruct the full summary text.
#  - except APIConnectionError: one non-streaming retry as a fallback.
#  - `or ""` on the fallback: a None content never returns to the caller.
# Why this works: the streaming contract is identical to the non-streaming one
# modulo chunked delivery, so a non-streaming retry is a safe fallback; the
# None guard turns the protocol's metadata-only chunks into harmless empty
# strings instead of printing the literal word "None".
# </details>

# =============================================================================
# SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
# =============================================================================
# Pitfall 1
#   Symptom: "404 Not Found" or "NotFoundError" on every request.
#   Cause: base_url is missing the trailing "/v1" path segment.
#   Fix:
#     client = OpenAI(base_url="http://localhost:30000/v1", api_key="EMPTY")
#     # NOT: base_url="http://localhost:30000"
#
# Pitfall 2
#   Symptom: "NotFoundError: model not found" or empty/bad output.
#   Cause: the `model` string does not match what SGLang loaded with
#          --model-path at launch.
#   Fix:
#     # Check what the server actually loaded:
#     # curl http://localhost:30000/v1/models
#     # Then pass that exact id as model=.
#
# Pitfall 3
#   Symptom: the literal string "None" appears in streamed output.
#   Cause: the first/last chunks carry role/finish metadata, so
#          delta.content is None and `print(None)` writes "None".
#   Fix:
#     for chunk in stream:
#         print(chunk.choices[0].delta.content or "", end="")
#
# Pitfall 4
#   Symptom: "AuthenticationError" / 401 even with api_key="EMPTY".
#   Cause: the server was launched with --api-key <secret>, so SGLang now
#          enforces it and "EMPTY" is rejected.
#   Fix:
#     client = OpenAI(base_url="http://localhost:30000/v1", api_key="your-secret")
#
# Pitfall 5
#   Symptom: requests hang forever with no error.
#   Cause: no server is running, or host/port mismatch (e.g. 127.0.0.1 vs
#          0.0.0.0, wrong port).
#   Fix:
#     # Confirm the server is up and reachable first:
#     # curl http://localhost:30000/health
#     # curl http://localhost:30000/v1/models
#
# Pitfall 6
#   Symptom: only the first choice is ever used but output looks truncated.
#   Cause: assuming choices has one entry; some configs return more, and the
#          best answer is not always choices[0].
#   Fix:
#     # If you asked for n>1, iterate; otherwise choices[0] is correct.
#     for choice in resp.choices:
#         print(choice.message.content)
#
# Debugging checklist (5 items):
#   1) Does curl http://<host>:<port>/health return 200 (server is up)?
#   2) Does curl http://<host>:<port>/v1/models list the model id you pass?
#   3) Does base_url end in /v1 and use the host:port the server listens on?
#   4) If the server used --api-key, is the same key in api_key=?
#   5) For streaming, are you coercing delta None with `or ""`?

# =============================================================================
# SECTION 8 — CHEAT SHEET
# =============================================================================
# client = OpenAI(base_url="http://localhost:30000/v1", api_key="EMPTY")
# client.chat.completions.create(model=..., messages=[...], temperature=, max_tokens=, stream=)
# messages roles: "system" | "user" | "assistant" | "tool"
# resp.choices[0].message.content      -> non-streaming reply text
# stream=True -> iterate chunks: chunk.choices[0].delta.content or ""
# resp.choices[0].finish_reason        -> "stop" | "length" | "tool_calls"
# GET /health                          -> server readiness (200)
# GET /v1/models                       -> list loaded model ids
# POST /v1/chat/completions            -> the chat endpoint
# temperature 0.0 ~ deterministic ; 0.7 ~ balanced ; 1.0+ ~ creative
# max_tokens caps OUTPUT length only (prompt tokens are separate)
# api_key="EMPTY" works unless the server was launched with --api-key

# =============================================================================
# SECTION 9 — WHAT TO LEARN NEXT
# =============================================================================
# 1) Tool / function calling via the Chat Completions API — the same client
#    supports tools=[...] so the model can call your Acme internal APIs.
# 2) Structured outputs (response_format json_schema) — force the reply into a
#    JSON schema you control, ideal for data-processing pipelines.
# 3) SGLang native frontend (sgl.function, sgl.gen) — a typed Python DSL that
#    targets the same server with branching and multi-call graphs.
# 4) Server launch arguments (--model-path, --host, --port, --mem-fraction-
#    static) — once the client works, tune the server it talks to.
# 5) Embeddings endpoint (/v1/embeddings) — the same server can serve vector
#    embeddings for RAG alongside chat completions.
