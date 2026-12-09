# =============================================================================
# CARD 14 — SGLang OpenAI API: Streaming Responses
# Category: API - Streaming
# Skill Level: Beginner
# =============================================================================

# =============================================================================
# SECTION 1 — WHAT IS STREAMING? (ELI5)
# =============================================================================
# Imagine you ask a friend to tell you a story. One friend says "wait here" and
# comes back ten minutes later with the whole story printed on paper. Another
# friend starts talking the moment she knows the first word, and keeps adding
# words one at a time: "Once... upon... a... time... there... was...". You hear
# the story as it is being made, word by word.
#
# The first friend is a normal API call: you wait, then get the complete answer
# all at once. The second friend is streaming: the server sends back the answer
# piece by piece (token by token) as the model generates it.
#
# Streaming matters because models can take several seconds to write a long
# answer. With streaming, your user starts seeing words immediately instead of
# staring at a spinner, which feels much faster even when the total time is the
# same.
#
# In SGLang's OpenAI-compatible API, you turn on the second friend by setting
# stream=True in the request, then you read the answer chunk by chunk.
#
# So in code, that means you ask for stream=True and then loop over the pieces
# the server sends, printing each piece as it arrives.

# =============================================================================
# SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
# =============================================================================
# Without streaming, long completions force the user to wait for the entire
# response before seeing a single character. On a 200-token answer that can mean
# 5-15 seconds of dead UI, which users perceive as broken or slow. It also
# blocks pipelines that could start downstream work on early tokens.

# --- BEFORE: blocking call, user waits for the whole answer ------------------
# from openai import OpenAI
# client = OpenAI(base_url="http://localhost:30000/v1", api_key="x")
# resp = client.chat.completions.create(
#     model="model",
#     messages=[{"role": "user", "content": "Explain how Acme's refund policy works."}],
# )
# # User stares at a spinner until the ENTIRE answer is ready, then this prints:
# print(resp.choices[0].message.content)

# --- AFTER: stream=True, tokens appear immediately --------------------------
from openai import OpenAI

client = OpenAI(base_url="http://localhost:30000/v1", api_key="x")

stream = client.chat.completions.create(
    model="model",
    messages=[{"role": "user", "content": "Explain how Acme's refund policy works."}],
    stream=True,                  # turn on token-by-token delivery
)
for chunk in stream:                                  # each chunk = a few tokens
    piece = chunk.choices[0].delta.content or ""      # may be None on first/last
    print(piece, end="", flush=True)                  # print immediately
print()                                               # final newline
# What improved: the first words appear within a second, the UI feels live, and
# you can cancel early or feed partial text to a downstream step.

# =============================================================================
# SECTION 3 — CORE MENTAL MODEL
# =============================================================================
# - stream=True switches the HTTP response from "one JSON at the end" to a
#   sequence of small JSON chunks (Server-Sent Events style) sent as generated.
# - Each chunk's choices[0].delta carries an incremental piece, NOT the full
#   text so far; concatenate deltas to reconstruct the full answer.
# - delta.content can be None on the first chunk (role only) and on the final
#   chunk (finish_reason set, no content) — guard with `or ""`.
# - The model still generates the same total text; streaming changes delivery,
#   not the answer itself.
# - You iterate the stream synchronously; each iteration blocks briefly until
#   the next chunk arrives, so the loop paces with generation.
#
#   request(stream=True) ---> server
#        ^                    | chunk1 {delta:{content:"Acme"}}
#        |                    | chunk2 {delta:{content:" offers"}}
#        |                    | chunk3 {delta:{content:" 30-day"}}
#        |                    | chunkN {delta:{}, finish_reason:"stop"}
#        |______print each____|
#
# Common misconceptions:
# 1) "Streaming makes the model faster." No — total generation time is about the
#    same; streaming reduces perceived latency by showing early tokens.
# 2) "chunk.choices[0].delta.content is the full text so far." No — it is only
#    the NEW tokens since the last chunk; you must accumulate them.
# 3) "You must use an async client to stream." No — the synchronous client
#    streams fine; async is optional and only helps with concurrency.

# =============================================================================
# SECTION 4 — APPLICATION SCENARIOS
# =============================================================================

# -----------------------------------------------------------------------------
# Scenario 1 — Data Processing: stream long Acme contract summaries to a file
# -----------------------------------------------------------------------------
# Problem: Acme Legal processes 50-page contracts and needs a ~300-token
# summary written to disk. Blocking mode means a 10-second hang per contract;
# streaming lets the pipeline write tokens to file as they arrive and show a
# progress indicator.
# Why this concept fits: stream=True plus incremental file writes avoid holding
# the whole summary in memory and give visible progress.
from openai import OpenAI

client = OpenAI(base_url="http://localhost:30000/v1", api_key="x")

def stream_summary_to_file(contract_text, out_path, model="model"):
    stream = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You summarize Acme contracts in 3 sentences."},
            {"role": "user", "content": contract_text},
        ],
        stream=True,
        max_tokens=200,
        temperature=0.2,
    )
    token_count = 0
    with open(out_path, "w", encoding="utf-8") as fh:
        for chunk in stream:
            piece = chunk.choices[0].delta.content or ""
            if piece:
                fh.write(piece)             # persist incrementally
                token_count += 1
                if token_count % 10 == 0:
                    print(f"[progress] {token_count} chunks written...")
    print(f"[done] summary saved to {out_path}")

contract = ("Master Services Agreement, Acme Corp and Beta Logistics, "
            "effective 2026-01-01. 30-day termination for material breach. "
            "Warehousing at $4.20/sqft monthly, 12-month term with auto-renewal.")
stream_summary_to_file(contract, "/home/z/my-project/download/contract_summary.txt")
# Expected output:
# [progress] 10 chunks written...
# [progress] 20 chunks written...
# [done] summary saved to /home/z/my-project/download/contract_summary.txt

# -----------------------------------------------------------------------------
# Scenario 2 — Web/API: stream an Acme helpdesk reply to a simulated browser
# -----------------------------------------------------------------------------
# Problem: A helpdesk web app must show the assistant's reply live, token by
# token, so the customer sees words appear like a human typing. The backend
# forwards the OpenAI-compatible stream as server-sent events.
# Why this concept fits: stream=True maps directly to an SSE response the
# browser can render incrementally.
from openai import OpenAI

client = OpenAI(base_url="http://localhost:30000/v1", api_key="x")

def sse_helpdesk_reply(user_msg, model="model"):
    # In a real web framework you'd yield these strings to an SSE response.
    stream = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are Acme's helpdesk assistant. Be concise."},
            {"role": "user", "content": user_msg},
        ],
        stream=True,
        max_tokens=150,
        temperature=0.4,
    )
    for chunk in stream:
        piece = chunk.choices[0].delta.content or ""
        if piece:
            # SSE framing: "data: <piece>\n\n" is what the browser expects.
            print(f"data: {piece!r}", flush=True)

sse_helpdesk_reply("How do I invite teammates to my Acme workspace?")
# Expected output (each line prints as a token arrives):
# data: 'Go'
# data: ' to'
# data: ' Settings'
# data: ' >'
# data: ' Team'
# ...

# -----------------------------------------------------------------------------
# Scenario 3 — CLI/automation: stream an Acme release-notes draft with Ctrl-C
# -----------------------------------------------------------------------------
# Problem: A CLI tool drafts release notes from a git log. Long drafts can take
# 20+ seconds; the operator wants to see progress and abort early if the draft
# goes off track, without waiting for the full completion.
# Why this concept fits: streaming lets the operator read tokens live and press
# Ctrl-C to cancel, halting both the print and the underlying generation.
import sys
from openai import OpenAI

client = OpenAI(base_url="http://localhost:30000/v1", api_key="x")

def stream_release_notes(git_log, model="model"):
    stream = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You write concise Acme release notes as bullet points."},
            {"role": "user", "content": f"Draft release notes from this git log:\n{git_log}"},
        ],
        stream=True,
        max_tokens=200,
        temperature=0.3,
    )
    try:
        for chunk in stream:
            piece = chunk.choices[0].delta.content or ""
            if piece:
                sys.stdout.write(piece)        # write without newline
                sys.stdout.flush()
    except KeyboardInterrupt:
        print("\n[aborted by operator]")
        return
    print()  # trailing newline after the draft

git_log = ("feat(export): add pagination for >10k rows; "
           "fix(auth): staging 401 on test keys; "
           "chore: bump deps.")
stream_release_notes(git_log)
# Expected output (tokens stream live; operator can Ctrl-C anytime):
# - Added pagination to the exports view for datasets over 10k rows.
# - Fixed a staging-only 401 affecting test API keys.
# - Bumped third-party dependencies.

# =============================================================================
# SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
# =============================================================================
# We build an Acme product-description streamer incrementally.

# -----------------------------------------------------------------------------
# Step 1 — minimal working stream
# -----------------------------------------------------------------------------
from openai import OpenAI

client = OpenAI(base_url="http://localhost:30000/v1", api_key="x")

stream = client.chat.completions.create(
    model="model",
    messages=[{"role": "user", "content": "Write a 15-word product description for the Acme Ergonomic Mouse."}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
print()
# What changed: smallest possible streaming loop; prints tokens as they arrive.
# Run: python card14_*.py   Expected: a ~15-word description prints word by word.
# Predict before you run: what does the FIRST chunk's delta.content often look
# like? (Often None or the very first word — the role chunk may carry no content.)

# -----------------------------------------------------------------------------
# Step 2 — add feature A: accumulate the full text
# -----------------------------------------------------------------------------
# Besides printing live, keep the full answer for downstream use.
stream = client.chat.completions.create(
    model="model",
    messages=[{"role": "user", "content": "Write a 15-word product description for the Acme Ergonomic Mouse."}],
    stream=True,
)
full_text = ""
for chunk in stream:
    piece = chunk.choices[0].delta.content or ""
    if piece:
        full_text += piece                       # accumulate
        print(piece, end="", flush=True)
print()
print(f"[accumulated] {len(full_text)} chars")
# What changed: a running buffer captures the whole answer while still streaming.
# Run: same. Expected: description streams, then a char count prints.
# Predict before you run: is len(full_text) equal to the non-stream response
# length? Yes — streaming does not change the text, only delivery.

# -----------------------------------------------------------------------------
# Step 3 — add feature B: detect completion via finish_reason
# -----------------------------------------------------------------------------
# Use the final chunk's finish_reason to know WHY generation stopped (stop,
# length, content_filter) instead of assuming it always ended cleanly.
stream = client.chat.completions.create(
    model="model",
    messages=[{"role": "user", "content": "Write a 15-word product description for the Acme Ergonomic Mouse."}],
    stream=True,
    max_tokens=30,                                # small cap to show length cutoff
)
full_text = ""
finish_reason = None
for chunk in stream:
    choice = chunk.choices[0]
    piece = choice.delta.content or ""
    if piece:
        full_text += piece
        print(piece, end="", flush=True)
    if choice.finish_reason:                      # only the last chunk sets this
        finish_reason = choice.finish_reason
print()
print(f"[finish_reason] {finish_reason}")
# What changed: we read finish_reason to distinguish a clean stop from a
# length/content_filter cutoff. Run: same.
# Expected: with max_tokens=30, finish_reason may be "length" instead of "stop".
# Predict before you run: with max_tokens=30, which finish_reason is more likely?
# ("length" — 30 tokens is often fewer than a 15-word description needs.)

# -----------------------------------------------------------------------------
# Step 4 — refactor / harden: error handling + a reusable function
# -----------------------------------------------------------------------------
# Wrap streaming in a function with try/except for connection/timeout errors,
# validate inputs, and return both the full text and the finish reason.
import sys

def stream_completion(messages, model="model", max_tokens=200, temperature=0.3):
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list")
    try:
        stream = client.chat.completions.create(
            model=model,
            messages=messages,
            stream=True,
            max_tokens=max_tokens,
            temperature=temperature,
        )
    except Exception as exc:
        raise RuntimeError(f"failed to start stream: {exc}") from exc

    full_text = ""
    finish_reason = None
    try:
        for chunk in stream:
            choice = chunk.choices[0]
            piece = choice.delta.content or ""
            if piece:
                full_text += piece
                sys.stdout.write(piece)
                sys.stdout.flush()
            if choice.finish_reason:
                finish_reason = choice.finish_reason
        sys.stdout.write("\n")
    except KeyboardInterrupt:
        print("\n[aborted]")
        return full_text, "aborted"
    except Exception as exc:
        raise RuntimeError(f"stream interrupted: {exc}") from exc
    return full_text, finish_reason

text, reason = stream_completion(
    [{"role": "user", "content": "Write a 15-word product description for the Acme Ergonomic Mouse."}],
    max_tokens=80,
)
print(f"[result] {len(text)} chars, finish_reason={reason}")
# What changed: a reusable, validated, error-handling streamer that returns the
# full text and finish reason. Run: same.
# Expected: description streams, then "[result] N chars, finish_reason=stop".
# Predict before you run: does a KeyboardInterrupt still return partial text?
# Yes — the except clause returns what was accumulated before Ctrl-C.

# =============================================================================
# SECTION 6 — EXERCISES + SOLUTIONS
# =============================================================================

# -----------------------------------------------------------------------------
# Exercise 1 (EASY) — Stream a one-line greeting
# -----------------------------------------------------------------------------
# Title: Print an Acme greeting token by token
# Problem: Use stream=True to print a one-line greeting for a given customer
# name, accumulating the full text and printing it again after the stream ends.
# Acceptance criteria:
#   - uses stream=True
#   - prints tokens live with end="" and flush=True
#   - prints the accumulated full text once more after the loop
#
# Starter code:
# from openai import OpenAI
# client = OpenAI(base_url="http://localhost:30000/v1", api_key="x")
# name = "Priya"
# # TODO: stream a one-line greeting, accumulate, reprint
#
# # <details><summary>Hint</summary>
# # Hint 1: pass stream=True to client.chat.completions.create.
# # Hint 2: piece = chunk.choices[0].delta.content or "".
# # Hint 3: full += piece; print(piece, end="", flush=True).
# # </details>

# <details><summary>Show solution</summary>
from openai import OpenAI

client = OpenAI(base_url="http://localhost:30000/v1", api_key="x")
name = "Priya"

stream = client.chat.completions.create(
    model="model",
    messages=[{"role": "user", "content": f"Greet {name} in one friendly sentence for the Acme app."}],
    stream=True,
    max_tokens=40,
    temperature=0.6,
)
full = ""
for chunk in stream:
    piece = chunk.choices[0].delta.content or ""
    if piece:
        full += piece
        print(piece, end="", flush=True)
print()
print(f"[full] {full}")
# Expected output:
# Welcome to Acme, Priya! We're glad you're here.
# [full] Welcome to Acme, Priya! We're glad you're here.
# Line-by-line:
#  - stream=True requests chunked delivery.
#  - piece = ... or "" guards against None on role/final chunks.
#  - full += piece accumulates while print(..., end="", flush=True) shows live.
#  - final print of full confirms the accumulated text equals the streamed text.
# Why this works: deltas are incremental, so accumulating them reconstructs the
# exact answer the model produced, while flushing each piece gives live output.
# </details>

# -----------------------------------------------------------------------------
# Exercise 2 (MEDIUM) — Stream to a file with a progress counter
# -----------------------------------------------------------------------------
# Title: Save an Acme FAQ answer to disk while streaming
# Problem: Stream a ~100-token answer to an Acme FAQ question, write each piece
# to a file as it arrives, and print a progress line every 5 chunks. Return the
# final char count and finish_reason.
# Acceptance criteria:
#   - writes incrementally to /home/z/my-project/download/faq_answer.txt
#   - prints "[progress] N chunks" every 5 chunks
#   - returns (char_count, finish_reason)
#
# Starter code:
# from openai import OpenAI
# client = OpenAI(base_url="http://localhost:30000/v1", api_key="x")
# def stream_faq(question, out_path):
#     # TODO: stream, write incrementally, progress every 5 chunks, return stats
#     ...
# # TODO: call it and print the returned stats
#
# # <details><summary>Hint</summary>
# # Hint 1: open(out_path, "w") and fh.write(piece) inside the loop.
# # Hint 2: keep a chunk counter; if chunk_count % 5 == 0: print progress.
# # Hint 3: read choice.finish_reason on the last chunk.
# # </details>

# <details><summary>Show solution</summary>
from openai import OpenAI

client = OpenAI(base_url="http://localhost:30000/v1", api_key="x")

def stream_faq(question, out_path, model="model"):
    stream = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You answer Acme product FAQs accurately in 2-3 sentences."},
            {"role": "user", "content": question},
        ],
        stream=True,
        max_tokens=100,
        temperature=0.2,
    )
    char_count = 0
    chunk_count = 0
    finish_reason = None
    with open(out_path, "w", encoding="utf-8") as fh:
        for chunk in stream:
            choice = chunk.choices[0]
            piece = choice.delta.content or ""
            if piece:
                fh.write(piece)
                char_count += len(piece)
            chunk_count += 1
            if chunk_count % 5 == 0:
                print(f"[progress] {chunk_count} chunks, {char_count} chars")
            if choice.finish_reason:
                finish_reason = choice.finish_reason
    return char_count, finish_reason

chars, reason = stream_faq(
    "What is Acme's refund window for annual Pro plans?",
    "/home/z/my-project/download/faq_answer.txt",
)
print(f"[done] {chars} chars, finish_reason={reason}")
# Expected output:
# [progress] 5 chunks, 18 chars
# [progress] 10 chunks, 42 chars
# [done] 96 chars, finish_reason=stop
# Line-by-line:
#  - stream=True + max_tokens=100 bound the answer length.
#  - fh.write(piece) persists each delta to disk immediately.
#  - chunk_count increments per chunk (including role/final chunks).
#  - progress prints every 5 chunks using modulo.
#  - finish_reason captured from the final chunk for caller awareness.
# Why this works: incremental writes avoid holding the whole answer in memory,
# the progress counter gives visible feedback, and the finish_reason tells the
# caller whether the answer was complete or truncated.
# </details>

# -----------------------------------------------------------------------------
# Exercise 3 (CHALLENGING) — Stream with cancellation + finish-reason handling
# -----------------------------------------------------------------------------
# Title: Stream an Acme incident report with early abort and truncation check
# Problem: Stream a ~150-token incident report. If the operator presses Ctrl-C,
# catch it and return the partial text with finish_reason="aborted". If the
# stream ends with finish_reason="length" (truncated), append "\n[truncated]"
# to the accumulated text before returning. Validate that the prompt is
# non-empty before starting the stream.
# Acceptance criteria:
#   - empty prompt raises ValueError before any network call
#   - Ctrl-C returns (partial_text, "aborted")
#   - finish_reason=="length" appends "\n[truncated]"
#   - returns (full_text, finish_reason)
#
# Starter code:
# import sys
# from openai import OpenAI
# client = OpenAI(base_url="http://localhost:30000/v1", api_key="x")
# def stream_incident(prompt, max_tokens=150):
#     # TODO: validate, stream, handle Ctrl-C, handle length, return tuple
#     ...
# # TODO: call it on a real prompt and print the result
#
# # <details><summary>Hint</summary>
# # Hint 1: if not prompt.strip(): raise ValueError("prompt required").
# # Hint 2: wrap the for-loop in try/except KeyboardInterrupt.
# # Hint 3: after loop, if finish_reason == "length": full_text += "\n[truncated]".
# # </details>

# <details><summary>Show solution</summary>
import sys
from openai import OpenAI

client = OpenAI(base_url="http://localhost:30000/v1", api_key="x")

def stream_incident(prompt, max_tokens=150, model="model"):
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    stream = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You write concise Acme incident reports."},
            {"role": "user", "content": prompt.strip()},
        ],
        stream=True,
        max_tokens=max_tokens,
        temperature=0.2,
    )
    full_text = ""
    finish_reason = None
    try:
        for chunk in stream:
            choice = chunk.choices[0]
            piece = choice.delta.content or ""
            if piece:
                full_text += piece
                sys.stdout.write(piece)
                sys.stdout.flush()
            if choice.finish_reason:
                finish_reason = choice.finish_reason
        sys.stdout.write("\n")
    except KeyboardInterrupt:
        sys.stdout.write("\n")
        return full_text, "aborted"
    if finish_reason == "length":
        full_text += "\n[truncated]"
        print("[truncated]")
    return full_text, finish_reason

text, reason = stream_incident(
    "db.pool exhausted for 8m at 09:14 UTC; orders API returned 5xx.",
    max_tokens=60,   # intentionally small to demonstrate the length path
)
print(f"[result] {len(text)} chars, finish_reason={reason}")
# Expected output (with max_tokens=60):
# Incident: DB connection pool exhausted for 8 minutes starting 09:14 UTC,
# causing 5xx errors on the orders API.
# [truncated]
# [result] ~95 chars, finish_reason=length
# Line-by-line:
#  - validation rejects empty prompts before any network call (no tokens spent).
#  - stream=True + max_tokens bound the generation.
#  - try/except KeyboardInterrupt returns partial text with reason "aborted".
#  - finish_reason check appends "[truncated]" when generation hit max_tokens.
#  - the returned tuple always has a concrete finish_reason for the caller.
# Why this works: streaming exposes finish_reason and partial state, so the
# function can distinguish a clean stop, a truncation, and an operator abort —
# and validation prevents wasted requests on empty input.
# </details>

# =============================================================================
# SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
# =============================================================================
# Pitfall 1
#   Symptom: printed output contains "None" literals between words.
#   Cause: chunk.choices[0].delta.content is None on the role/final chunks, and
#          you printed it directly: print(chunk.choices[0].delta.content).
#   Fix:
#     piece = chunk.choices[0].delta.content or ""
#     print(piece, end="", flush=True)
#
# Pitfall 2
#   Symptom: the accumulated text is missing the first few words.
#   Cause: you only appended when piece was truthy but skipped empty-string
#          deltas that still carried role metadata — actually fine; the real
#          cause is usually reading delta.content from the wrong choice index.
#   Fix: always read chunk.choices[0].delta.content (index 0 for single n=1).
#
# Pitfall 3
#   Symptom: program hangs forever on the streaming loop.
#   Cause: the server stopped sending chunks without closing the stream, or a
#          network stall; no timeout on the client.
#   Fix: set a timeout on the client: OpenAI(base_url=..., timeout=30).
#
# Pitfall 4
#   Symptom: stream=True but you still get one big JSON, not chunks.
#   Cause: you forgot stream=True, or the proxy/gateway buffers SSE.
#   Fix: confirm stream=True is in the create() call; bypass buffering proxies
#        for the /v1/chat/completions route.
#
# Pitfall 5
#   Symptom: downstream code sees truncated text silently.
#   Cause: generation hit max_tokens and finish_reason=="length", but you never
#          checked it.
#   Fix:
#     if choice.finish_reason == "length":
#         full_text += "\n[truncated]"
#
# Alternative approach note: for high-concurrency servers, use the AsyncOpenAI
# client with `async for chunk in stream` to stream many requests concurrently.
# The synchronous client shown here is the primary path for simplicity.
#
# Debugging checklist (5 items):
#   1) Did you pass stream=True in the create() call?
#   2) Are you guarding delta.content with `or ""` before printing/appending?
#   3) Are you reading chunk.choices[0] (not a stale variable) every iteration?
#   4) Did you set a client timeout so a stalled stream cannot hang forever?
#   5) Did you check finish_reason to detect "length"/"content_filter" cutoffs?

# =============================================================================
# SECTION 8 — CHEAT SHEET
# =============================================================================
# client.chat.completions.create(..., stream=True)   # enable token streaming
# for chunk in stream: ...                           # iterate chunks
# chunk.choices[0].delta.content or ""               # safe incremental piece
# full_text += piece                                 # accumulate the answer
# print(piece, end="", flush=True)                   # live output to terminal
# choice.finish_reason                               # "stop" | "length" | ...
# OpenAI(base_url=..., api_key=..., timeout=30)      # client with timeout
# max_tokens, temperature                            # bound and tune generation
# stream=True + sys.stdout.write(piece)              # CLI live printing pattern
# stream=True + fh.write(piece)                      # incremental file write
# AsyncOpenAI + `async for chunk in stream`          # concurrent streaming (alt)

# =============================================================================
# SECTION 9 — WHAT TO LEARN NEXT
# =============================================================================
# 1) Non-streaming completions — learn the blocking path first so you can choose
#    streaming deliberately when latency perception matters.
# 2) Multi-turn conversation with state — streaming pairs with chat transcripts;
#    stream the assistant turn while the state object holds the full history.
# 3) Tool/function calling — tools can also stream; learn how tool_call deltas
#    arrive incrementally versus regular content deltas.
# 4) Server-side tool-call parser selection — when your backend is a local
#    sglang server, the parser you launch with affects how streamed tool calls
#    are structured.
# 5) AsyncOpenAI concurrency — once one stream is comfortable, run many streams
#    concurrently with async to maximize throughput on a shared server.
