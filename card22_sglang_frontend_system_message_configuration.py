# =============================================================================
# CARD 22 — SGLang Frontend: System Message Configuration
# Category: Frontend - Prompting
# Skill Level: Beginner
# Reference: https://docs.sglang.io/references/frontend/frontend_tutorial.html
# =============================================================================

# =============================================================================
# SECTION 1 — WHAT IS A SYSTEM MESSAGE? (ELI5)
# =============================================================================
#
# Imagine the model is a new hire at Acme Corp on their first day. Before any
# customer walks up, the manager hands them a name badge that says "You are
# the polite returns clerk; greet every customer, then ask for the receipt."
# That badge is the system message: instructions that shape how the new hire
# behaves before the first question is asked.
#
# In SGLang you pin that badge on at the very start of a function with
# sgl.system("..."). Everything the customer (user) says afterward is then
# answered through the lens of those instructions.
#
# So in code, that means you call sgl.system() once at the top of your
# sgl.function to set the model's role and rules for every turn that follows.

# =============================================================================
# SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
# =============================================================================
#
# Without a system message, the model has no persona or rules. The same
# question gets inconsistent tone, no guardrails, and you must re-state
# instructions in every user prompt.
#
# BEFORE — no system message, instructions crammed into the user turn, and
# they drift between calls:

# import sglang as sgl
#
# @sgl.function
# def support_reply(s, ticket_text):
#     # Instruction jammed into the user turn; must be repeated everywhere.
#     s += sgl.user(
#         "You are a polite Acme support agent. Reply in under 50 words. "
#         f"Ticket: {ticket_text}"
#     )
#     s += sgl.assistant(sgl.gen("reply"))
# # Result: tone varies, word limit often ignored, hard to maintain.

# AFTER — system message sets the persona once, user turn stays clean:

# import sglang as sgl
#
# @sgl.function
# def support_reply(s, ticket_text):
#     s += sgl.system("You are a polite Acme support agent. Reply in under 50 words.")
#     s += sgl.user(ticket_text)
#     s += sgl.assistant(sgl.gen("reply"))
# # Result: consistent polite persona, short replies, reusable across tickets.

# What improved: the rule lives in one place, every call inherits it, and the
# user turn carries only the actual question.

# =============================================================================
# SECTION 3 — CORE MENTAL MODEL
# =============================================================================
#
# - A chat is an ordered list of role-tagged messages: system, user, assistant.
# - sgl.system(text) appends a message with role "system" to the prompt state.
# - The system message is rendered FIRST, before any user/assistant turn, so
#   the model treats it as standing instructions.
# - Calling sgl.system twice appends two system messages; prefer one at top.
# - sgl.function turns the body into a graph; s += ... extends that graph.
#
# Internal prompt layout:
#
#   [ system: "You are a polite Acme agent. <50 words." ]
#   [ user:   "Ticket #4821: my order arrived damaged."          ]
#   [ assistant: sgl.gen("reply")  ->  "I'm sorry to hear..."    ]
#
# Common misconceptions:
# - "The system message is just a user message." No. It carries the "system"
#   role and is positioned first; models weight it as standing context.
# - "You need sgl.system on every turn." No. Set it once at the top of the
#   function; subsequent user turns reuse it within the same call.
# - "System messages are enforced by code." No. They are guidance; the model
#   can still deviate. Pair with structured outputs when you need guarantees.

# =============================================================================
# SECTION 4 — APPLICATION SCENARIOS
# =============================================================================

# ---------------------------------------------------------------------------
# Scenario 4A — Customer support reply generator (web/API service)
# Problem: Acme Corp receives 500 support tickets/day and wants drafted
# replies in a consistent polite tone, under 50 words, never admitting legal
# liability.
# Why this fits: a system message pins tone, length, and a liability rule
# once, so every ticket draft inherits the same constraints.
# ---------------------------------------------------------------------------

import sglang as sgl


@sgl.function
def draft_support_reply(s, ticket_text: str):
    # Standing instructions: persona, length, and a liability guardrail.
    s += sgl.system(
        "You are a polite Acme Corp support agent. "
        "Reply in under 50 words. Never admit legal liability; "
        "offer to escalate unresolved issues to a specialist."
    )
    # The user turn carries only the raw ticket — no instructions here.
    s += sgl.user(ticket_text)
    s += sgl.assistant(sgl.gen("reply", max_tokens=80))


# Run against a launched server (host/port from Card 21).
if __name__ == "__main__":
    sgl.set_default_backend(sgl.RuntimeEndpoint("http://127.0.0.1:8000"))
    ticket = ("Ticket #4821 — Customer reports their AcmePro blender "
              "arrived with a cracked jar and asks for a refund.")
    state = draft_support_reply(ticket)
    print(state["reply"])

# Expected output (paraphrased, model-dependent):
# "I'm sorry your blender arrived damaged. Please reply with your order
#  number and a photo, and I'll arrange a replacement or refund. If the
#  issue persists, I can escalate to our product specialist."

# ---------------------------------------------------------------------------
# Scenario 4B — Medical intake summarizer (data-processing pipeline)
# Problem: A clinic processes patient intake forms and needs structured,
# neutral summaries that never include a diagnosis, only reported symptoms.
# Why this fits: the system message encodes "summarize, do not diagnose" so
# the model acts as a transcriber, not a clinician.
# ---------------------------------------------------------------------------

@sgl.function
def summarize_intake(s, intake_text: str):
    # Persona + safety rule: transcribe, never diagnose.
    s += sgl.system(
        "You are a clinical intake summarizer. "
        "Produce a neutral summary of reported symptoms in 3 bullet points. "
        "Do NOT provide a diagnosis or treatment advice."
    )
    s += sgl.user(intake_text)
    s += sgl.assistant(sgl.gen("summary", max_tokens=120))


if __name__ == "__main__":
    sgl.set_default_backend(sgl.RuntimeEndpoint("http://127.0.0.1:8000"))
    intake = ("Patient: Maria Lopez, age 47. Reports intermittent headaches "
              "for two weeks, worse in the morning, no nausea. No prior history.")
    print(summarize_intake(intake)["summary"])

# Expected output (paraphrased):
# - Patient reports intermittent headaches for two weeks.
# - Headaches are worse in the morning, with no nausea.
# - No prior relevant medical history reported.

# ---------------------------------------------------------------------------
# Scenario 4C — CLI release-notes formatter (automation)
# Problem: The platform team generates release notes from raw commit logs and
# wants them in a single consistent markdown style, grouped by category.
# Why this fits: the system message fixes the output style and grouping so
# every release looks the same without re-prompting.
# ---------------------------------------------------------------------------

@sgl.function
def format_release_notes(s, raw_commits: str):
    # Fixed style: markdown, grouped, audience-aware.
    s += sgl.system(
        "You are a release-notes writer for Acme Platform. "
        "Output markdown grouped under: Added, Changed, Fixed. "
        "Audience: developers. One bullet per commit. No preamble."
    )
    s += sgl.user(raw_commits)
    s += sgl.assistant(sgl.gen("notes", max_tokens=200))


if __name__ == "__main__":
    sgl.set_default_backend(sgl.RuntimeEndpoint("http://127.0.0.1:8000"))
    commits = (
        "feat(api): add /v1/exports endpoint\n"
        "fix(auth): refresh tokens expiring early\n"
        "chore(deps): bump requests to 2.32"
    )
    print(format_release_notes(commits)["notes"])

# Expected output (paraphrased):
# ### Added
# - New `/v1/exports` endpoint.
# ### Changed
# - Bumped `requests` dependency to 2.32.
# ### Fixed
# - Refresh tokens no longer expire early.

# ---------------------------------------------------------------------------
# Scenario 4D — Testing/debugging: a deterministic polite QA harness
# Problem: QA wants to compare two models on the same question set and needs
# both to answer politely so tone does not skew the comparison.
# Why this fits: one system message enforces politeness across every question
# in the set, isolating content differences from style differences.
# ---------------------------------------------------------------------------

@sgl.function
def polite_qa(s, question: str):
    # Enforce a polite, concise persona for fair model comparison.
    s += sgl.system("You are a polite assistant. Answer in one sentence.")
    s += sgl.user(question)
    s += sgl.assistant(sgl.gen("answer", max_tokens=60))


if __name__ == "__main__":
    sgl.set_default_backend(sgl.RuntimeEndpoint("http://127.0.0.1:8000"))
    for q in ["What is ACID in databases?", "What does REST stand for?"]:
        print(q, "->", polite_qa(q)["answer"])

# Expected output (paraphrased):
# What is ACID in databases? -> ACID is a set of properties — atomicity,
#   consistency, isolation, durability — that reliable transactions follow.
# What does REST stand for? -> REST stands for Representational State Transfer,
#   an architectural style for distributed hypermedia systems.

# =============================================================================
# SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
# =============================================================================
#
# We build an "Acme triage assistant" incrementally. It classifies a support
# ticket and drafts a reply, using a system message that grows more specific.
#
# STEP 1 — minimal working version: system message + one user turn
# ---------------------------------------------------------------------------

import sglang as sgl


@sgl.function
def triage_v1(s, ticket_text: str):
    # Minimal persona.
    s += sgl.system("You are an Acme support assistant.")
    s += sgl.user(ticket_text)
    s += sgl.assistant(sgl.gen("reply"))
# What changed: smallest possible function with a system message.
# Why: confirm the plumbing works before adding rules.
# Run: sgl.set_default_backend(sgl.RuntimeEndpoint("http://127.0.0.1:8000"))
#      print(triage_v1("My AcmePro blender cracked")["reply"])
# Expected: a short helpful reply, but tone/length vary.
# Predict: will the reply stay under 50 words? Not reliably — no rule yet.

# ---------------------------------------------------------------------------
# STEP 2 — add feature A: tone and length rule
# ---------------------------------------------------------------------------

@sgl.function
def triage_v2(s, ticket_text: str):
    # Add persona + length + tone rules.
    s += sgl.system(
        "You are a polite Acme support assistant. Reply in under 50 words, "
        "address the customer as 'you', and end by offering next steps."
    )
    s += sgl.user(ticket_text)
    s += sgl.assistant(sgl.gen("reply", max_tokens=80))
# What changed: the system message now carries tone, length, and structure.
# Why: consistent replies across tickets.
# Run: print(triage_v2("My AcmePro blender cracked")["reply"])
# Expected: polite, short, ends with next steps.
# Predict: will every reply end with next steps? Most will; a few may not.

# ---------------------------------------------------------------------------
# STEP 3 — add feature B: classification before reply
# ---------------------------------------------------------------------------

@sgl.function
def triage_v3(s, ticket_text: str):
    # Same standing instructions; add a classification turn before the reply.
    s += sgl.system(
        "You are a polite Acme support assistant. Reply in under 50 words "
        "and offer next steps. First classify the ticket, then reply."
    )
    s += sgl.user(ticket_text)
    # First assistant turn: classify (one of billing, shipping, defect, other).
    s += sgl.assistant(sgl.gen("category", max_tokens=10))
    # Second assistant turn: the actual customer-facing reply.
    s += sgl.assistant(sgl.gen("reply", max_tokens=80))
# What changed: two assistant turns — classify, then reply — sharing one
# system message.
# Why: downstream routing can read state["category"] without a second call.
# Run: st = triage_v3("My AcmePro blender cracked"); print(st["category"], st["reply"])
# Expected: category "defect" and a polite reply.
# Predict: does the category appear before the reply in the prompt? Yes —
# turns are ordered, so the model sees its own category before replying.

# ---------------------------------------------------------------------------
# STEP 4 — harden: input validation and a parameterized persona
# ---------------------------------------------------------------------------

import sglang as sgl
from typing import Literal


def triage_v4(ticket_text: str, persona: str = "polite") -> dict:
    if not ticket_text or not ticket_text.strip():
        raise ValueError("ticket_text must be non-empty")
    if persona not in {"polite", "concise", "empathetic"}:
        raise ValueError(f"unknown persona: {persona}")

    personas = {
        "polite": "polite Acme support assistant, reply under 50 words",
        "concise": "concise Acme support agent, reply under 25 words, no pleasantries",
        "empathetic": "empathetic Acme support assistant, acknowledge feelings first",
    }

    @sgl.function
    def _triage(s, text: str):
        # Persona is injected into the system message at build time.
        s += sgl.system(f"You are a {personas[persona]}. Offer next steps.")
        s += sgl.user(text)
        s += sgl.assistant(sgl.gen("category", max_tokens=10))
        s += sgl.assistant(sgl.gen("reply", max_tokens=80))

    state = _triage(ticket_text)
    return {"category": state["category"], "reply": state["reply"]}
# What changed: input validation, a parameterized persona, and a factory
# that builds the system message from a controlled choice.
# Why: prevents prompt injection via persona and keeps the surface small.
# Run: print(triage_v4("My AcmePro blender cracked", persona="empathetic"))
# Expected: {"category": "defect", "reply": "I'm sorry your blender arrived
#           cracked — that's frustrating. Please share your order number..."}
# Predict: what does triage_v4("") do? Raises ValueError before any API call.

# =============================================================================
# SECTION 6 — EXERCISES (EXACTLY 3) + SOLUTIONS
# =============================================================================

# ---------------------------------------------------------------------------
# EXERCISE 1 (EASY) — Add a system message to a Q&A function
# ---------------------------------------------------------------------------
# Title: Make the assistant answer in one sentence
# Problem: The function below returns long-winded answers. Add a system
# message so every answer is exactly one polite sentence.
# Acceptance criteria: the returned answer is a single sentence and polite.
#
# Starter code:

# import sglang as sgl
#
# @sgl.function
# def one_liner(s, question):
#     # TODO: add sgl.system(...) to enforce one polite sentence
#     s += sgl.user(question)
#     s += sgl.assistant(sgl.gen("answer"))
#
# # <details><summary>Hint</summary>
# # Call s += sgl.system(...) BEFORE the user turn. State persona + length.
# # </details>
#
# # <details><summary>Show solution</summary>
# import sglang as sgl
#
# @sgl.function
# def one_liner(s, question):
#     s += sgl.system("You are a polite assistant. Answer in exactly one sentence.")
#     s += sgl.user(question)
#     s += sgl.assistant(sgl.gen("answer", max_tokens=60))
#
# if __name__ == "__main__":
#     sgl.set_default_backend(sgl.RuntimeEndpoint("http://127.0.0.1:8000"))
#     print(one_liner("What is ACID in databases?")["answer"])
# # Why this works: the system message sets persona and length; max_tokens
# # caps the budget so the model cannot ramble. Expected: one polite sentence.
# # </details>

# ---------------------------------------------------------------------------
# EXERCISE 2 (MEDIUM) — Persona-parameterized release-notes writer
# ---------------------------------------------------------------------------
# Title: Switch between developer and exec release notes
# Problem: Acme Platform needs the same commits summarized two ways: terse
# bullets for developers, and a one-paragraph executive summary for leadership.
# Use a system message whose persona is chosen by an argument.
# Acceptance criteria: persona="dev" yields grouped bullets; persona="exec"
# yields one paragraph; an invalid persona raises ValueError.
#
# Starter code:

# import sglang as sgl
#
# def release_notes(commits: str, persona: str) -> str:
#     # TODO: validate persona in {"dev", "exec"}
#     # TODO: build a system message that changes with persona
#     # TODO: call sgl.function internally and return the generated text
#     pass
#
# # <details><summary>Hint</summary>
# # Pick the system text from a dict keyed by persona; build the function
# # inside release_notes so the persona is captured.
# # </details>
#
# # <details><summary>Show solution</summary>
# import sglang as sgl
#
# def release_notes(commits: str, persona: str) -> str:
#     if persona not in {"dev", "exec"}:
#         raise ValueError(f"unknown persona: {persona}")
#     personas = {
#         "dev": "You are a release-notes writer for developers. "
#                "Output markdown grouped under Added, Changed, Fixed. One bullet per commit.",
#         "exec": "You are an executive-summary writer. Summarize the changes "
#                 "in one paragraph for leadership, no bullets, no jargon.",
#     }
#
#     @sgl.function
#     def _notes(s, raw: str):
#         s += sgl.system(personas[persona])
#         s += sgl.user(raw)
#         s += sgl.assistant(sgl.gen("notes", max_tokens=200))
#
#     sgl.set_default_backend(sgl.RuntimeEndpoint("http://127.0.0.1:8000"))
#     return _notes(commits)["notes"]
#
# if __name__ == "__main__":
#     commits = "feat(api): add /v1/exports\nfix(auth): refresh tokens early\nchore(deps): bump requests"
#     print(release_notes(commits, "dev"))
#     print(release_notes(commits, "exec"))
# # Why this works: a single function shape adapts its system message per
# # persona, so the same input yields two valid output styles. Validation
# # blocks unknown personas before any model call.
# # </details>

# ---------------------------------------------------------------------------
# EXERCISE 3 (CHALLENGING) — Multi-turn triage with a liability guardrail
# ---------------------------------------------------------------------------
# Title: Classify, then reply, without admitting liability
# Problem: Build a triage function that (1) classifies a ticket into one of
# {billing, shipping, defect, other}, (2) drafts a polite reply under 50
# words, and (3) never admits legal liability. Edge case: if the ticket text
# is empty or whitespace, raise ValueError before any model call.
# Acceptance criteria: returns {"category", "reply"}, reply never contains
# "liable"/"liability"/"at fault", and empty input raises immediately.
#
# Starter code:

# import sglang as sgl
#
# def triage(ticket_text: str) -> dict:
#     # TODO: validate input
#     # TODO: system message with persona + length + liability guardrail
#     # TODO: classify turn, then reply turn
#     pass
#
# # <details><summary>Hint</summary>
# # Use one sgl.system at the top, then two sgl.assistant turns. Check the
# # reply string for forbidden words after generation and re-gen if needed.
# # </details>
#
# # <details><summary>Show solution</summary>
# import sglang as sgl
#
# FORBIDDEN = {"liable", "liability", "at fault"}
#
# def triage(ticket_text: str) -> dict:
#     if not ticket_text or not ticket_text.strip():
#         raise ValueError("ticket_text must be non-empty")
#
#     @sgl.function
#     def _triage(s, text: str):
#         s += sgl.system(
#             "You are a polite Acme support assistant. "
#             "Reply in under 50 words and offer next steps. "
#         )
#         s += sgl.user(text)
#         s += sgl.assistant(sgl.gen("category", max_tokens=10))
#         s += sgl.assistant(sgl.gen("reply", max_tokens=80))
#
#     sgl.set_default_backend(sgl.RuntimeEndpoint("http://127.0.0.1:8000"))
#     st = _triage(ticket_text)
#     reply = st["reply"]
#     # Guardrail check: re-generate once if a forbidden word slipped in.
#     if any(w in reply.lower() for w in FORBIDDEN):
#         st = _triage(ticket_text)
#         reply = st["reply"]
#     return {"category": st["category"], "reply": reply}
#
# if __name__ == "__main__":
#     out = triage("My AcmePro blender arrived cracked and I want compensation.")
#     print(out)
# # Why this works: the system message sets tone/length, two assistant turns
# # give routing + reply, the forbidden-word check is a backstop for the
# # guardrail the model can still violate. Empty input is rejected upstream.
# # Expected: {"category": "defect", "reply": "...no liability wording..."}
# # </details>

# =============================================================================
# SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
# =============================================================================
#
# PITFALL 1 — System message placed AFTER the user turn
# Symptom: tone/length rules are ignored.
# Cause: order matters; the model treats the first messages as context.
# Fix: put sgl.system first.
#   s += sgl.system("...")   # FIRST
#   s += sgl.user(q)         # then user
#
# PITFALL 2 — Two sgl.system calls in one function
# Symptom: conflicting instructions; model picks one inconsistently.
# Cause: each call appends another system message.
# Fix: merge into one system message at the top.
#   s += sgl.system("persona + rule A + rule B")  # one, not two
#
# PITFALL 3 — Rules in the system message are not enforced by code
# Symptom: "under 50 words" sometimes yields 70.
# Cause: language models follow instructions probabilistically.
# Fix: also cap with max_tokens and post-validate when it must hold.
#   s += sgl.assistant(sgl.gen("reply", max_tokens=80))
#   if len(reply.split()) > 50: ...  # post-check
#
# PITFALL 4 — Persona string built from untrusted input
# Symptom: prompt injection overrides the persona.
# Cause: f-string interpolates user text into the system message.
# Fix: keep the system message constant; put variable content in the user turn.
#   s += sgl.system("You are a polite Acme agent.")  # constant
#   s += sgl.user(user_text)                         # variable here
#
# PITFALL 5 — Forgetting to set a backend before running
# Symptom: RuntimeError about no default backend.
# Cause: sgl.set_default_backend(...) was never called.
# Fix: point at a running server.
#   sgl.set_default_backend(sgl.RuntimeEndpoint("http://127.0.0.1:8000"))
#
# DEBUGGING CHECKLIST:
# 1. Confirm sgl.system is the FIRST append in the function.
# 2. Confirm only ONE system message per function (grep for sgl.system).
# 3. Confirm a backend is set (sgl.set_default_backend).
# 4. Confirm the server is up: curl http://127.0.0.1:8000/health.
# 5. Inspect the rendered prompt: print(state.text()) to see role order.

# =============================================================================
# SECTION 8 — CHEAT SHEET
# =============================================================================
#
# s += sgl.system(text)        -> add a system-role message (put FIRST)
# s += sgl.user(text)          -> add a user-role message
# s += sgl.assistant(text)     -> add an assistant-role message (literal)
# s += sgl.assistant(sgl.gen("name")) -> generate into variable "name"
#
# @sgl.function
# def fn(s, *args):
#     s += sgl.system("persona + rules")
#     s += sgl.user(...)
#     s += sgl.assistant(sgl.gen("reply"))
#
# Backend setup:
#   sgl.set_default_backend(sgl.RuntimeEndpoint("http://HOST:PORT"))
#
# Read results:
#   state = fn(input)
#   state["reply"]     # generated text
#   state.text()       # full rendered prompt (for debugging)
#
# Common system-message patterns:
#   persona:   "You are a polite Acme support agent."
#   length:    "Reply in under 50 words."
#   style:     "Output markdown grouped under Added, Changed, Fixed."
#   guardrail: "Never admit legal liability."
#   format:    "Answer in one sentence."

# =============================================================================
# SECTION 9 — WHAT TO LEARN NEXT
# =============================================================================
#
# - sgl.user / sgl.assistant turns and multi-turn chat: build on a system
#   message with several user/assistant exchanges and reference earlier turns.
# - sgl.gen parameters (max_tokens, temperature, stop): control how the
#   generation after your system message actually behaves.
# - Structured outputs (json_schema / regex / ebnf): when a system message
#   is "guidance" but you need a hard format guarantee, add a grammar.
# - Frontend primitives (sgl.image, sgl.startsgl, sgl.assistant_start): extend
#   the prompt graph beyond plain system/user/assistant text.
# - Radix attention and prefix caching: understand why a fixed system message
#   is cheap to reuse across many requests (shared prefix).
