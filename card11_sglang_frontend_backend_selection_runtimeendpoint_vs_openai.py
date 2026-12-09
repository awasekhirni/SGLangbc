# =============================================================================
# CARD 11 — SGLang Frontend: Backend Selection (RuntimeEndpoint vs OpenAI)
# Category: Frontend - Backends
# Skill Level: Beginner
# =============================================================================

# =============================================================================
# SECTION 1 — WHAT IS BACKEND SELECTION? (ELI5)
# =============================================================================
# Imagine you want to send a letter to a friend. You have two ways to deliver it:
# you can hand it to your own private courier (your friend who works in the same
# building as you), or you can give it to the big national postal service (Post
# Office Inc.) that delivers letters for everyone in the country.
#
# Your private courier is fast and free because he lives with you, but he only
# carries the kinds of letters your household writes. The national postal service
# handles every kind of letter in the world, but it costs a stamp and you have to
# trust them with your message.
#
# In SGLang, the "letter" is your prompt, and the "courier" or "postal service"
# is called a backend. set_default_backend() is the address book where you write
# down which delivery service to use for every letter you send from now on.
#
# RuntimeEndpoint is your own courier — a self-hosted SGLang server running on
# your machine. OpenAI is the national postal service — a remote paid API.
#
# So in code, that means you tell SGLang once "send my prompts here", and every
# @sgl.function you run afterward routes through that chosen delivery service.

# =============================================================================
# SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
# =============================================================================
# Without a default backend, every SGLang call would either need a backend
# passed explicitly every time, or it would guess — leading to "backend not set"
# errors and silent routing to the wrong endpoint. Teams especially suffer when
# a developer writes code against a local SGLang server, then a teammate runs
# the same code expecting OpenAI and gets connection refused errors.

# --- BEFORE: no default backend, fragile and repeated wiring ----------------
# from sglang import sgl, set_default_backend
#
# @sgl.function
# def summarize(s, text):
#     s += sgl.system("Summarize the following support ticket.")
#     s += sgl.user(text)
#     s += sgl.assistant(sgl.gen("summary"))
#
# # Problem 1: callers must remember to pass a backend each call, or it errors.
# # Problem 2: switching providers means editing call sites scattered everywhere.
# state = summarize.run(ticket_text, backend=__import__("sglang").RuntimeEndpoint("http://localhost:30000"))

# --- AFTER: one set_default_backend call, every run uses it -----------------
from sglang import set_default_backend, RuntimeEndpoint, OpenAI

# Choose once, at process start. Every @sgl.function below inherits this.
set_default_backend(RuntimeEndpoint("http://localhost:30000"))

@sgl.function
def summarize(s, text):
    s += sgl.system("Summarize the following support ticket.")
    s += sgl.user(text)
    s += sgl.assistant(sgl.gen("summary"))

# No backend argument needed — the default is used automatically.
state = summarize.run("Customer reports login timeout at 9am daily.")
# state["summary"] now holds the model's summary from the local server.
print(state["summary"])

# What improved: a single source of truth for the endpoint, zero backend
# arguments at call sites, and swapping providers becomes a one-line change.

# =============================================================================
# SECTION 3 — CORE MENTAL MODEL
# =============================================================================
# - A backend is a destination: it takes prompts and returns completions.
# - set_default_backend() writes that destination into SGLang's process-global
#   configuration, so all subsequent runs use it unless overridden per-call.
# - RuntimeEndpoint points at an http(s) URL of a running sglang server.
# - OpenAI points at OpenAI's cloud API and requires OPENAI_API_KEY in env.
# - You can still override per-call via run(..., backend=...) when needed.
#
# Internal flow:
#
#   @sgl.function          set_default_backend(X)        backend X
#        |                       |                          |
#        v                       v                          v
#   func.run(args) ---> [resolve backend: per-call? default?] ---> HTTP POST ---> model
#        ^                                                            |
#        |____________________________________________________________|
#                              state object returned
#
# Common misconceptions:
# 1) "set_default_backend changes the server itself." Wrong — it only changes
#    where the SGLang frontend SENDS requests. The server is untouched.
# 2) "You must restart Python to switch backends." Wrong — calling
#    set_default_backend again mid-process updates it immediately.
# 3) "OpenAI() takes a URL like RuntimeEndpoint." Wrong — OpenAI() takes a
#    model name string; the URL is fixed to OpenAI's API.

# =============================================================================
# SECTION 4 — APPLICATION SCENARIOS
# =============================================================================

# -----------------------------------------------------------------------------
# Scenario 1 — Data Processing: batch-summarize Acme Corp support tickets
# -----------------------------------------------------------------------------
# Problem: Acme's CX team receives ~5,000 tickets/day. Analysts need a one-line
# summary on each before routing. They run an on-prem SGLang server (GPU box in
# the data center) for privacy and cost control.
# Why this concept fits: set_default_backend(RuntimeEndpoint(...)) wires the
# whole batch pipeline to the local server with one line, no per-call config.

import os
from sglang import sgl, set_default_backend, RuntimeEndpoint

set_default_backend(RuntimeEndpoint("http://localhost:30000"))

@sgl.function
def ticket_summary(s, ticket_text):
    s += sgl.system("You summarize customer support tickets in one sentence.")
    s += sgl.user(ticket_text)
    s += sgl.assistant(sgl.gen("summary", max_tokens=60, temperature=0.1))
    return s["summary"]

tickets = [
    "User jchen@acme.io reports the exports page hangs after 10k rows. Browser Chrome 124.",
    "Billing: invoice INV-22047 shows double charge for the Pro tier renewal on Dec 1.",
    "API key sk-test-*** returns 401 only when called from the staging cluster.",
]

for t in tickets:
    state = ticket_summary.run(t)
    print(state["summary"])

# Expected output (illustrative):
# Export page times out on large datasets; user requests a pagination fix.
# Customer flagged a duplicate Pro renewal charge on invoice INV-22047.
# Staging-only 401 on the test API key suggests an environment scoping issue.

# -----------------------------------------------------------------------------
# Scenario 2 — Web/API: route chat to OpenAI for a SaaS assistant
# -----------------------------------------------------------------------------
# Problem: A SaaS "helpdesk copilot" web app needs GPT-class reasoning but the
# team has no GPU infrastructure. They want to ship fast and pay per token.
# Why this concept fits: set_default_backend(OpenAI("gpt-3.5-turbo")) plugs the
# same frontend code into OpenAI with no logic changes.

from sglang import set_default_backend, OpenAI

# Requires: export OPENAI_API_KEY="sk-..." before starting the process.
if not os.environ.get("OPENAI_API_KEY"):
    raise RuntimeError("OPENAI_API_KEY must be set in the environment.")
set_default_backend(OpenAI("gpt-3.5-turbo"))

@sgl.function
def copilot_reply(s, user_question):
    s += sgl.system("You are Acme's helpdesk copilot. Be concise and friendly.")
    s += sgl.user(user_question)
    s += sgl.assistant(sgl.gen("reply", max_tokens=200, temperature=0.6))
    return s["reply"]

# Simulated incoming request from the web frontend.
incoming = "How do I invite my team to the Acme workspace?"
state = copilot_reply.run(incoming)
print(state["reply"])

# Expected output (illustrative):
# Go to Settings > Team > Invite Members, paste their emails, and click Send.

# -----------------------------------------------------------------------------
# Scenario 3 — CLI/automation: dev-vs-prod backend toggle via env var
# -----------------------------------------------------------------------------
# Problem: A CLI tool used both locally (against a dev SGLang server) and in CI
# (against OpenAI) needs to switch backends without code edits.
# Why this concept fits: read an env var once at startup and call
# set_default_backend with the matching provider.

import os
from sglang import set_default_backend, RuntimeEndpoint, OpenAI

def configure_backend():
    backend_choice = os.environ.get("ACME_BACKEND", "local").lower()
    if backend_choice == "openai":
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("ACME_BACKEND=openai requires OPENAI_API_KEY.")
        set_default_backend(OpenAI("gpt-3.5-turbo"))
        print("[backend] OpenAI gpt-3.5-turbo")
    else:
        url = os.environ.get("ACME_SGLANG_URL", "http://localhost:30000")
        set_default_backend(RuntimeEndpoint(url))
        print(f"[backend] SGLang RuntimeEndpoint {url}")

configure_backend()

@sgl.function
def classify(s, text):
    s += sgl.user(f"Classify sentiment (positive/neutral/negative): {text}")
    s += sgl.assistant(sgl.gen("sentiment", choices=["positive", "neutral", "negative"]))
    return s["sentiment"]

# Run with: ACME_BACKEND=openai OPENAI_API_KEY=sk-... python card11_*.py
#   or     : ACME_BACKEND=local python card11_*.py
print(classify.run("The new billing flow is fantastic, saved me 20 minutes.")["sentiment"])

# Expected output:
# [backend] SGLang RuntimeEndpoint http://localhost:30000
# positive

# =============================================================================
# SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
# =============================================================================
# We build an inventory-descriptions generator incrementally.

# -----------------------------------------------------------------------------
# Step 1 — minimal working version
# -----------------------------------------------------------------------------
# Goal: route a single product description request to a local SGLang server.
from sglang import sgl, set_default_backend, RuntimeEndpoint

set_default_backend(RuntimeEndpoint("http://localhost:30000"))

@sgl.function
def describe_product(s, sku, name):
    s += sgl.user(f"Write a 20-word product description for {name} (SKU {sku}).")
    s += sgl.assistant(sgl.gen("description", max_tokens=50, temperature=0.3))
    return s["description"]

state = describe_product.run("SKU-1024", "Acme Wireless Ergonomic Mouse")
print(state["description"])
# What changed: minimal wiring — one set_default_backend, one function.
# Run: python card11_*.py   Expected: a single ~20-word description printed.

# Predict before you run: what happens if the server at :30000 is offline?
# Answer below in Step 4.

# -----------------------------------------------------------------------------
# Step 2 — add feature A: fall back to OpenAI if local is unreachable
# -----------------------------------------------------------------------------
# We keep the default as local but allow a per-call OpenAI backend override
# for the catalog pipeline that must not fail.
from sglang import OpenAI

@sgl.function
def describe_product(s, sku, name):
    s += sgl.user(f"Write a 20-word product description for {name} (SKU {sku}).")
    s += sgl.assistant(sgl.gen("description", max_tokens=50, temperature=0.3))
    return s["description"]

# Per-call override (does NOT change the global default).
openai_backend = OpenAI("gpt-3.5-turbo")
state = describe_product.run("SKU-2048", "Acme Mechanical Keyboard", backend=openai_backend)
print(state["description"])
# What changed: introduced backend= override so one call uses OpenAI while the
# process default stays local. Run: same command. Expected: description printed,
# routed through OpenAI.

# Predict before you run: does set_default_backend still read "local" afterward?
# Yes — per-call overrides do not mutate the default.

# -----------------------------------------------------------------------------
# Step 3 — add feature B: validate inputs before sending
# -----------------------------------------------------------------------------
# Add SKU format validation so bad data never reaches the model.
import re

SKU_RE = re.compile(r"^SKU-\d{3,6}$")

@sgl.function
def describe_product(s, sku, name):
    if not SKU_RE.match(sku):
        raise ValueError(f"Bad SKU format: {sku}")
    if not name or len(name) > 80:
        raise ValueError("name must be 1-80 chars")
    s += sgl.user(f"Write a 20-word product description for {name} (SKU {sku}).")
    s += sgl.assistant(sgl.gen("description", max_tokens=50, temperature=0.3))
    return s["description"]

try:
    describe_product.run("BAD-SKU", "Acme Mouse")
except ValueError as e:
    print(f"[rejected] {e}")
# What changed: guard clauses reject malformed SKUs/names before any HTTP call.
# Run: same command. Expected: [rejected] Bad SKU format: BAD-SKU

# Predict before you run: does a rejected input consume any tokens? No.

# -----------------------------------------------------------------------------
# Step 4 — refactor / harden: connection error handling + env-driven backend
# -----------------------------------------------------------------------------
# Wrap the default-backend choice in a helper that picks local-or-OpenAI from
# env, validates reachability of the local endpoint, and degrades gracefully.
import os
import urllib.request

def pick_backend():
    choice = os.environ.get("ACME_BACKEND", "local").lower()
    if choice == "openai":
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY unset; cannot use OpenAI backend.")
        return OpenAI("gpt-3.5-turbo")
    url = os.environ.get("ACME_SGLANG_URL", "http://localhost:30000")
    try:
        # Quick health probe (GET /health); 5s timeout.
        urllib.request.urlopen(url + "/health", timeout=5).read()
    except Exception as exc:
        raise RuntimeError(f"Local SGLang server unreachable at {url}: {exc}") from exc
    return RuntimeEndpoint(url)

set_default_backend(pick_backend())

@sgl.function
def describe_product(s, sku, name):
    if not SKU_RE.match(sku) or not name or len(name) > 80:
        raise ValueError("invalid sku/name")
    s += sgl.user(f"Write a 20-word product description for {name} (SKU {sku}).")
    s += sgl.assistant(sgl.gen("description", max_tokens=50, temperature=0.3))
    return s["description"]

print(describe_product.run("SKU-4096", "Acme USB-C Docking Station")["description"])
# What changed: backend selection is env-driven, validated, and fails fast with
# a clear message instead of a deep stack trace inside SGLang.
# Answer to the Step-1 prediction: an offline local server now raises
# "Local SGLang server unreachable at ..." at startup, not mid-generation.
# Run: ACME_BACKEND=local python card11_*.py   Expected: description printed,
# or a clear RuntimeError if the server is down.

# =============================================================================
# SECTION 6 — EXERCISES + SOLUTIONS
# =============================================================================

# -----------------------------------------------------------------------------
# Exercise 1 (EASY) — Switch the default backend to OpenAI
# -----------------------------------------------------------------------------
# Title: Route every call to OpenAI
# Problem: Write a script that sets OpenAI as the default backend for the
# model "gpt-3.5-turbo", checks that OPENAI_API_KEY is present, and runs a
# single @sgl.function that returns a one-line greeting.
# Acceptance criteria:
#   - raises a clear error if OPENAI_API_KEY is missing
#   - prints the greeting returned by the model
#
# Starter code:
# from sglang import sgl, set_default_backend, OpenAI
# import os
# # TODO: validate env var
# # TODO: set default backend to OpenAI("gpt-3.5-turbo")
# @sgl.function
# def greet(s, name):
#     # TODO: ask for a one-line greeting
#     ...
# print(greet.run("Priya")["greeting"])
#
# # <details><summary>Hint</summary>
# # Hint 1: use os.environ.get("OPENAI_API_KEY") and raise if falsy.
# # Hint 2: set_default_backend(OpenAI("gpt-3.5-turbo")).
# # Hint 3: s += sgl.user(...); s += sgl.assistant(sgl.gen("greeting")).
# # </details>

# <details><summary>Show solution</summary>
from sglang import sgl, set_default_backend, OpenAI
import os

if not os.environ.get("OPENAI_API_KEY"):
    raise RuntimeError("OPENAI_API_KEY is not set in the environment.")
set_default_backend(OpenAI("gpt-3.5-turbo"))

@sgl.function
def greet(s, name):
    s += sgl.user(f"Greet {name} in one friendly sentence.")
    s += sgl.assistant(sgl.gen("greeting", max_tokens=40, temperature=0.7))
    return s["greeting"]

print(greet.run("Priya")["greeting"])
# Expected output: Hi Priya! Great to have you on the Acme platform today.
# Line-by-line:
#  - import os: needed to read the API key from the environment.
#  - raise if key missing: fail fast with a human-readable cause.
#  - set_default_backend(OpenAI(...)): every run now routes to OpenAI.
#  - @sgl.function greet: defines the prompt graph.
#  - sgl.gen("greeting", ...): stores the model output under key "greeting".
# Why this works: the default backend is set before any run(), so greet.run
# resolves to OpenAI automatically; the key guard prevents a cryptic 401.
# </details>

# -----------------------------------------------------------------------------
# Exercise 2 (MEDIUM) — Per-call backend override for a sensitive request
# -----------------------------------------------------------------------------
# Title: Keep local default, route one call to OpenAI
# Problem: Acme's PII redaction pipeline runs on a local SGLang server by
# default, but a single "executive summary" call must use OpenAI for higher
# quality. Keep the default as RuntimeEndpoint(local), but run the executive
# summary call through OpenAI via per-call override.
# Acceptance criteria:
#   - default backend is RuntimeEndpoint("http://localhost:30000")
#   - exactly one call uses backend=OpenAI("gpt-3.5-turbo")
#   - other calls use the default (no backend argument)
#
# Starter code:
# from sglang import sgl, set_default_backend, RuntimeEndpoint, OpenAI
# # TODO: set default to local
# @sgl.function
# def redact(s, note):
#     # TODO: redact PII in the note
#     ...
# @sgl.function
# def exec_summary(s, note):
#     # TODO: executive summary
#     ...
# # TODO: run redact on default, run exec_summary on OpenAI override
#
# # <details><summary>Hint</summary>
# # Hint 1: set_default_backend(RuntimeEndpoint("http://localhost:30000")).
# # Hint 2: build openai_be = OpenAI("gpt-3.5-turbo") once.
# # Hint 3: pass backend=openai_be to the exec_summary.run call only.
# # </details>

# <details><summary>Show solution</summary>
from sglang import sgl, set_default_backend, RuntimeEndpoint, OpenAI

set_default_backend(RuntimeEndpoint("http://localhost:30000"))
openai_be = OpenAI("gpt-3.5-turbo")

@sgl.function
def redact(s, note):
    s += sgl.system("Replace names and emails in the text with [REDACTED].")
    s += sgl.user(note)
    s += sgl.assistant(sgl.gen("redacted", max_tokens=120, temperature=0.0))
    return s["redacted"]

@sgl.function
def exec_summary(s, note):
    s += sgl.system("Write a one-sentence executive summary.")
    s += sgl.user(note)
    s += sgl.assistant(sgl.gen("summary", max_tokens=60, temperature=0.3))
    return s["summary"]

raw = "Patient Jane Doe (jane.doe@acme-clinic.io) reported chest pain at 8am."
print(redact.run(raw)["redacted"])                              # uses default local
print(exec_summary.run(raw, backend=openai_be)["summary"])      # uses OpenAI
# Expected output:
# Patient [REDACTED] ([REDACTED]) reported chest pain at 8am.
# A patient flagged morning chest pain, triggering an intake review.
# Line-by-line:
#  - set_default_backend(local): all calls default to the local server.
#  - openai_be = OpenAI(...): prepared once, reused for the override.
#  - redact.run(raw): no backend arg -> uses default RuntimeEndpoint.
#  - exec_summary.run(raw, backend=openai_be): explicit override -> OpenAI.
# Why this works: per-call backend= takes precedence over the process default
# for that single call only, leaving everything else on the local server.
# </details>

# -----------------------------------------------------------------------------
# Exercise 3 (CHALLENGING) — Env-driven backend with reachability + fallback
# -----------------------------------------------------------------------------
# Title: Pick backend from env, probe local health, fall back to OpenAI
# Problem: Write configure_backend() that reads ACME_BACKEND. If "local", it
# probes http://localhost:30000/health with a 2s timeout; if the probe fails,
# it falls back to OpenAI ONLY if OPENAI_API_KEY is set, otherwise raises.
# Then run a classify function and print the chosen backend and result.
# Acceptance criteria:
#   - never silently uses a dead local server
#   - prints which backend was chosen
#   - raises a clear error if both local and OpenAI are unavailable
#
# Starter code:
# import os, urllib.request
# from sglang import set_default_backend, RuntimeEndpoint, OpenAI
# def configure_backend():
#     # TODO: read env, probe local health, fall back to OpenAI, else raise
#     ...
#     return chosen_name
# # TODO: define @sgl.function classify and run it
#
# # <details><summary>Hint</summary>
# # Hint 1: urllib.request.urlopen(url+"/health", timeout=2) inside try/except.
# # Hint 2: on failure, check os.environ.get("OPENAI_API_KEY") before falling back.
# # Hint 3: return a label so callers can print which backend was chosen.
# # </details>

# <details><summary>Show solution</summary>
import os
import urllib.request
from sglang import sgl, set_default_backend, RuntimeEndpoint, OpenAI

def configure_backend():
    choice = os.environ.get("ACME_BACKEND", "local").lower()
    if choice == "local":
        url = os.environ.get("ACME_SGLANG_URL", "http://localhost:30000")
        try:
            urllib.request.urlopen(url + "/health", timeout=2).read()
            set_default_backend(RuntimeEndpoint(url))
            return f"local:{url}"
        except Exception:
            if os.environ.get("OPENAI_API_KEY"):
                set_default_backend(OpenAI("gpt-3.5-turbo"))
                return "openai:fallback"
            raise RuntimeError("Local SGLang down and OPENAI_API_KEY unset.")
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("ACME_BACKEND=openai requires OPENAI_API_KEY.")
    set_default_backend(OpenAI("gpt-3.5-turbo"))
    return "openai:explicit"

chosen = configure_backend()
print(f"[backend chosen] {chosen}")

@sgl.function
def classify(s, text):
    s += sgl.user(f"Classify sentiment as positive, neutral, or negative: {text}")
    s += sgl.assistant(sgl.gen("sentiment", choices=["positive", "neutral", "negative"]))
    return s["sentiment"]

print(classify.run("Acme's new dashboard is blazing fast and beautiful.")["sentiment"])
# Expected output:
# [backend chosen] local:http://localhost:30000
# positive
# (If local is down but OPENAI_API_KEY is set: [backend chosen] openai:fallback)
# Line-by-line:
#  - configure_backend reads env; defaults to "local".
#  - urllib probe: 2s timeout; success -> RuntimeEndpoint; failure -> fallback.
#  - fallback only if OPENAI_API_KEY present; otherwise raise with clear cause.
#  - returns a label so the caller can log which path was taken.
#  - classify.run uses whatever backend was set as default.
# Why this works: the health probe guarantees we never send prompts to a dead
# server, the fallback keeps the pipeline running when OpenAI is available,
# and the explicit raise prevents silent failure when neither is usable.
# </details>

# =============================================================================
# SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
# =============================================================================
# Pitfall 1
#   Symptom: "ValueError: Backend is not set" when calling func.run().
#   Cause: set_default_backend was never called and no backend= was passed.
#   Fix:
#     from sglang import set_default_backend, RuntimeEndpoint
#     set_default_backend(RuntimeEndpoint("http://localhost:30000"))
#
# Pitfall 2
#   Symptom: OpenAI calls fail with HTTP 401 Unauthorized.
#   Cause: OPENAI_API_KEY missing or wrong in the environment.
#   Fix:
#     import os
#     assert os.environ.get("OPENAI_API_KEY"), "set OPENAI_API_KEY"
#     set_default_backend(OpenAI("gpt-3.5-turbo"))
#
# Pitfall 3
#   Symptom: Connection refused to http://localhost:30000.
#   Cause: no sglang server running, or wrong port/host.
#   Fix:
#     # Start a server first:
#     # python -m sglang.launch_server --model-path Qwen/Qwen2.5-7B-Instruct --port 30000
#     # Then point RuntimeEndpoint at the matching host:port.
#
# Pitfall 4
#   Symptom: You "switched" backends but calls still hit the old endpoint.
#   Cause: you called set_default_backend on a stale import path or in a
#          subprocess that the worker doesn't share.
#   Fix: call set_default_backend in the same process that calls func.run().
#
# Pitfall 5
#   Symptom: OpenAI("http://localhost:30000") crashes / is ignored.
#   Cause: OpenAI() takes a MODEL NAME, not a URL. Use RuntimeEndpoint for URLs.
#   Fix:
#     set_default_backend(OpenAI("gpt-3.5-turbo"))            # model name
#     set_default_backend(RuntimeEndpoint("http://..."))      # url
#
# Pitfall 6
#   Symptom: per-call backend= override seems to change the global default.
#   Cause: misreading; per-call overrides are scoped to that call only.
#   Fix: nothing to fix — verify with get_default_backend() before and after.
#
# Debugging checklist (5 items):
#   1) Is set_default_backend called BEFORE the first func.run() in this process?
#   2) For OpenAI, is OPENAI_API_KEY exported in the shell that started Python?
#   3) For RuntimeEndpoint, does curl <url>/health return 200?
#   4) Did you pass OpenAI(...) a model name and RuntimeEndpoint(...) a URL?
#   5) Are you measuring the right process? (subprocess/worker default differs)

# =============================================================================
# SECTION 8 — CHEAT SHEET
# =============================================================================
# set_default_backend(backend)            # set process-global default
# RuntimeEndpoint("http://host:port")     # backend = self-hosted sglang server
# OpenAI("model-name")                    # backend = OpenAI cloud API (needs key)
# func.run(args, backend=other_backend)   # per-call override (default unchanged)
# os.environ["OPENAI_API_KEY"]            # required for OpenAI backend
# backend == RuntimeEndpoint | OpenAI     # two built-in backend types
# Health probe: GET <url>/health          # quick reachability check
# Switch mid-process: call set_default_backend again — takes effect immediately
# get_default_backend()                   # inspect current default (if exposed)

# =============================================================================
# SECTION 9 — WHAT TO LEARN NEXT
# =============================================================================
# 1) Multi-turn conversation with state — once a backend is chosen, build chats
#    that keep history across turns using the sgl.state object.
# 2) Python control flow inside @sgl.function — add if/for/while to make the
#    program dynamic instead of a single straight prompt.
# 3) OpenAI-compatible streaming — set stream=True to receive tokens live; pairs
#    well with any backend, including RuntimeEndpoint.
# 4) Server-side tool-call parser selection — when your backend is a local
#    sglang server, choose --tool-call-parser to match your model family.
# 5) Batched/offline inference with sglang offline mode — push many prompts
#    through the chosen backend efficiently for data-processing pipelines.
