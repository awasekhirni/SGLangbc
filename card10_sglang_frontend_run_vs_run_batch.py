# =============================================================================
# CARD 10 — SGLang Frontend: Run vs. Run_Batch
# Category: Frontend - Execution
# Skill Level: Beginner
# Reference: https://docs.sglang.io/references/frontend/frontend_tutorial.html
# =============================================================================
# Purpose: Execute SGLang frontend functions for single (run) or batched
# (run_batch) inputs.

# =============================================================================
# SECTION 1 — WHAT IS RUN VS RUN_BATCH? (ELI5)
# =============================================================================
# Imagine a washing machine. You can wash one shirt, or you can stuff a whole
# load of shirts in at once. The machine fills with water and runs the drum
# either way, so washing one shirt at a time means filling and draining the
# machine twenty times — slow and wasteful. Washing the whole load at once uses
# the same water and one drum cycle, so each shirt comes out clean for far less
# effort per shirt.
#
# In SGLang, a prompt is a shirt and the @sgl.function is the wash program.
# func.run(...) sends ONE prompt to the model server — useful when you have a
# single question right now. func.run_batch([...]) sends a whole LIST of
# prompts in one trip, and the server schedules them together so the GPU stays
# busy and each prompt costs less wall-clock time than running them one by one.
#
# The batch size is not a separate argument you tune: it is simply the length
# of the list you hand to run_batch. Ten dicts in the list means a batch of ten.
#
# Both return state objects — run returns ONE state, run_batch returns a LIST of
# states, one per input dict, in the same order you passed them in.
#
# So in code, that means: use run for a single live prompt, and run_batch with
# a list of input dicts when you have many prompts to process at once.

# =============================================================================
# SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
# =============================================================================
# Without run_batch, processing many prompts means a Python loop of run() calls,
# each one a separate round-trip to the server. The GPU sits idle between
# requests, latency adds up linearly, and a 1,000-item job takes 1,000 serial
# round-trips instead of a handful of batched ones.
#
# BEFORE — a serial loop of run() calls, one round-trip per ticket:

# from sglang import sgl, set_default_backend, RuntimeEndpoint
# set_default_backend(RuntimeEndpoint("http://localhost:30000"))
#
# @sgl.function
# def classify(s, ticket):
#     s += sgl.user(f"Classify department (billing/security/feature): {ticket}")
#     s += sgl.assistant(sgl.gen("dept", choices=["billing", "security", "feature"]))
#     return s["dept"]
#
# tickets = ["..."] * 200
# # 200 serial round-trips; GPU idles between each; slow.
# results = [classify.run(ticket=t)["dept"] for t in tickets]

# AFTER — one run_batch call hands all 200 inputs to the server at once:

from sglang import sgl, set_default_backend, RuntimeEndpoint

set_default_backend(RuntimeEndpoint("http://localhost:30000"))

@sgl.function
def classify(s, ticket):
    s += sgl.user(f"Classify department (billing/security/feature): {ticket}")
    s += sgl.assistant(sgl.gen("dept", choices=["billing", "security", "feature"]))
    return s["dept"]

tickets = ["Invoice INV-22047 double charge."] * 200
# One call, 200 inputs batched and scheduled together by the server.
states = classify.run_batch([{"ticket": t} for t in tickets])
results = [s["dept"] for s in states]
print(results[:3])

# What improved: the server schedules all inputs together so the GPU stays busy
# and total wall-clock time drops sharply versus 200 serial round-trips, while
# the call-site code stays a single line returning an ordered list of states.

# =============================================================================
# SECTION 3 — CORE MENTAL MODEL
# =============================================================================
# - @sgl.function defines a prompt graph with parameters (the function args).
#   Each arg becomes a key in the input dict passed to run / run_batch.
# - func.run(**kwargs) executes the graph ONCE and returns a single state.
#   Access generated fields with state["field_name"].
# - func.run_batch(list_of_dicts) executes the graph once PER dict, scheduled
#   together, and returns a LIST of states in the same order as the inputs.
# - The batch size is implicit: len(list_of_dicts). There is no separate
#   batch_size argument.
# - Both require a backend: set it once with set_default_backend(...) or pass
#   backend= per call.
#
# Execution flow:
#
#   func.run(arg1=v)               func.run_batch([{arg1:v1}, {arg1:v2}, ...])
#        |                                  |
#        v                                  v
#   one request ---> server           one batched request ---> server
#        |                                  |
#        v                                  v
#   single state                     scheduler runs them together on the GPU
#                                            |
#                                            v
#                                     [state_1, state_2, ...]  (same order)
#
# Common misconceptions:
# 1) "run_batch needs a batch_size argument." No. The batch size is just the
#    length of the input list; you control it by how many dicts you pass.
# 2) "run_batch reorders results by length." No. The returned states are in the
#    SAME ORDER as the input dicts, regardless of which finished first.
# 3) "run_batch only works with a local RuntimeEndpoint." No. It works with any
#    backend (RuntimeEndpoint, OpenAI, etc.) — it is a frontend feature.

# =============================================================================
# SECTION 4 — APPLICATION SCENARIOS
# =============================================================================

# -----------------------------------------------------------------------------
# Scenario 1 — Data processing: batch-classify Acme support tickets by department
# -----------------------------------------------------------------------------
# Problem: Acme's CX team receives ~2,000 tickets per day and must route each to
# billing, security, or feature support before a human reads it. A serial loop
# of run() calls takes ~40 minutes; the team needs it under 5 minutes.
# Why this concept fits: run_batch hands all tickets to the server in one call
# so the GPU stays saturated and total latency drops by an order of magnitude.

from sglang import sgl, set_default_backend, RuntimeEndpoint

set_default_backend(RuntimeEndpoint("http://localhost:30000"))

@sgl.function
def route_ticket(s, ticket_text):
    s += sgl.system("Classify the support ticket into exactly one department.")
    s += sgl.user(
        f"Departments: billing, security, feature. Ticket: {ticket_text}\n"
        "Reply with one word."
    )
    s += sgl.assistant(sgl.gen("dept", choices=["billing", "security", "feature"]))
    return s["dept"]

tickets = [
    "User jchen@acme.io reports invoice INV-22047 charged twice on Dec 1.",
    "API key sk-test-*** leaks in staging logs; please rotate immediately.",
    "Request: add CSV export to the inventory dashboard (like the PDF export).",
    "Billing: Pro tier renewal shows double charge for INV-22048.",
    "Suspected account takeover on user mokafor — login from new geo at 03:00.",
]

# run_batch takes a list of dicts; each dict maps function args to values.
states = route_ticket.run_batch([{"ticket_text": t} for t in tickets])
for ticket, state in zip(tickets, states):
    print(f"{state['dept']:>8}  <-  {ticket[:50]}")

# Expected output:
#  billing  <-  User jchen@acme.io reports invoice INV-22047 charged twice
# security  <-  API key sk-test-*** leaks in staging logs; please rotate
#  feature  <-  Request: add CSV export to the inventory dashboard
#  billing  <-  Billing: Pro tier renewal shows double charge for INV-22048
# security  <-  Suspected account takeover on user mokafor — login from new

# -----------------------------------------------------------------------------
# Scenario 2 — Web/API: generate product descriptions for an e-commerce catalog
# -----------------------------------------------------------------------------
# Problem: Acme Retail adds 500 new SKUs per week and needs a 20-word marketing
# description for each, generated overnight so the catalog is fresh by morning.
# The web admin triggers the job from a button; it must finish in one batch.
# Why this concept fits: run_batch processes the whole SKU list in one call,
# and the returned ordered list maps cleanly back to the input SKUs.

from sglang import sgl, set_default_backend, RuntimeEndpoint

set_default_backend(RuntimeEndpoint("http://localhost:30000"))

@sgl.function
def describe(s, sku, name):
    s += sgl.user(f"Write a 20-word product description for {name} (SKU {sku}).")
    s += sgl.assistant(sgl.gen("description", max_tokens=50, temperature=0.3))
    return s["description"]

catalog = [
    {"sku": "SKU-1024", "name": "Acme Wireless Ergonomic Mouse"},
    {"sku": "SKU-2048", "name": "Acme Mechanical Keyboard"},
    {"sku": "SKU-4096", "name": "Acme USB-C Docking Station"},
]

states = describe.run_batch(catalog)  # each dict already matches the args
for item, state in zip(catalog, states):
    print(f"{item['sku']}: {state['description']}")

# Expected output:
# SKU-1024: A contoured wireless mouse with silent clicks and all-day battery.
# SKU-2048: A tactile mechanical keyboard with hot-swappable switches and RGB.
# SKU-4096: A compact USB-C dock driving two displays, power, and peripherals.

# -----------------------------------------------------------------------------
# Scenario 3 — CLI/automation: batch-translate a folder of release notes
# -----------------------------------------------------------------------------
# Problem: The platform team writes release notes in English and ships localized
# copies in French and German. A CLI tool reads every .md file in a folder and
# must translate them all in one batch run rather than file by file.
# Why this concept fits: run_batch over the file list processes all notes in one
# call, and the ordered states zip back to the input filenames cleanly.

import os
from sglang import sgl, set_default_backend, RuntimeEndpoint

set_default_backend(RuntimeEndpoint("http://localhost:30000"))

@sgl.function
def translate(s, source_text, target_lang):
    s += sgl.system(f"You translate release notes into {target_lang}, preserving markdown.")
    s += sgl.user(source_text)
    s += sgl.assistant(sgl.gen("translated", max_tokens=400, temperature=0.2))
    return s["translated"]

NOTES_DIR = "/home/z/my-project/notes"
files = sorted(f for f in os.listdir(NOTES_DIR) if f.endswith(".md"))
# Read each file and build the input dicts for the batch.
inputs = []
for fname in files:
    with open(os.path.join(NOTES_DIR, fname), encoding="utf-8") as fh:
        inputs.append({"source_text": fh.read(), "target_lang": "French"})

states = translate.run_batch(inputs)
for fname, state in zip(files, states):
    print(f"== {fname} (FR) ==")
    print(state["translated"][:80])

# Expected output (illustrative):
# == 2026-12-01.md (FR) ==
# ## Notes de version — 2026-12-01
# - Ajout de l'export CSV pour le tableau de bord d'inventaire.

# =============================================================================
# SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
# =============================================================================
# We build an Acme ticket classifier incrementally: single run, then run_batch,
# then ordered result mapping, then per-item validation with a single-run
# fallback for any item that fails.

# -----------------------------------------------------------------------------
# Step 1 — minimal working version: a single run
# -----------------------------------------------------------------------------
# Goal: classify one ticket with run() and print the department.
from sglang import sgl, set_default_backend, RuntimeEndpoint

set_default_backend(RuntimeEndpoint("http://localhost:30000"))

@sgl.function
def classify(s, ticket):
    s += sgl.user(f"Classify department (billing/security/feature): {ticket}")
    s += sgl.assistant(sgl.gen("dept", choices=["billing", "security", "feature"]))
    return s["dept"]

state = classify.run(ticket="Invoice INV-22047 double charge.")
print(state["dept"])
# What changed: minimal wiring — one @sgl.function and one run() call.
# Why: establish the single-prompt path before batching.
# Run: python card10_*.py   Expected: "billing"
# Predict before you run: what does run() return — a dict or a state object?
# A state object; you read fields with state["dept"].

# -----------------------------------------------------------------------------
# Step 2 — add feature A: run_batch over a list of inputs
# -----------------------------------------------------------------------------
# Goal: classify many tickets in one batched call.
from sglang import sgl, set_default_backend, RuntimeEndpoint

set_default_backend(RuntimeEndpoint("http://localhost:30000"))

@sgl.function
def classify(s, ticket):
    s += sgl.user(f"Classify department (billing/security/feature): {ticket}")
    s += sgl.assistant(sgl.gen("dept", choices=["billing", "security", "feature"]))
    return s["dept"]

tickets = [
    "Invoice INV-22047 double charge.",
    "API key sk-test-*** leaks in staging logs.",
    "Add CSV export to the inventory dashboard.",
]
# run_batch takes a list of dicts; keys must match the function parameters.
states = classify.run_batch([{"ticket": t} for t in tickets])
# states is a LIST, one state per input dict, in the same order.
for t, st in zip(tickets, states):
    print(f"{st['dept']:>8}  <-  {t}")
# What changed: swapped run() for run_batch([...]) over a list of dicts.
# Why: one batched call replaces a serial loop; the GPU stays busy.
# Run: same command. Expected: three department labels, one per ticket.
# Predict: is the order of `states` guaranteed to match the input order? Yes —
# run_batch returns states in the same order as the input dicts.

# -----------------------------------------------------------------------------
# Step 3 — add feature B: map results back to inputs and handle larger batches
# -----------------------------------------------------------------------------
# Goal: keep the input id alongside each result so labels map back to source
# records, and process a larger list safely.
from sglang import sgl, set_default_backend, RuntimeEndpoint

set_default_backend(RuntimeEndpoint("http://localhost:30000"))

@sgl.function
def classify(s, ticket):
    s += sgl.user(f"Classify department (billing/security/feature): {ticket}")
    s += sgl.assistant(sgl.gen("dept", choices=["billing", "security", "feature"]))
    return s["dept"]

records = [
    {"id": "T-1001", "ticket": "Invoice INV-22047 double charge."},
    {"id": "T-1002", "ticket": "API key sk-test-*** leaks in staging logs."},
    {"id": "T-1003", "ticket": "Add CSV export to the inventory dashboard."},
    {"id": "T-1004", "ticket": "Suspected account takeover on user mokafor."},
]
# Build inputs carrying only the function arg; keep the id outside for mapping.
inputs = [{"ticket": r["ticket"]} for r in records]
states = classify.run_batch(inputs)
# Zip records (with ids) against the ordered states to label each source row.
labeled = [{"id": r["id"], "dept": s["dept"]} for r, s in zip(records, states)]
print(labeled)
# What changed: inputs are built from richer source records and results are
# zipped back with the source id so each label maps to its ticket.
# Why: real pipelines must return labeled rows, not bare strings.
# Run: same command. Expected: a list of {id, dept} dicts in input order.
# Predict: if a larger list has 1,000 items, does run_batch send 1,000 at once?
# Yes — chunk the list yourself if you need to cap memory or concurrency.

# -----------------------------------------------------------------------------
# Step 4 — refactor / harden: validate inputs and fall back per failed item
# -----------------------------------------------------------------------------
# Goal: reject malformed inputs before any call, and for any item whose batched
# state is missing the generated field, retry that one item with run().
import os
from sglang import sgl, set_default_backend, RuntimeEndpoint

set_default_backend(RuntimeEndpoint("http://localhost:30000"))

@sgl.function
def classify(s, ticket):
    if not ticket or not ticket.strip():
        raise ValueError("ticket must not be empty")  # guard inside the graph
    s += sgl.user(f"Classify department (billing/security/feature): {ticket}")
    s += sgl.assistant(sgl.gen("dept", choices=["billing", "security", "feature"]))
    return s["dept"]

def classify_batch(records):
    # Validate every input BEFORE building the batch; never send bad data.
    cleaned = []
    for r in records:
        if "ticket" not in r or not r["ticket"].strip():
            raise ValueError(f"record {r.get('id')} has an empty ticket")
        cleaned.append(r)
    inputs = [{"ticket": r["ticket"]} for r in cleaned]
    states = classify.run_batch(inputs)
    results = []
    for r, s in zip(cleaned, states):
        dept = s.get("dept")  # may be missing if that item failed mid-batch
        if not dept:          # per-item fallback: retry just this one with run()
            dept = classify.run(ticket=r["ticket"])["dept"]
        results.append({"id": r["id"], "dept": dept})
    return results

records = [
    {"id": "T-1001", "ticket": "Invoice INV-22047 double charge."},
    {"id": "T-1002", "ticket": "API key sk-test-*** leaks in staging logs."},
    {"id": "T-1003", "ticket": "Add CSV export to the inventory dashboard."},
]
print(classify_batch(records))
# What changed: input validation up front, and a per-item single-run fallback
# for any batched state missing the generated field.
# Why: a batch should not silently drop an item if the model returned no value
# for it; the fallback recovers that item without re-running the whole batch.
# Answer to the Step-1 prediction: run() returns a state object, not a dict;
# you index generated fields with state["dept"] or the safer state.get("dept").
# Run: python card10_*.py   Expected: a list of {id, dept} dicts, all populated.

# =============================================================================
# SECTION 6 — EXERCISES (EXACTLY 3) + SOLUTIONS
# =============================================================================

# -----------------------------------------------------------------------------
# Exercise 1 (EASY) — Single run: ask one question
# -----------------------------------------------------------------------------
# Title: Answer one question with run()
# Problem: Define an @sgl.function qa(s, question) that asks the model a
# question and stores the answer, then run it ONCE with run() for the question
# "What is AI?" and print the answer.
# Acceptance criteria:
#   - uses set_default_backend(RuntimeEndpoint("http://localhost:30000"))
#   - calls qa.run(question="What is AI?")
#   - prints the generated answer from the returned state
#
# Starter code:
# from sglang import sgl, set_default_backend, RuntimeEndpoint
# set_default_backend(RuntimeEndpoint("http://localhost:30000"))
# @sgl.function
# def qa(s, question):
#     # TODO: add a user turn with the question and gen("answer")
#     ...
# # TODO: call qa.run(question="What is AI?") and print the answer
#
# # <details><summary>Hint</summary>
# # Hint 1: s += sgl.user(question) adds the user turn.
# # Hint 2: s += sgl.assistant(sgl.gen("answer")) stores the reply under "answer".
# # Hint 3: state = qa.run(question=...); print(state["answer"]).
# # </details>

# <details><summary>Show solution</summary>
from sglang import sgl, set_default_backend, RuntimeEndpoint

set_default_backend(RuntimeEndpoint("http://localhost:30000"))

@sgl.function
def qa(s, question):
    s += sgl.user(question)
    s += sgl.assistant(sgl.gen("answer"))
    return s["answer"]

state = qa.run(question="What is AI?")
print(state["answer"])
# Expected output: AI is the field of building systems that perform tasks
# normally requiring human intelligence.
# Line-by-line:
#  - set_default_backend: every run() routes to the local SGLang server.
#  - @sgl.function qa: a prompt graph with one parameter, `question`.
#  - sgl.user(question): the user turn carrying the question text.
#  - sgl.gen("answer"): stores the model reply under the key "answer".
#  - qa.run(question=...): executes the graph ONCE, returns one state.
#  - state["answer"]: reads the generated reply from that state.
# Why this works: run() executes the graph for a single set of arguments and
# returns one state object whose generated fields you read by key.
# </details>

# -----------------------------------------------------------------------------
# Exercise 2 (MEDIUM) — run_batch over a list of questions
# -----------------------------------------------------------------------------
# Title: Answer many questions in one batched call
# Problem: Using the same qa function, answer three questions at once with
# run_batch. Print each question with its answer. Acceptance criteria:
#   - calls qa.run_batch([{...}, {...}, ...]) with at least 3 inputs
#   - prints each question/answer pair, in input order
#   - the printed order matches the input list order
#
# Starter code:
# from sglang import sgl, set_default_backend, RuntimeEndpoint
# set_default_backend(RuntimeEndpoint("http://localhost:30000"))
# @sgl.function
# def qa(s, question):
#     s += sgl.user(question)
#     s += sgl.assistant(sgl.gen("answer"))
#     return s["answer"]
# questions = ["What is AI?", "What is ML?", "What is a neural network?"]
# # TODO: build a list of dicts and call run_batch
# # TODO: print each question with its answer, in input order
#
# # <details><summary>Hint</summary>
# # Hint 1: inputs = [{"question": q} for q in questions].
# # Hint 2: states = qa.run_batch(inputs) returns a LIST of states.
# # Hint 3: zip(questions, states) preserves order for printing.
# # </details>

# <details><summary>Show solution</summary>
from sglang import sgl, set_default_backend, RuntimeEndpoint

set_default_backend(RuntimeEndpoint("http://localhost:30000"))

@sgl.function
def qa(s, question):
    s += sgl.user(question)
    s += sgl.assistant(sgl.gen("answer"))
    return s["answer"]

questions = ["What is AI?", "What is ML?", "What is a neural network?"]
inputs = [{"question": q} for q in questions]
states = qa.run_batch(inputs)  # returns a list of states, in input order
for q, st in zip(questions, states):
    print(f"Q: {q}\nA: {st['answer']}\n")
# Expected output:
# Q: What is AI?
# A: AI is the field of building systems that perform tasks requiring human intelligence.
# Q: What is ML?
# A: ML is the subset of AI where systems learn patterns from data.
# Q: What is a neural network?
# A: A neural network is a model of layers of connected units inspired by the brain.
# Line-by-line:
#  - inputs: a list of dicts whose keys match the function parameter `question`.
#  - run_batch(inputs): one batched call; the server schedules all three together.
#  - states: a list, one state per input dict, in the SAME order as inputs.
#  - zip(questions, states): pairs each question with its ordered state.
# Why this works: run_batch returns states in input order, so zipping the
# questions against the states labels each answer correctly without any index
# bookkeeping.
# </details>

# -----------------------------------------------------------------------------
# Exercise 3 (CHALLENGING) — Validated batch with per-item single-run fallback
# -----------------------------------------------------------------------------
# Title: Robust ticket classifier with validation and recovery
# Problem: Write classify_batch(records) that (1) validates each record has a
# non-empty `ticket`, raising ValueError with the record id if any is empty;
# (2) runs the batch with run_batch; (3) for any returned state whose "dept"
# field is missing/empty, retries that single record with run(); (4) returns a
# list of {id, dept} dicts in input order. Edge case: an empty ticket must
# raise BEFORE any network call, and a missing "dept" in a batched state must
# be recovered, not skipped.
# Acceptance criteria:
#   - empty ticket raises ValueError naming the record id, before any HTTP call
#   - a state with no "dept" is recovered via a run() retry, not dropped
#   - returned list is in input order with one dict per valid input
#
# Starter code:
# from sglang import sgl, set_default_backend, RuntimeEndpoint
# set_default_backend(RuntimeEndpoint("http://localhost:30000"))
# @sgl.function
# def classify(s, ticket):
#     s += sgl.user(f"Classify department (billing/security/feature): {ticket}")
#     s += sgl.assistant(sgl.gen("dept", choices=["billing", "security", "feature"]))
#     return s["dept"]
# def classify_batch(records):
#     # TODO: validate each record's ticket (raise with the id if empty)
#     # TODO: run_batch over the valid inputs
#     # TODO: for any state missing "dept", retry that one with run()
#     # TODO: return [{id, dept}, ...] in input order
#     ...
#
# # <details><summary>Hint</summary>
# # Hint 1: validate in a loop BEFORE building inputs; raise ValueError(f"... {id}").
# # Hint 2: read dept with state.get("dept") so a missing key returns None.
# # Hint 3: if not dept, retry with classify.run(ticket=record["ticket"])["dept"].
# # </details>

# <details><summary>Show solution</summary>
from sglang import sgl, set_default_backend, RuntimeEndpoint

set_default_backend(RuntimeEndpoint("http://localhost:30000"))

@sgl.function
def classify(s, ticket):
    s += sgl.user(f"Classify department (billing/security/feature): {ticket}")
    s += sgl.assistant(sgl.gen("dept", choices=["billing", "security", "feature"]))
    return s["dept"]

def classify_batch(records):
    # Validate every record BEFORE any network call.
    cleaned = []
    for r in records:
        if "ticket" not in r or not r["ticket"].strip():
            raise ValueError(f"record {r.get('id')} has an empty ticket")
        cleaned.append(r)
    inputs = [{"ticket": r["ticket"]} for r in cleaned]
    states = classify.run_batch(inputs)
    results = []
    for r, s in zip(cleaned, states):
        dept = s.get("dept")          # None if the field is missing for this item
        if not dept:                  # per-item recovery via a single run()
            dept = classify.run(ticket=r["ticket"])["dept"]
        results.append({"id": r["id"], "dept": dept})
    return results

records = [
    {"id": "T-1001", "ticket": "Invoice INV-22047 double charge."},
    {"id": "T-1002", "ticket": "API key sk-test-*** leaks in staging logs."},
    {"id": "T-1003", "ticket": "Add CSV export to the inventory dashboard."},
]
print(classify_batch(records))
# Expected output:
# [{'id': 'T-1001', 'dept': 'billing'}, {'id': 'T-1002', 'dept': 'security'}, {'id': 'T-1003', 'dept': 'feature'}]
# Line-by-line:
#  - validation loop: raises ValueError naming the id BEFORE run_batch, so no
#    HTTP call is made on bad input.
#  - inputs: only the function arg (`ticket`) per dict; the id stays outside.
#  - run_batch: one batched call; states come back in input order.
#  - s.get("dept"): safe read; returns None if that state has no "dept".
#  - if not dept: recover just that one item with run(); never drop it.
#  - results: one {id, dept} dict per valid input, in input order.
# Why this works: validation prevents wasted requests on bad data, and the
# per-item run() fallback guarantees every valid input produces a label even if
# the batched response was incomplete for one item.
# </details>

# =============================================================================
# SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
# =============================================================================
# Pitfall 1
#   Symptom: "Backend is not set" when calling run() or run_batch().
#   Cause: set_default_backend was never called and no backend= was passed.
#   Fix:
#     from sglang import set_default_backend, RuntimeEndpoint
#     set_default_backend(RuntimeEndpoint("http://localhost:30000"))
#
# Pitfall 2
#   Symptom: run_batch returns a single state, not a list (or you index [0] and
#   get a TypeError).
#   Cause: you passed a single dict instead of a LIST of dicts.
#   Fix: wrap the inputs in a list, one dict per item.
#     states = func.run_batch([{"q": v1}, {"q": v2}])  # list of dicts
#
# Pitfall 3
#   Symptom: results are misaligned with the source records.
#   Cause: you zipped the states against a reordered or filtered input list.
#   Fix: keep the source list and the inputs list in lockstep, and zip the
#   source list against the returned states (which are in input order).
#     for r, s in zip(records, states): ...
#
# Pitfall 4
#   Symptom: KeyError("dept") on some states from run_batch.
#   Cause: the model returned no value for that item (e.g. a choices mismatch),
#   so the field is absent from that state.
#   Fix: read with state.get("dept") and retry that one item with run().
#     dept = s.get("dept") or func.run(**that_input)["dept"]
#
# Pitfall 5
#   Symptom: huge run_batch call OOMs the server or times out.
#   Cause: the whole list was sent as one batch; too many tokens at once.
#   Fix: chunk the input list yourself into smaller batches.
#     for i in range(0, len(inputs), 64):
#         states += func.run_batch(inputs[i:i+64])
#
# Pitfall 6
#   Symptom: per-item arg names do not match the function parameters.
#   Cause: the dict keys differ from the @sgl.function argument names.
#   Fix: the dict keys must EXACTLY match the parameter names.
#     def qa(s, question): ...   # input dict key must be "question"
#
# Debugging checklist (5 items):
#   1) Is set_default_backend called BEFORE the first run/run_batch in this process?
#   2) Did you pass run_batch a LIST of dicts (not a single dict)?
#   3) Do the dict keys exactly match the @sgl.function parameter names?
#   4) Are you zipping the source list against the states in input order?
#   5) Are you reading generated fields with state.get(...) to survive a missing one?

# =============================================================================
# SECTION 8 — CHEAT SHEET
# =============================================================================
# @sgl.function def f(s, arg1, arg2): ...        # define a prompt graph
# s += sgl.user(text) / sgl.system(text)         # add a turn
# s += sgl.assistant(sgl.gen("key", ...))        # generate into state["key"]
# state = f.run(arg1=v1, arg2=v2)                # single execution -> ONE state
# states = f.run_batch([{...}, {...}, ...])      # batched -> LIST of states
# state["key"] / state.get("key")                # read a generated field
# set_default_backend(RuntimeEndpoint(url))      # where run/run_batch send requests
# run(..., backend=other)                        # per-call backend override
# choices=[...] on sgl.gen                       # constrained/regex generation
# batch size = len(list_of_dicts)                # implicit; no batch_size arg
# order: returned states match input dict order  # always, regardless of finish order

# =============================================================================
# SECTION 9 — WHAT TO LEARN NEXT
# =============================================================================
# 1) Multi-turn conversation with state — once run_batch works, build chats that
#    keep history across turns using the sgl.state object per item.
# 2) Python control flow inside @sgl.function — add if/for/while so a single
#    graph branches per input instead of one graph per case.
# 3) Structured generation (choices / regex / json_schema) on sgl.gen — pin the
#    output shape so run_batch returns reliably parseable fields per item.
# 4) Backend selection (RuntimeEndpoint vs OpenAI) — choose where run/run_batch
#    send requests, and switch between self-hosted and cloud without touching
#    the call sites.
# 5) Streaming with the OpenAI-compatible client — for live single-prompt output
#    where batching is not the right tool (e.g. an interactive chat session).
