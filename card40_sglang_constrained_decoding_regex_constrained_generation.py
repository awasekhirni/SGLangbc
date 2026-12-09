# =============================================================================
# CARD 40 — SGLang Constrained Decoding: Regex-Constrained Generation
# Category:    Constrained Decoding - Regex
# Skill Level: Intermediate
# =============================================================================
#
# ELI5: You can tell the model to only generate text that matches a pattern,
# like an IP address or a date.
#
# References:
#   https://docs.sglang.io/references/frontend/frontend_tutorial.html
# =============================================================================
#
# Documentation is comments; code blocks are runnable SGLang frontend code.
# Requires an SGLang server (python -m sglang.launch_server --model-path
# Qwen/Qwen2.5-7B-Instruct --port 30000) and `pip install sglang`.


# =============================================================================
# SECTION 1 — WHAT IS REGEX-CONSTRAINED GENERATION? (ELI5)
# =============================================================================
#
# Imagine a form that only lets you type digits into the phone-number box and
# dashes into the date box. No matter what you press, the box refuses wrong
# characters, so the answer is always a valid phone number or date when you
# finish. You still choose the digits, but the field shape is locked.
#
# Regex-constrained generation does this for a language model. You give sgl.gen()
# a regular expression, and SGLang compiles it into a finite-state machine (FSM).
# At every generation step, the engine masks out any token that would push the
# text off a valid path through the FSM, so the model can only emit text that
# matches the regex. Long forced stretches (like the dashes in a date) are
# detected and skipped in a single forward pass, so the constraint is fast.
#
# So in code, that means: pass regex=r"..." to sgl.gen() and the output is
# guaranteed to match the pattern — an IP, a date, a yes/no, a phone number —
# with no post-hoc parsing or retries.


# =============================================================================
# SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
# =============================================================================
#
# Pain point: you ask the model "what is the server's IP?" and parse the answer
# with a regex afterward. The model says "192.168.0.1 (the default gateway)" or
# "around 10.0.0.5-ish" or "I'm not sure". Your parser fails on the extra words,
# and retrying wastes tokens and latency.
#
# --- BEFORE: free generation + retry loop -------------------------------
#
# for _ in range(5):
#     out = model.generate(prompt, max_tokens=16)
#     m = re.search(r"\d+\.\d+\.\d+\.\d+", out)
#     if m:
#         ip = m.group(); break
# else:
#     ip = None        # gave up; downstream code must handle None
#
# --- AFTER: constrained, one call, always valid -------------------------

import sglang as sgl
import re

# A reusable IPv4 regex (four octets 0-255).
IPV4_REGEX = r"((25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(25[0-5]|2[0-4]\d|[01]?\d\d?)"

@sgl.function
def gen_ip_demo(s, host_hint):
    s += sgl.user(f"Name a plausible private IPv4 address for {host_hint}.")
    s += sgl.assistant(sgl.gen("ip", regex=IPV4_REGEX, max_tokens=16))
#
# What improved: the output is guaranteed to match the regex, so no parsing, no
# retries, no None branch. The model still chooses the digits, but the surface
# form is locked to the pattern. This makes regex constraints well-suited for
# any field with a known shape: IPs, dates, phone numbers, IDs, yes/no answers.


# =============================================================================
# SECTION 3 — CORE MENTAL MODEL
# =============================================================================
#
# - sgl.gen("var", regex=r"...", max_tokens=N) generates text that matches the
#   regex exactly, stored under var.
# - SGLang compiles the regex into an FSM (finite-state machine) over tokens.
# - At each step, only tokens that keep the partial string on a valid FSM path
#   are allowed; everything else is masked to -inf before sampling.
# - Deterministic stretches (tokens the FSM forces, like the dot in "1.2.3.4")
#   are detected and emitted in a single forward pass — no per-token round trips.
# - The constraint shapes the surface form; the model still supplies the choices
#   (which digits, which branch of an alternation) consistent with the prompt.
#
#   regex -> compile -> FSM over the tokenizer's vocabulary
#   each step: mask logits to tokens on a valid FSM path -> sample -> advance FSM
#   forced runs (e.g., literal ".") jumped in one forward pass
#
# Misconceptions corrected:
# 1. "The regex chooses the output." No — the regex only restricts the allowed
#    tokens; the model still picks among valid ones based on the prompt. A regex
#    of \d+ does not decide which digits; it guarantees they are digits.
# 2. "Any regex works." Most do, but extremely complex or pathological patterns
#    (catastrophic backtracking, huge character classes) can be slow to compile
#    or bloat the FSM. Prefer simple, anchored patterns.
# 3. "Constrained output is always correct output." The shape is correct, but
#    the value can still be wrong (a valid IP that is not the real server IP).
#    The regex guarantees format, not factual accuracy.


# =============================================================================
# SECTION 4 — APPLICATION SCENARIOS (AT LEAST 3)
# =============================================================================

# -----------------------------------------------------------------------------
# Scenario 4.1 — Generating an IP address (Acme network ops)
# Problem: Acme's ops bot must emit a server IP for a config template. Free text
# often adds prose ("the IP is ...") that breaks templating.
# Why it fits: the regex locks the output to a syntactically valid IPv4 address.
# -----------------------------------------------------------------------------
@sgl.function
def generate_ip(s, host_hint):
    s += sgl.user(f"Name a plausible private IPv4 address for {host_hint}.")
    s += sgl.assistant(sgl.gen("ip", regex=IPV4_REGEX, max_tokens=16))

state = generate_ip.run(host_hint="the internal build agent")
print(state["ip"])
# Expected output: 10.0.0.7   (always a valid IPv4, model chooses the digits)

# -----------------------------------------------------------------------------
# Scenario 4.2 — Generating a date in ISO format (Riverside Clinic scheduling)
# Problem: The scheduling assistant must return an appointment date as
# YYYY-MM-DD for the calendar API. Free text gives "December 10th" or "next Tue".
# Why it fits: the regex forces the ISO shape; the model fills valid numbers.
# -----------------------------------------------------------------------------
ISO_DATE_REGEX = r"\d{4}-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])"

@sgl.function
def next_appointment_date(s, context):
    s += sgl.user(f"Suggest the next available clinic date as YYYY-MM-DD. Context: {context}")
    s += sgl.assistant(sgl.gen("date", regex=ISO_DATE_REGEX, max_tokens=12))

state = next_appointment_date.run(context="today is 2026-12-08; avoid weekends")
print(state["date"])
# Expected output: 2026-12-09   (valid ISO date; model picks a sensible value)

# -----------------------------------------------------------------------------
# Scenario 4.3 — Yes/no answer for a workflow gate (Acme finance approval)
# Problem: An expense approval workflow needs a strict yes/no to branch on. Free
# text ("Yes, I think so") breaks the gate's equality check.
# Why it fits: the regex restricts the answer to exactly "yes" or "no".
# -----------------------------------------------------------------------------
YES_NO_REGEX = r"(yes|no)"

@sgl.function
def approve_expense(s, expense_line):
    s += sgl.user(
        f"Should this expense be approved? Reply with exactly 'yes' or 'no'.\n{expense_line}"
    )
    s += sgl.assistant(sgl.gen("decision", regex=YES_NO_REGEX, max_tokens=4))

expense = "Acme travel: $312.40, client visit, receipts attached, within policy."
state = approve_expense.run(expense_line=expense)
print(state["decision"])
# Expected output: yes


# =============================================================================
# SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
# =============================================================================

# Step 1 — Minimal: a digit-only answer.
@sgl.function
def step1_digits(s):
    s += sgl.user("Pick a two-digit number.")
    s += sgl.assistant(sgl.gen("n", regex=r"\d\d", max_tokens=4))
# What changed: the simplest constraint — exactly two digits.
# Why: confirms the regex masks non-digit tokens and forces the length.
# Run: print(step1_digits.run()["n"])
# Expected output: 42   (always two digits; model chooses which)
# Predict before you run: can the model emit "7" (one digit) or "421" (three)?
# (No — the regex \d\d requires exactly two digits; the FSM rejects both.)

# Step 2 — Edge A: an alternation (yes/no) with case control.
@sgl.function
def step2_yesno(s, question):
    s += sgl.user(question + " Reply with exactly 'yes' or 'no'.")
    s += sgl.assistant(sgl.gen("answer", regex=r"(yes|no)", max_tokens=4))
# What changed: alternation instead of a character class.
# Why: demonstrates that the FSM handles choices, not just repeated classes.
# Run: print(step2_yesno.run(question="Is water wet?")["answer"])
# Expected output: yes
# Predict before you run: can the output be "Yes" with a capital Y?
# (No — the regex is lowercase; for capitals include them: (Yes|No|yes|no).)

# Step 3 — Edge B: a structured field (US phone number).
PHONE_REGEX = r"\(\d{3}\) \d{3}-\d{4}"

@sgl.function
def step3_phone(s, name):
    s += sgl.user(f"Provide a plausible US phone number for {name} in (XXX) XXX-XXXX form.")
    s += sgl.assistant(sgl.gen("phone", regex=PHONE_REGEX, max_tokens=16))
# What changed: literal characters (parentheses, space, dash) interleaved with
# digit classes — the FSM forces the literals and lets the model pick digits.
# Why: shows that fixed formatting is enforced for free, no post-processing.
# Run: print(step3_phone.run(name="Acme support desk")["phone"])
# Expected output: (800) 555-0142
# Predict before you run: will the output ever omit the parentheses or dash?
# (No — they are literals in the regex; the FSM forces them in those positions.)

# Step 4 — Harden: anchor the regex and validate the result defensively.
@sgl.function
def step4_harden(s):
    s += sgl.user("Generate a valid IPv4 address.")
    s += sgl.assistant(sgl.gen("ip", regex=IPV4_REGEX, max_tokens=16))

def safe_ip():
    state = step4_harden.run()
    ip = state["ip"]
    # Defensive check: the engine guarantees a match, but assert at the boundary.
    assert re.fullmatch(IPV4_REGEX, ip), f"regex constraint produced invalid IP: {ip!r}"
    # Each octet must be 0-255 (the regex already encodes this; double-check).
    octets = [int(o) for o in ip.split(".")]
    assert all(0 <= o <= 255 for o in octets)
    return ip
# What changed: a fullmatch assert and an octet-range assert wrap the output.
# Why: defense in depth — if a future regex change relaxed an octet rule, the
# assert fails loudly instead of leaking an invalid IP into configs.
# Run: print(safe_ip())
# Expected output: 192.168.1.10
# Predict before you run: will the assert ever fire under the current regex?
# (No — IPV4_REGEX already restricts each octet to 0-255, so fullmatch always
# passes. The assert is a guard against future regex edits, not today's behavior.)


# =============================================================================
# SECTION 6 — EXERCISES (EXACTLY 3) + SOLUTIONS
# =============================================================================

# ---- Exercise 1 (Easy) ----
# Title: Force a yes/no answer
# Acceptance criteria: write `yes_or_no(question)` that returns exactly "yes" or
# "no" using a regex constraint. No surrounding text.
# Starter code:
# @sgl.function
# def yes_or_no(s, question):
#     # TODO: user turn with the question, assistant gen with regex r"(yes|no)".
#     pass
#
# # <details><summary>Hint</summary>
# # s += sgl.assistant(sgl.gen("answer", regex=r"(yes|no)", max_tokens=4))
# # </details>
#
# # <details><summary>Hint</summary>
# # Read state["answer"]; it will be exactly one of the two words.
# # </details>
#
# # <details><summary>Show solution</summary>
# @sgl.function
# def yes_or_no(s, question):
#     s += sgl.user(question + " Reply with exactly 'yes' or 'no'.")
#     s += sgl.assistant(sgl.gen("answer", regex=r"(yes|no)", max_tokens=4))
#
# print(yes_or_no.run(question="Is the Acme drill battery removable?")["answer"])
# # Expected output: yes
# # Why this works: the regex (yes|no) compiles to a tiny FSM with two accepting
# # paths; the engine masks every other token, so the assistant turn can only
# # produce one of the two literal strings. No parsing, no normalization.
# # </details>

# ---- Exercise 2 (Medium) ----
# Title: ISO 8601 date with bounded ranges
# Acceptance criteria: write `iso_date(context)` that returns a YYYY-MM-DD date
# where the month is 01-12 and the day is 01-31, using a regex. Then write a
# Python validator `is_valid_date(text)` that additionally rejects impossible
# dates like 2026-02-30 (use datetime to parse).
# Starter code:
# DATE_REGEX = r"..."
# @sgl.function
# def iso_date(s, context):
#     # TODO: gen with DATE_REGEX.
#     pass
# def is_valid_date(text):
#     # TODO: return True iff text is a real calendar date.
#     pass
#
# # <details><summary>Hint</summary>
# # Regex: r"\d{4}-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])". This bounds month
# # and day syntactically but NOT semantically (Feb 30 passes the regex).
# # </details>
#
# # <details><summary>Hint</summary>
# # For semantic validation, try datetime.datetime.strptime(text, "%Y-%m-%d")
# # and return False on ValueError.
# # </details>
#
# # <details><summary>Show solution</summary>
# import datetime
#
# DATE_REGEX = r"\d{4}-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])"
#
# @sgl.function
# def iso_date(s, context):
#     s += sgl.user(f"Suggest a date as YYYY-MM-DD. Context: {context}")
#     s += sgl.assistant(sgl.gen("date", regex=DATE_REGEX, max_tokens=12))
#
# def is_valid_date(text):
#     try:
#         datetime.datetime.strptime(text, "%Y-%m-%d")
#         return True
#     except ValueError:
#         return False
#
# state = iso_date.run(context="today is 2026-12-08; pick a weekday next week")
# d = state["date"]
# print(d, is_valid_date(d))
# # Expected output: 2026-12-09 True
# # Why this works: the regex guarantees the format and coarse ranges, but only
# # datetime.strptime can reject semantically impossible dates (Feb 30, Apr 31).
# # Pairing a regex constraint with a calendar check gives both speed (format) and
# # correctness (semantics) — a common pattern for date fields.
# # </details>

# ---- Exercise 3 (Challenging) ----
# Title: Structured record with multiple regex fields and a fallback
# Acceptance criteria: write `inventory_record(hint)` that generates a record
# line of the form "SKU:<7 digits> QTY:<1-3 digits>
# WAREHOUSE:<DC-East|DC-West|DC-Central>" using a single regex, then validates
# each field in Python. If the engine somehow returns a non-matching string,
# fall back to a default record "SKU:0000000 QTY:0 WAREHOUSE:DC-East" and log.
# Starter code:
# RECORD_REGEX = r"..."
# @sgl.function
# def inventory_record(s, hint):
#     # TODO: gen with RECORD_REGEX.
#     pass
# def parse_record(text):
#     # TODO: validate and return (sku, qty, warehouse) or the default tuple.
#     pass
#
# # <details><summary>Hint</summary>
# # Single regex: r"SKU:\d{7} QTY:\d{1,3} WAREHOUSE:(DC-East|DC-West|DC-Central)"
# # Anchor the literals; use \d{7} and \d{1,3} for the numeric fields.
# # </details>
#
# # <details><summary>Hint</summary>
# # Use re.fullmatch; on a match, split on spaces and colons to extract fields.
# # On no match, return the default and print a warning (do not raise).
# # </details>
#
# # <details><summary>Show solution</summary>
# import logging
#
# logging.basicConfig(level=logging.WARNING)
# log = logging.getLogger("inventory")
#
# RECORD_REGEX = r"SKU:\d{7} QTY:\d{1,3} WAREHOUSE:(DC-East|DC-West|DC-Central)"
# DEFAULT_RECORD = ("0000000", "0", "DC-East")
#
# @sgl.function
# def inventory_record(s, hint):
#     s += sgl.user(
#         "Generate one inventory record in the exact form "
#         "'SKU:<7 digits> QTY:<1-3 digits> WAREHOUSE:<DC-East|DC-West|DC-Central>'. "
#         f"Hint: {hint}"
#     )
#     s += sgl.assistant(sgl.gen("record", regex=RECORD_REGEX, max_tokens=40))
#
# def parse_record(text):
#     if not re.fullmatch(RECORD_REGEX, text or ""):
#         log.warning("regex constraint produced unexpected record: %r; using default", text)
#         return DEFAULT_RECORD
#     # Split "SKU:1234567 QTY:42 WAREHOUSE:DC-East" into fields.
#     sku_part, qty_part, wh_part = text.split()
#     sku = sku_part.split(":")[1]
#     qty = qty_part.split(":")[1]
#     warehouse = wh_part.split(":")[1]
#     return sku, qty, warehouse
#
# state = inventory_record.run(hint="Widgets restocked from the east dock")
# sku, qty, warehouse = parse_record(state["record"])
# print(sku, qty, warehouse)
# # Expected output: 1234567 42 DC-East
# # Why this works: a single regex locks the whole record shape (literals, digit
# # widths, and the warehouse alternation), so the model cannot emit malformed
# # SKUs or unknown warehouses. The fullmatch + fallback is defensive depth: the
# # regex should always match, but if an engine regression or a future regex edit
# # ever breaks that guarantee, the pipeline degrades to a safe default and logs
# # instead of crashing downstream stock systems.
# # </details>


# =============================================================================
# SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
# =============================================================================
#
# Pitfall 1 — Symptom: output does not match the regex.
#            Cause: you passed the regex as a positional arg or with the wrong
#                   key (e.g., regex= missing).
#            Fix: pass regex=r"..." as a keyword to sgl.gen().
#   sgl.gen("ip", regex=IPV4_REGEX, max_tokens=16)
#
# Pitfall 2 — Symptom: generation stops too early / truncates valid output.
#            Cause: max_tokens too small for the longest regex match.
#            Fix: raise max_tokens to fit the maximum expected length.
#
# Pitfall 3 — Symptom: regex compiles but allows invalid values (e.g., Feb 30).
#            Cause: the regex encodes format, not semantics.
#            Fix: add a Python validator (datetime.strptime, int range checks)
#            on top of the regex constraint.
#
# Pitfall 4 — Symptom: very slow first request with a new regex.
#            Cause: FSM compilation over the tokenizer vocabulary is one-time
#                   work; the first call pays it.
#            Fix: warm up the regex with one small call at startup, or accept
#            the one-time cost.
#
# Pitfall 5 — Symptom: regex with catastrophic backtracking hangs compilation.
#            Cause: nested quantifiers like (a+)+.
#            Fix: rewrite the pattern; prefer anchored, non-nested alternatives.
#
# Pitfall 6 — Symptom: case mismatch (model emits "Yes", regex wanted "yes").
#            Cause: regex is case-sensitive by default.
#            Fix: include both cases in the alternation: (yes|Yes|no|No).
#
# Debugging checklist:
# 1. regex= passed as a keyword to sgl.gen()?
# 2. max_tokens large enough for the longest valid match?
# 3. Pattern simple and anchored (no nested quantifiers)?
# 4. Semantic validators added for fields the regex cannot check (dates, ranges)?
# 5. re.fullmatch(REGEX, output) passes in a quick unit test?


# =============================================================================
# SECTION 8 — CHEAT SHEET
# =============================================================================
#
# sgl.gen("var", regex=r"PATTERN", max_tokens=N) -> state["var"] matches PATTERN.
# Regex -> FSM over vocab -> per-step logit mask -> forced runs jumped in one pass.
# IPv4: r"((25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(25[0-5]|2[0-4]\d|[01]?\d\d?)"
# ISO date: r"\d{4}-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])"
# Yes/No: r"(yes|no)"   (add capitals for case tolerance)
# Phone: r"\(\d{3}\) \d{3}-\d{4}"
# Regex guarantees FORMAT, not semantic correctness -> add Python validators.
# Keep patterns simple; avoid nested quantifiers; set max_tokens for worst case.


# =============================================================================
# SECTION 9 — WHAT TO LEARN NEXT
# =============================================================================
#
# - JSON-schema constrained decoding: force a full JSON object matching a schema
#   for richer structured output than a single regex.
# - Grammar/CFG constrained decoding: constrain by a context-free grammar for
#   nested structures (SQL fragments, code, nested expressions).
# - sgl.select(): a special case of constrained decoding for a flat choice list;
#   use it when the options are few and known.
# - Combining regex with fork: sample n regex-constrained outputs and pick the
#   most frequent / best-scoring one for robust structured generation.
# - Outlines / xgrammar backends: the libraries SGLang uses to compile regex and
#   grammars into FSMs; useful to understand limits and supported features.
