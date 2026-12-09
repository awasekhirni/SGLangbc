# =============================================================================
# CARD 13 — SGLang Frontend: Python Control Flow Integration
# Category: Frontend - Control Flow
# Skill Level: Beginner
# =============================================================================

# =============================================================================
# SECTION 1 — WHAT IS PYTHON CONTROL FLOW IN SGLANG? (ELI5)
# =============================================================================
# Imagine you are following a recipe in a cookbook. Most steps say "do this, then
# do that" in a straight line. But some recipes have notes like "if the dough is
# sticky, add more flour" or "repeat kneading until smooth". Those notes are the
# recipe's way of being smart: it changes what you do based on what happened a
# moment ago.
#
# SGLang programs are recipes for a language model. Normally the steps go in a
# straight line: ask, answer, ask, answer. But because an SGLang program is an
# ordinary Python function, you can put normal Python "if", "for", and "while" notes
# right inside it. The program can look at the model's last answer and decide
# what to ask next, or loop until the answer is good enough.
#
# The model is the cook; your Python control flow is the smart notes that tell
# the cook which branch of the recipe to follow based on what happened a moment ago.
#
# So in code, that means your @sgl.function can contain if/else, for, while, and
# helper-function calls that read s["..."] values and steer the conversation.

# =============================================================================
# SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
# =============================================================================
# Without in-function control flow, dynamic behavior is forced outside the model
# program: you run a generation, inspect the result in the caller, branch in
# plain Python, then call the model again in a separate request — losing the
# single transcript and the runtime's ability to optimize the whole program.

# --- BEFORE: control flow outside the program, transcript fragmented ---------
# from openai import OpenAI
# client = OpenAI(base_url="http://localhost:30000/v1", api_key="x")
# msgs = [{"role": "system", "content": "Route the user request."},
#         {"role": "user", "content": "What is 12 * 7?"}]
# r = client.chat.completions.create(model="m", messages=msgs)
# tool = r.choices[0].message.content.strip()
# if tool == "calculator":
#     msgs.append({"role": "assistant", "content": "I will use the calculator."})
# else:
#     msgs.append({"role": "assistant", "content": "I will search the web."})
# r2 = client.chat.completions.create(model="m", messages=msgs)
# print(r2.choices[0].message.content)
# Problems: manual message threading, no single program object, no optimization.

# --- AFTER: control flow lives inside one @sgl.function ---------------------
import sglang as sgl

@sgl.function
def tool_use(s, question):
    s += sgl.user(question)
    s += sgl.assistant(sgl.gen("tool", choices=["calculator", "search"]))
    if s["tool"] == "calculator":                       # in-function branch
        s += sgl.assistant("I will use the calculator.")
    else:
        s += sgl.assistant("I will search the web.")
    return s["tool"], s.messages()[-1]["content"]

tool, last = tool_use.run("What is 12 times 7?")
print("tool:", tool, "| last:", last)
# What improved: the branch is part of the program object, the transcript stays
# coherent, and SGLang can see the full structure for tracing and optimization.

# =============================================================================
# SECTION 3 — CORE MENTAL MODEL
# =============================================================================
# - An @sgl.function body is ordinary Python; control flow executes as written.
# - s["name"] returns the generated value as a string (or chosen option) you can
#   test in if/while conditions.
# - Branches and loops can add more s += sgl.user/assistant turns dynamically,
#   so the transcript length depends on runtime data.
# - The runtime records the executed program structure, which enables tracing,
#   replay, and (in some modes) structural optimization across runs.
# - Helper functions called from inside the function run normally; only s += ...
#   statements contribute messages to the state.
#
#   question -> [gen tool] -> read s["tool"] -> branch:
#                                            +-> calculator: assistant("calc")
#                                            +-> search:     assistant("web")
#
# Common misconceptions:
# 1) "if/for inside @sgl.function is special DSL." No — it is real Python; you
#    can import modules, call functions, raise exceptions, use try/except.
# 2) "s['tool'] is read asynchronously." No — after sgl.gen completes, s["tool"]
#    is a concrete string you can branch on immediately.
# 3) "Loops create new backends per iteration." No — the same backend serves
#    every sgl.gen; the loop only adds turns to the shared state.

# =============================================================================
# SECTION 4 — APPLICATION SCENARIOS
# =============================================================================

# -----------------------------------------------------------------------------
# Scenario 1 — Data Processing: classify then transform Acme support tickets
# -----------------------------------------------------------------------------
# Problem: Acme CX wants tickets classified (billing/technical/other), and each
# category needs a DIFFERENT follow-up transformation (billing -> extract invoice
# number; technical -> extract error text; other -> one-line summary).
# Why this concept fits: one @sgl.function branches on the classification and
# applies the right transformation in the same transcript.
import sglang as sgl
import re

@sgl.function
def route_and_extract(s, ticket):
    s += sgl.system("You are Acme's ticket router. Output only the category.")
    s += sgl.user(ticket)
    s += sgl.assistant(sgl.gen("category", choices=["billing", "technical", "other"]))
    if s["category"] == "billing":
        s += sgl.user("Extract any invoice number and disputed amount from the ticket.")
        s += sgl.assistant(sgl.gen("billing_detail", max_tokens=60, temperature=0.0))
        return s["category"], s["billing_detail"]
    elif s["category"] == "technical":
        s += sgl.user("Extract the exact error message and the affected feature.")
        s += sgl.assistant(sgl.gen("tech_detail", max_tokens=60, temperature=0.0))
        return s["category"], s["tech_detail"]
    else:
        s += sgl.user("Summarize the ticket in one sentence.")
        s += sgl.assistant(sgl.gen("summary", max_tokens=60, temperature=0.0))
        return s["category"], s["summary"]

tickets = [
    "Invoice INV-22047 double-charged me $49 for Pro renewal on Dec 1.",
    "Exports page throws 'NetworkError 504' when loading >10k rows in Chrome.",
    "Just wanted to say the new dark mode is great, thanks!",
]
for t in tickets:
    cat, detail = route_and_extract.run(t)
    print(f"[{cat}] {detail}")
# Expected output (illustrative):
# [billing] Invoice INV-22047; disputed amount $49 (duplicate Pro renewal).
# [technical] Error: NetworkError 504; feature: Exports page (>10k rows).
# [other] Customer praised the new dark mode feature.

# -----------------------------------------------------------------------------
# Scenario 2 — Web/API: Acme shopping assistant loops until budget fits
# -----------------------------------------------------------------------------
# Problem: A shopping assistant suggests gift items, but the total must stay
# under the user's budget. It keeps swapping the most expensive item for a
# cheaper alternative until the total fits (bounded retries).
# Why this concept fits: a while loop with a retry counter inside the function
# re-prompts until a numeric condition is satisfied.
import sglang as sgl

def _total(text):
    # Pull the first integer dollar total out of the model's reply.
    m = re.search(r"\$(\d+)", text)
    return int(m.group(1)) if m else 10**9  # huge if parse fails -> keep looping

@sgl.function
def budget_gift_picker(s, recipient, budget, max_iters=4):
    s += sgl.system("You suggest gift bundles as a comma list with a $total at the end.")
    s += sgl.user(f"Suggest a gift bundle for {recipient} with a total under ${budget}. "
                  f"End the line with Total: $X.")
    s += sgl.assistant(sgl.gen("bundle", max_tokens=80, temperature=0.4))
    iters = 0
    while _total(s["bundle"]) > budget and iters < max_iters:
        iters += 1
        s += sgl.user(f"That total is over ${budget}. Replace the most expensive item "
                      f"with a cheaper alternative and give a new Total: $X.")
        s += sgl.assistant(sgl.gen(f"bundle", max_tokens=80, temperature=0.4))
    return s["bundle"], iters

bundle, tries = budget_gift_picker.run("a 7-year-old who loves dinosaurs", 40)
print(f"final bundle (after {tries} swap(s)):", bundle)
# Expected output (illustrative):
# final bundle (after 1 swap(s)): Dinosaur sticker book, fossil dig kit, dino
#   T-shirt. Total: $38

# -----------------------------------------------------------------------------
# Scenario 3 — CLI/automation: Acme log analyzer with early-exit on severity
# -----------------------------------------------------------------------------
# Problem: A CLI ingests a log snippet, asks the model for a severity label, and
# only runs the expensive root-cause analysis if severity is "high" or "critical".
# Low-severity logs get a one-line acknowledgment and skip the costly second call.
# Why this concept fits: an if/else short-circuits the program so cheap logs do
# not pay for a second generation.
import sglang as sgl

@sgl.function
def analyze_log(s, log_snippet):
    s += sgl.system("You triage Acme service logs. Output severity: low|medium|high|critical.")
    s += sgl.user(f"Classify this log:\n{log_snippet}")
    s += sgl.assistant(sgl.gen("severity", choices=["low", "medium", "high", "critical"]))
    if s["severity"] in ("high", "critical"):
        s += sgl.user("Propose a root cause and one mitigation step.")
        s += sgl.assistant(sgl.gen("root_cause", max_tokens=100, temperature=0.2))
        return s["severity"], s["root_cause"]
    else:
        s += sgl.assistant("Logged for trend analysis; no immediate action required.")
        return s["severity"], "no action"

logs = [
    "2026-12-08T09:14:22Z ERROR db.pool exhausted (0/20 connections free) for 8m.",
    "2026-12-08T09:15:01Z INFO cache warmed in 1.2s.",
]
for lg in logs:
    sev, result = analyze_log.run(lg)
    print(f"[{sev}] {result}")
# Expected output (illustrative):
# [critical] Likely a connection leak in the orders service; mitigate by
#            restarting the pod and raising pool max to 40 temporarily.
# [low] no action

# =============================================================================
# SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
# =============================================================================
# We build an Acme expense approver incrementally.

# -----------------------------------------------------------------------------
# Step 1 — minimal working version: classify then branch
# -----------------------------------------------------------------------------
import sglang as sgl

@sgl.function
def approve_expense(s, description, amount):
    s += sgl.system("You are Acme's expense policy checker. Output only: approve or review.")
    s += sgl.user(f"Expense: {description}; amount ${amount}.")
    s += sgl.assistant(sgl.gen("decision", choices=["approve", "review"]))
    if s["decision"] == "approve":
        s += sgl.assistant("Expense approved automatically.")
    else:
        s += sgl.assistant("Expense flagged for manager review.")
    return s["decision"], s.messages()[-1]["content"]

decision, note = approve_expense.run("Team lunch, 4 people", 60)
print(decision, "|", note)
# What changed: one branch on the generated decision drives the final message.
# Run: python card13_*.py   Expected: e.g. approve | Expense approved automatically.
# Predict before you run: what does the function output for a $9,000 amount?
# (Likely "review" — the model sees an unusually high amount.)

# -----------------------------------------------------------------------------
# Step 2 — add feature A: amount threshold overrides the model
# -----------------------------------------------------------------------------
# Hard business rule: anything over $5,000 is ALWAYS reviewed, regardless of the
# model's first guess. Combine Python logic with the model output.
@sgl.function
def approve_expense(s, description, amount):
    s += sgl.system("You are Acme's expense policy checker. Output only: approve or review.")
    s += sgl.user(f"Expense: {description}; amount ${amount}.")
    s += sgl.assistant(sgl.gen("decision", choices=["approve", "review"]))
    if amount > 5000:                                   # hard business rule
        s["decision"] = "review"                        # override the model
        s += sgl.assistant("Over $5000 — flagged for manager review by policy.")
    elif s["decision"] == "approve":
        s += sgl.assistant("Expense approved automatically.")
    else:
        s += sgl.assistant("Expense flagged for manager review.")
    return s["decision"], s.messages()[-1]["content"]

decision, note = approve_expense.run("Annual software license", 7200)
print(decision, "|", note)
# What changed: a deterministic threshold takes precedence over the model. Run:
# same. Expected: review | Over $5000 — flagged for manager review by policy.
# Predict before you run: can a $200 expense ever be auto-reviewed? Only if the
# model itself returns "review" (e.g., suspicious description).

# -----------------------------------------------------------------------------
# Step 3 — add feature B: loop to retry on ambiguous output
# -----------------------------------------------------------------------------
# If the model returns something other than the two choices, retry up to twice.
@sgl.function
def approve_expense(s, description, amount):
    s += sgl.system("You are Acme's expense policy checker. Output only: approve or review.")
    s += sgl.user(f"Expense: {description}; amount ${amount}.")
    attempts = 0
    s += sgl.assistant(sgl.gen("decision", choices=["approve", "review"]))
    # (sgl.gen with choices already constrains output; this loop is a safety net
    # for free-text gens or unexpected parse failures in production variants.)
    while s["decision"] not in ("approve", "review") and attempts < 2:
        attempts += 1
        s += sgl.user("Please reply with exactly one word: approve or review.")
        s += sgl.assistant(sgl.gen("decision", choices=["approve", "review"]))
    if amount > 5000:
        s["decision"] = "review"
        s += sgl.assistant("Over $5000 — flagged for manager review by policy.")
    elif s["decision"] == "approve":
        s += sgl.assistant("Expense approved automatically.")
    else:
        s += sgl.assistant("Expense flagged for manager review.")
    return s["decision"], s.messages()[-1]["content"], attempts

decision, note, attempts = approve_expense.run("Conference travel", 1850)
print(decision, "|", note, "| retries:", attempts)
# What changed: a bounded while loop defends against ambiguous model output.
# Run: same. Expected: retries: 0 (choices= usually nails it first try).
# Predict before you run: what is the max number of model calls for one expense?
# (Answer: 1 initial + up to 2 retries = up to 3 decision gens + 1 final.)

# -----------------------------------------------------------------------------
# Step 4 — refactor / harden: validation + helper function
# -----------------------------------------------------------------------------
# Validate inputs, extract the threshold into a helper, and centralize the final
# message logic so the control flow reads top-to-bottom.
import re

def _valid_amount(amount):
    if not isinstance(amount, (int, float)) or amount <= 0:
        raise ValueError(f"amount must be a positive number, got {amount!r}")
    return float(amount)

def _final_message(decision, amount, threshold=5000):
    if amount > threshold:
        return f"Over ${threshold} — flagged for manager review by policy."
    if decision == "approve":
        return "Expense approved automatically."
    return "Expense flagged for manager review."

@sgl.function
def approve_expense(s, description, amount):
    if not isinstance(description, str) or not description.strip():
        raise ValueError("description must be a non-empty string")
    amount = _valid_amount(amount)
    s += sgl.system("You are Acme's expense policy checker. Output only: approve or review.")
    s += sgl.user(f"Expense: {description.strip()}; amount ${amount:.2f}.")
    s += sgl.assistant(sgl.gen("decision", choices=["approve", "review"]))
    attempts = 0
    while s["decision"] not in ("approve", "review") and attempts < 2:
        attempts += 1
        s += sgl.user("Please reply with exactly one word: approve or review.")
        s += sgl.assistant(sgl.gen("decision", choices=["approve", "review"]))
    if amount > 5000:
        s["decision"] = "review"
    s += sgl.assistant(_final_message(s["decision"], amount))
    return s["decision"], s.messages()[-1]["content"], attempts

try:
    approve_expense.run("", 100)
except ValueError as e:
    print(f"[rejected] {e}")
decision, note, attempts = approve_expense.run("Marketing ad spend, Meta", 8200)
print(decision, "|", note, "| retries:", attempts)
# What changed: input validation, a typed amount helper, and a single source of
# truth for the final message. Run: same.
# Expected: [rejected] description must be a non-empty string
#           review | Over $5000 — flagged for manager review by policy. | retries: 0
# Predict before you run: does _valid_amount run before any model call? Yes.

# =============================================================================
# SECTION 6 — EXERCISES + SOLUTIONS
# =============================================================================

# -----------------------------------------------------------------------------
# Exercise 1 (EASY) — Branch on a generated choice
# -----------------------------------------------------------------------------
# Title: Route an Acme IT request by category
# Problem: Write a @sgl.function that classifies a request as "hardware",
# "software", or "access", then prints a DIFFERENT fixed instruction per branch.
# Acceptance criteria:
#   - uses sgl.gen with choices
#   - if/elif/else covers all three categories
#   - returns the category and the chosen instruction
#
# Starter code:
# import sglang as sgl
# @sgl.function
# def route_it(s, request):
#     # TODO: classify, then branch to a fixed instruction
#     ...
# # TODO: run on three different requests
#
# # <details><summary>Hint</summary>
# # Hint 1: sgl.gen("category", choices=["hardware","software","access"]).
# # Hint 2: if s["category"] == "hardware": s += sgl.assistant("...").
# # Hint 3: return s["category"], s.messages()[-1]["content"].
# # </details>

# <details><summary>Show solution</summary>
import sglang as sgl

@sgl.function
def route_it(s, request):
    s += sgl.system("You route Acme IT requests. Output only the category.")
    s += sgl.user(request)
    s += sgl.assistant(sgl.gen("category", choices=["hardware", "software", "access"]))
    if s["category"] == "hardware":
        s += sgl.assistant("Open a ticket with the IT depot; include asset tag and serial.")
    elif s["category"] == "software":
        s += sgl.assistant("Open a ticket with the App Support team; include app name and version.")
    else:
        s += sgl.assistant("Open an access request in the Acme IAM portal; specify the resource.")
    return s["category"], s.messages()[-1]["content"]

for req in ["My laptop screen is cracked.",
            "Excel keeps crashing on save.",
            "I need read access to the finance shared drive."]:
    cat, instr = route_it.run(req)
    print(f"[{cat}] {instr}")
# Expected output:
# [hardware] Open a ticket with the IT depot; include asset tag and serial.
# [software] Open a ticket with the App Support team; include app name and version.
# [access] Open an access request in the Acme IAM portal; specify the resource.
# Line-by-line:
#  - sgl.gen(..., choices=[...]) forces a known category label.
#  - if/elif/else selects the matching fixed instruction per branch.
#  - s += sgl.assistant("...") records the chosen instruction in the transcript.
#  - return category + last message gives callers both pieces.
# Why this works: the branch reads a concrete generated value and routes to a
# deterministic instruction, so the program adapts per request without any
# manual message threading in the caller.
# </details>

# -----------------------------------------------------------------------------
# Exercise 2 (MEDIUM) — Loop until a quality gate passes
# -----------------------------------------------------------------------------
# Title: Regenerate an Acme changelog entry until it mentions the version
# Problem: Generate a one-sentence changelog entry; if it does not contain the
# version string (e.g., "v2.4"), ask the model to fix it; retry up to 3 times.
# Acceptance criteria:
#   - returns the final entry and the number of attempts
#   - stops early once the version string appears
#   - raises if input version is empty
#
# Starter code:
# import sglang as sgl
# @sgl.function
# def changelog(s, feature, version, max_tries=3):
#     # TODO: validate version, generate, loop while version not in entry
#     ...
# # TODO: run and print entry + attempts
#
# # <details><summary>Hint</summary>
# # Hint 1: if not version.strip(): raise ValueError("version required").
# # Hint 2: while version not in s["entry"] and tries < max_tries: regenerate.
# # Hint 3: increment tries each loop; break early on success.
# # </details>

# <details><summary>Show solution</summary>
import sglang as sgl

@sgl.function
def changelog(s, feature, version, max_tries=3):
    if not isinstance(version, str) or not version.strip():
        raise ValueError("version must be a non-empty string")
    version = version.strip()
    s += sgl.system("You write one-sentence Acme changelog entries that mention the version.")
    s += sgl.user(f"Write a changelog entry for '{feature}' in release {version}.")
    s += sgl.assistant(sgl.gen("entry", max_tokens=50, temperature=0.4))
    tries = 1
    while version not in s["entry"] and tries < max_tries:
        tries += 1
        s += sgl.user(f"Your entry did not mention {version}. Rewrite and include it.")
        s += sgl.assistant(sgl.gen("entry", max_tokens=50, temperature=0.4))
    return s["entry"], tries

entry, tries = changelog.run("bulk export pagination", "v2.4")
print(f"(tries={tries}) {entry}")
# Expected output:
# (tries=1) v2.4 adds pagination to the bulk export feature for large datasets.
# Line-by-line:
#  - version validation rejects empty input before any model call.
#  - initial sgl.gen produces the first candidate entry.
#  - while loop checks the quality gate (version string present) and regenerates.
#  - tries counts attempts and caps at max_tries to avoid infinite loops.
#  - early stop: once the version string appears, the loop exits immediately.
# Why this works: the loop reads a concrete generated value as a quality signal
# and re-prompts within the same transcript, so each retry is grounded in the
# prior attempt without manual message management.
# </details>

# -----------------------------------------------------------------------------
# Exercise 3 (CHALLENGING) — Combine branching, a loop, and an error path
# -----------------------------------------------------------------------------
# Title: Acme incident responder with retry + fallback
# Problem: Build a @sgl.function that (1) classifies an incident as "sev1",
# "sev2", or "sev3"; (2) for sev1, loops up to 2 times asking for a mitigation
# until the mitigation contains the word "restart" OR "rollback"; (3) for sev2/
# sev3, emits a single short note; (4) if the incident text is empty, raises
# ValueError BEFORE any model call; (5) returns severity, mitigation (or note),
# and retry count.
# Acceptance criteria:
#   - empty input raises ValueError, no tokens spent
#   - sev1 path loops with the quality gate, capped at 2 retries
#   - sev2/sev3 path makes exactly one extra assistant turn
#   - all three return values populated
#
# Starter code:
# import sglang as sgl
# @sgl.function
# def incident(s, text):
#     # TODO: validate, classify, branch+loop for sev1, short note otherwise
#     ...
# # TODO: run a sev1 and a sev2 case, and an empty case
#
# # <details><summary>Hint</summary>
# # Hint 1: if not text.strip(): raise ValueError("incident text required").
# # Hint 2: sgl.gen("sev", choices=["sev1","sev2","sev3"]).
# # Hint 3: while not any(k in s["mit"] for k in ("restart","rollback")) and r<2.
# # </details>

# <details><summary>Show solution</summary>
import sglang as sgl

@sgl.function
def incident(s, text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("incident text required (non-empty)")
    s += sgl.system("You are Acme's incident responder. Output only sev1, sev2, or sev3.")
    s += sgl.user(f"Classify this incident:\n{text.strip()}")
    s += sgl.assistant(sgl.gen("sev", choices=["sev1", "sev2", "sev3"]))

    if s["sev"] == "sev1":
        s += sgl.user("Propose a mitigation that includes either 'restart' or 'rollback'.")
        s += sgl.assistant(sgl.gen("mitigation", max_tokens=60, temperature=0.2))
        retries = 0
        while not any(k in s["mitigation"] for k in ("restart", "rollback")) and retries < 2:
            retries += 1
            s += sgl.user("Your mitigation must mention restart or rollback. Rewrite.")
            s += sgl.assistant(sgl.gen("mitigation", max_tokens=60, temperature=0.2))
        return s["sev"], s["mitigation"], retries
    else:
        s += sgl.assistant(f"Logged as {s['sev']}; trend analysis queued, no immediate action.")
        return s["sev"], s.messages()[-1]["content"], 0

sev, out, retries = incident.run(
    "2026-12-08T09:14:22Z ERROR db.pool exhausted (0/20 free) for 8m; orders API 5xx."
)
print(f"[{sev}] (retries={retries}) {out}")

sev2, out2, r2 = incident.run("2026-12-08T09:15:01Z INFO cache warmed in 1.2s.")
print(f"[{sev2}] (retries={r2}) {out2}")

try:
    incident.run("   ")
except ValueError as e:
    print(f"[rejected] {e}")
# Expected output:
# [sev1] (retries=0) Rollback the orders-service deployment to the previous image,
#        then restart the pod to release the leaked DB connections.
# [sev2] (retries=0) Logged as sev2; trend analysis queued, no immediate action.
# [rejected] incident text required (non-empty)
# Line-by-line:
#  - validation guard rejects empty input before the first sgl.gen (no tokens spent).
#  - sgl.gen with choices forces a known severity label.
#  - sev1 branch: first mitigation gen, then a while loop enforcing the quality
#    gate ("restart" or "rollback" present), capped at 2 retries.
#  - sev2/sev3 branch: a single deterministic assistant note, exactly one turn.
#  - return tuple always has three populated values (severity, output, retries).
# Why this works: branching picks the path, the loop enforces a content quality
# gate for the high-severity case, and the upfront validation guarantees we never
# spend tokens on empty input — all inside one coherent transcript.
# </details>

# =============================================================================
# SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
# =============================================================================
# Pitfall 1
#   Symptom: if s["tool"] == "calculator" never matches, always hits else.
#   Cause: sgl.gen was used WITHOUT choices, so the model returned free text
#          like "I'd use the calculator" instead of the bare label.
#   Fix: sgl.gen("tool", choices=["calculator", "search"])  # constrains output
#
# Pitfall 2
#   Symptom: while loop runs forever, draining tokens.
#   Cause: the loop condition never becomes false and there is no retry cap.
#   Fix: while <condition> and tries < MAX_TRIES: tries += 1; ...
#
# Pitfall 3
#   Symptom: branching on s["x"] raises KeyError.
#   Cause: the gen name and the read key differ (typo), or the gen was skipped
#          because an earlier branch returned before reaching it.
#   Fix: ensure every branch that reads s["x"] actually ran the matching sgl.gen.
#
# Pitfall 4
#   Symptom: control flow seems ignored; every run takes the same path.
#   Cause: you read s["x"] before the sgl.gen that produces it executed (e.g.,
#          branched on a variable assigned outside the function).
#   Fix: branch only AFTER the s += sgl.assistant(sgl.gen("x", ...)) line.
#
# Pitfall 5
#   Symptom: helper function called inside @sgl.function raises NameError.
#   Cause: the helper was defined in a scope the function cannot see (e.g.,
#          inside another function or after the @sgl.function at module level).
#   Fix: define helpers at module level BEFORE the @sgl.function that uses them.
#
# Alternative approach note: for very dynamic graphs you can also build the
# message list manually outside a @sgl.function and pass it to the backend, but
# you lose the single program object and runtime tracing — prefer in-function
# control flow as the primary path.
#
# Debugging checklist (5 items):
#   1) Did the sgl.gen you branch on use choices= to force a known label?
#   2) Does every while/for loop have a hard retry/iteration cap?
#   3) Is the branch reading s["x"] AFTER the gen that produces "x"?
#   4) Are helper functions defined at module level before the @sgl.function?
#   5) Print s.messages() once to confirm the executed transcript matches your
#      intended control-flow path.

# =============================================================================
# SECTION 8 — CHEAT SHEET
# =============================================================================
# @sgl.function def prog(s, ...): ...      # ordinary Python function body
# if s["name"] == "x": ...                  # branch on a generated value
# elif / else: ...                          # standard Python branching
# for item in items: s += sgl.user(...)     # loop to add turns
# while <cond> and tries < MAX: tries += 1  # bounded retry loop
# s["name"] = "override"                    # override a generated value in logic
# sgl.gen("name", choices=[...])            # constrain output to known labels
# s += sgl.assistant(_helper(...))          # call a module-level helper
# raise ValueError(...)                     # validation; runs before any gen
# s.messages()                              # inspect the executed transcript
# return s["a"], s["b"], tries              # return multiple results from one run

# =============================================================================
# SECTION 9 — WHAT TO LEARN NEXT
# =============================================================================
# 1) Multi-turn conversation with state — control flow reads and writes the same
#    state object that multi-turn chats use, so the two compose naturally.
# 2) Backend selection (RuntimeEndpoint vs OpenAI) — pick where your control-flow
#    programs execute before relying on s["..."] values.
# 3) Streaming responses — when a loop produces long turns, stream tokens to the
#    UI instead of waiting for each sgl.gen to finish.
# 4) Tool/function calling — let a branch emit a structured tool call your code
#    executes, then feed the result back as a new user turn inside the loop.
# 5) Structured output (regex/JSON constraints) — pair choices= with regex or
#    JSON schemas to make branching conditions even more reliable.
