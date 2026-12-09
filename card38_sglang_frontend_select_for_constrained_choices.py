# =============================================================================
# CARD 38 — SGLang Frontend: Select for Constrained Choices
# Category:    Frontend - Constrained Choices
# Skill Level: Intermediate
# =============================================================================
#
# ELI5: You can let the model choose among a fixed set of options, like
# multiple-choice, and SGLang will only generate valid choices.
#
# References:
#   https://docs.sglang.io/references/frontend/frontend_tutorial.html
# =============================================================================
#
# Documentation is comments; code blocks are runnable SGLang frontend code.
# Requires an SGLang server (python -m sglang.launch_server --model-path
# Qwen/Qwen2.5-7B-Instruct --port 30000) and `pip install sglang`.


# =============================================================================
# SECTION 1 — WHAT IS SELECT? (ELI5)
# =============================================================================
#
# Imagine a fill-in-the-blank test where the answer must be one of three words
# written on the board: "sunny", "cloudy", or "rainy". Instead of writing any
# letters you want, you circle exactly one of the listed words. The teacher can
# grade it instantly because the answer is always one of the allowed options.
#
# sgl.select() is that multiple-choice constraint for a language model. You give
# it a list of allowed strings, and SGLang makes sure the model emits exactly
# one of them — no partial words, no typos, no off-list answers. Under the hood
# the engine masks the token logits so only tokens consistent with one of the
# choices can be sampled, then it commits to a single choice.
#
# So in code, that means: instead of free-text generation plus fragile regex
# parsing, you call sgl.select("name", choices=[...]) and read the exact choice
# back from the state. Classification, routing, and multiple-choice QA become
# one call with a guaranteed-valid result.


# =============================================================================
# SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
# =============================================================================
#
# Pain point: you ask the model "is this review positive, negative, or neutral?"
# and parse the free text. The model says "Positive." (with a period), or
# "Overall positive", or "POSITIVE", or occasionally "mixed". Your parser breaks
# on every variation, and a stray token can crash downstream logic.
#
# --- BEFORE: free generation + string parsing ---------------------------
#
# s += sgl.assistant(sgl.gen("sentiment", max_tokens=8))
# label = state["sentiment"].strip().lower().rstrip(".")
# if label not in {"positive", "negative", "neutral"}:
#     label = "unknown"        # silent fallback; metrics get noisy
#
# --- AFTER: constrained with select -------------------------------------

import sglang as sgl

# (function defined just below)
#
# What improved: the output is guaranteed to be one of the listed choices, so no
# parsing, no normalization, no "unknown" bucket, no crashes. The model still
# uses its judgment to pick, but the surface form is locked. This makes select
# well-suited for classification, routing, and any step that feeds a Python branch.


# =============================================================================
# SECTION 3 — CORE MENTAL MODEL
# =============================================================================
#
# - sgl.select("var_name", choices=[...]) generates exactly one choice string
#   and stores it under var_name in the state.
# - The engine builds a token-level mask from the choices: at each step only
#   tokens that can still complete one of the remaining choices are allowed.
# - Choices are matched as literal strings (case-sensitive); pick the casing you
#   want in the output when you write the list.
# - The result is read exactly like a gen() result: state["var_name"].
# - select composes with other primitives: it can sit inside a fork, a user/-
#   assistant turn, or a multi-step function.
#
#   prompt -> logits -> mask to choice-prefix tokens -> sample -> commit
#                                                          |
#                                              state["var"] = chosen string
#
# Misconceptions corrected:
# 1. "select is just gen() with a regex." Close in spirit, but select takes a
#    flat list of complete strings, not a pattern; it is simpler and faster for
#    fixed option sets.
# 2. "Choices can be partial words." They can, but matching is on the literal
#    token sequence; prefer whole, unambiguous choices to avoid surprising masks.
# 3. "select always returns the most likely choice." No — with temperature>0 it
#    samples among allowed choices; with temperature=0 it takes the argmax over
#    the masked logits. Set temperature=0 for deterministic classification.


# =============================================================================
# SECTION 4 — APPLICATION SCENARIOS (AT LEAST 3)
# =============================================================================

# -----------------------------------------------------------------------------
# Scenario 4.1 — Sentiment classification (Acme product reviews)
# Problem: Acme Corp rates incoming product reviews into three sentiment buckets
# to drive a dashboard. Free-text labels leak noise into the dashboard.
# Why it fits: select locks the label to exactly one of three strings.
# -----------------------------------------------------------------------------
@sgl.function
def classify_sentiment(s, review):
    s += sgl.user(f"Classify the sentiment of this review as one word:\n{review}")
    s += sgl.assistant(
        sgl.select("sentiment", choices=["positive", "negative", "neutral"],
                   temperature=0.0)
    )

state = classify_sentiment.run(review="The Acme drill battery lasted 3 days on one charge. Incredible.")
print(state["sentiment"])
# Expected output: positive

# -----------------------------------------------------------------------------
# Scenario 4.2 — Intent classification for routing (Riverside Clinic reception)
# Problem: A reception chatbot must route each patient message to book_appointment,
# ask_billing, or report_symptoms. Free-text routing breaks the dispatcher.
# Why it fits: select emits exactly one routing key usable in a Python branch.
# -----------------------------------------------------------------------------
@sgl.function
def route_intent(s, message):
    s += sgl.user(
        "Classify the patient's intent into one of: book_appointment, "
        f"ask_billing, report_symptoms.\nMessage: {message}"
    )
    s += sgl.assistant(
        sgl.select("intent",
                   choices=["book_appointment", "ask_billing", "report_symptoms"],
                   temperature=0.0)
    )

def dispatch(message):
    state = route_intent.run(message=message)
    intent = state["intent"]
    if intent == "book_appointment":
        return "handing off to scheduling"
    elif intent == "ask_billing":
        return "handing off to billing"
    elif intent == "report_symptoms":
        return "handing off to triage nurse"
    return "escalating to human"

print(dispatch("I've had chest tightness for two hours, what should I do?"))
# Expected output: handing off to triage nurse

# -----------------------------------------------------------------------------
# Scenario 4.3 — Multiple-choice QA (logistics certification exam)
# Problem: A logistics training system grades trainees on multiple-choice
# questions about hazmat handling. The model must pick A/B/C/D, never prose.
# Why it fits: select guarantees a single letter answer with no parsing.
# -----------------------------------------------------------------------------
@sgl.function
def multiple_choice(s, question, options):
    # options is a list like ["A. ...", "B. ...", ...]; build the prompt body.
    body = question + "\n" + "\n".join(options)
    s += sgl.user(f"{body}\nAnswer with only the letter: A, B, C, or D.")
    s += sgl.assistant(sgl.select("answer", choices=["A", "B", "C", "D"],
                                  temperature=0.0))

question = "Which placard is required for a Class 3 flammable liquid shipment?"
options = [
    "A. Class 1 explosive (orange)",
    "B. Class 3 flammable liquid (red)",
    "C. Class 5 oxidizer (yellow)",
    "D. Class 8 corrosive (black/white)",
]
state = multiple_choice.run(question=question, options=options)
print(state["answer"])
# Expected output: B


# =============================================================================
# SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
# =============================================================================

# Step 1 — Minimal: a two-choice select.
@sgl.function
def step1_minimal(s, claim):
    s += sgl.user(f"Is this claim true or false? {claim}")
    s += sgl.assistant(sgl.select("verdict", choices=["true", "false"]))
# What changed: the smallest possible select — two choices, default settings.
# Why: confirms the contract (state["verdict"] is exactly one choice).
# Run: print(step1_minimal.run(claim="The Acme drill runs on 20V lithium.")["verdict"])
# Expected output: true
# Predict before you run: with no temperature set, is the result deterministic?
# (Behavior follows the engine default; for reproducibility set temperature=0.0.)

# Step 2 — Edge A: deterministic classification with temperature=0.
@sgl.function
def step2_deterministic(s, review):
    s += sgl.user(f"Sentiment (one word): {review}")
    s += sgl.assistant(
        sgl.select("sentiment", choices=["positive", "negative", "neutral"],
                   temperature=0.0)
    )
# What changed: added temperature=0.0 to force argmax over masked logits.
# Why: classification pipelines must be reproducible for grading and audits.
# Run: print(step2_deterministic.run(review="Acme support resolved my ticket in 10 minutes.")["sentiment"])
# Expected output: positive
# Predict before you run: will two runs on the same input always agree now?
# (Yes — temperature=0 makes the masked choice deterministic.)

# Step 3 — Edge B: use the choice in a Python conditional inside the function.
@sgl.function
def step3_branch_on_select(s, message):
    s += sgl.user(f"Classify intent: {message}")
    s += sgl.assistant(
        sgl.select("intent",
                   choices=["book_appointment", "ask_billing", "report_symptoms"],
                   temperature=0.0)
    )
    # After select, branch inside the function on the chosen value.
    if s["intent"] == "report_symptoms":
        s += sgl.assistant(sgl.gen("advice", max_tokens=32,
                                   instruction="Give one line of safe first-aid guidance."))
    else:
        s += sgl.assistant(sgl.gen("reply", max_tokens=32,
                                   instruction="Acknowledge and route the patient."))
# What changed: select's output drives the next turn inside the same function.
# Why: routing + first response in one structured call, no external dispatcher.
# Run: state = step3_branch_on_select.run(message="Chest tightness, 2 hours.")
#      print(state["intent"], "|", state.get("advice") or state.get("reply"))
# Expected output: report_symptoms | Call 911 if pain spreads or worsens; stay still.
# Predict before you run: which key ("advice" or "reply") will be present?
# ("advice" — because intent is report_symptoms, the first branch runs.)

# Step 4 — Harden: validate choices at the boundary and default safely.
VALID_INTENTS = {"book_appointment", "ask_billing", "report_symptoms"}

@sgl.function
def step4_harden(s, message):
    s += sgl.user(f"Classify intent: {message}")
    s += sgl.assistant(
        sgl.select("intent", choices=sorted(VALID_INTENTS), temperature=0.0)
    )

def safe_route(message):
    if not message or not message.strip():
        return "escalating to human (empty input)"
    state = step4_harden.run(message=message)
    intent = state["intent"]
    assert intent in VALID_INTENTS, f"select returned unexpected value: {intent!r}"
    return intent
# What changed: choices sourced from a constant set, input guarded, return
# value asserted to be in the allowed set.
# Why: a single source of truth for the option list and a hard assertion catch
# any engine surprise before it reaches downstream routing.
# Run: print(safe_route("When is my next invoice due?"))
# Expected output: ask_billing
# Predict before you run: what does safe_route("") return?
# ("escalating to human (empty input)" — the guard short-circuits before select.)


# =============================================================================
# SECTION 6 — EXERCISES (EXACTLY 3) + SOLUTIONS
# =============================================================================

# ---- Exercise 1 (Easy) ----
# Title: Three-way sentiment
# Acceptance criteria: write `sentiment(text)` that returns one of "positive",
# "negative", "neutral" using select with temperature=0.0.
# Starter code:
# @sgl.function
# def sentiment(s, text):
#     # TODO: user turn with the text, assistant turn with sgl.select.
#     pass
#
# # <details><summary>Hint</summary>
# # s += sgl.user(...); s += sgl.assistant(sgl.select("sentiment",
# # choices=[...], temperature=0.0))
# # </details>
#
# # <details><summary>Hint</summary>
# # Read the result with state["sentiment"] after .run(...).
# # </details>
#
# # <details><summary>Show solution</summary>
# @sgl.function
# def sentiment(s, text):
#     s += sgl.user(f"Classify the sentiment in one word:\n{text}")
#     s += sgl.assistant(
#         sgl.select("sentiment",
#                    choices=["positive", "negative", "neutral"],
#                    temperature=0.0)
#     )
#
# print(sentiment.run(text="The Acme vacuum lost suction after one week.")["sentiment"])
# # Expected output: negative
# # Why this works: select constrains the assistant turn to exactly one of the
# # three strings, and temperature=0.0 makes the choice reproducible. No parsing.
# # </details>

# ---- Exercise 2 (Medium) ----
# Title: Intent router with follow-up generation
# Acceptance criteria: write `route_and_reply(message)` that selects an intent
# from ["book_appointment", "ask_billing", "report_symptoms"] and then, only for
# "report_symptoms", generates a one-line safety reminder under "reminder".
# Returns a dict {"intent": ..., "reminder": ... or None}.
# Starter code:
# @sgl.function
# def route_and_reply(s, message):
#     # TODO: select intent; if report_symptoms, gen "reminder"; else leave None.
#     pass
#
# # <details><summary>Hint</summary>
# # Branch on s["intent"] inside the function; call sgl.gen("reminder", ...) only
# # in the symptoms branch.
# # </details>
#
# # <details><summary>Hint</summary>
# # For the non-symptoms branches, do not call gen for "reminder"; the state will
# # simply not contain that key, so use .get("reminder") when reading.
# # </details>
#
# # <details><summary>Show solution</summary>
# @sgl.function
# def route_and_reply(s, message):
#     s += sgl.user(f"Classify intent: {message}")
#     s += sgl.assistant(
#         sgl.select("intent",
#                    choices=["book_appointment", "ask_billing", "report_symptoms"],
#                    temperature=0.0)
#     )
#     if s["intent"] == "report_symptoms":
#         s += sgl.assistant(
#             sgl.gen("reminder", max_tokens=32,
#                     instruction="One line of safe, non-diagnostic guidance.")
#         )
#
# def run_route(message):
#     state = route_and_reply.run(message=message)
#     return {"intent": state["intent"], "reminder": state.get("reminder")}
#
# print(run_route("I feel dizzy and my vision is blurry."))
# # Expected output: {'intent': 'report_symptoms',
# #                   'reminder': 'Sit or lie down immediately and call 911.'}
# # Why this works: select pins the intent to a valid routing key, and the in-
# # function branch ensures the safety reminder is generated only when it is
# # clinically relevant. .get("reminder") keeps the return shape uniform.
# # </details>

# ---- Exercise 3 (Challenging) ----
# Title: Cascading selects for a decision tree
# Acceptance criteria: write `triage_decision(symptoms_text)` that first selects
# a department from ["cardiology", "general", "emergency"] then, if "emergency",
# selects a priority from ["p1_immediate", "p2_urgent"]; otherwise priority is
# "p3_routine". Returns {"department": ..., "priority": ...}. Handle the case
# where the model selects a department with no follow-up select.
# Starter code:
# @sgl.function
# def triage_decision(s, symptoms_text):
#     # TODO: select department; if emergency, select priority; else routine.
#     pass
#
# # <details><summary>Hint</summary>
# # Two sgl.select calls: the second only runs inside `if s["department"] == "emergency"`.
# # </details>
#
# # <details><summary>Hint</summary>
# # For the non-emergency branches, set the priority by emitting a constant via
# # sgl.assistant(sgl.select("priority", choices=["p3_routine"])) so the "priority"
# # key always exists. Then assert the invariant in Python when reading.
# # </details>
#
# # <details><summary>Show solution</summary>
# @sgl.function
# def triage_decision(s, symptoms_text):
#     s += sgl.user(
#         "Triage this presentation to one department: cardiology, general, "
#         f"emergency.\n{symptoms_text}"
#     )
#     s += sgl.assistant(
#         sgl.select("department",
#                    choices=["cardiology", "general", "emergency"],
#                    temperature=0.0)
#     )
#     if s["department"] == "emergency":
#         s += sgl.assistant(
#             sgl.select("priority",
#                        choices=["p1_immediate", "p2_urgent"],
#                        temperature=0.0)
#         )
#     else:
#         s += sgl.assistant(sgl.select("priority", choices=["p3_routine"],
#                                       temperature=0.0))
#
# def run_triage(symptoms_text):
#     state = triage_decision.run(symptoms_text=symptoms_text)
#     dept = state["department"]
#     prio = state["priority"]
#     assert dept in {"cardiology", "general", "emergency"}
#     assert prio in {"p1_immediate", "p2_urgent", "p3_routine"}
#     assert (prio == "p3_routine") == (dept != "emergency")
#     return {"department": dept, "priority": prio}
#
# print(run_triage("54yo, crushing chest pain, left arm numbness, diaphoretic."))
# # Expected output: {'department': 'emergency', 'priority': 'p1_immediate'}
# # Why this works: the first select constrains the department; the conditional
# # second select only fires for emergencies, so priorities are always valid and
# # consistent with the department. The assertions encode the invariant
# # (non-emergency -> p3_routine) so a regression in the cascade fails loudly
# # instead of producing an impossible combination like {general, p1_immediate}.
# # </details>


# =============================================================================
# SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
# =============================================================================
#
# Pitfall 1 — Symptom: state["label"] is None or KeyError.
#            Cause: you read the variable under a different name than the one
#                   passed to select, or you read before the assistant turn ran.
#            Fix: the first arg to select is the storage key; read that exact key.
#
# Pitfall 2 — Symptom: classification flips between runs.
#            Cause: temperature not set; engine default may be >0.
#            Fix: pass temperature=0.0 for reproducible classification.
#   sgl.select("sentiment", choices=[...], temperature=0.0)
#
# Pitfall 3 — Symptom: select returns a choice not in your list.
#            Cause: you passed choices as a tuple/set or with extra whitespace;
#                   or you edited the list after passing it.
#            Fix: pass a clean list of literal strings; validate at the boundary.
#
# Pitfall 4 — Symptom: model "wants" to answer with prose but is forced silent.
#            Cause: choices do not include the option the model would pick
#                   (e.g., missing "mixed" for borderline sentiment).
#            Fix: add the missing option or rephrase the prompt; do not force a
#            bad fit onto too few choices.
#
# Pitfall 5 — Symptom: select inside a fork behaves oddly.
#            Cause: forks share the prefix but each branch's select runs
#                   independently — that is expected, not a bug.
#            Fix: read each branch's selected value separately after join().
#
# Debugging checklist:
# 1. The storage key passed to select matches the key you read from state?
# 2. temperature=0.0 set for deterministic classification?
# 3. choices is a plain list of exact, trimmed strings?
# 4. The choices list actually covers the model's likely answer?
# 5. For cascades, every branch sets the downstream variable (no missing key)?


# =============================================================================
# SECTION 8 — CHEAT SHEET
# =============================================================================
#
# sgl.select("var", choices=[...], temperature=0.0)
#   -> state["var"] is exactly one of the choices.
# Use inside @sgl.function:
#   s += sgl.assistant(sgl.select("sentiment",
#                                 choices=["positive","negative","neutral"],
#                                 temperature=0.0))
# Branch on the choice inside the function:
#   if s["sentiment"] == "negative": s += sgl.assistant(sgl.gen("reply", ...))
# Deterministic: temperature=0.0. Choices are literal, case-sensitive strings.
# Composes with fork, gen, and multi-turn functions.


# =============================================================================
# SECTION 9 — WHAT TO LEARN NEXT
# =============================================================================
#
# - regex-constrained generation (sgl.gen(regex=...)): constrain to a pattern
#   instead of a fixed list, e.g. dates, IPs, structured fields.
# - JSON/grammar-constrained decoding: force a full JSON schema or CFG for
#   richer structured output than a flat choice list.
# - fork + select: sample n constrained classifications and majority-vote for
#   more robust labels on borderline inputs.
# - Tool/function calling: select can route to a tool name, then gen fills the
#   tool arguments under a regex or schema.
# - Evaluation harnesses: because select is deterministic and parse-free, it
#   slots cleanly into accuracy/F1 pipelines over labeled datasets.
