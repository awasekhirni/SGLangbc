# =============================================================================
# CARD 12 — SGLang Frontend: Multi-Turn Conversation with State
# Category: Frontend - Conversation
# Skill Level: Beginner
# =============================================================================

# =============================================================================
# SECTION 1 — WHAT IS MULTI-TURN CONVERSATION WITH STATE? (ELI5)
# =============================================================================
# Imagine you are playing a game of catch with a friend. Each time you throw the
# ball, your friend remembers the last throw and decides the next one. If your
# friend had no memory, every throw would feel like the first one and the game
# would make no sense — you would keep repeating "hi, I'm Sam" over and over.
#
# A multi-turn conversation is that game of catch, but with words. Each turn you
# say something (a user message), and the model says something back (an assistant
# message). The model needs to remember everything said so far so its next answer
# makes sense in context.
#
# In SGLang, the "memory" is a state object (the variable `s` in your function).
# Every time you do `s += sgl.user(...)` or `s += sgl.assistant(...)`, you add
# another line to the remembered conversation. The model sees the whole growing
# transcript each time it generates a new reply.
#
# So in code, that means you build the chat like stacking toy blocks: user block,
# assistant block, user block, assistant block — and `s` holds the tower.

# =============================================================================
# SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
# =============================================================================
# Without state tracking, a developer must manually assemble the message list and
# re-thread it through every API call. This is error-prone: forgetting one turn,
# swapping roles, or losing the assistant's previous answer breaks the chat. It
# also makes the code verbose and hard to read.

# --- BEFORE: manually rebuilding the message array each turn -----------------
# from openai import OpenAI
# client = OpenAI(base_url="http://localhost:30000/v1", api_key="x")
# messages = [{"role": "system", "content": "You are a triage nurse."}]
# messages.append({"role": "user", "content": "I have a headache and a fever."})
# r1 = client.chat.completions.create(model="m", messages=messages)
# a1 = r1.choices[0].message.content
# messages.append({"role": "assistant", "content": a1})          # easy to forget!
# messages.append({"role": "user", "content": "Should I take ibuprofen?"})
# r2 = client.chat.completions.create(model="m", messages=messages)
# print(r2.choices[0].message.content)
# Problems: manual role juggling, easy to drop the assistant turn, no named keys.

# --- AFTER: SGLang state tracks the whole transcript for you ----------------
import sglang as sgl

@sgl.function
def triage_chat(s, symptom, follow_up):
    s += sgl.system("You are a calm triage nurse. Be brief.")
    s += sgl.user(symptom)
    s += sgl.assistant(sgl.gen("first_advice", max_tokens=80, temperature=0.3))
    s += sgl.user(follow_up)
    s += sgl.assistant(sgl.gen("followup_advice", max_tokens=80, temperature=0.3))
    return s["first_advice"], s["followup_advice"]

a1, a2 = triage_chat.run(
    "I have a headache and a mild fever since this morning.",
    "Should I take ibuprofen before seeing a doctor?",
)
print("Turn 1:", a1)
print("Turn 2:", a2)
# What improved: the state object owns the transcript, roles are typed by helper,
# and every generated turn is retrievable by name (s["first_advice"], etc.).

# =============================================================================
# SECTION 3 — CORE MENTAL MODEL
# =============================================================================
# - `s` is a running conversation: appending to it grows the message list.
# - sgl.system / sgl.user / sgl.assistant map to chat roles; order matters.
# - sgl.gen("name") inside sgl.assistant both generates AND stores the reply
#   under the given name, accessible later via s["name"].
# - s.messages() returns the full ordered transcript for inspection/logging.
# - Each sgl.gen is a separate model call; SGLang feeds the accumulated state as
#   context, so later turns see earlier ones automatically.
#
#   s (state) grows turn by turn:
#
#     s += sgl.system(...)            [system]
#     s += sgl.user(q1)               [system, user]
#     s += sgl.assistant(sgl.gen a1)  [system, user, assistant]   -> model call 1
#     s += sgl.user(q2)               [system, user, assistant, user]
#     s += sgl.assistant(sgl.gen a2)  [..., assistant]            -> model call 2
#
# Common misconceptions:
# 1) "sgl.user(q) generates a reply." No — sgl.user only adds the user message;
#    you must add sgl.assistant(sgl.gen(...)) to actually generate a response.
# 2) "s['a1'] is a separate variable from the transcript." It is a stored view
#    of the generated assistant turn; the same text also lives in s.messages().
# 3) "Order of roles is cosmetic." Wrong — chat-tuned models are trained on a
#    strict system/user/assistant/user/assistant rhythm; reordering degrades
#    quality or causes server-side validation errors.

# =============================================================================
# SECTION 4 — APPLICATION SCENARIOS
# =============================================================================

# -----------------------------------------------------------------------------
# Scenario 1 — Data Processing: iteratively refine Acme contract summaries
# -----------------------------------------------------------------------------
# Problem: Acme Legal ingests 200 contracts/day. A first pass summarizes each
# contract; a second pass tightens the summary using the analyst's follow-up
# constraint (e.g., "focus on termination clauses"). The model needs the first
# summary in context to refine it.
# Why this concept fits: state carries turn 1's output into turn 2 with zero
# manual message threading.
import sglang as sgl

@sgl.function
def refine_summary(s, contract_text, focus):
    s += sgl.system("You are a contracts analyst for Acme Legal.")
    s += sgl.user(f"Summarize this contract in 3 sentences:\n{contract_text}")
    s += sgl.assistant(sgl.gen("draft_summary", max_tokens=120, temperature=0.2))
    s += sgl.user(f"Now rewrite focusing on: {focus}. Keep it to 2 sentences.")
    s += sgl.assistant(sgl.gen("focused_summary", max_tokens=100, temperature=0.2))
    return s["draft_summary"], s["focused_summary"]

contract = (
    "Master Services Agreement between Acme Corp and Beta Logistics, effective "
    "2026-01-01. Either party may terminate for material breach with 30 days "
    "written notice. Beta provides warehousing at $4.20/sqft monthly."
)
draft, focused = refine_summary.run(contract, "termination clauses")
print("Draft:", draft)
print("Focused:", focused)
# Expected output (illustrative):
# Draft: Acme and Beta signed a Master Services Agreement from 2026 for warehouse
#        space at $4.20/sqft; either party may terminate for material breach with
#        30 days notice.
# Focused: Either party may terminate for material breach with 30 days written
#          notice; no early-exit penalty is specified.

# -----------------------------------------------------------------------------
# Scenario 2 — Web/API: Acme helpdesk follow-up chat with a customer
# -----------------------------------------------------------------------------
# Problem: A customer support web app needs a two-step chat: first capture the
# reported issue, then ask the customer a clarifying question and answer their
# reply. The assistant's first answer must inform the second.
# Why this concept fits: the state object is exactly the running transcript the
# web app wants to persist and render.
import sglang as sgl

@sgl.function
def support_chat(s, issue_report, customer_reply):
    s += sgl.system("You are Acme's support assistant. Ask one clarifying question.")
    s += sgl.user(f"Customer issue: {issue_report}")
    s += sgl.assistant(sgl.gen("clarifying_q", max_tokens=60, temperature=0.4))
    s += sgl.user(customer_reply)
    s += sgl.assistant(sgl.gen("resolution", max_tokens=120, temperature=0.3))
    return s["clarifying_q"], s["resolution"]

q, resolution = support_chat.run(
    "My Acme dashboard won't load exports larger than 10k rows.",
    "Chrome 124 on macOS, no errors in the console, it just hangs.",
)
print("Assistant asks:", q)
print("Assistant resolves:", resolution)
# Expected output (illustrative):
# Assistant asks: Which browser and OS are you using, and do you see any console errors?
# Assistant resolves: Large exports time out client-side in Chrome; try the
#                    scheduled-export feature or filter to <10k rows before exporting.

# -----------------------------------------------------------------------------
# Scenario 3 — CLI/automation: Acme logistics route planner, two-step decision
# -----------------------------------------------------------------------------
# Problem: A CLI tool plans a delivery route. Turn 1 proposes a route from a
# shipment list; turn 2 adjusts it given a constraint the dispatcher types in.
# Why this concept fits: the planner's first proposal is the context the
# adjustment needs, and state carries it without manual glue.
import sglang as sgl

@sgl.function
def route_planner(s, shipments, constraint):
    s += sgl.system("You are Acme's logistics route optimizer. Output routes as bullet lines.")
    s += sgl.user(f"Plan a delivery route for these shipments:\n{shipments}")
    s += sgl.assistant(sgl.gen("initial_route", max_tokens=150, temperature=0.2))
    s += sgl.user(f"Revise the route given this constraint: {constraint}")
    s += sgl.assistant(sgl.gen("revised_route", max_tokens=150, temperature=0.2))
    return s["initial_route"], s["revised_route"]

shipments = (
    "PKG-9001 to 12 Oak St; PKG-9002 to 4 Pine Ave; PKG-9003 to 88 Maple Rd; "
    "PKG-9004 to 12 Oak St (second drop). Depot at 1 Center Plaza."
)
initial, revised = route_planner.run(shipments, "vehicle capacity is 3 packages per trip")
print("Initial:", initial)
print("Revised:", revised)
# Expected output (illustrative):
# Initial: Center Plaza -> 12 Oak St (PKG-9001, 9004) -> 4 Pine Ave (9002) -> 88 Maple Rd (9003).
# Revised: Trip 1: Center Plaza -> 12 Oak St (PKG-9001, 9004) -> 4 Pine Ave (9002).
#          Trip 2: Center Plaza -> 88 Maple Rd (9003).

# =============================================================================
# SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
# =============================================================================
# We build an Acme patient intake assistant incrementally.

# -----------------------------------------------------------------------------
# Step 1 — minimal working two-turn conversation
# -----------------------------------------------------------------------------
import sglang as sgl

@sgl.function
def intake(s, complaint):
    s += sgl.system("You are an Acme Clinic intake assistant.")
    s += sgl.user(complaint)
    s += sgl.assistant(sgl.gen("triage", max_tokens=80, temperature=0.3))
    s += sgl.user("How long has this been going on?")
    s += sgl.assistant(sgl.gen("followup", max_tokens=80, temperature=0.3))
    return s["triage"], s["followup"]

t, f = intake.run("My throat has been sore since yesterday.")
print(t); print(f)
# What changed: minimal two-turn chat with a fixed follow-up question.
# Run: python card12_*.py   Expected: two short printed replies.
# Predict before you run: does the model see the first complaint when answering
# the follow-up? (Answer: yes — state carries it into context.)

# -----------------------------------------------------------------------------
# Step 2 — add feature A: dynamic follow-up from the model's first answer
# -----------------------------------------------------------------------------
# Instead of a hardcoded question, let the user pass a dynamic follow-up.
@sgl.function
def intake(s, complaint, follow_up):
    s += sgl.system("You are an Acme Clinic intake assistant.")
    s += sgl.user(complaint)
    s += sgl.assistant(sgl.gen("triage", max_tokens=80, temperature=0.3))
    s += sgl.user(follow_up)
    s += sgl.assistant(sgl.gen("followup", max_tokens=80, temperature=0.3))
    return s["triage"], s["followup"]

t, f = intake.run("My throat has been sore since yesterday.",
                  "I also have a low fever, around 100.4F.")
print(t); print(f)
# What changed: the second user turn is now a real parameter, so callers control
# the follow-up content. Run: same. Expected: triage reflects both symptoms.
# Predict before you run: what happens if follow_up is an empty string?
# (Answer: still works, but the model may ask for clarification.)

# -----------------------------------------------------------------------------
# Step 3 — add feature B: inspect the full transcript and a third turn
# -----------------------------------------------------------------------------
# Add a third assistant turn and expose the whole message list for logging.
@sgl.function
def intake(s, complaint, follow_up):
    s += sgl.system("You are an Acme Clinic intake assistant. Recommend next step.")
    s += sgl.user(complaint)
    s += sgl.assistant(sgl.gen("triage", max_tokens=80, temperature=0.3))
    s += sgl.user(follow_up)
    s += sgl.assistant(sgl.gen("followup", max_tokens=80, temperature=0.3))
    s += sgl.user("Given all that, what should I do next?")
    s += sgl.assistant(sgl.gen("next_step", max_tokens=80, temperature=0.3))
    return s["triage"], s["followup"], s["next_step"], s.messages()

t, f, n, transcript = intake.run("Sore throat since yesterday.", "Low fever 100.4F.")
print("Triage:", t)
print("Followup:", f)
print("Next step:", n)
print("Transcript roles:", [m["role"] for m in transcript])
# What changed: third turn added; s.messages() exposes the ordered role list.
# Run: same. Expected: transcript roles print as
#   ['system', 'user', 'assistant', 'user', 'assistant', 'user', 'assistant']
# Predict before you run: how many model calls happen? (Answer: three — one per
# sgl.gen.)

# -----------------------------------------------------------------------------
# Step 4 — refactor / harden: per-turn max_tokens + validation
# -----------------------------------------------------------------------------
# Validate inputs and tune token budgets per turn so a runaway reply in turn 1
# does not blow the context window for later turns.
def _nonempty(text, field):
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return text.strip()

@sgl.function
def intake(s, complaint, follow_up):
    complaint = _nonempty(complaint, "complaint")
    follow_up = _nonempty(follow_up, "follow_up")
    s += sgl.system("You are an Acme Clinic intake assistant. Recommend next step.")
    s += sgl.user(complaint)
    s += sgl.assistant(sgl.gen("triage", max_tokens=80, temperature=0.2))   # tighter
    s += sgl.user(follow_up)
    s += sgl.assistant(sgl.gen("followup", max_tokens=100, temperature=0.2))
    s += sgl.user("Given all that, what should I do next?")
    s += sgl.assistant(sgl.gen("next_step", max_tokens=80, temperature=0.2))
    return s["triage"], s["followup"], s["next_step"]

try:
    intake.run("", "fever")
except ValueError as e:
    print(f"[rejected] {e}")
# What changed: guard function rejects empty inputs before any model call, and
# each turn has a tuned max_tokens so context stays bounded.
# Run: same. Expected: [rejected] complaint must be a non-empty string
# Predict before you run: does validation cost any tokens? No — it runs before
# the first sgl.gen.

# =============================================================================
# SECTION 6 — EXERCISES + SOLUTIONS
# =============================================================================

# -----------------------------------------------------------------------------
# Exercise 1 (EASY) — Two-turn Acme FAQ chat
# -----------------------------------------------------------------------------
# Title: Build a two-turn FAQ assistant
# Problem: Create a @sgl.function faq(s, q1, q2) with a system message, turn 1
# answering q1, and turn 2 answering q2 in the context of q1's answer.
# Acceptance criteria:
#   - returns both answers by name
#   - prints both answers
#
# Starter code:
# import sglang as sgl
# @sgl.function
# def faq(s, q1, q2):
#     # TODO: system + turn1 (q1) + turn2 (q2)
#     ...
# # TODO: run and print both answers
#
# # <details><summary>Hint</summary>
# # Hint 1: s += sgl.system("You answer Acme product FAQs concisely.")
# # Hint 2: sgl.assistant(sgl.gen("a1")) stores turn 1 under "a1".
# # Hint 3: return s["a1"], s["a2"].
# # </details>

# <details><summary>Show solution</summary>
import sglang as sgl

@sgl.function
def faq(s, q1, q2):
    s += sgl.system("You answer Acme product FAQs concisely and accurately.")
    s += sgl.user(q1)
    s += sgl.assistant(sgl.gen("a1", max_tokens=80, temperature=0.2))
    s += sgl.user(q2)
    s += sgl.assistant(sgl.gen("a2", max_tokens=80, temperature=0.2))
    return s["a1"], s["a2"]

a1, a2 = faq.run("What is Acme's refund window?",
                 "Does that apply to annual Pro plans?")
print(a1)
print(a2)
# Expected output:
# Acme offers a 30-day refund window from the purchase date for most plans.
# Yes, the 30-day window applies to annual Pro plans as well.
# Line-by-line:
#  - sgl.system: sets the assistant persona.
#  - sgl.user(q1) then sgl.assistant(sgl.gen("a1")): turn 1 generates and stores.
#  - sgl.user(q2) then sgl.assistant(sgl.gen("a2")): turn 2 sees turn 1 in state.
#  - return s["a1"], s["a2"]: hand back both named outputs.
# Why this works: state automatically threads a1 into the context for a2, so the
# second answer correctly references "30-day window" from the first.
# </details>

# -----------------------------------------------------------------------------
# Exercise 2 (MEDIUM) — Inspect and assert the transcript structure
# -----------------------------------------------------------------------------
# Title: Verify the message role sequence
# Problem: Write a three-turn chat function and, after running, assert that
# s.messages() has exactly the role order
# [system, user, assistant, user, assistant, user, assistant]. Raise if not.
# Acceptance criteria:
#   - three assistant generations, each stored by name
#   - assertion checks roles and length
#
# Starter code:
# import sglang as sgl
# @sgl.function
# def chat3(s, q1, q2, q3):
#     # TODO: system + 3 turns
#     ...
#     return s["a1"], s["a2"], s["a3"], s.messages()
# # TODO: run, then assert roles == expected list
#
# # <details><summary>Hint</summary>
# # Hint 1: build the 7-element expected list and compare to [m["role"] for m in msgs].
# # Hint 2: use assert roles == expected, f"got {roles}".
# # Hint 3: sgl.assistant(sgl.gen("aX")) creates the assistant role entries.
# # </details>

# <details><summary>Show solution</summary>
import sglang as sgl

@sgl.function
def chat3(s, q1, q2, q3):
    s += sgl.system("You are Acme's onboarding bot. Be concise.")
    s += sgl.user(q1)
    s += sgl.assistant(sgl.gen("a1", max_tokens=60, temperature=0.2))
    s += sgl.user(q2)
    s += sgl.assistant(sgl.gen("a2", max_tokens=60, temperature=0.2))
    s += sgl.user(q3)
    s += sgl.assistant(sgl.gen("a3", max_tokens=60, temperature=0.2))
    return s["a1"], s["a2"], s["a3"], s.messages()

a1, a2, a3, msgs = chat3.run(
    "How do I create an Acme workspace?",
    "Can I invite teammates during the trial?",
    "What happens to my data when the trial ends?",
)
roles = [m["role"] for m in msgs]
expected = ["system", "user", "assistant", "user", "assistant", "user", "assistant"]
assert roles == expected, f"unexpected transcript: {roles}"
print("Transcript OK:", roles)
print(a1); print(a2); print(a3)
# Expected output:
# Transcript OK: ['system', 'user', 'assistant', 'user', 'assistant', 'user', 'assistant']
# Go to acme.io/start, name your workspace, and click Create.
# Yes, you can invite teammates during the trial at no cost.
# Your data is retained for 30 days after the trial, then permanently deleted.
# Line-by-line:
#  - three sgl.user/sgl.assistant pairs build the alternating transcript.
#  - s.messages() returns the ordered list of role/content dicts.
#  - roles list comprehension extracts only the role of each message.
#  - assert enforces the canonical chat structure before we trust the outputs.
# Why this works: SGLang appends messages in the exact order of the += calls, so
# the role sequence is deterministic and safe to assert against.
# </details>

# -----------------------------------------------------------------------------
# Exercise 3 (CHALLENGING) — Branch on a turn's output for the next question
# -----------------------------------------------------------------------------
# Title: Conditional third turn based on turn 1's content
# Problem: Build an Acme support triage that, after turn 1's "category" answer,
# asks a DIFFERENT follow-up depending on whether the category is "billing" or
# "technical". Use Python control flow inside the @sgl.function to pick the
# follow-up text, then run a third turn that resolves the issue.
# Acceptance criteria:
#   - turn 1 returns a category (use choices=["billing","technical","other"])
#   - follow-up text differs per branch
#   - third turn produces a "resolution"
#   - empty initial message is rejected with a clear error
#
# Starter code:
# import sglang as sgl
# @sgl.function
# def triage(s, issue):
#     # TODO: validate, turn1 category, branch follow-up, turn2 resolution
#     ...
# # TODO: run twice (billing vs technical) and print results
#
# # <details><summary>Hint</summary>
# # Hint 1: if not issue.strip(): raise ValueError("issue must be non-empty").
# # Hint 2: sgl.gen("category", choices=["billing","technical","other"]).
# # Hint 3: follow = {...}[s["category"]] then s += sgl.user(follow).
# # </details>

# <details><summary>Show solution</summary>
import sglang as sgl

FOLLOWUPS = {
    "billing": "Please share the invoice number and the charge amount you dispute.",
    "technical": "Share the exact error message and the browser you are using.",
    "other": "Can you give one more detail about what you expected vs. what happened?",
}

@sgl.function
def triage(s, issue):
    if not isinstance(issue, str) or not issue.strip():
        raise ValueError("issue must be a non-empty string")
    s += sgl.system("You are Acme support triage. First output only the category.")
    s += sgl.user(issue)
    s += sgl.assistant(sgl.gen("category", choices=["billing", "technical", "other"]))
    follow = FOLLOWUPS[s["category"]]
    s += sgl.user(follow)
    s += sgl.assistant(sgl.gen("resolution", max_tokens=100, temperature=0.3))
    return s["category"], s["resolution"], s.messages()

cat, res, _ = triage.run("I was double-charged for my Pro renewal on invoice INV-22047.")
print("Category:", cat)
print("Resolution:", res)

cat2, res2, _ = triage.run("The exports page freezes when I load more than 10k rows.")
print("Category:", cat2)
print("Resolution:", res2)

try:
    triage.run("   ")
except ValueError as e:
    print(f"[rejected] {e}")
# Expected output:
# Category: billing
# Resolution: Please open a billing dispute for INV-22047; the duplicate Pro
#             renewal charge will be reversed within 3 business days.
# Category: technical
# Resolution: Use the scheduled-export feature or filter to <10k rows; a fix for
#             large client-side exports is in the next release.
# [rejected] issue must be a non-empty string
# Line-by-line:
#  - validation guard rejects whitespace-only issues before any model call.
#  - sgl.gen("category", choices=[...]) forces the model to pick a known label.
#  - FOLLOWUPS dict maps each label to a tailored follow-up question.
#  - the third sgl.assistant(sgl.gen("resolution")) answers using the full state.
#  - running twice shows the branch produces different follow-ups and resolutions.
# Why this works: state carries the category into context, and Python control
# flow selects the follow-up text, so the resolution is grounded in the right
# branch — and the validation guard prevents empty issues from wasting tokens.
# </details>

# =============================================================================
# SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
# =============================================================================
# Pitfall 1
#   Symptom: the model's turn-2 answer ignores turn 1 entirely.
#   Cause: you forgot to add the assistant turn with sgl.gen between the two
#          user turns, so the transcript is user/user with no assistant gap.
#   Fix:
#     s += sgl.user(q1)
#     s += sgl.assistant(sgl.gen("a1"))   # MUST be present
#     s += sgl.user(q2)
#     s += sgl.assistant(sgl.gen("a2"))
#
# Pitfall 2
#   Symptom: KeyError when reading s["a1"].
#   Cause: the gen name does not match the key you read (typo, or you used
#          sgl.gen() with no name).
#   Fix: sgl.assistant(sgl.gen("a1")) and read s["a1"] — identical strings.
#
# Pitfall 3
#   Symptom: server rejects the request with a role-order error.
#   Cause: roles out of order, e.g., two assistant messages in a row, or a user
#          message placed before the system message.
#   Fix: keep the rhythm system -> (user, assistant)* strictly.
#
# Pitfall 4
#   Symptom: later turns degrade or get truncated mid-sentence.
#   Cause: earlier turns had unbounded max_tokens and ate the context window.
#   Fix: set a per-turn max_tokens so the transcript stays within the model's
#        context limit, e.g., sgl.gen("a1", max_tokens=80).
#
# Pitfall 5
#   Symptom: s.messages() shows the assistant turn with empty content.
#   Cause: sgl.assistant("static text") was used instead of sgl.gen; static
#          strings are fine but produce no generation and no stored key.
#   Fix: use sgl.assistant(sgl.gen("name")) when you need a model reply.
#
# Pitfall 6
#   Symptom: program runs but every turn gives near-identical answers.
#   Cause: temperature too low (0.0) combined with weak system prompt variation.
#   Fix: raise temperature slightly (0.2-0.4) and make the system prompt specific.
#
# Debugging checklist (5 items):
#   1) Did you add sgl.assistant(sgl.gen(...)) after EVERY sgl.user that needs a reply?
#   2) Do all gen names match the keys you later read from s[...]?
#   3) Is the role order strictly system -> (user, assistant)* ?
#   4) Does each turn have a bounded max_tokens so context does not overflow?
#   5) Print s.messages() once and eyeball the transcript — missing turns show up fast.

# =============================================================================
# SECTION 8 — CHEAT SHEET
# =============================================================================
# s += sgl.system(text)                   # add system message
# s += sgl.user(text)                     # add user message
# s += sgl.assistant(sgl.gen("name"))     # generate assistant reply, store by name
# s += sgl.assistant("static text")       # add fixed assistant message (no gen)
# s["name"]                               # read a generated turn's text
# s.messages()                            # full ordered transcript [{role, content}]
# sgl.gen("x", max_tokens=80, temperature=0.3, choices=[...])  # generation knobs
# @sgl.function def chat(s, q1, q2): ...  # define the conversation graph
# chat.run(q1, q2)                        # execute; returns a state-like result
# Rhythm: system -> (user, assistant)*    # the only safe message ordering

# =============================================================================
# SECTION 9 — WHAT TO LEARN NEXT
# =============================================================================
# 1) Python control flow inside @sgl.function — branch on s["name"] to make the
#    conversation path dynamic instead of a fixed linear script.
# 2) Backend selection (RuntimeEndpoint vs OpenAI) — pick where these multi-turn
#    chats actually execute before you rely on the state object.
# 3) Streaming responses — for long assistant turns, stream tokens to the UI
#    instead of waiting for the whole sgl.gen to finish.
# 4) Tool/function calling — let an assistant turn emit a structured tool call
#    that your code executes, then feed the tool result back as a new user turn.
# 5) State serialization — save s.messages() to persist a conversation across
#    process restarts or hand it to another backend.
