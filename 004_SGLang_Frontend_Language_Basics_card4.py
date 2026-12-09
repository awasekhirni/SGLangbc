# =============================================================================
# FILE: SGLang_Frontend_Language_Basics_card4.py
# =============================================================================
# SGLang Frontend Language Basics — A Learn-by-Coding Guide
#
# Concept:        SGLang Frontend DSL (@sgl.function)
# Stack:          Python 3.10+ with sglang package and a running SGLang backend
# Target level:   Beginner
# Prior knowledge: Python functions, decorators, basic LLM prompting concepts
# Estimated time: 45–60 minutes
#
# Prerequisites:
#   pip install sglang
#   A running SGLang server (launch with: python -m sglang.launch_server
#   --model-path <model> --host 0.0.0.0 --port 30000)
#
# All examples assume a default backend has been configured:
#   import sglang as sgl
#   sgl.set_default_backend(sgl.RuntimeEndpoint("http://localhost:30000"))
#
# =============================================================================


# =============================================================================
# SECTION 1 — WHAT IS @sgl.function? (ELI5)
# =============================================================================
#
# Imagine you are at a sandwich shop. You give the person behind the counter
# a recipe card. The recipe says: "First, put a system message on the bread.
# Then add the user's question. Then let the assistant generate an answer."
#
# The @sgl.function decorator is like laminating that recipe card. It turns
# your plain Python function into a program that the SGLang runtime can read,
# optimize, and execute against a language model. Inside the function, you
# build the conversation step by step — just like layering ingredients —
# using primitives like sgl.system(), sgl.user(), sgl.assistant(), and
# sgl.gen(). The runtime handles the messy parts: calling the model,
# caching repeated prefixes, and returning a state dictionary with your
# generated answers.
#
# So in code, that means: you write a Python function decorated with
# @sgl.function, and inside it you describe the conversation flow; SGLang
# turns that description into an optimized execution plan.[reference:0][reference:1]


# =============================================================================
# SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
# =============================================================================

# ----- BEFORE: Manual API calls with string formatting (painful) -----

# Without SGLang, a multi-turn chat requires manual string construction,
# role formatting, and separate API calls. This becomes unreadable and
# error-prone as prompts grow.

# before_example.py
#
# import openai
#
# def manual_chat(question):
#     system_msg = "You are a helpful assistant."
#     prompt = f"{system_msg}\nUser: {question}\nAssistant:"
#     response = openai.chat.completions.create(
#         model="gpt-3.5-turbo",
#         messages=[
#             {"role": "system", "content": system_msg},
#             {"role": "user", "content": question},
#         ],
#     )
#     return response.choices[0].message.content
#
# Problems:
#   - Role formatting is manual and easy to get wrong.
#   - No automatic prefix caching across repeated calls.
#   - Difficult to extend to multi-turn or branching logic.

# ----- AFTER: The SGLang way (readable, optimized) -----

# sglang_after_example.py
#
# import sglang as sgl
#
# @sgl.function
# def chat(s, question):
#     s += sgl.system("You are a helpful assistant.")  # system instruction
#     s += sgl.user(question)                           # user turn
#     s += sgl.assistant(sgl.gen("answer", max_tokens=256))  # model generates
#
# state = chat.run(question="What is the capital of France?")
# print(state["answer"])
#
# What improved:
#   - The conversation structure is declarative and readable.
#   - SGLang automatically caches repeated prefixes (the system message),
#     speeding up repeated calls.[reference:2]
#   - The function composes with Python control flow, making multi-step
#     programs natural to express.


# =============================================================================
# SECTION 3 — CORE MENTAL MODEL
# =============================================================================

# 1. The state object `s` is the single source of truth.
#    Every += operation appends to the conversation history tracked by `s`.
#    Generated outputs are stored in `s` and retrieved via `state["name"]`.
#
# 2. The @sgl.function decorator creates an SglFunction object.
#    It gains .run(), .run_batch(), .trace(), and .cache() methods.
#    The original Python function becomes a blueprint, not a direct executor.
#
# 3. Primitives are expressions, not statements.
#    sgl.gen(), sgl.system(), sgl.user(), and sgl.assistant() return
#    expression objects that are appended to `s` with +=.
#
# 4. Execution is lazy and interpreted.
#    The function body is traced into an intermediate representation (IR)
#    and executed by the SGLang interpreter against the backend.
#
# ---- ASCII Diagram: How a program flows ----
#
#   @sgl.function
#   def chat(s, q):
#       s += sgl.system("...")      ──┐
#       s += sgl.user(q)              │  Traced into
#       s += sgl.assistant(           │  an IR and
#           sgl.gen("ans"))           │  executed
#                                     ┘  by interpreter
#                                          │
#                                          ▼
#                                    Backend (model server)
#                                          │
#                                          ▼
#                                   ProgramState (s)
#                                   state["ans"] = "..."
#
# ---- Common misconceptions ----
#
# Misconception 1: "s += text is just string concatenation."
# Correction: `s +=` appends to the ProgramState's prompt history; it is
# not plain string concatenation. The state manages role formatting and
# generation boundaries.
#
# Misconception 2: "The function runs immediately when called."
# Correction: The decorated function is not executed directly. You must
# call .run() or .run_batch() to trigger execution against the backend.
#
# Misconception 3: "sgl.gen() returns a string immediately."
# Correction: sgl.gen() returns an expression object during tracing.
# The actual generated text is available only after execution, via
# state["variable_name"].[reference:3]


# =============================================================================
# SECTION 4 — APPLICATION SCENARIOS (AT LEAST 3)
# =============================================================================

# -----------------------------------------------------------------------------
# SCENARIO A — Multi-Turn Customer Support Chat
# -----------------------------------------------------------------------------
# Business problem:
#   A support bot must handle a back-and-forth conversation with a customer
#   while maintaining context across turns. Manual API calls make this
#   verbose and error-prone.
#
# Why SGLang fits:
#   The @sgl.function DSL natively models multi-turn dialogues with
#   sgl.user() and sgl.assistant() turns, and the state object tracks the
#   entire history automatically.

# scenario_a_support_chat.py
#
# import sglang as sgl
#
# @sgl.function
# def support_chat(s, customer_issue, follow_up):
#     # System prompt sets the assistant's persona
#     s += sgl.system("You are a patient and knowledgeable support agent.")
#     # First customer turn
#     s += sgl.user(f"My issue: {customer_issue}")
#     # First assistant response is generated and stored as "first_reply"
#     s += sgl.assistant(sgl.gen("first_reply", max_tokens=150))
#     # Second customer turn
#     s += sgl.user(follow_up)
#     # Second assistant response
#     s += sgl.assistant(sgl.gen("second_reply", max_tokens=150))
#
# # Execute the program
# state = support_chat.run(
#     customer_issue="My order #12345 arrived damaged.",
#     follow_up="Can I get a replacement shipped today?",
# )
#
# # Access generated outputs from the state dictionary
# print("First reply:", state["first_reply"])
# print("Second reply:", state["second_reply"])
#
# Expected output (example):
# First reply: I'm sorry to hear that your order arrived damaged. I've
#   initiated a replacement request for order #12345. You should receive
#   a confirmation email shortly.
# Second reply: Yes, I've marked the replacement for expedited shipping.
#   It will go out today and you'll receive tracking information once
#   it ships.

# -----------------------------------------------------------------------------
# SCENARIO B — Few-Shot Sentiment Classification Pipeline
# -----------------------------------------------------------------------------
# Business problem:
#   A data team needs to classify customer reviews into sentiment categories
#   using a few-shot prompting template. They want consistent formatting
#   and the ability to run the classifier on batches of reviews.
#
# Why SGLang fits:
#   The role markers and sgl.gen() with stop sequences make it easy to
#   define a reusable few-shot template. .run_batch() processes many inputs
#   efficiently with automatic prefix caching.[reference:4]

# scenario_b_few_shot_classifier.py
#
# import sglang as sgl
#
# @sgl.function
# def sentiment_classifier(s, review):
#     # System instruction defines the task
#     s += sgl.system("Classify the sentiment as POSITIVE, NEGATIVE, or NEUTRAL.")
#     # Few-shot examples (static, repeated prefix → cached automatically)
#     s += sgl.user("The product works great and I love it.")
#     s += sgl.assistant("POSITIVE")
#     s += sgl.user("Terrible quality, broke after one day.")
#     s += sgl.assistant("NEGATIVE")
#     s += sgl.user("It's okay, nothing special.")
#     s += sgl.assistant("NEUTRAL")
#     # The actual review to classify
#     s += sgl.user(review)
#     # Generate a single-word classification, stopping at newline
#     s += sgl.assistant(sgl.gen("label", max_tokens=5, stop="\n"))
#
# # Batch execution over multiple reviews
# reviews = [
#     {"review": "Fast shipping and excellent build quality!"},
#     {"review": "The screen cracked within a week."},
#     {"review": "Does what it says, nothing more."},
# ]
# states = sentiment_classifier.run_batch(reviews)
# for i, state in enumerate(states):
#     print(f"Review {i+1}: {state['label'].strip()}")
#
# Expected output (example):
# Review 1: POSITIVE
# Review 2: NEGATIVE
# Review 3: NEUTRAL

# -----------------------------------------------------------------------------
# SCENARIO C — Structured Data Extraction from Unstructured Text
# -----------------------------------------------------------------------------
# Business problem:
#   An operations team receives free-text incident reports and needs to
#   extract structured fields (severity, component, summary) for triage.
#
# Why SGLang fits:
#   sgl.gen() supports regex constraints and JSON schemas, enabling
#   reliable structured output without post-processing hacks.[reference:5]

# scenario_c_incident_extraction.py
#
# import sglang as sgl
#
# @sgl.function
# def extract_incident(s, report_text):
#     s += sgl.system(
#         "Extract incident details. Respond with:\n"
#         "Severity: <LOW|MEDIUM|HIGH>\n"
#         "Component: <component name>\n"
#         "Summary: <one-sentence summary>"
#     )
#     s += sgl.user(report_text)
#     # Constrain severity to a fixed set of choices
#     s += "Severity: " + sgl.gen("severity", choices=["LOW", "MEDIUM", "HIGH"])
#     s += "\nComponent: " + sgl.gen("component", max_tokens=20, stop="\n")
#     s += "\nSummary: " + sgl.gen("summary", max_tokens=60)
#
# report = (
#     "At 14:32 UTC, the payments database replica in us-east-1 "
#     "stopped responding to health checks. Failover was triggered "
#     "and transactions were routed to the primary."
# )
# state = extract_incident.run(report_text=report)
# print(f"Severity: {state['severity']}")
# print(f"Component: {state['component']}")
# print(f"Summary: {state['summary']}")
#
# Expected output (example):
# Severity: HIGH
# Component: payments-database
# Summary: The payments database replica in us-east-1 failed health
#   checks and failover routed traffic to the primary.


# =============================================================================
# SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
# =============================================================================
#
# We will build a "meeting summarizer" program incrementally. It takes a
# meeting transcript and produces a summary and a list of action items.

# -----------------------------------------------------------------------------
# STEP 1 — Minimal working version
# -----------------------------------------------------------------------------
# The smallest SGLang program: one system message, one user message,
# and one generation. This proves the decorator and .run() work.

# step1_minimal.py
#
# import sglang as sgl
#
# @sgl.function
# def meeting_summary(s, transcript):
#     s += sgl.system("Summarize the meeting transcript in 2 sentences.")
#     s += sgl.user(transcript)
#     s += sgl.assistant(sgl.gen("summary", max_tokens=100))
#
# transcript = (
#     "Alice: We need to ship v2.0 by Friday. Bob: The API is ready, "
#     "but docs are incomplete. Carol: I'll finish docs by Thursday."
# )
# state = meeting_summary.run(transcript=transcript)
# print(state["summary"])
#
# How to run: save as step1_minimal.py and run with python.
# Expected output: a 2-sentence summary of the transcript.
#
# Predict before you run: What happens if you remove the sgl.assistant()
# wrapper and only call sgl.gen()? (Answer: the generation will still
# work, but it won't be formatted as an assistant turn for chat models.)

# -----------------------------------------------------------------------------
# STEP 2 — Add a second generation (action items)
# -----------------------------------------------------------------------------
# We extend the program to produce two outputs: a summary and a list of
# action items. Each sgl.gen() stores its result under a distinct name.

# step2_two_outputs.py
#
# import sglang as sgl
#
# @sgl.function
# def meeting_summary(s, transcript):
#     s += sgl.system(
#         "You are a meeting assistant. Produce a summary and action items."
#     )
#     s += sgl.user(transcript)
#     # First generation: summary
#     s += sgl.assistant(sgl.gen("summary", max_tokens=80))
#     # Second generation: action items, separated by a newline
#     s += sgl.assistant("\nAction items:\n" + sgl.gen("actions", max_tokens=100))
#
# transcript = (
#     "Alice: We need to ship v2.0 by Friday. Bob: The API is ready, "
#     "but docs are incomplete. Carol: I'll finish docs by Thursday."
# )
# state = meeting_summary.run(transcript=transcript)
# print("SUMMARY:", state["summary"])
# print("ACTIONS:", state["actions"])
#
# What changed: we added a second sgl.gen() with a different name.
# Why: SGLang stores each generation under its name in the state,
# so you can retrieve them independently.
#
# Predict before you run: If both generations used the same name "output",
# which value would state["output"] contain? (Answer: the last one,
# overwriting the first.)

# -----------------------------------------------------------------------------
# STEP 3 — Add a system-level constraint with a stop sequence
# -----------------------------------------------------------------------------
# We refine the action-items generation with a stop sequence to prevent
# the model from rambling into unrelated text.

# step3_stop_sequence.py
#
# import sglang as sgl
#
# @sgl.function
# def meeting_summary(s, transcript):
#     s += sgl.system(
#         "You are a meeting assistant. Format action items as a bullet list. "
#         "Stop after the bullet list."
#     )
#     s += sgl.user(transcript)
#     s += sgl.assistant(sgl.gen("summary", max_tokens=80))
#     s += sgl.assistant(
#         "\nAction items:\n"
#         + sgl.gen("actions", max_tokens=120, stop=["\n\n", "END"])
#     )
#
# transcript = (
#     "Alice: We need to ship v2.0 by Friday. Bob: The API is ready, "
#     "but docs are incomplete. Carol: I'll finish docs by Thursday."
# )
# state = meeting_summary.run(transcript=transcript)
# print(state["actions"])
#
# What changed: we added stop=["\n\n", "END"] to the actions generation.
# Why: stop sequences tell the model when to stop generating, which
# reduces token usage and keeps the output focused.[reference:6]
#
# Predict before you run: What happens if the model never produces a stop
# sequence? (Answer: generation stops at max_tokens.)

# -----------------------------------------------------------------------------
# STEP 4 — Refactor and harden (validation, error handling, batch mode)
# -----------------------------------------------------------------------------
# We add input validation, a fallback for empty transcripts, and a batch
# execution example to show production-readiness.

# step4_hardened.py
#
# import sglang as sgl
#
# @sgl.function
# def meeting_summary(s, transcript):
#     # System prompt with explicit output contract
#     s += sgl.system(
#         "Summarize the meeting in 2 sentences. Then list action items as "
#         "bullets. If the transcript is empty, respond with 'NO_CONTENT'."
#     )
#     s += sgl.user(transcript if transcript.strip() else "(empty transcript)")
#     s += sgl.assistant(sgl.gen("summary", max_tokens=80))
#     s += sgl.assistant(
#         "\nAction items:\n"
#         + sgl.gen("actions", max_tokens=120, stop="\n\n")
#     )
#
# def summarize_meetings(transcripts):
#     """Validate inputs and run batch execution."""
#     valid = []
#     for t in transcripts:
#         if not isinstance(t, str):
#             raise ValueError("Each transcript must be a string.")
#         valid.append({"transcript": t})
#     # Run all valid transcripts in parallel
#     states = meeting_summary.run_batch(valid, progress_bar=False)
#     return [
#         {"summary": st["summary"], "actions": st["actions"]}
#         for st in states
#     ]
#
# # Batch example
# transcripts = [
#     "Alice: Ship v2.0 by Friday. Bob: API ready, docs pending.",
#     "Carol: Budget review next Monday. Dave: I'll prepare the numbers.",
#     "",  # edge case: empty transcript
# ]
# results = summarize_meetings(transcripts)
# for i, r in enumerate(results):
#     print(f"Meeting {i+1} summary: {r['summary'][:60]}...")
#     print(f"Meeting {i+1} actions: {r['actions'][:60]}...")
#
# What changed:
#   - Added input validation (type checking, empty-string guard).
#   - Used run_batch() for parallel execution, which is more efficient
#     than looping over .run().[reference:7]
#   - The system prompt now handles the empty-transcript edge case.
#
# Predict before you run: Will the empty transcript raise an error or
# produce "NO_CONTENT"? (Answer: it depends on the model, but the prompt
# instructs "NO_CONTENT", so a well-behaved model should follow that.)


# =============================================================================
# SECTION 6 — EXERCISES (EXACTLY 3) + SOLUTIONS
# =============================================================================

# -----------------------------------------------------------------------------
# EXERCISE 1 (EASY) — Single-Turn QA with a Confidence Score
# -----------------------------------------------------------------------------
# Problem statement:
#   Write an SGLang program that answers a trivia question and also outputs
#   a confidence score between 0 and 100.
#   Acceptance criteria:
#     - The state must contain "answer" and "confidence".
#     - The confidence generation must be constrained to integers 0–100.
#
# Starter code:
#
# import sglang as sgl
#
# @sgl.function
# def trivia_qa(s, question):
#     s += sgl.system("Answer the trivia question and rate your confidence.")
#     s += sgl.user(question)
#     # TODO: generate the answer (store as "answer")
#     # TODO: generate the confidence (store as "confidence", 0–100)
#     pass
#
# state = trivia_qa.run(question="What is the boiling point of water at sea level?")
# print(state["answer"], state["confidence"])
#
# Hints:
# <details><summary>Hint 1</summary>
# Use sgl.gen("answer", max_tokens=50) for the answer.
# </details>
# <details><summary>Hint 2</summary>
# For confidence, use sgl.gen("confidence", regex=r"[0-9]{1,3}", max_tokens=3).
# </details>
#
# Solution:
# <details><summary>Show solution</summary>
#
# import sglang as sgl
#
# @sgl.function
# def trivia_qa(s, question):
#     s += sgl.system("Answer the trivia question and rate your confidence.")
#     s += sgl.user(question)
#     s += sgl.assistant(sgl.gen("answer", max_tokens=50))
#     s += "\nConfidence (0-100): " + sgl.gen(
#         "confidence", regex=r"[0-9]{1,3}", max_tokens=3
#     )
#
# state = trivia_qa.run(question="What is the boiling point of water at sea level?")
# print(f"Answer: {state['answer']}")
# print(f"Confidence: {state['confidence']}")
#
# Expected output (example):
# Answer: The boiling point of water at sea level is 100°C (212°F).
# Confidence: 98
#
# Why this works:
#   The regex parameter constrains the model's output to 1–3 digits,
#   ensuring the confidence is numeric. Each sgl.gen() stores its result
#   under the given name in the state dictionary.[reference:8][reference:9]
#
# </details>

# -----------------------------------------------------------------------------
# EXERCISE 2 (MEDIUM) — Multi-Turn Math Tutoring with Follow-Up
# -----------------------------------------------------------------------------
# Problem statement:
#   Build a two-turn math tutoring program. The first turn asks the model
#   to explain a concept; the second turn asks a follow-up question.
#   Acceptance criteria:
#     - Two separate generations stored as "explanation" and "followup_answer".
#     - The second turn must reference the first turn's context.
#
# Starter code:
#
# import sglang as sgl
#
# @sgl.function
# def math_tutor(s, concept, followup):
#     s += sgl.system("You are a patient math tutor.")
#     # TODO: first turn — user asks about the concept, assistant explains
#     # TODO: second turn — user asks follow-up, assistant answers
#     pass
#
# state = math_tutor.run(
#     concept="the Pythagorean theorem",
#     followup="Can you give me a real-world example?",
# )
# print(state["explanation"])
# print(state["followup_answer"])
#
# Hints:
# <details><summary>Hint 1</summary>
# Use sgl.user() and sgl.assistant() for each turn.
# </details>
# <details><summary>Hint 2</summary>
# The second sgl.user() should contain the follow-up question; the
# assistant turn generates the answer.
# </details>
#
# Solution:
# <details><summary>Show solution</summary>
#
# import sglang as sgl
#
# @sgl.function
# def math_tutor(s, concept, followup):
#     s += sgl.system("You are a patient math tutor.")
#     # Turn 1
#     s += sgl.user(f"Explain {concept} in simple terms.")
#     s += sgl.assistant(sgl.gen("explanation", max_tokens=120))
#     # Turn 2 — the follow-up sees the previous turn in the state
#     s += sgl.user(followup)
#     s += sgl.assistant(sgl.gen("followup_answer", max_tokens=100))
#
# state = math_tutor.run(
#     concept="the Pythagorean theorem",
#     followup="Can you give me a real-world example?",
# )
# print("EXPLANATION:", state["explanation"])
# print("FOLLOW-UP:", state["followup_answer"])
#
# Expected output (example):
# EXPLANATION: The Pythagorean theorem states that in a right triangle,
#   the square of the hypotenuse equals the sum of the squares of the
#   other two sides: a² + b² = c².
# FOLLOW-UP: Sure! If a ladder is 5 meters long and leans against a wall
#   with its base 3 meters from the wall, the height it reaches is
#   √(5² - 3²) = 4 meters.
#
# Why this works:
#   SGLang’s state object accumulates the entire conversation history.
#   The second user turn is appended after the first assistant turn,
#   so the model sees the full context when generating the follow-up
#   answer.[reference:10][reference:11]
#
# </details>

# -----------------------------------------------------------------------------
# EXERCISE 3 (CHALLENGING) — Structured Product Review with Error Handling
# -----------------------------------------------------------------------------
# Problem statement:
#   Write an SGLang program that extracts structured fields from a product
#   review: rating (1–5), pros (list), and cons (list). The program must
#   handle malformed input gracefully.
#   Acceptance criteria:
#     - Use sgl.gen() with choices for the rating.
#     - If the input review is shorter than 10 characters, return a
#       fallback dictionary with "error" key instead of calling the model.
#     - The state must contain "rating", "pros", and "cons" for valid input.
#
# Starter code:
#
# import sglang as sgl
#
# @sgl.function
# def review_extractor(s, review_text):
#     s += sgl.system(
#         "Extract: rating (1-5), pros (comma-separated), cons (comma-separated)."
#     )
#     s += sgl.user(review_text)
#     # TODO: generate rating with choices=["1","2","3","4","5"]
#     # TODO: generate pros and cons
#     pass
#
# def safe_extract(review_text):
#     """Wrapper that validates input before running the SGLang program."""
#     # TODO: if len(review_text.strip()) < 10, return {"error": "too short"}
#     # TODO: otherwise run review_extractor and return the state as a dict
#     pass
#
# print(safe_extract("Great battery life, but the screen is dim."))
# print(safe_extract("Bad."))  # should return error without model call
#
# Hints:
# <details><summary>Hint 1</summary>
# Use choices=["1", "2", "3", "4", "5"] in sgl.gen() for the rating.
# </details>
# <details><summary>Hint 2</summary>
# In safe_extract, check the length before calling .run().
# </details>
# <details><summary>Hint 3</summary>
# Use stop="\n" for pros and cons to keep them on one line.
# </details>
#
# Solution:
# <details><summary>Show solution</summary>
#
# import sglang as sgl
#
# @sgl.function
# def review_extractor(s, review_text):
#     s += sgl.system(
#         "Extract: rating (1-5), pros (comma-separated), cons (comma-separated)."
#     )
#     s += sgl.user(review_text)
#     s += "Rating: " + sgl.gen("rating", choices=["1", "2", "3", "4", "5"])
#     s += "\nPros: " + sgl.gen("pros", max_tokens=40, stop="\n")
#     s += "\nCons: " + sgl.gen("cons", max_tokens=40, stop="\n")
#
# def safe_extract(review_text):
#     # Input validation: reject very short reviews
#     if len(review_text.strip()) < 10:
#         return {"error": "Review is too short for meaningful extraction."}
#     # Run the SGLang program
#     state = review_extractor.run(review_text=review_text)
#     # Return a plain dictionary with the extracted fields
#     return {
#         "rating": state["rating"],
#         "pros": state["pros"].strip(),
#         "cons": state["cons"].strip(),
#     }
#
# # Valid review
# print(safe_extract("Great battery life, but the screen is dim."))
# # Invalid review (too short) — no model call
# print(safe_extract("Bad."))
#
# Expected output (example):
# {'rating': '4', 'pros': 'great battery life', 'cons': 'dim screen'}
# {'error': 'Review is too short for meaningful extraction.'}
#
# Why this works:
#   The safe_extract wrapper performs a cheap pre-check before spending
#   tokens on a model call. The choices parameter in sgl.gen() constrains
#   the rating to valid values, and stop sequences keep pros/cons concise.
#   This combines SGLang’s structured generation with defensive Python
#   programming.[reference:12][reference:13]
#
# </details>


# =============================================================================
# SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
# =============================================================================

# Pitfall 1: Forgetting to call .run() after defining the function.
# Symptom: The function appears to do nothing; no output is printed.
# Cause: The decorated function is a blueprint, not an executor.
# Fix:
#   # Wrong: chat(question="...")
#   # Right:
#   state = chat.run(question="...")
#   print(state["answer"])

# Pitfall 2: Using the same name for multiple sgl.gen() calls.
# Symptom: Only the last generation is accessible in the state.
# Cause: Generations overwrite previous values with the same key.
# Fix:
#   s += sgl.gen("answer_1", max_tokens=50)
#   s += sgl.gen("answer_2", max_tokens=50)  # use distinct names

# Pitfall 3: Forgetting the `s` parameter in the decorated function.
# Symptom: TypeError about missing positional argument or unexpected
#   behavior during tracing.
# Cause: The first parameter must be the state object `s`.[reference:14]
# Fix:
#   @sgl.function
#   def my_program(s, question):  # `s` is required
#       s += sgl.user(question)
#       s += sgl.assistant(sgl.gen("answer"))

# Pitfall 4: Mixing plain strings with role markers without separators.
# Symptom: The model receives a malformed prompt and produces poor output.
# Cause: Role markers format the conversation, but raw strings appended
#   without newlines can merge turns.
# Fix:
#   s += sgl.user(question)
#   s += sgl.assistant("\n" + sgl.gen("answer", max_tokens=100))
#   # Add "\n" before the generation to separate turns cleanly.

# Pitfall 5: Assuming the default backend is configured automatically.
# Symptom: RuntimeError about no backend or connection refused.
# Cause: SGLang needs a running backend (local runtime or server endpoint).
# Fix:
#   import sglang as sgl
#   sgl.set_default_backend(sgl.RuntimeEndpoint("http://localhost:30000"))

# Pitfall 6: Using `max_new_tokens` instead of `max_tokens` in sgl.gen().
# Symptom: TypeError or unexpected keyword argument.
# Cause: SGLang’s gen() uses `max_tokens`, not the OpenAI-style name.
# Fix:
#   s += sgl.gen("answer", max_tokens=100)  # correct parameter name

# ---- Debugging Checklist (5 items) ----
# 1. Is the backend running and set as default?
#    Check: sgl.get_server_info() or verify the RuntimeEndpoint URL.
# 2. Does the decorated function have `s` as its first parameter?
#    Check: inspect the function signature.
# 3. Are all sgl.gen() names unique?
#    Check: list all generation names in the function.
# 4. Did you call .run() or .run_batch() to execute the program?
#    Check: the function alone does not execute.
# 5. Are stop sequences or max_tokens preventing infinite generation?
#    Check: always set max_tokens for unconstrained generations.


# =============================================================================
# SECTION 8 — CHEAT SHEET
# =============================================================================

# ┌──────────────────────────────────────────────────────────────────────────┐
# │ SGLang Frontend Cheat Sheet                                             │
# ├──────────────────────────────────────────────────────────────────────────┤
# │ Import                          │ import sglang as sgl                 │
# │ Decorator                       │ @sgl.function                        │
# │ Required first parameter        │ s (the ProgramState object)          │
# │ Append text                     │ s += "literal text"                  │
# │ System prompt                   │ s += sgl.system("...")               │
# │ User turn                       │ s += sgl.user("...")                 │
# │ Assistant turn (generation)     │ s += sgl.assistant(sgl.gen("name"))  │
# │ Generate text                   │ sgl.gen("name", max_tokens=100)      │
# │ Constrain to choices            │ sgl.gen("name", choices=["A","B"])   │
# │ Constrain with regex            │ sgl.gen("name", regex=r"[0-9]+")     │
# │ Set stop sequences              │ sgl.gen("name", stop="\n")           │
# │ Run single execution            │ state = fn.run(arg=val)              │
# │ Run batch execution             │ states = fn.run_batch([{...}, ...])  │
# │ Access generated output         │ state["generation_name"]             │
# │ Set default backend             │ sgl.set_default_backend(backend)     │
# │ Connect to server               │ sgl.RuntimeEndpoint("http://host:port")│
# └──────────────────────────────────────────────────────────────────────────┘


# =============================================================================
# SECTION 9 — WHAT TO LEARN NEXT
# =============================================================================

# 1. sgl.fork() and parallel branching.
#    Learn to fork the state into parallel generation paths and join
#    results. This unlocks parallel hypothesis generation and map-reduce
#    patterns over LLM calls.[reference:15]

# 2. Constrained decoding with JSON schemas and regex.
#    SGLang’s sgl.gen() supports json_schema and regex parameters for
#    reliable structured output. This is essential for production
#    pipelines that feed model outputs into downstream systems.[reference:16]

# 3. Streaming execution with .run(stream=True) and text_iter().
#    Streaming is critical for user-facing applications where latency
#    matters. SGLang supports token-by-token streaming out of the box.[reference:17]

# 4. Backend abstraction: OpenAI, Anthropic, LiteLLM, and RuntimeEndpoint.
#    SGLang programs are backend-agnostic. Learning to switch backends
#    lets you prototype locally and deploy to any provider without
#    changing the program code.[reference:18]

# 5. Comparison with LangChain and DSPy.
#    SGLang’s DSL is lower-level and more performance-oriented than
#    LangChain, and more structured than raw API calls. DSPy focuses on
#    automatic prompt optimization; SGLang focuses on execution efficiency
#    and composable primitives. Understanding the trade-offs helps you
#    choose the right tool for each project.[reference:19][reference:20]
