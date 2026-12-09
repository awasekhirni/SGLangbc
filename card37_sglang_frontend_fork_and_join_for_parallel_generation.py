# =============================================================================
# CARD 37 — SGLang Frontend: Fork and Join for Parallel Generation
# Category:    Frontend - Parallel Generation
# Skill Level: Intermediate
# =============================================================================
#
# ELI5: You can ask the model to try several different answers at once by
# creating parallel branches, then combine the results.
#
# References:
#   https://docs.sglang.io/references/frontend/frontend_tutorial.html
# =============================================================================
#
# Documentation is comments; code blocks are runnable SGLang frontend code.
# Requires an SGLang server (python -m sglang.launch_server --model-path
# Qwen/Qwen2.5-7B-Instruct --port 30000) and `pip install sglang`.


# =============================================================================
# SECTION 1 — WHAT IS FORK/JOIN? (ELI5)
# =============================================================================
#
# Imagine you ask five friends the same arithmetic problem; each works it out
# alone on their own scratchpad, then you collect all five answers and pick the
# one most of them agree on. Doing it five times in a row is slow; asking all
# five at once and gathering their papers when they finish is faster and more
# reliable.
#
# SGLang's fork/join does exactly that for a language model. `s.fork(n)` creates
# n parallel branches of the conversation so far. Each branch generates
# independently. `forks.join()` waits for all branches to finish and merges
# them back into a list you can read. Because all branches share the same
# prompt prefix, RadixAttention caches that prefix once and reuses it across
# every branch, so the cost grows with the new tokens, not the whole prompt.
#
# So in code, that means: one @sgl.function, one shared prefix, n independent
# continuations gathered with .join() — well-suited for self-consistency,
# best-of-N, and tree-of-thought.


# =============================================================================
# SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
# =============================================================================
#
# Pain point: you want self-consistency (sample n answers, majority vote) but
# the only obvious way is a Python for-loop that sends n independent requests,
# each re-tokenizing and re-processing the full prompt. That is n times the
# latency and n times the prefix compute.
#
# --- BEFORE: serial loop, no prefix reuse --------------------------------
#
# answers = []
# for _ in range(5):
#     s = tokenizer + model + full_prompt   # reprocessed every time
#     answers.append(model.generate(s, temperature=0.7, max_tokens=64))
# # 5x latency; 5x prefix compute; no shared cache
#
# --- AFTER: fork/join with shared prefix ---------------------------------

import sglang as sgl
from collections import Counter

@sgl.function
def self_consistency_demo(s, question, n=5):
    s += sgl.user(question)
    forks = s.fork(n)
    forks += sgl.assistant(sgl.gen("answer", temperature=0.7, max_tokens=64))
    forks.join()
    return [f["answer"] for f in forks]
#
# What improved: the prefix is processed once and cached via RadixAttention;
# the n branches diverge only at the generation step, so total latency is close
# to a single long generation, not n separate ones. Branches run concurrently
# inside the engine, and join() gives you a clean list to reduce (vote, pick
# best, etc.).


# =============================================================================
# SECTION 3 — CORE MENTAL MODEL
# =============================================================================
#
# - `s.fork(n)` splits the current state into n identical copies; each is an
#   independent branch that can be extended with `+=`.
# - The branches share the prefix up to the fork point; RadixAttention caches
#   it once, so adding branches is cheaper than adding full requests.
# - `forks += sgl.assistant(sgl.gen(...))` schedules generation on every branch.
# - `forks.join()` blocks until all branches finish and returns a list of states.
# - Each branch's named variables (e.g., "answer") are read via `fork["answer"]`.
#
#                s += sgl.user(question)
#                          |
#                    s.fork(n=3)
#                    /     |     \
#               branch0  branch1  branch2
#               gen()    gen()    gen()
#                    \     |     /
#                    forks.join()  ->  [b0, b1, b2]
#
# Misconceptions corrected:
# 1. "fork(n) sends n requests." No — it schedules n branches inside one engine
#    call; the runtime batches them and shares the prefix cache.
# 2. "Branches can see each other's outputs." No — branches are isolated until
#    join(); the model in branch1 does not see branch0's tokens.
# 3. "join() returns the merged text." No — it returns a list of state objects;
#    you reduce them yourself (vote, max, filter).


# =============================================================================
# SECTION 4 — APPLICATION SCENARIOS (AT LEAST 3)
# =============================================================================

# -----------------------------------------------------------------------------
# Scenario 4.1 — Self-consistency for arithmetic (Acme finance)
# Problem: Acme Corp's finance assistant must compute 17 * 23 reliably. A
# single greedy pass often mis-carries; sampling once is noisy.
# Why it fits: fork n branches at temperature>0, take the majority answer.
# -----------------------------------------------------------------------------
@sgl.function
def self_consistency(s, question, n=5):
    s += sgl.user(question)
    forks = s.fork(n)
    forks += sgl.assistant(sgl.gen("answer", temperature=0.7, max_tokens=64))
    forks.join()
    return [f["answer"] for f in forks]

def majority_vote(answers):
    # Strip stray whitespace, then count the most common exact answer.
    cleaned = [a.strip() for a in answers]
    return Counter(cleaned).most_common(1)[0]

answers = self_consistency.run(question="What is 17 * 23? Give just the number.", n=5)
print(answers)
# Expected output (illustrative): ['391', '391', '391', '389', '391']
winner, votes = majority_vote(answers)
print(f"majority answer: {winner} ({votes}/{len(answers)} votes)")
# Expected output: majority answer: 391 (4/5 votes)

# -----------------------------------------------------------------------------
# Scenario 4.2 — Best-of-N selection (Riverside Clinic triage)
# Problem: A triage assistant drafts a patient summary; one draft may omit a
# symptom. Generate n drafts and keep the longest (most complete) one.
# Why it fits: fork n branches, score each in Python, pick the best.
# -----------------------------------------------------------------------------
@sgl.function
def best_of_n_summaries(s, intake_note, n=4):
    s += sgl.user(f"Summarize this intake note in one clinical sentence:\n{intake_note}")
    forks = s.fork(n)
    forks += sgl.assistant(sgl.gen("summary", temperature=0.8, max_tokens=80))
    forks.join()
    return [f["summary"] for f in forks]

intake = ("54yo patient, chest tightness 2h, radiates to left arm, "
          "diaphoretic, BP 150/95, HR 102, no prior cardiac history.")
drafts = best_of_n_summaries.run(intake_note=intake, n=4)
print(drafts)
# Expected output (illustrative): 4 one-sentence summaries of varying detail.
best = max(drafts, key=len)
print(f"chosen (longest) draft: {best}")
# Expected output: chosen (longest) draft: 54yo male with 2h exertional chest
# tightness radiating to the left arm, diaphoretic, hypertensive and tachycardic.

# -----------------------------------------------------------------------------
# Scenario 4.3 — Tree-of-thought branching (logistics routing)
# Problem: A dispatcher must choose a route for 12 parcels across 3 vans.
# Branching lets the model explore distinct strategies (fewest vans vs. shortest
# distance vs. balanced load), then you compare.
# Why it fits: fork n branches with different steering prompts appended after
# the fork, each producing one candidate plan.
# -----------------------------------------------------------------------------
@sgl.function
def route_brainstorm(s, manifest, strategies, max_tokens=120):
    s += sgl.user(f"Manifest: {manifest}\nPropose a routing plan.")
    forks = s.fork(len(strategies))
    # Each branch gets a distinct steering instruction appended in its user turn.
    for branch, strategy in zip(forks, strategies):
        branch += sgl.user(f"Optimize for: {strategy}.")
        branch += sgl.assistant(sgl.gen("plan", temperature=0.6, max_tokens=max_tokens))
    forks.join()
    return [(strat, f["plan"]) for strat, f in zip(strategies, forks)]

manifest = ("12 parcels, 3 vans (A-7, B-2, C-9), depot DC-East, "
            "destinations: 5x ZIP 30303, 4x ZIP 30305, 3x ZIP 30309.")
strategies = ["fewest vans used", "shortest total distance", "most balanced load"]
plans = route_brainstorm.run(manifest=manifest, strategies=strategies)
for strat, plan in plans:
    print(f"== {strat} ==\n{plan}\n")
# Expected output: three distinct routing plans, each biased toward its strategy.
# e.g. fewest vans -> pack 12 into 2 vans; shortest distance -> 3 vans, tight
# clusters; balanced load -> 4 parcels per van.


# =============================================================================
# SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
# =============================================================================

# Step 1 — Minimal: a single fork, no reduction.
@sgl.function
def step1_minimal(s, question):
    s += sgl.user(question)
    forks = s.fork(2)                                   # two identical branches
    forks += sgl.assistant(sgl.gen("answer", temperature=0.7, max_tokens=16))
    forks.join()                                        # wait for both
    return [f["answer"] for f in forks]
# What changed: the smallest fork/join — fork(2), one gen per branch, join.
# Why: confirms the mechanics before adding reduction logic.
# Run: print(step1_minimal.run(question="Capital of France?"))
# Expected output: ['Paris', 'Paris']
# Predict before you run: with temperature 0.7 and a factual question, will the
# two branches agree? (Usually yes for high-confidence facts; fork adds variety
# mainly on harder or open-ended prompts.)

# Step 2 — Edge A: vary temperature per branch.
@sgl.function
def step2_per_branch_temp(s, question):
    s += sgl.user(question)
    forks = s.fork(3)
    temps = [0.2, 0.7, 1.0]
    for branch, t in zip(forks, temps):
        branch += sgl.assistant(sgl.gen("answer", temperature=t, max_tokens=16))
    forks.join()
    return list(zip(temps, [f["answer"] for f in forks]))
# What changed: instead of one shared gen call, a loop assigns a different
# temperature to each branch.
# Why: low temp = safe/conservative, high temp = creative; you can compare in
# one call.
# Run: print(step2_per_branch_temp.run(question="A one-word metaphor for fog."))
# Expected output: [(0.2, 'blanket'), (0.7, 'veil'), (1.0, 'ghost')]
# Predict before you run: which temperature is most likely to repeat the same
# word across branches? (0.2 — low temperature sharpens the distribution.)

# Step 3 — Edge B: branch count from a runtime argument.
@sgl.function
def step3_dynamic_n(s, question, n):
    s += sgl.user(question)
    forks = s.fork(n)                                   # n is a runtime arg
    forks += sgl.assistant(sgl.gen("answer", temperature=0.7, max_tokens=16))
    forks.join()
    return [f["answer"] for f in forks]
# What changed: the fork count is no longer hardcoded; it flows from run(...).
# Why: callers tune breadth vs. cost per query.
# Run: print(step3_dynamic_n.run(question="Name a primary color.", n=4))
# Expected output: ['red', 'blue', 'red', 'yellow']
# Predict before you run: does a larger n always improve majority-vote accuracy?
# (Up to a point; diminishing returns and rising cost. n=5-10 is a common sweet spot.)

# Step 4 — Harden: guard empty results and cap n to avoid runaway cost.
@sgl.function
def step4_harden(s, question, n):
    n = max(1, min(int(n), 16))                         # clamp 1..16
    s += sgl.user(question)
    forks = s.fork(n)
    forks += sgl.assistant(sgl.gen("answer", temperature=0.7, max_tokens=32))
    forks.join()
    answers = [f["answer"].strip() for f in forks if f.get("answer")]
    if not answers:
        raise ValueError("no branch produced an answer")
    return answers
# What changed: clamped n, filtered empty answers, raised on total failure.
# Why: production callers should never pass n=0 or n=10000, and should know
# when every branch failed.
# Run: print(step4_harden.run(question="17 * 23?", n=8))
# Expected output: ['391', '391', '391', '391', '391', '389', '391', '391']
# Predict before you run: with n clamped to 16, what happens if you pass n=100?
# (It runs with n=16 — the clamp prevents a runaway cost spike.)


# =============================================================================
# SECTION 6 — EXERCISES (EXACTLY 3) + SOLUTIONS
# =============================================================================

# ---- Exercise 1 (Easy) ----
# Title: Fork and print raw branches
# Acceptance criteria: write `fork_and_print(question, n)` that forks n branches
# at temperature 0.5 and prints each branch's "answer" with its index.
# Starter code:
# @sgl.function
# def fork_and_print(s, question, n):
#     # TODO: fork n, gen "answer", join, print index + answer
#     pass
#
# # <details><summary>Hint</summary>
# # Use enumerate(forks) after join(): for i, f in enumerate(forks): print(i, f["answer"])
# # </details>
#
# # <details><summary>Hint</summary>
# # forks is iterable after join(); you do not need to materialize a list first.
# # </details>
#
# # <details><summary>Show solution</summary>
# @sgl.function
# def fork_and_print(s, question, n):
#     s += sgl.user(question)
#     forks = s.fork(n)
#     forks += sgl.assistant(sgl.gen("answer", temperature=0.5, max_tokens=16))
#     forks.join()
#     for i, f in enumerate(forks):
#         print(i, f["answer"])
#
# fork_and_print.run(question="A one-word synonym for 'happy'.", n=3)
# # Expected output:
# # 0 joyful
# # 1 glad
# # 2 happy
# # Why this works: fork(3) creates three branches off the shared user prefix;
# # gen runs on each; join() makes them readable; enumerate gives stable indices.
# # </details>

# ---- Exercise 2 (Medium) ----
# Title: Weighted best-of-N by length and keyword
# Acceptance criteria: write `best_summary(note, n)` that forks n branches, then
# picks the answer that both (a) is longest and (b) contains the keyword
# "patient". If none contain "patient", fall back to the longest.
# Starter code:
# @sgl.function
# def best_summary(s, note, n):
#     # TODO: fork n, gen "summary", join, apply the scoring rule above.
#     pass
#
# def select(drafts):
#     # TODO: implement the keyword + length rule.
#     pass
#
# # <details><summary>Hint</summary>
# # Filter drafts with "patient" in them; if that list is non-empty, take max by
# # len; otherwise take max by len over all drafts.
# # </details>
#
# # <details><summary>Hint</summary>
# # max(iterable, key=len) returns the longest string; guard the empty case.
# # </details>
#
# # <details><summary>Show solution</summary>
# @sgl.function
# def best_summary(s, note, n):
#     s += sgl.user(f"Summarize in one sentence:\n{note}")
#     forks = s.fork(n)
#     forks += sgl.assistant(sgl.gen("summary", temperature=0.8, max_tokens=80))
#     forks.join()
#     return [f["summary"] for f in forks]
#
# def select(drafts):
#     with_kw = [d for d in drafts if "patient" in d.lower()]
#     pool = with_kw if with_kw else drafts
#     if not pool:
#         raise ValueError("no drafts produced")
#     return max(pool, key=len)
#
# drafts = best_summary.run(
#     note="Patient: 54yo, chest tightness 2h, radiates to left arm.", n=4)
# print(select(drafts))
# # Expected output: the longest draft that mentions the patient, e.g.
# # "The patient is a 54-year-old with 2 hours of chest tightness radiating to
# # the left arm, suggestive of possible cardiac origin."
# # Why this works: the keyword filter enforces clinical relevance, and length
# # is a cheap proxy for completeness; the fallback keeps the function robust
# # when no draft happens to use the word "patient".
# # </details>

# ---- Exercise 3 (Challenging) ----
# Title: Self-consistency with answer normalization and tie-breaking
# Acceptance criteria: write `robust_self_consistency(question, n)` that forks n
# branches, normalizes each answer (strip, lowercase, strip trailing period),
# counts votes, and on a tie re-runs a single greedy (temperature=0) branch to
# decide. Returns the winning answer and the vote tally.
# Starter code:
# @sgl.function
# def robust_self_consistency(s, question, n):
#     # TODO: fork n, gen, join, normalize, vote, tie-break with a greedy gen.
#     pass
#
# # <details><summary>Hint</summary>
# # Normalize in Python: a.strip().lower().rstrip("."). Counter(...).most_common()
# # returns [(answer, count), ...]; a tie is when the top two counts are equal.
# # </details>
#
# # <details><summary>Hint</summary>
# # For the tie-break, you cannot reuse `s` after join() cleanly; define a second
# # @sgl.function that does a single greedy generation and call it.
# # </details>
#
# # <details><summary>Show solution</summary>
# @sgl.function
# def sample_branches(s, question, n):
#     s += sgl.user(question)
#     forks = s.fork(n)
#     forks += sgl.assistant(sgl.gen("answer", temperature=0.7, max_tokens=16))
#     forks.join()
#     return [f["answer"] for f in forks]
#
# @sgl.function
# def greedy_answer(s, question):
#     s += sgl.user(question)
#     s += sgl.assistant(sgl.gen("answer", temperature=0.0, max_tokens=16))
#
# def normalize(a):
#     return a.strip().lower().rstrip(".")
#
# def robust_self_consistency(question, n=5):
#     raw = sample_branches.run(question=question, n=n)
#     norm = [normalize(a) for a in raw]
#     counts = Counter(norm).most_common()
#     top_answer, top_count = counts[0]
#     if len(counts) > 1 and counts[1][1] == top_count:
#         # Tie: ask the model once, greedily, and use its normalized answer.
#         state = greedy_answer.run(question=question)
#         return normalize(state["answer"]), dict(counts)
#     return top_answer, dict(counts)
#
# winner, tally = robust_self_consistency("What is 17 * 23? Just the number.", n=5)
# print(winner, tally)
# # Expected output: 391 {'391': 4, '389': 1}
# # Why this works: normalization collapses surface differences ("391.", " 391",
# # "391") into one bucket so votes aggregate correctly. The tie-break handles the
# # rare case where two distinct answers each get half the votes by falling back
# # to a deterministic greedy pass — a common pattern in production self-
# # consistency pipelines.
# # </details>


# =============================================================================
# SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
# =============================================================================
#
# Pitfall 1 — Symptom: only one answer appears despite fork(n=5).
#            Cause: you forgot forks.join() before reading.
#            Fix: always call join() before accessing fork outputs.
#   forks = s.fork(5); forks += sgl.assistant(sgl.gen("answer")); forks.join()
#
# Pitfall 2 — Symptom: all branches return identical text even at temperature 1.
#            Cause: temperature set on the wrong layer (e.g. server default 0).
#            Fix: pass temperature= inside sgl.gen(), not as a server flag.
#
# Pitfall 3 — Symptom: TypeError 'Forks' object is not subscriptable.
#            Cause: indexing forks before join(), or indexing instead of iterating.
#            Fix: call join() first, then `for f in forks` or `forks[i]`.
#
# Pitfall 4 — Symptom: high latency despite fork (n branches).
#            Cause: max_tokens per branch is large; total tokens = n * max_tokens.
#            Fix: cap max_tokens; reduce n; branches still share the prefix.
#
# Pitfall 5 — Symptom: memory pressure / OOM with large n.
#            Cause: n too high for the engine's batch budget.
#            Fix: clamp n (e.g. 1..16) and scale out across DP workers.
#
# Pitfall 6 — Symptom: branches seem to share state (branch1 sees branch0).
#            Cause: misunderstanding — branches share only the prefix up to the
#                   fork; after fork they are independent.
#            Fix: nothing to fix; verify with distinct per-branch prompts.
#
# Debugging checklist:
# 1. forks.join() is called before any fork["answer"] read?
# 2. temperature is set inside sgl.gen() (not the server)?
# 3. n is clamped to a sane range (1..16)?
# 4. max_tokens per branch is bounded so n * max_tokens is affordable?
# 5. reduction logic (vote / max) handles the all-empty case?


# =============================================================================
# SECTION 8 — CHEAT SHEET
# =============================================================================
#
# forks = s.fork(n)                              # split state into n branches
# forks += sgl.assistant(sgl.gen("name", ...))  # gen on every branch
# for branch, x in zip(forks, items): branch += ...  # per-branch steering
# forks.join()                                   # wait, then read
# answers = [f["name"] for f in forks]           # collect outputs
# Prefix is cached once via RadixAttention; cost ~ n * new_tokens, not n * prompt.
# Common reductions: Counter(...).most_common(1), max(drafts, key=...),
#                    filter + rank. Clamp n; cap max_tokens; handle empty.


# =============================================================================
# SECTION 9 — WHAT TO LEARN NEXT
# =============================================================================
#
# - sgl.select(): constrain each branch to a fixed choice set for classification.
# - Speculative decoding: a draft model proposes tokens the main model verifies,
#   complementary to fork for latency on long generations.
# - RadixAttention internals: how prefix sharing is detected and cached across
#   forks and across separate requests.
# - Tree-of-thought with pruning: fork, score, keep top-k, fork again — multi-
#   level search instead of one-shot best-of-N.
# - Constrained decoding (regex/JSON): combine fork with regex-constrained gen
#   so every branch emits a parseable structured answer for safe voting.
