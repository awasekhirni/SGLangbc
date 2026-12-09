# =============================================================================
# CARD 24 — SGLang Structured Outputs: Single Constraint Parameter Rule
# Category: Structured Outputs - Configuration
# Skill Level: Beginner
# Reference: https://docs.sglang.io/docs/advanced_features/structured_outputs
# =============================================================================

# =============================================================================
# SECTION 1 — WHAT IS THE SINGLE CONSTRAINT PARAMETER RULE? (ELI5)
# =============================================================================
#
# Imagine you are filling out a form at the post office, and the clerk says
# you may pick ONE stencil to guide your pen: the rectangle stencil, the
# circle stencil, OR the triangle stencil. You cannot overlay two stencils at
# once — your pen would jam between them and the line would not know which
# shape to follow.
#
# SGLang's structured-output constraints work the same way. Each request can
# use exactly ONE grammar stencil: json_schema (rectangle), regex (circle),
# or ebnf (triangle). If you pass two, the decoding mask gets conflicting
# instructions and the server rejects the request.
#
# So in code, that means each chat/completions call sets exactly one of
# json_schema, regex, or ebnf inside extra_body — never more than one.

# =============================================================================
# SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
# =============================================================================
#
# Without this rule, a developer who wants "JSON that also matches a phone
# pattern" might pass both json_schema and regex. The two grammars disagree
# on which tokens are allowed next, so decoding either crashes, hangs, or
# silently returns an empty completion.
#
# BEFORE — two constraints, request fails or returns garbage:

# from openai import OpenAI
# client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="x")
# schema = {"type": "object", "properties": {"phone": {"type": "string"}}, "required": ["phone"]}
# resp = client.chat.completions.create(
#     model="model",
#     messages=[{"role": "user", "content": "Acme support phone:"}],
#     extra_body={"json_schema": schema, "regex": r"\d{3}-\d{3}-\d{4}"})
# # Result: error / empty completion — two grammars conflict on the mask.

# AFTER — one constraint (here json_schema, with the pattern baked into the
# field description) plus a clear prompt:

# schema = {"type": "object", "properties": {
#     "phone": {"type": "string", "pattern": r"^\d{3}-\d{3}-\d{4}$"}},
#     "required": ["phone"]}
# resp = client.chat.completions.create(
#     model="model",
#     messages=[{"role": "user", "content":
#         'Return JSON {"phone": "NNN-NNN-NNNN"}.\nAcme support phone:'}],
#     extra_body={"json_schema": schema})
# # Result: {"phone": "555-123-4567"} — one constraint, valid and meaningful.

# What improved: a single grammar keeps the decoding mask consistent, so the
# request succeeds and the output respects both shape and pattern.

# =============================================================================
# SECTION 3 — CORE MENTAL MODEL
# =============================================================================
#
# - A grammar is a function that, given the text so far, returns the set of
#   allowed next tokens. SGLang intersects that set with the model's logits.
# - Two grammars would need to AGREE on every next token; in practice they
#   rarely do, so SGLang forbids passing more than one.
# - json_schema, regex, and ebnf are three DSLs for the SAME masking engine;
#   pick the most expressive one that fits your need.
# - Need two constraints at once? Encode them in ONE grammar (e.g., a JSON
#   schema whose string field carries a "pattern", or an EBNF that includes
#   the regex as a production).
#
# Internal flow:
#
#   choose ONE of: json_schema | regex | ebnf
#               |
#               v
#        [build grammar mask]
#               |
#   each step:  allowed_tokens = grammar.prefix_allowed(text_so_far)
#               logits = mask(logits, allowed_tokens)
#               next_token = sample(logits)
#
# Common misconceptions:
# - "json_schema + regex just ANDs them." No. SGLang does not merge grammars;
#   it rejects requests that pass more than one.
# - "EBNF is only for experts; always use JSON." No. EBNF is the right tool
#   when JSON cannot express your format (e.g., a custom DSL or code).
# - "Passing none means unconstrained output." Yes — that is valid and
#   common; just do not pass two at the same time.

# =============================================================================
# SECTION 4 — APPLICATION SCENARIOS
# =============================================================================

# ---------------------------------------------------------------------------
# Scenario 4A — Patient record export (data-processing pipeline)
# Problem: A clinic exports patient summaries as JSON rows for a data lake,
# and each row's "phone" must match a strict US pattern.
# Why this fits: ONE json_schema with a per-field "pattern" expresses both
# the row shape AND the phone format — no second constraint needed.
# ---------------------------------------------------------------------------

from openai import OpenAI
import json

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="x")

PATIENT_SCHEMA = {
    "type": "object",
    "properties": {
        "patient_id": {"type": "string", "pattern": r"^P-\d{6}$"},
        "phone": {"type": "string", "pattern": r"^\d{3}-\d{3}-\d{4}$"},
        "intake_date": {"type": "string", "pattern": r"^\d{4}-\d{2}-\d{2}$"},
    },
    "required": ["patient_id", "phone", "intake_date"],
}


def export_patient_row(blob: str) -> dict:
    # ONE constraint: json_schema. Patterns live inside the schema.
    prompt = (
        'Return JSON {"patient_id": "P-NNNNNN", "phone": "NNN-NNN-NNNN", '
        '"intake_date": "YYYY-MM-DD"}.\n' + blob.strip()
    )
    resp = client.chat.completions.create(
        model="model",
        messages=[{"role": "user", "content": prompt}],
        extra_body={"json_schema": PATIENT_SCHEMA},  # single constraint
    )
    return json.loads(resp.choices[0].message.content)


if __name__ == "__main__":
    blob = "Maria Lopez, id P-042017, phone 555-123-4567, seen 2026-12-08."
    print(export_patient_row(blob))

# Expected output:
# {"patient_id": "P-042017", "phone": "555-123-4567", "intake_date": "2026-12-08"}

# ---------------------------------------------------------------------------
# Scenario 4B — SKU code normalizer (web/API service)
# Problem: Acme's product API must return a normalized SKU like
# "ACME-XXXX-99" from free-text product titles; JSON is overkill, a regex is
# the right single constraint.
# Why this fits: a single regex grammar forces the exact SKU format with no
# conflicting second constraint.
# ---------------------------------------------------------------------------

SKU_REGEX = r"ACME-[A-Z]{4}-\d{2}"


def normalize_sku(title: str) -> str:
    # ONE constraint: regex. No json_schema here.
    prompt = f"Return the normalized SKU only, format ACME-XXXX-99.\n{title.strip()}"
    resp = client.chat.completions.create(
        model="model",
        messages=[{"role": "user", "content": prompt}],
        extra_body={"regex": SKU_REGEX},  # single constraint
    )
    return resp.choices[0].message.content


if __name__ == "__main__":
    print(normalize_sku("AcmePro blender, model BLND, rev 07"))

# Expected output:
# ACME-BLND-07

# ---------------------------------------------------------------------------
# Scenario 4C — Custom DSL response for a route planner (CLI automation)
# Problem: A logistics CLI needs the model to emit a custom mini-language
# "ROUTE <city> -> <city> VIA <hub>" that JSON and regex cannot express
# cleanly (variable number of hops). EBNF is the right single constraint.
# Why this fits: one EBNF grammar encodes the whole DSL, subsuming what
# would otherwise need regex + schema.
# ---------------------------------------------------------------------------

ROUTE_EBNF = r"""root ::= "ROUTE " city (" -> " city)+ " VIA " hub
city ::= [A-Z][a-z]+
hub ::= [A-Z][a-z]+"""


def plan_route(describe: str) -> str:
    # ONE constraint: ebnf. Subsumes both shape and token patterns.
    prompt = f"Plan a route using the DSL: ROUTE <city> -> <city> VIA <hub>.\n{describe.strip()}"
    resp = client.chat.completions.create(
        model="model",
        messages=[{"role": "user", "content": prompt}],
        extra_body={"ebnf": ROUTE_EBNF},  # single constraint
    )
    return resp.choices[0].message.content


if __name__ == "__main__":
    print(plan_route("Ship from Lyon to Bordeaux via the Paris hub."))

# Expected output:
# ROUTE Lyon -> Paris -> Bordeaux VIA Paris

# ---------------------------------------------------------------------------
# Scenario 4D — Testing/debugging: a guard that blocks double constraints
# Problem: QA wants to PREVENT developers from accidentally shipping code
# that passes two grammars, so they wrap the client with a validator.
# Why this fits: a small guard raises before the request ever leaves the
# process, turning a silent server error into a clear local error.
# ---------------------------------------------------------------------------

ALLOWED = {"json_schema", "regex", "ebnf"}


def safe_structured_create(client, model, messages, extra_body):
    # Enforce the single-constraint rule BEFORE calling the server.
    present = ALLOWED & set(extra_body or {})
    if len(present) > 1:
        raise ValueError(
            f"Pass exactly ONE of {sorted(ALLOWED)}; got {sorted(present)}")
    return client.chat.completions.create(
        model=model, messages=messages, extra_body=extra_body)


if __name__ == "__main__":
    # Good: one constraint.
    ok = safe_structured_create(
        client, "model",
        [{"role": "user", "content": "Acme phone:"}],
        {"json_schema": {"type": "object",
                         "properties": {"phone": {"type": "string"}},
                         "required": ["phone"]}})
    print("ok:", ok.choices[0].message.content)

    # Bad: two constraints -> caught locally, never hits the server.
    try:
        safe_structured_create(
            client, "model",
            [{"role": "user", "content": "Acme phone:"}],
            {"json_schema": {"type": "object"},
             "regex": r"\d{3}-\d{3}-\d{4}"})
    except ValueError as e:
        print("blocked:", e)

# Expected output:
# ok: {"phone": "555-123-4567"}
# blocked: Pass exactly ONE of ['ebnf', 'json_schema', 'regex']; got ['json_schema', 'regex']

# =============================================================================
# SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
# =============================================================================
#
# We build an "Acme contact card" extractor that must emit JSON with a
# phone field matching NNN-NNN-NNNN. We evolve from a broken two-constraint
# version toward a single-grammar version, then add a guard.
#
# STEP 1 — minimal (but wrong): two constraints
# ---------------------------------------------------------------------------

from openai import OpenAI
import json

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="x")

CONTACT_SCHEMA_BAD = {"type": "object", "properties": {"phone": {"type": "string"}}, "required": ["phone"]}


def contact_v1(blob: str) -> dict:
    # DON'T DO THIS: two constraints at once.
    resp = client.chat.completions.create(
        model="model",
        messages=[{"role": "user", "content": blob}],
        extra_body={"json_schema": CONTACT_SCHEMA_BAD, "regex": r"\d{3}-\d{3}-\d{4}"})
    return json.loads(resp.choices[0].message.content)
# What changed: a deliberately broken baseline with two grammars.
# Why: shows the failure mode the rule exists to prevent.
# Run: contact_v1("Acme support: 555-123-4567")
# Expected: server error or empty content — the two masks conflict.
# Predict: will this raise locally or remotely? Remotely — the request is
# sent before the conflict is detected.

# ---------------------------------------------------------------------------
# STEP 2 — fix: collapse to ONE json_schema with a pattern
# ---------------------------------------------------------------------------

CONTACT_SCHEMA = {
    "type": "object",
    "properties": {
        "phone": {"type": "string", "pattern": r"^\d{3}-\d{3}-\d{4}$"},
    },
    "required": ["phone"],
}


def contact_v2(blob: str) -> dict:
    prompt = f'Return JSON {{"phone": "NNN-NNN-NNNN"}}.\n{blob.strip()}'
    resp = client.chat.completions.create(
        model="model",
        messages=[{"role": "user", "content": prompt}],
        extra_body={"json_schema": CONTACT_SCHEMA})  # ONE constraint
    return json.loads(resp.choices[0].message.content)
# What changed: removed regex; folded the phone pattern into the schema.
# Why: one grammar, one consistent mask — the rule satisfied.
# Run: print(contact_v2("Acme support: 555-123-4567"))
# Expected: {"phone": "555-123-4567"}
# Predict: what happens if the source text has no phone? The pattern forces
# the model to still emit a valid NNN-NNN-NNNN (possibly fabricated) — verify!

# ---------------------------------------------------------------------------
# STEP 3 — add feature: a name field with its own pattern, still one schema
# ---------------------------------------------------------------------------

CONTACT_SCHEMA_V3 = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "pattern": r"^[A-Z][a-z]+(?:\s[A-Z][a-z]+)?$"},
        "phone": {"type": "string", "pattern": r"^\d{3}-\d{3}-\d{4}$"},
    },
    "required": ["name", "phone"],
}


def contact_v3(blob: str) -> dict:
    prompt = (f'Return JSON {{"name": "First Last", "phone": "NNN-NNN-NNNN"}}.\n'
              f'{blob.strip()}')
    resp = client.chat.completions.create(
        model="model",
        messages=[{"role": "user", "content": prompt}],
        extra_body={"json_schema": CONTACT_SCHEMA_V3})  # still ONE constraint
    return json.loads(resp.choices[0].message.content)
# What changed: added a second field with its own pattern — all inside one schema.
# Why: shows multiple field-level patterns are fine; only one GRAMMAR is allowed.
# Run: print(contact_v3("Maria Lopez, Acme support: 555-123-4567"))
# Expected: {"name": "Maria Lopez", "phone": "555-123-4567"}
# Predict: is "pattern" enforced by the model or the grammar? By the grammar
# mask — the model cannot emit a token that breaks the pattern.

# ---------------------------------------------------------------------------
# STEP 4 — harden: local guard + parse + retry
# ---------------------------------------------------------------------------

ALLOWED_GRAMMARS = {"json_schema", "regex", "ebnf"}


def guarded_create(extra_body):
    present = ALLOWED_GRAMMARS & set(extra_body or {})
    if len(present) > 1:
        raise ValueError(f"Use exactly ONE grammar; got {sorted(present)}")
    if len(present) == 0:
        raise ValueError(f"Pass one of {sorted(ALLOWED_GRAMMARS)}")


def contact_v4(blob: str, max_retries: int = 2) -> dict:
    if not blob or not blob.strip():
        raise ValueError("blob must be non-empty")
    extra_body = {"json_schema": CONTACT_SCHEMA_V3}  # single constraint
    guarded_create(extra_body)  # local rule check
    prompt = (f'Return JSON {{"name": "First Last", "phone": "NNN-NNN-NNNN"}}.\n'
              f'{blob.strip()}')
    last_err = None
    for _ in range(max_retries + 1):
        resp = client.chat.completions.create(
            model="model",
            messages=[{"role": "user", "content": prompt}],
            extra_body=extra_body)
        try:
            obj = json.loads(resp.choices[0].message.content)
        except json.JSONDecodeError as e:
            last_err = e
            continue
        # Semantic check the grammar does not enforce (non-empty values).
        if obj.get("name") and obj.get("phone"):
            return obj
        last_err = ValueError(f"bad content: {obj}")
    raise last_err
# What changed: a local guard that blocks double constraints before the call,
# input validation, and a parse+retry loop.
# Why: fail fast on the rule violation, and recover from rare bad parses.
# Run: print(contact_v4("Maria Lopez, Acme support: 555-123-4567"))
# Expected: {"name": "Maria Lopez", "phone": "555-123-4567"}
# Predict: what does contact_v4("") do? Raises ValueError before any call.

# =============================================================================
# SECTION 6 — EXERCISES (EXACTLY 3) + SOLUTIONS
# =============================================================================

# ---------------------------------------------------------------------------
# EXERCISE 1 (EASY) — Pick the right single constraint
# ---------------------------------------------------------------------------
# Title: Choose json_schema, regex, or ebnf for each task
# Problem: Three tasks need structured output. For each, choose the ONE
# correct constraint and write the extra_body. Tasks:
#   (a) Return {"city": "...", "pop": <int>} JSON.
#   (b) Return a date in YYYY-MM-DD only.
#   (c) Return "ORDER <id> THEN SHIP <city>" mini-language (id is digits).
# Acceptance criteria: each extra_body has exactly ONE key from
# {json_schema, regex, ebnf}.
#
# Starter code:

# extra_body_a = None  # TODO
# extra_body_b = None  # TODO
# extra_body_c = None  # TODO
#
# # <details><summary>Hint</summary>
# # JSON object -> json_schema. Fixed text format -> regex. Custom
# # multi-token language -> ebnf.
# # </details>
#
# # <details><summary>Show solution</summary>
# extra_body_a = {"json_schema": {
#     "type": "object",
#     "properties": {"city": {"type": "string"}, "pop": {"type": "integer"}},
#     "required": ["city", "pop"]}}
# extra_body_b = {"regex": r"\d{4}-\d{2}-\d{2}"}
# extra_body_c = {"ebnf": r'root ::= "ORDER " id " THEN SHIP " city\nid ::= \d+\ncity ::= [A-Z][a-z]+'}
# assert len({"json_schema","regex","ebnf"} & set(extra_body_a)) == 1
# assert len({"json_schema","regex","ebnf"} & set(extra_body_b)) == 1
# assert len({"json_schema","regex","ebnf"} & set(extra_body_c)) == 1
# # Why this works: each task maps to the single most expressive grammar for
# # its shape, and each extra_body has exactly one grammar key.
# # </details>

# ---------------------------------------------------------------------------
# EXERCISE 2 (MEDIUM) — Merge two constraints into one json_schema
# ---------------------------------------------------------------------------
# Title: Express JSON shape + phone pattern with ONE constraint
# Problem: A teammate wrote a call that passes BOTH json_schema and regex
# for a contact card. Refactor so it uses ONE json_schema whose "phone"
# field has a "pattern". Acceptance criteria: extra_body has exactly one
# grammar key, and the output phone matches NNN-NNN-NNNN.
#
# Starter code:

# from openai import OpenAI
# import json
# client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="x")
# def contact(blob):
#     # BAD: two constraints. Refactor to one.
#     resp = client.chat.completions.create(
#         model="model",
#         messages=[{"role":"user","content":blob}],
#         extra_body={"json_schema": {"type":"object","properties":{"phone":{"type":"string"}},"required":["phone"]},
#                     "regex": r"\d{3}-\d{3}-\d{4}"})
#     return json.loads(resp.choices[0].message.content)
#
# # <details><summary>Hint</summary>
# # Drop the regex key. Add "pattern": r"^\d{3}-\d{3}-\d{4}$" to the phone
# # property inside the json_schema.
# # </details>
#
# # <details><summary>Show solution</summary>
# from openai import OpenAI
# import json
# client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="x")
# SCHEMA = {"type":"object","properties":{
#     "phone":{"type":"string","pattern":r"^\d{3}-\d{3}-\d{4}$"}},"required":["phone"]}
# def contact(blob):
#     prompt = f'Return JSON {{"phone":"NNN-NNN-NNNN"}}.\n{blob.strip()}'
#     resp = client.chat.completions.create(
#         model="model",
#         messages=[{"role":"user","content":prompt}],
#         extra_body={"json_schema": SCHEMA})  # ONE constraint
#     return json.loads(resp.choices[0].message.content)
# if __name__ == "__main__":
#     print(contact("Acme support: 555-123-4567"))
# assert len({"json_schema","regex","ebnf"} & set({"json_schema":SCHEMA})) == 1
# # Why this works: the pattern lives inside the schema, so the grammar mask
# # enforces both the object shape and the phone format from a single source.
# # Expected: {"phone": "555-123-4567"}
# # </details>

# ---------------------------------------------------------------------------
# EXERCISE 3 (CHALLENGING) — Local guard + retry + edge case
# ---------------------------------------------------------------------------
# Title: Build a safe_structured client that enforces the rule and recovers
# Problem: Wrap client.chat.completions.create so it (1) raises ValueError
# if extra_body has zero or more than one grammar key, (2) parses JSON when
# the single grammar is json_schema, (3) retries up to 2 times on
# JSONDecodeError, (4) returns the parsed dict. Edge case: an empty
# messages list raises ValueError before any API call.
# Acceptance criteria: double-constraint raises locally; valid single
# json_schema call returns a parsed dict; bad first parse retries.
#
# Starter code:

# from openai import OpenAI
# import json
# client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="x")
# GRAMMARS = {"json_schema","regex","ebnf"}
# def safe_structured(model, messages, extra_body, max_retries=2):
#     # TODO: validate messages non-empty
#     # TODO: validate exactly one grammar in extra_body
#     # TODO: loop: call, json.loads if json_schema present, retry on parse error
#     pass
#
# # <details><summary>Hint</summary>
# # Use set intersection to count grammar keys. Try json.loads only when
# # "json_schema" is the chosen grammar (regex/ebnf return plain strings).
# # </details>
#
# # <details><summary>Show solution</summary>
# from openai import OpenAI
# import json
# client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="x")
# GRAMMARS = {"json_schema","regex","ebnf"}
# def safe_structured(model, messages, extra_body, max_retries=2):
#     if not messages:
#         raise ValueError("messages must be non-empty")
#     present = GRAMMARS & set(extra_body or {})
#     if len(present) != 1:
#         raise ValueError(f"Pass exactly ONE of {sorted(GRAMMARS)}; got {sorted(present)}")
#     grammar = next(iter(present))
#     last_err = None
#     for _ in range(max_retries + 1):
#         resp = client.chat.completions.create(model=model, messages=messages, extra_body=extra_body)
#         text = resp.choices[0].message.content
#         if grammar == "json_schema":
#             try:
#                 return json.loads(text)
#             except json.JSONDecodeError as e:
#                 last_err = e; continue
#         return text  # regex / ebnf return raw constrained text
#     raise last_err
# if __name__ == "__main__":
#     SCHEMA = {"type":"object","properties":{"phone":{"type":"string","pattern":r"^\d{3}-\d{3}-\d{4}$"}},"required":["phone"]}
#     print(safe_structured("model",
#         [{"role":"user","content":'Return JSON {"phone":"NNN-NNN-NNNN"}.\nAcme: 555-123-4567'}],
#         {"json_schema": SCHEMA}))
# # Why this works: the guard turns the rule into a local precondition, the
# # grammar is always exactly one, and the retry loop tolerates rare bad
# # parses. Empty messages and zero/two grammars fail before any API call.
# # Expected: {"phone": "555-123-4567"}
# # </details>

# =============================================================================
# SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
# =============================================================================
#
# PITFALL 1 — Passing json_schema AND regex "to be safe"
# Symptom: 400 / empty completion / decoding error.
# Cause: two grammars produce conflicting token masks.
# Fix: keep one; fold the pattern into the schema.
#   extra_body={"json_schema": {... "pattern": r"^\d{3}-\d{3}-\d{4}$" ...}}
#
# PITFALL 2 — Using regex when JSON was needed
# Symptom: output is a flat string, not a parseable object.
# Cause: regex cannot express nested structure.
# Fix: switch to json_schema (one constraint, the right one).
#   extra_body={"json_schema": schema}
#
# PITFALL 3 — Using JSON when a custom DSL was needed
# Symptom: model forces everything into strings, losing structure.
# Cause: JSON is too rigid for the format.
# Fix: use ebnf (one constraint, expressive enough).
#   extra_body={"ebnf": "root ::= ..."}
#
# PITFALL 4 — Empty extra_body silently disables constraints
# Symptom: free-form text where you expected structure.
# Cause: no grammar key present (allowed, but often unintended).
# Fix: assert exactly one grammar key is set in tests.
#   assert len({"json_schema","regex","ebnf"} & set(extra_body)) == 1
#
# PITFALL 5 — Trusting the grammar for cross-field rules
# Symptom: each field valid, but row inconsistent (start > end date).
# Cause: schemas validate per-field, not cross-field.
# Fix: post-validate in Python; the single grammar handles per-field shape.
#   if obj["start"] > obj["end"]: raise ValueError(...)
#
# DEBUGGING CHECKLIST:
# 1. Print set(extra_body) & {"json_schema","regex","ebnf"}; expect size 1.
# 2. Print the raw response text before json.loads.
# 3. Confirm the chosen grammar matches the format (JSON vs flat vs DSL).
# 4. For json_schema, confirm "required" lists every field you read.
# 5. Add a local guard so double constraints fail in your test, not in prod.

# =============================================================================
# SECTION 8 — CHEAT SHEET
# =============================================================================
#
# RULE: exactly ONE of json_schema | regex | ebnf per request.
#
# Choose by shape:
#   JSON object/array  -> json_schema
#   flat fixed format  -> regex        (e.g., dates, phone, SKU)
#   custom mini-lang   -> ebnf         (e.g., "ROUTE A -> B VIA H")
#
# extra_body forms:
#   {"json_schema": {"type":"object","properties":{...},"required":[...]}}
#   {"regex": r"\d{4}-\d{2}-\d{2}"}
#   {"ebnf": "root ::= ..."}
#
# Merge two needs into ONE grammar:
#   JSON + pattern  -> json_schema field "pattern"
#   JSON + enum     -> json_schema field "enum"
#   format + custom -> ebnf production
#
# Guard pattern:
#   present = {"json_schema","regex","ebnf"} & set(extra_body)
#   assert len(present) == 1
#
# DO NOT:
#   extra_body={"json_schema":..., "regex":...}   # two grammars
#   extra_body={}                                 # none (unless intended)

# =============================================================================
# SECTION 9 — WHAT TO LEARN NEXT
# =============================================================================
#
# - Prompt instructions for better quality (Card 23): the prompt half of the
#   grammar+prompt pair; complements this rule naturally.
# - json_schema "pattern", "enum", "minimum/maximum": encode richer per-field
#   rules so a single grammar subsumes what you used to do with two.
# - EBNF basics: when JSON and regex are not enough, learn a small EBNF to
#   express a custom output language in one constraint.
# - Constraint decoding internals: why one grammar maps cleanly to a token
#   mask and why two would not compose.
# - Function/tool calling: a higher-level structured-output API built on top
#   of these grammars, useful when you want the framework to manage schemas.
