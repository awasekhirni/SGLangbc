# =============================================================================
# CARD 23 — SGLang Structured Outputs: Prompt Instructions for Better Quality
# Category: Structured Outputs - Prompting
# Skill Level: Beginner
# Reference: https://docs.sglang.io/docs/advanced_features/structured_outputs
# =============================================================================

# =============================================================================
# SECTION 1 — WHAT ARE PROMPT INSTRUCTIONS FOR STRUCTURED OUTPUTS? (ELI5)
# =============================================================================
#
# Imagine you order a cake from a bakery, but the baker only knows you want
# "a cake". You might get chocolate when you wanted lemon. So you also write
# a note: "lemon, two layers, serves 8." The bakery's cake tin (the grammar
# constraint) guarantees the cake comes out round and stacked — but your
# note decides what flavor and how big.
#
# SGLang's grammar constraint (json_schema, regex, or ebnf) is the cake tin:
# it forces the SHAPE of the answer. The prompt instructions are your note:
# they tell the model what to put inside that shape so the content is good.
#
# So in code, that means you pass BOTH a clear instruction in the prompt AND
# a grammar in extra_body — the grammar fixes syntax, the prompt guides
# meaning.

# =============================================================================
# SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
# =============================================================================
#
# With only a grammar, the model emits valid JSON but with empty-ish or
# hallucinated fields, because nothing told it what each field should contain.
# With only a prompt, the format is unreliable even if the content is good.
#
# BEFORE — grammar only, vague prompt; valid JSON but weak content:

# from openai import OpenAI
# client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="x")
# schema = {"type": "object", "properties": {
#     "name": {"type": "string"},
#     "population": {"type": "integer"}}, "required": ["name", "population"]}
# resp = client.chat.completions.create(
#     model="model",
#     messages=[{"role": "user", "content": "Paris info:"}],
#     extra_body={"json_schema": schema})
# # Result: {"name": "", "population": 0}  — valid JSON, useless content.

# AFTER — explicit format instruction in the prompt PLUS the grammar:

# prompt = ('Please generate the output in the following JSON format: '
#           '{"name": ..., "population": ...}\nParis info:')
# resp = client.chat.completions.create(
#     model="model",
#     messages=[{"role": "user", "content": prompt}],
#     extra_body={"json_schema": schema})
# # Result: {"name": "Paris", "population": 2161000}  — valid AND meaningful.

# What improved: the schema guarantees shape; the prompt fills the shape with
# the right semantics, so fields carry real values instead of placeholders.

# =============================================================================
# SECTION 3 — CORE MENTAL MODEL
# =============================================================================
#
# - The grammar is a hard syntactic constraint enforced token-by-token; the
#   model literally cannot emit a token that violates it.
# - The prompt is a soft semantic guide; it nudges which valid tokens to pick.
# - Quality = grammar (shape) + prompt (meaning). Either alone is weak.
# - Put the format template literally in the prompt so the model sees the
#   field names it must fill, then end with the seed text (e.g. "Paris info:").
#
# Internal flow:
#
#   prompt text ──┐
#                 ├──> [model with grammar mask] ──> valid JSON w/ good values
#   json_schema ──┘
#
# Common misconceptions:
# - "The schema is enough; the prompt does not matter." No. The schema allows
#   "" and 0; the prompt is what makes the model write "Paris" and 2161000.
# - "Put the format only in the prompt, skip the grammar." No. Pure prompting
#   leaks invalid JSON on long outputs; the grammar is the safety net.
# - "The prompt must restate the full schema verbatim." No. Restating the
#   key field names and an example is enough; the grammar covers the rest.

# =============================================================================
# SECTION 4 — APPLICATION SCENARIOS
# =============================================================================

# ---------------------------------------------------------------------------
# Scenario 4A — City facts extractor (data-processing pipeline)
# Problem: A travel data team scrapes city paragraphs and needs each one
# turned into a strict {name, population} JSON row for a warehouse load.
# Why this fits: the schema guarantees rows load without parse errors, and
# the prompt instruction ensures population is a real integer, not 0.
# ---------------------------------------------------------------------------

from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="x")

CITY_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "population": {"type": "integer"},
    },
    "required": ["name", "population"],
}


def extract_city(paragraph: str) -> dict:
    # The prompt names the fields and seeds the subject; the schema enforces shape.
    prompt = (
        'Please generate the output in the following JSON format: '
        '{"name": <city name>, "population": <integer estimate>}.\n'
        f'{paragraph.strip()}'
    )
    resp = client.chat.completions.create(
        model="model",
        messages=[{"role": "user", "content": prompt}],
        extra_body={"json_schema": CITY_SCHEMA},
    )
    import json
    return json.loads(resp.choices[0].message.content)


if __name__ == "__main__":
    para = ("Lyon, France info: Lyon is a major city in east-central France "
            "with a metro population around 2.3 million.")
    print(extract_city(para))

# Expected output:
# {"name": "Lyon", "population": 2300000}

# ---------------------------------------------------------------------------
# Scenario 4B — Support ticket triage (web/API service)
# Problem: Acme Corp's chat endpoint must return a structured triage object
# {category, urgency, suggested_action} so the frontend can route tickets.
# Why this fits: the schema gives the frontend a stable contract; the prompt
# instruction defines what each enum value means so routing is meaningful.
# ---------------------------------------------------------------------------

TRIAGE_SCHEMA = {
    "type": "object",
    "properties": {
        "category": {"type": "string", "enum": ["billing", "shipping", "defect", "other"]},
        "urgency": {"type": "string", "enum": ["low", "medium", "high"]},
        "suggested_action": {"type": "string"},
    },
    "required": ["category", "urgency", "suggested_action"],
}


def triage_ticket(ticket_text: str) -> dict:
    # Enum values are explained in the prompt so the model maps correctly.
    prompt = (
        "Please generate the output in the following JSON format:\n"
        '{"category": "billing|shipping|defect|other", '
        '"urgency": "low|medium|high", '
        '"suggested_action": "<one short sentence>"}\n'
        "Rules: defect = product broken/damaged; shipping = delivery issue; "
        "billing = payment/refund; other = anything else.\n"
        f"Ticket: {ticket_text.strip()}"
    )
    resp = client.chat.completions.create(
        model="model",
        messages=[{"role": "user", "content": prompt}],
        extra_body={"json_schema": TRIAGE_SCHEMA},
    )
    import json
    return json.loads(resp.choices[0].message.content)


if __name__ == "__main__":
    print(triage_ticket("My AcmePro blender arrived with a cracked jar."))

# Expected output:
# {"category": "defect", "urgency": "medium",
#  "suggested_action": "Request a photo and order number, then ship a replacement jar."}

# ---------------------------------------------------------------------------
# Scenario 4C — CLI log classifier (automation)
# Problem: A DevOps CLI parses one nginx log line at a time and must emit a
# fixed JSON shape {method, path, status} for a downstream alerting rule.
# Why this fits: regex on free text is brittle; a schema + a prompt that
# names the fields yields stable, machine-readable rows from a CLI loop.
# ---------------------------------------------------------------------------

LOG_SCHEMA = {
    "type": "object",
    "properties": {
        "method": {"type": "string", "enum": ["GET", "POST", "PUT", "DELETE", "PATCH"]},
        "path": {"type": "string"},
        "status": {"type": "integer"},
    },
    "required": ["method", "path", "status"],
}


def classify_log_line(line: str) -> dict:
    prompt = (
        "Please generate the output in the following JSON format: "
        '{"method": <HTTP verb>, "path": <url path>, "status": <integer code>}.\n'
        f'Log line: {line.strip()}'
    )
    resp = client.chat.completions.create(
        model="model",
        messages=[{"role": "user", "content": prompt}],
        extra_body={"json_schema": LOG_SCHEMA},
    )
    import json
    return json.loads(resp.choices[0].message.content)


if __name__ == "__main__":
    line = '127.0.0.1 - - [08/Dec/2026:10:15:30] "GET /v1/exports HTTP/1.1" 200 1234'
    print(classify_log_line(line))

# Expected output:
# {"method": "GET", "path": "/v1/exports", "status": 200}

# ---------------------------------------------------------------------------
# Scenario 4D — Testing/debugging: comparing grammar-only vs grammar+prompt
# Problem: QA wants to PROVE that adding the format instruction raises field
# fill rate, so they run both variants on the same inputs and count empties.
# Why this fits: a side-by-side harness isolates the prompt's contribution.
# ---------------------------------------------------------------------------

EMPTY_TOKENS = {"", "n/a", "none", "null", "0"}


def run_variant(paragraph: str, with_prompt: bool) -> dict:
    content = (
        f'Please generate the output in the following JSON format: '
        f'{{"name": <city>, "population": <integer>}}.\n{paragraph.strip()}'
        if with_prompt else f'{paragraph.strip()}'
    )
    resp = client.chat.completions.create(
        model="model",
        messages=[{"role": "user", "content": content}],
        extra_body={"json_schema": CITY_SCHEMA},
    )
    import json
    return json.loads(resp.choices[0].message.content)


def fill_rate(rows):
    filled = sum(1 for r in rows
                 if str(r.get("name", "")).lower() not in EMPTY_TOKENS
                 and int(r.get("population", 0)) > 0)
    return filled / max(1, len(rows))


if __name__ == "__main__":
    samples = [
        "Paris info: capital of France, metro ~12 million.",
        "Lyon info: east-central France, metro ~2.3 million.",
        "Bordeaux info: southwest France, metro ~1.2 million.",
    ]
    only_grammar = [run_variant(p, with_prompt=False) for p in samples]
    with_prompt = [run_variant(p, with_prompt=True) for p in samples]
    print("grammar-only fill rate:", fill_rate(only_grammar))
    print("grammar+prompt fill rate:", fill_rate(with_prompt))

# Expected output (model-dependent, but prompt variant >= grammar-only):
# grammar-only fill rate: 0.33
# grammar+prompt fill rate: 1.0

# =============================================================================
# SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
# =============================================================================
#
# We build an "Acme product spec" extractor: from a free-text product blurb,
# produce a JSON object {name, price_usd, in_stock}. We add the prompt
# instruction incrementally and watch the content quality improve.
#
# STEP 1 — minimal: schema only, vague prompt
# ---------------------------------------------------------------------------

from openai import OpenAI
import json

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="x")

SPEC_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "price_usd": {"type": "number"},
        "in_stock": {"type": "boolean"},
    },
    "required": ["name", "price_usd", "in_stock"],
}


def spec_v1(blurb: str) -> dict:
    resp = client.chat.completions.create(
        model="model",
        messages=[{"role": "user", "content": blurb}],
        extra_body={"json_schema": SPEC_SCHEMA},
    )
    return json.loads(resp.choices[0].message.content)
# What changed: bare schema, no format instruction.
# Why: baseline — shows what the grammar alone produces.
# Run: print(spec_v1("AcmePro blender, $89.99, in stock"))
# Expected: {"name": "AcmePro blender", "price_usd": 89.99, "in_stock": true}
#           — but on harder blurbs, name may be "" or price 0.
# Predict: will price_usd be a number or a string? A number — schema enforces it.

# ---------------------------------------------------------------------------
# STEP 2 — add feature A: explicit format instruction in the prompt
# ---------------------------------------------------------------------------

def spec_v2(blurb: str) -> dict:
    prompt = (
        "Please generate the output in the following JSON format: "
        '{"name": <product name>, "price_usd": <number>, '
        '"in_stock": <true|false>}.\n'
        f'{blurb.strip()}'
    )
    resp = client.chat.completions.create(
        model="model",
        messages=[{"role": "user", "content": prompt}],
        extra_body={"json_schema": SPEC_SCHEMA},
    )
    return json.loads(resp.choices[0].message.content)
# What changed: prompt now states the exact JSON shape with field names.
# Why: the model sees which fields to fill, so empty values drop sharply.
# Run: print(spec_v2("AcmePro blender, $89.99, in stock"))
# Expected: same shape, but consistently filled across more inputs.
# Predict: on "AcmePro blender, sold out, was $89.99" — will in_stock be
# false? Yes, the prompt names true|false and the blurb says sold out.

# ---------------------------------------------------------------------------
# STEP 3 — add feature B: a worked example and field rules
# ---------------------------------------------------------------------------

def spec_v3(blurb: str) -> dict:
    prompt = (
        "Please generate the output in the following JSON format: "
        '{"name": <product name>, "price_usd": <number, USD>, '
        '"in_stock": <true|false>}.\n'
        'Example: input "AcmePro kettle, $24.50, in stock" -> '
        '{"name": "AcmePro kettle", "price_usd": 24.50, "in_stock": true}.\n'
        "Rules: price_usd is a number with cents, not a string; "
        "in_stock is true only if the blurb says available/in stock.\n"
        f'{blurb.strip()}'
    )
    resp = client.chat.completions.create(
        model="model",
        messages=[{"role": "user", "content": prompt}],
        extra_body={"json_schema": SPEC_SCHEMA},
    )
    return json.loads(resp.choices[0].message.content)
# What changed: added a one-shot example and explicit field rules.
# Why: few-shot + rules anchor the model on the exact semantics per field.
# Run: print(spec_v3("AcmePro blender, $89.99, currently out of stock"))
# Expected: {"name": "AcmePro blender", "price_usd": 89.99, "in_stock": false}
# Predict: with "out of stock", will the boolean now be false? Yes — the
# rule ties in_stock to the wording, and the example shows the mapping.

# ---------------------------------------------------------------------------
# STEP 4 — harden: parse validation and retry on bad content
# ---------------------------------------------------------------------------

def spec_v4(blurb: str, max_retries: int = 2) -> dict:
    if not blurb or not blurb.strip():
        raise ValueError("blurb must be non-empty")
    prompt = (
        "Please generate the output in the following JSON format: "
        '{"name": <product name>, "price_usd": <number, USD>, '
        '"in_stock": <true|false>}.\n'
        'Example: input "AcmePro kettle, $24.50, in stock" -> '
        '{"name": "AcmePro kettle", "price_usd": 24.50, "in_stock": true}.\n'
        "Rules: name is non-empty; price_usd > 0; in_stock reflects wording.\n"
        f'{blurb.strip()}'
    )
    last_err = None
    for _ in range(max_retries + 1):
        resp = client.chat.completions.create(
            model="model",
            messages=[{"role": "user", "content": prompt}],
            extra_body={"json_schema": SPEC_SCHEMA},
        )
        try:
            obj = json.loads(resp.choices[0].message.content)
        except json.JSONDecodeError as e:
            last_err = e
            continue
        # Semantic validation the grammar cannot enforce.
        if (obj.get("name")
                and isinstance(obj.get("price_usd"), (int, float))
                and obj["price_usd"] > 0
                and isinstance(obj.get("in_stock"), bool)):
            return obj
        last_err = ValueError(f"bad content: {obj}")
    raise last_err
# What changed: input validation, JSON parse try/except, and semantic checks
# (non-empty name, positive price, real bool) with a retry loop.
# Why: the grammar guarantees shape but not "good" values; this backstops that.
# Run: print(spec_v4("AcmePro blender, $89.99, in stock"))
# Expected: a fully valid object; bad runs retry silently up to max_retries.
# Predict: what does spec_v4("") do? Raises ValueError before any API call.

# =============================================================================
# SECTION 6 — EXERCISES (EXACTLY 3) + SOLUTIONS
# =============================================================================

# ---------------------------------------------------------------------------
# EXERCISE 1 (EASY) — Add a format instruction to a city extractor
# ---------------------------------------------------------------------------
# Title: Improve a grammar-only city extractor with a prompt instruction
# Problem: The function below uses only json_schema and gets empty names.
# Add a prompt instruction naming the fields so names and populations fill in.
# Acceptance criteria: extract_city("Paris info: ~2.16M") returns a dict
# with name "Paris" and population >= 2_000_000.
#
# Starter code:

# from openai import OpenAI
# import json
# client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="x")
# SCHEMA = {"type": "object", "properties": {"name": {"type": "string"},
#           "population": {"type": "integer"}}, "required": ["name", "population"]}
# def extract_city(paragraph: str) -> dict:
#     # TODO: write a prompt that names the JSON fields and seeds the subject
#     resp = client.chat.completions.create(
#         model="model",
#         messages=[{"role": "user", "content": paragraph}],
#         extra_body={"json_schema": SCHEMA})
#     return json.loads(resp.choices[0].message.content)
#
# # <details><summary>Hint</summary>
# # Start the prompt with 'Please generate the output in the following JSON
# # format: {"name": ..., "population": ...}' then append the paragraph.
# # </details>
#
# # <details><summary>Show solution</summary>
# from openai import OpenAI
# import json
# client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="x")
# SCHEMA = {"type": "object", "properties": {"name": {"type": "string"},
#           "population": {"type": "integer"}}, "required": ["name", "population"]}
# def extract_city(paragraph: str) -> dict:
#     prompt = ('Please generate the output in the following JSON format: '
#               '{"name": <city>, "population": <integer>}.\n'
#               f'{paragraph.strip()}')
#     resp = client.chat.completions.create(
#         model="model",
#         messages=[{"role": "user", "content": prompt}],
#         extra_body={"json_schema": SCHEMA})
#     return json.loads(resp.choices[0].message.content)
# if __name__ == "__main__":
#     print(extract_city("Paris info: capital of France, metro ~2.16M"))
# # Why this works: the schema fixes the shape; the prompt instruction tells
# # the model to fill name with the city and population with an integer,
# # which the grammar then cannot violate. Expected: {"name":"Paris","population":2160000}
# # </details>

# ---------------------------------------------------------------------------
# EXERCISE 2 (MEDIUM) — Ticket triage with enum explanation in the prompt
# ---------------------------------------------------------------------------
# Title: Produce {category, urgency} with correct enum mapping
# Problem: Acme needs triage JSON with category in
# {billing, shipping, defect, other} and urgency in {low, medium, high}.
# The grammar-only path mislabels "cracked jar" as "shipping".
# Add a prompt instruction that defines each enum value.
# Acceptance criteria: "cracked jar" -> category "defect";
# "refund not posted" -> category "billing".
#
# Starter code:

# from openai import OpenAI
# import json
# client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="x")
# SCHEMA = {"type": "object", "properties": {
#     "category": {"type": "string", "enum": ["billing", "shipping", "defect", "other"]},
#     "urgency": {"type": "string", "enum": ["low", "medium", "high"]}},
#     "required": ["category", "urgency"]}
# def triage(ticket: str) -> dict:
#     # TODO: prompt that explains each enum value
#     pass
#
# # <details><summary>Hint</summary>
# # List the enum values in the JSON template and add a one-line rule per
# # value (defect = broken/damaged, shipping = delivery, billing = payment).
# # </details>
#
# # <details><summary>Show solution</summary>
# from openai import OpenAI
# import json
# client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="x")
# SCHEMA = {"type": "object", "properties": {
#     "category": {"type": "string", "enum": ["billing", "shipping", "defect", "other"]},
#     "urgency": {"type": "string", "enum": ["low", "medium", "high"]}},
#     "required": ["category", "urgency"]}
# def triage(ticket: str) -> dict:
#     prompt = ('Please generate the output in the following JSON format: '
#         '{"category": "billing|shipping|defect|other", "urgency": "low|medium|high"}\n'
#         "Rules: defect = product broken/damaged; shipping = delivery issue; "
#         "billing = payment/refund; other = anything else. "
#         "urgency high = data loss or safety; medium = blocked workflow; low = cosmetic.\n"
#         f"Ticket: {ticket.strip()}")
#     resp = client.chat.completions.create(
#         model="model",
#         messages=[{"role": "user", "content": prompt}],
#         extra_body={"json_schema": SCHEMA})
#     return json.loads(resp.choices[0].message.content)
# if __name__ == "__main__":
#     print(triage("My AcmePro blender arrived with a cracked jar."))
#     print(triage("My refund of $89.99 was never posted."))
# # Why this works: the enum is constrained by the schema, but the prompt's
# # per-value rules tell the model WHICH enum to pick, so cracked jars map
# # to defect and refunds to billing. Expected accordingly.
# # </details>

# ---------------------------------------------------------------------------
# EXERCISE 3 (CHALLENGING) — Spec extractor with semantic validation + retry
# ---------------------------------------------------------------------------
# Title: Guarantee non-empty name, positive price, and a real boolean
# Problem: Build spec_v4-style extraction for {name, price_usd, in_stock}
# where the grammar alone can return name="" or price_usd=0. Combine a
# format instruction + one-shot example + field rules in the prompt, AND
# add semantic validation with up to 2 retries. Edge case: empty input
# raises ValueError; a blurb with no price should still return a dict with
# price_usd > 0 (the model estimates) or trigger a retry.
# Acceptance criteria: name is non-empty, price_usd > 0, in_stock is a bool;
# empty input raises immediately; a bad first attempt retries.
#
# Starter code:

# from openai import OpenAI
# import json
# client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="x")
# SCHEMA = {"type": "object", "properties": {
#     "name": {"type": "string"},
#     "price_usd": {"type": "number"},
#     "in_stock": {"type": "boolean"}}, "required": ["name", "price_usd", "in_stock"]}
# def extract_spec(blurb: str, max_retries: int = 2) -> dict:
#     # TODO: validate input
#     # TODO: build prompt = format instruction + example + field rules
#     # TODO: loop with json parse + semantic checks; retry on failure
#     pass
#
# # <details><summary>Hint</summary>
# # Mirror spec_v4: a prompt with a one-shot example, then json.loads +
# # checks (name truthy, price_usd > 0, isinstance in_stock bool). Retry
# # up to max_retries; raise the last error if all fail.
# # </details>
#
# # <details><summary>Show solution</summary>
# from openai import OpenAI
# import json
# client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="x")
# SCHEMA = {"type": "object", "properties": {
#     "name": {"type": "string"},
#     "price_usd": {"type": "number"},
#     "in_stock": {"type": "boolean"}}, "required": ["name", "price_usd", "in_stock"]}
# def extract_spec(blurb: str, max_retries: int = 2) -> dict:
#     if not blurb or not blurb.strip():
#         raise ValueError("blurb must be non-empty")
#     prompt = ("Please generate the output in the following JSON format: "
#         '{"name": <product>, "price_usd": <number USD>, "in_stock": <true|false>}.\n'
#         'Example: "AcmePro kettle, $24.50, in stock" -> '
#         '{"name": "AcmePro kettle", "price_usd": 24.50, "in_stock": true}\n'
#         "Rules: name non-empty; price_usd > 0 (estimate if not stated); "
#         "in_stock true only if available.\n"
#         f"{blurb.strip()}")
#     last_err = None
#     for _ in range(max_retries + 1):
#         resp = client.chat.completions.create(
#             model="model",
#             messages=[{"role": "user", "content": prompt}],
#             extra_body={"json_schema": SCHEMA})
#         try:
#             obj = json.loads(resp.choices[0].message.content)
#         except json.JSONDecodeError as e:
#             last_err = e; continue
#         if (obj.get("name")
#                 and isinstance(obj.get("price_usd"), (int, float)) and obj["price_usd"] > 0
#                 and isinstance(obj.get("in_stock"), bool)):
#             return obj
#         last_err = ValueError(f"bad content: {obj}")
#     raise last_err
# if __name__ == "__main__":
#     print(extract_spec("AcmePro blender, $89.99, in stock"))
# # Why this works: prompt instruction + example + rules fill the schema
# # with good values; semantic checks catch what the grammar allows but the
# # model gets wrong (empty name, 0 price), and the retry loop recovers.
# # Expected: {"name": "AcmePro blender", "price_usd": 89.99, "in_stock": true}
# # </details>

# =============================================================================
# SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
# =============================================================================
#
# PITFALL 1 — Grammar-only, no format instruction in the prompt
# Symptom: valid JSON with empty strings or 0/placeholder values.
# Cause: nothing told the model what each field should contain.
# Fix: prefix the prompt with the JSON shape and field meanings.
#   prompt = 'Please generate the output in the following JSON format: {"name": ...}\n' + text
#
# PITFALL 2 — Format instruction without the grammar
# Symptom: occasionally invalid JSON on longer outputs (trailing text, unbalanced braces).
# Cause: relying on the prompt alone for shape.
# Fix: also pass extra_body={"json_schema": schema}.
#
# PITFALL 3 — Seeding the prompt with the wrong subject
# Symptom: model fills fields for the wrong entity.
# Cause: the seed text after the format template is ambiguous or missing.
# Fix: end the prompt with the concrete subject, e.g. "\nParis info:".
#
# PITFALL 4 — Enum values in the schema but undefined in the prompt
# Symptom: wrong enum picked (cracked jar -> "shipping").
# Cause: the model guesses enum semantics.
# Fix: define each enum value with a one-line rule in the prompt.
#
# PITFALL 5 — Trusting the grammar for semantic correctness
# Symptom: name "" or price 0 passes because the schema allows them.
# Cause: schema validates type, not value quality.
# Fix: add semantic checks and a retry loop after json.loads.
#
# DEBUGGING CHECKLIST:
# 1. Print the full prompt to confirm the format template is present.
# 2. Print resp.choices[0].message.content to see the raw JSON.
# 3. Confirm extra_body actually contains the schema (not None).
# 4. Confirm the prompt ends with the concrete subject seed.
# 5. Add semantic asserts (non-empty, >0, isinstance bool) and retry.

# =============================================================================
# SECTION 8 — CHEAT SHEET
# =============================================================================
#
# Pattern (always BOTH):
#   prompt = "Please generate the output in the following JSON format: {fields}\n" + subject
#   resp = client.chat.completions.create(
#       model=..., messages=[{"role":"user","content":prompt}],
#       extra_body={"json_schema": schema})
#
# Schema basics:
#   {"type":"object","properties":{...},"required":[...]}
#   enum: {"type":"string","enum":["a","b"]}
#   number/integer/boolean/string
#
# Prompt anatomy that works:
#   1) "Please generate the output in the following JSON format: {template}"
#   2) optional one-shot example: 'Example: input -> {...}'
#   3) field rules: "name non-empty; price > 0; in_stock reflects wording"
#   4) seed subject: "Paris info:" / "Ticket: ..." / "Log line: ..."
#
# Parse + validate:
#   obj = json.loads(resp.choices[0].message.content)
#   assert obj.get("name") and obj["price_usd"] > 0
#
# Roles:
#   grammar  -> guarantees SHAPE (syntax)
#   prompt   -> guides MEANING (semantics)
#   retry    -> backstops values the grammar allows but the model gets wrong

# =============================================================================
# SECTION 9 — WHAT TO LEARN NEXT
# =============================================================================
#
# - Single constraint parameter rule (json_schema OR regex OR ebnf): learn
#   why you cannot pass two grammars and how to choose one.
# - regex and ebnf grammars: when JSON is too loose (e.g., force a date
#   format YYYY-MM-DD or a custom mini-language).
# - Radix attention + structured outputs: how shared prompt prefixes stay
#   cheap even with per-request grammars.
# - Constraint decoding internals: how the grammar mask prunes tokens at
#   each step, and why it is fast on SGLang.
# - Tool/function calling: structured outputs are the foundation; function
#   calling composes a schema with multi-turn tool use.
