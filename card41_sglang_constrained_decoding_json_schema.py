# =============================================================================
# CARD 41 — SGLang Constrained Decoding: JSON Schema
# Category: Structured Outputs - Constrained Decoding
# Skill Level: Intermediate
# Reference: https://docs.sglang.io/references/frontend/frontend_tutorial.html
# =============================================================================
# Purpose: Use json_schema constraints in sgl.gen() to guarantee valid JSON
# output conforming to a provided schema. SGLang compiles the schema into an
# FSM and masks the logits at every step so the model can only emit tokens
# that keep the partial output valid against the schema.

# =============================================================================
# SECTION 1 — WHAT IS JSON SCHEMA CONSTRAINED DECODING? (ELI5)
# =============================================================================
#
# Imagine you hand a kid a blank form that asks for "name" and "age." Left
# alone, the kid might scribble outside the boxes, miss a field, write "thirty"
# where a number belongs, or hand back a doodle instead of a filled form.
#
# JSON Schema constrained decoding is like handing the kid a magic form where
# each box physically refuses the wrong kind of answer. The "name" box only
# accepts letters; the "age" box only accepts whole numbers; the form cannot be
# turned in until every required box is filled, and the boxes auto-arrange
# themselves into the right shape (a JSON object with the exact keys you asked
# for). The model still "writes" the answer itself — but the pen is constrained
# so it can only produce valid strokes.
#
# Under the hood, SGLang compiles your JSON Schema into a finite state machine
# (FSM). At every generation step it looks at the current state and zeros out
# the logits of any token that would push the partial JSON into an invalid
# state. The model therefore cannot emit a token that breaks the schema, no
# matter how hard it tries.
#
# So in code, that means: pass json_schema=<your dict> to sgl.gen(), and the
# returned string is guaranteed to parse as JSON and validate against the
# schema — every time, with no retry loop needed.

# =============================================================================
# SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
# =============================================================================
#
# Without schema constraints, asking a model to "return JSON" is a gamble. The
# model usually complies, but it also wraps output in markdown fences, adds a
# chatty preamble ("Sure! Here is the JSON:"), drops a field, or emits a
# trailing comma. Every downstream parser then crashes, and you end up writing
# fragile retry-and-repair loops.
#
# BEFORE — free-form generation, output is unreliable:

# @sgl.function
# def extract_invoice_unsafe(s, text):
#     s += sgl.user("Extract invoice fields as JSON: " + text)
#     s += sgl.assistant(sgl.gen("invoice", max_tokens=128))
# # Possible outputs the caller must all handle:
# #   {"vendor": "Acme", "total": 1200}        <- good
# #   ```json\n{"vendor":"Acme","total":1200}\n```  <- fenced, json.loads fails
# #   {"vendor": "Acme", "total": 1200,}       <- trailing comma, fails
# #   Sure! Here is the invoice: {"vendor":..}  <- preamble, fails
# state = extract_invoice_unsafe.run(text="Invoice from Acme for $1200.")
# import json
# record = json.loads(state["invoice"])  # raises JSONDecodeError ~1 time in N

# AFTER — same task, schema-constrained, output always valid:

# @sgl.function
# def extract_invoice_safe(s, text):
#     schema = {
#         "type": "object",
#         "properties": {
#             "vendor": {"type": "string"},
#             "total": {"type": "number"}
#         },
#         "required": ["vendor", "total"]
#     }
#     s += sgl.user("Extract invoice fields from: " + text)
#     s += sgl.assistant(sgl.gen("invoice", json_schema=schema, max_tokens=128))
# state = extract_invoice_safe.run(text="Invoice from Acme for $1200.")
# import json
# record = json.loads(state["invoice"])   # never raises; {"vendor":"Acme","total":1200.0}

# What improved: the caller no longer needs try/except/repair. The output is
# structurally guaranteed, so json.loads succeeds and every required key exists
# with the right type. You delete the retry loop entirely.

# =============================================================================
# SECTION 3 — CORE MENTAL MODEL
# =============================================================================
#
# - The schema is a HARD constraint enforced token-by-token via an FSM. The
#   model cannot emit a token that would make the partial string invalid, so
#   the final string is always parseable and schema-valid by construction.
# - json_schema is one of three SGLang constraint backends; the others are
#   regex (sgl.gen(..., regex=...)) and EBNF (sgl.gen(..., ebnf=...)). Use
#   json_schema for object/array shapes, regex for flat string formats (dates,
#   phone numbers), EBNF for custom grammars.
# - SGLang compiles the schema ONCE per program (the FSM is cached), so the
#   per-token cost of the constraint is small — a logits mask, not a re-parse.
# - max_tokens still applies and is the most common silent failure: if the
#   schema is large, the model can run out of tokens mid-object and truncate.
#   Always budget max_tokens generously for the schema size.
# - The constraint fixes STRUCTURE, not CONTENT. An empty string "" and a
#   zero 0 are valid against most schemas; pair the schema with a good prompt
#   (see Card 23) so the fields carry real values.
#
# Internal flow:
#
#   schema dict ──> [compile once] ──> FSM (states = positions in the grammar)
#                                          │
#   prompt tokens ──> [model forward] ─> logits ──> [FSM mask zeros
#                                          │        invalid next-tokens]
#                                          v
#                              sampled token ──> advance FSM state ──> loop
#
# Common misconceptions:
# - "The schema guarantees the values are correct." No. It guarantees SHAPE and
#   TYPE. The model can still fill "vendor": "" if the prompt is weak.
# - "I should also strip markdown fences in post-processing." Unnecessary and
#   usually wrong: with json_schema the model cannot emit fences at all, so
#   stripping is dead code that can mask a real misconfiguration.
# - "Bigger schema = slower per token." Mostly false: the FSM mask is O(vocab)
#   regardless of schema size; the one-off compile cost grows, but per-token
#   cost is flat.

# =============================================================================
# SECTION 4 — APPLICATION SCENARIOS
# =============================================================================
# Each scenario below is self-contained: define the schema, define the sgl
# program, run it on realistic input, and print the parsed result. All snippets
# assume a backend is reachable (launch once with the server running); the
# frontend code itself is what is shown.

# ---- Scenario A: Invoice data extraction into accounting records -----------

# import sglang as sgl
# import json
#
# invoice_schema = {
#     "type": "object",
#     "properties": {
#         "invoice_id": {"type": "string"},
#         "vendor": {"type": "string"},
#         "amount_usd": {"type": "number"},
#         "currency": {"type": "string", "enum": ["USD", "EUR", "GBP"]},
#         "due_date": {"type": "string"}            # ISO date as a string
#     },
#     "required": ["invoice_id", "vendor", "amount_usd", "currency", "due_date"]
# }
#
# @sgl.function
# def extract_invoice(s, raw_text):
#     # The prompt gives semantics; the schema gives shape.
#     s += sgl.user(
#         "Extract the invoice fields from this email body. "
#         "Use ISO date YYYY-MM-DD for due_date.\n\n" + raw_text
#     )
#     s += sgl.assistant(sgl.gen("invoice", json_schema=invoice_schema, max_tokens=200))
#
# raw = ("Subject: Invoice INV-20451 from Acme Supplies. "
#        "Total 1480.50 USD, due 2026-01-15.")
# state = extract_invoice.run(raw)
# record = json.loads(state["invoice"])
# # Expected output (printed):
# # {"invoice_id": "INV-20451", "vendor": "Acme Supplies",
# #  "amount_usd": 1480.5, "currency": "USD", "due_date": "2026-01-15"}
# print(json.dumps(record, indent=2))

# ---- Scenario B: Function-call argument generation for a routing dispatcher -

# Router models pick a tool and emit its arguments as JSON. The schema pins the
# argument shape so the downstream function call never fails on bad args.

# refund_schema = {
#     "type": "object",
#     "properties": {
#         "action": {"type": "string", "enum": ["issue_refund", "escalate", "deny"]},
#         "order_id": {"type": "string"},
#         "refund_amount": {"type": "number"},
#         "reason": {"type": "string"}
#     },
#     "required": ["action", "order_id", "reason"]
# }
#
# @sgl.function
# def route_refund_request(s, customer_message):
#     s += sgl.system(
#         "You are a refund router. Classify the request and emit a JSON action."
#     )
#     s += sgl.user(customer_message)
#     s += sgl.assistant(sgl.gen("decision", json_schema=refund_schema, max_tokens=160))
#
# msg = ("Order ORD-88210 arrived broken. I paid 89.99 and want my money back.")
# state = route_refund_request.run(msg)
# decision = json.loads(state["decision"])
# # Expected output:
# # {"action": "issue_refund", "order_id": "ORD-88210",
# #  "refund_amount": 89.99, "reason": "Item arrived damaged"}
# print(decision["action"], decision["order_id"])

# ---- Scenario C: Product catalog entry from a seller's free-text listing ----

# A marketplace ingests sloppy seller descriptions and must produce a clean,
# typed catalog row with nested variants.

# product_schema = {
#     "type": "object",
#     "properties": {
#         "title": {"type": "string"},
#         "brand": {"type": "string"},
#         "price_usd": {"type": "number"},
#         "in_stock": {"type": "boolean"},
#         "tags": {"type": "array", "items": {"type": "string"}}
#     },
#     "required": ["title", "brand", "price_usd", "in_stock", "tags"]
# }
#
# @sgl.function
# def normalize_listing(s, listing_text):
#     s += sgl.user(
#         "Normalize this seller listing into a product record. "
#         "tags must be an array of short lowercase strings.\n\n" + listing_text
#     )
#     s += sgl.assistant(sgl.gen("product", json_schema=product_schema, max_tokens=200))
#
# listing = ("Nike Pegasus 40 running shoes, $139.99, in stock right now. "
#            "Great for road running, lightweight, breathable.")
# state = normalize_listing.run(listing)
# product = json.loads(state["product"])
# # Expected output:
# # {"title": "Nike Pegasus 40", "brand": "Nike", "price_usd": 139.99,
# #  "in_stock": true, "tags": ["running", "road", "lightweight", "breathable"]}
# print(product["brand"], product["price_usd"], product["in_stock"], product["tags"])

# =============================================================================
# SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
# =============================================================================
# Four incremental steps. Each is a complete, runnable program (frontend code;
# a backend must be running). After each step: what changed, expected output,
# and a "predict before you run" question.

# ---- Step 1: minimal flat schema -----------------------------------------

# import sglang as sgl
# import json
#
# person_schema = {
#     "type": "object",
#     "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
#     "required": ["name", "age"]
# }
#
# @sgl.function
# def extract_person(s, text):
#     s += sgl.user("Extract person info from: " + text)
#     s += sgl.assistant(sgl.gen("person", json_schema=person_schema, max_tokens=80))
#
# state = extract_person.run(text="John is 30 years old.")
# print(state["person"])
# # Expected: {"name": "John", "age": 30}
#
# # What changed: nothing yet — this is the baseline. The schema has two flat
# # fields; the FSM allows exactly an object with "name" (string) and "age"
# # (integer), both required.
# # Predict before you run: if the input were "John is about thirty", would age
# # be 30 or null? Answer: the schema requires an integer, so the model is
# # forced to emit digits; it will likely output 30 (its best integer guess),
# # never null — null would violate the integer type.

# ---- Step 2: edge A — nested object (address inside person) ---------------

# import sglang as sgl
# import json
#
# person_schema_v2 = {
#     "type": "object",
#     "properties": {
#         "name": {"type": "string"},
#         "age": {"type": "integer"},
#         "address": {
#             "type": "object",
#             "properties": {
#                 "city": {"type": "string"},
#                 "country": {"type": "string"}
#             },
#             "required": ["city", "country"]
#         }
#     },
#     "required": ["name", "age", "address"]
# }
#
# @sgl.function
# def extract_person_v2(s, text):
#     s += sgl.user("Extract person and address from: " + text)
#     s += sgl.assistant(sgl.gen("person", json_schema=person_schema_v2, max_tokens=150))
#
# state = extract_person_v2.run(text="John, 30, lives in Lisbon, Portugal.")
# print(json.dumps(json.loads(state["person"]), indent=2))
# # Expected:
# # {"name": "John", "age": 30,
# #  "address": {"city": "Lisbon", "country": "Portugal"}}
#
# # What changed: a nested object. The FSM handles nesting naturally — once it
# # enters the "address" object it switches to that sub-grammar. Note we raised
# # max_tokens from 80 to 150 because the nested object needs more room.
# # Predict before you run: if you left max_tokens=80, where would it cut off?
# # Answer: somewhere inside the address object, producing invalid partial JSON
# # that json.loads would reject — even though the FSM kept it valid up to the
# # truncation point. Truncation is the one failure mode the mask cannot fix.

# ---- Step 3: edge B — array of items with a min count ---------------------

# import sglang as sgl
# import json
#
# order_schema = {
#     "type": "object",
#     "properties": {
#         "order_id": {"type": "string"},
#         "items": {
#             "type": "array",
#             "minItems": 1,
#             "items": {
#                 "type": "object",
#                 "properties": {
#                     "sku": {"type": "string"},
#                     "qty": {"type": "integer"}
#                 },
#                 "required": ["sku", "qty"]
#             }
#         }
#     },
#     "required": ["order_id", "items"]
# }
#
# @sgl.function
# def extract_order(s, text):
#     s += sgl.user("Extract the order and every line item from: " + text)
#     s += sgl.assistant(sgl.gen("order", json_schema=order_schema, max_tokens=250))
#
# state = extract_order.run(text="Order ORD-77: 3x SKU-A12 and 1x SKU-B09.")
# order = json.loads(state["order"])
# # Expected:
# # {"order_id": "ORD-77",
# #  "items": [{"sku": "SKU-A12", "qty": 3}, {"sku": "SKU-B09", "qty": 1}]}
# print(len(order["items"]), "items")
#
# # What changed: an array with minItems=1. The FSM enforces that "items" is a
# # non-empty array whose every element matches the item schema.
# # Predict before you run: if the input mentioned no items ("Order ORD-77."),
# # would the output have an empty array or one hallucinated item? Answer: the
# # FSM requires minItems=1, so the model cannot emit []; it will produce at
# # least one item object, likely a plausible-but-fabricated SKU. This is the
# # structural-vs-content gap: the schema forces presence, the prompt must
# # force correctness.

# ---- Step 4: harden — defensive parse + truncation detection --------------

# import sglang as sgl
# import json
#
# @sgl.function
# def extract_order_safe(s, text, schema):
#     # Generous budget so the nested array has room to close.
#     s += sgl.user("Extract the order and every line item from: " + text)
#     s += sgl.assistant(sgl.gen("order", json_schema=schema, max_tokens=512))
#
# def parse_or_raise(state, schema):
#     raw = state["order"]
#     try:
#         return json.loads(raw), None
#     except json.JSONDecodeError as err:
#         # The FSM guarantees validity unless we hit max_tokens mid-object.
#         # A decode error therefore means truncation, not a malformed model.
#         return None, "truncated_output_raise_max_tokens: " + str(err)
#
# order_schema = {
#     "type": "object",
#     "properties": {
#         "order_id": {"type": "string"},
#         "items": {"type": "array", "minItems": 1, "items": {
#             "type": "object",
#             "properties": {"sku": {"type": "string"}, "qty": {"type": "integer"}},
#             "required": ["sku", "qty"]}}},
#     "required": ["order_id", "items"]
# }
#
# state = extract_order_safe.run(
#     text="Order ORD-77: 3x SKU-A12, 1x SKU-B09, 2x SKU-C44, 5x SKU-D88.",
#     schema=order_schema)
# record, err = parse_or_raise(state, order_schema)
# if err:
#     print("PARSE FAILED ->", err)
# else:
#     print("OK, items:", len(record["items"]))
# # Expected: OK, items: 4
#
# # What changed: we (1) pass the schema as a parameter so one program serves
# # many schemas, (2) raise max_tokens to 512 so multi-item arrays fit, and
# # (3) wrap json.loads so a decode error is correctly diagnosed as truncation
# # rather than a model bug. This is the production pattern.
# # Predict before you run: with max_tokens=512 and a 4-item order, will the
# # output close cleanly? Answer: yes; 512 tokens is ample for 4 small items,
# # so json.loads succeeds and prints "OK, items: 4".

# =============================================================================
# SECTION 6 — EXERCISES (EXACTLY 3) + SOLUTIONS
# =============================================================================
# Difficulty rises Easy -> Medium -> Challenging. Each gives acceptance
# criteria, starter code with TODO, hints, and a full solution with a
# line-by-line explanation, expected output, and "why this works."

# ----------------------------------------------------------------------------
# EXERCISE 1 (Easy) — Flat schema for a contact record
# ----------------------------------------------------------------------------
# Acceptance criteria:
#   - Define a JSON schema with required string fields: full_name, email.
#   - Add an optional string field: phone.
#   - Run the program on "Reach Maya at maya@acme.io" and print parsed JSON
#     that has full_name and email populated and phone absent (or null-free).
#
# Starter:
#   import sglang as sgl, json
#   contact_schema = {  # TODO: define type/properties/required
#   }
#   @sgl.function
#   def extract_contact(s, text):
#       # TODO: prompt + sgl.gen with json_schema
#       pass
#
# # <details><summary>Hint</summary>
# # "Optional" means: list the field in "properties" but NOT in "required".
# # The model may then omit it; the FSM allows either presence or absence.
# # </details>
#
# # <details><summary>Hint</summary>
# # Keep max_tokens small (around 80): the object is tiny, so a large budget
# # only invites the model to pad. A small budget also makes truncation visible.
# # </details>
#
# # <details><summary>Show solution</summary>
# import sglang as sgl, json
# contact_schema = {
#     "type": "object",
#     "properties": {
#         "full_name": {"type": "string"},
#         "email": {"type": "string"},
#         "phone": {"type": "string"}
#     },
#     "required": ["full_name", "email"]      # phone intentionally omitted
# }
# @sgl.function
# def extract_contact(s, text):
#     s += sgl.user("Extract a contact record from: " + text)
#     s += sgl.assistant(sgl.gen("contact", json_schema=contact_schema, max_tokens=80))
# state = extract_contact.run(text="Reach Maya at maya@acme.io")
# record = json.loads(state["contact"])
# print(record)
# # Expected: {"full_name": "Maya", "email": "maya@acme.io"}
# # (phone may be present or absent; either is schema-valid.)
#
# # Why this works: required lists only full_name and email, so the FSM permits
# # the model to close the object after those two. The model reads "Reach Maya
# # at maya@acme.io" and fills the two required strings; phone is omitted
# # because no phone appears in the input. Line by line: the schema dict (1)
# # declares three string properties, (2) marks two as required; the program
# # (3) seeds the model with the input text, (4) calls sgl.gen with the schema,
# # (5) the FSM masks every token that would violate the schema, (6) the
# # returned string parses cleanly into the two-field object.
# # </details>

# ----------------------------------------------------------------------------
# EXERCISE 2 (Medium) — Nested schema for an order with a customer sub-object
# ----------------------------------------------------------------------------
# Acceptance criteria:
#   - Schema: object with order_id (string), customer (object with name string
#     and email string, both required), items (array of {sku, qty}, minItems 1).
#   - Run on "Order ORD-301 for Acme Corp (contact ops@acme.com): 2x Z-1, 7x Z-2."
#   - Print order_id, customer.email, and the number of items.
#
# Starter:
#   import sglang as sgl, json
#   order_schema = {  # TODO: nested customer + items array
#   }
#   @sgl.function
#   def extract_order(s, text):
#       # TODO
#       pass
#
# # <details><summary>Hint</summary>
# # Nest by putting a full {"type":"object", ...} dict as the value of the
# # "customer" property. The FSM compiles the whole tree recursively.
# # </details>
#
# # <details><summary>Hint</summary>
# # For the items array use {"type":"array","minItems":1,"items":{...}}. The
# # "items" keyword describes the schema EACH element must match.
# # </details>
#
# # <details><summary>Show solution</summary>
# import sglang as sgl, json
# order_schema = {
#     "type": "object",
#     "properties": {
#         "order_id": {"type": "string"},
#         "customer": {
#             "type": "object",
#             "properties": {
#                 "name": {"type": "string"},
#                 "email": {"type": "string"}
#             },
#             "required": ["name", "email"]
#         },
#         "items": {
#             "type": "array",
#             "minItems": 1,
#             "items": {
#                 "type": "object",
#                 "properties": {"sku": {"type": "string"}, "qty": {"type": "integer"}},
#                 "required": ["sku", "qty"]
#             }
#         }
#     },
#     "required": ["order_id", "customer", "items"]
# }
# @sgl.function
# def extract_order(s, text):
#     s += sgl.user("Extract the full order record from: " + text)
#     s += sgl.assistant(sgl.gen("order", json_schema=order_schema, max_tokens=300))
# state = extract_order.run(
#     text="Order ORD-301 for Acme Corp (contact ops@acme.com): 2x Z-1, 7x Z-2.")
# order = json.loads(state["order"])
# print(order["order_id"], order["customer"]["email"], len(order["items"]))
# # Expected: ORD-301 ops@acme.com 2
#
# # Why this works: the schema is a tree; SGLang compiles it into one FSM whose
# # states correspond to positions in the grammar (start, after "order_id":,
# # inside customer object, inside items array, etc.). At each step the mask
# # only allows tokens that advance to a legal next state, so the output is a
# # valid tree with order_id, a customer object carrying name+email, and a
# # non-empty items array. Line by line: (1) the nested customer dict is a full
# # object schema, (2) the items array uses minItems=1 to forbid [], (3) the
# # program seeds both the order id and the customer contact in the prompt,
# # (4) max_tokens=300 leaves room for the nested structure, (5) json.loads
# # then walks the tree to print the three requested fields.
# # </details>

# ----------------------------------------------------------------------------
# EXERCISE 3 (Challenging) — Multi-tool dispatcher with enum + truncation guard
# ----------------------------------------------------------------------------
# Acceptance criteria:
#   - Build a dispatcher that, given a user query, emits a JSON action choosing
#     ONE tool from an enum ["search_docs","open_ticket","refund","escalate"].
#   - Each action carries a target object: for search_docs {query: string};
#     for open_ticket {subject: string, priority: enum["low","med","high"]};
#     for refund {order_id: string, amount: number}; for escalate {reason: string}.
#   - Use oneOf on the "args" field to enforce the right shape per action.
#   - Wrap the parse so that a JSONDecodeError is reported as a truncation
#     error (not a model bug) and the program re-runs with double max_tokens.
#
# Starter:
#   import sglang as sgl, json
#   dispatch_schema = {  # TODO: action enum + args via oneOf
#   }
#   @sgl.function
#   def dispatch(s, query):
#       # TODO
#       pass
#   def safe_dispatch(query, schema, first_budget=256):
#       # TODO: try once; on truncation, retry with 2x budget
#       pass
#
# # <details><summary>Hint</summary>
# # Use "oneOf" on the args field: each branch is an object with a distinct
# # required key set (query vs subject vs order_id vs reason). The FSM will
# # only let the model produce args matching exactly one branch.
# # </details>
#
# # <details><summary>Hint</summary>
# # A JSONDecodeError under json_schema is almost always truncation: the FSM
# # kept the partial string valid, but max_tokens cut it before the closing
# # brace. Distinguish this from a real error by checking that the string ends
# # mid-object (no trailing "}").
# # </details>
#
# # <details><summary>Show solution</summary>
# import sglang as sgl, json
# dispatch_schema = {
#     "type": "object",
#     "properties": {
#         "action": {"type": "string",
#                    "enum": ["search_docs", "open_ticket", "refund", "escalate"]},
#         "args": {
#             "oneOf": [
#                 {"type": "object",
#                  "properties": {"query": {"type": "string"}},
#                  "required": ["query"]},
#                 {"type": "object",
#                  "properties": {"subject": {"type": "string"},
#                                 "priority": {"type": "string",
#                                              "enum": ["low", "med", "high"]}},
#                  "required": ["subject", "priority"]},
#                 {"type": "object",
#                  "properties": {"order_id": {"type": "string"},
#                                 "amount": {"type": "number"}},
#                  "required": ["order_id", "amount"]},
#                 {"type": "object",
#                  "properties": {"reason": {"type": "string"}},
#                  "required": ["reason"]}
#             ]
#         }
#     },
#     "required": ["action", "args"]
# }
# @sgl.function
# def dispatch(s, query, budget):
#     s += sgl.system("You route user requests to exactly one support tool.")
#     s += sgl.user(query)
#     s += sgl.assistant(sgl.gen("decision",
#                                json_schema=dispatch_schema, max_tokens=budget))
#
# def safe_dispatch(query, first_budget=256):
#     for budget in (first_budget, first_budget * 2):
#         state = dispatch.run(query=query, budget=budget)
#         raw = state["decision"]
#         try:
#             return json.loads(raw), None
#         except json.JSONDecodeError as err:
#             # FSM guarantees validity, so a decode error means truncation.
#             if budget == first_budget * 2:
#                 return None, "still_truncated_after_doubling_budget: " + str(err)
#             continue   # retry once with double budget
#     return None, "unreachable"
#
# decision, err = safe_dispatch(
#     "My order ORD-5521 was charged twice for $129.99, fix it please.")
# if err:
#     print("ERROR:", err)
# else:
#     print(decision["action"], decision["args"])
# # Expected: refund {'order_id': 'ORD-5521', 'amount': 129.99}
#
# # Why this works: the enum on "action" restricts the tool name to four exact
# # strings, and the oneOf on "args" makes the FSM switch sub-grammar based on
# # which branch's required keys the model starts emitting. Because each branch
# # has a distinct required key (query / subject / order_id / reason), the FSM
# # can disambiguate after the first key token, so the model cannot mix shapes.
# # The retry loop handles the one structural failure mode — truncation — by
# # doubling the budget; a second failure is reported as a real error rather
# # than blamed on the model. Line by line: (1) the enum fixes the tool name,
# # (2) oneOf gives four alternative object schemas for args, (3) dispatch
# # takes budget as a parameter so the retry can change it, (4) safe_dispatch
# # tries 256 then 512 tokens, (5) on JSONDecodeError it attributes the cause
# # to truncation and retries, (6) the final print shows the chosen action and
# # its correctly-shaped args.
# # </details>

# =============================================================================
# SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
# =============================================================================
#
# PITFALL 1 — Output truncated and json.loads raises.
#   Symptom: JSONDecodeError on the generated string.
#   Cause: max_tokens too small for the schema; the FSM kept the partial valid
#          but the object never closed.
#   Fix: raise max_tokens to comfortably exceed the largest valid instance.
#        if len(raw) > 0 and not raw.rstrip().endswith("}"):
#            raw = raw + '"' if raw.rstrip().endswith(':') else raw   # no — do NOT repair
#        # Correct fix: re-run with more tokens, never hand-patch the string.
#
# PITFALL 2 — Fields present but empty ("vendor": "").
#   Symptom: parses fine, but values are empty strings or zeros.
#   Cause: the schema only enforces SHAPE, not content; a weak prompt lets the
#          model fill the easiest valid value.
#   Fix: strengthen the prompt (see Card 23). Put the field names and the
#        expected source in the prompt, e.g. "vendor = the company that sent
#        the invoice". The schema fixes type; the prompt fixes value.
#
# PITFALL 3 — "enum" silently coerced or ignored.
#   Symptom: a field declared {"type":"string","enum":["USD","EUR"]} comes
#            back as "usd" or "Dollars".
#   Cause: you built the dict with a typo ("Enum" vs "enum") or attached the
#          enum to the wrong nesting level. JSON Schema keys are case-sensitive.
#   Fix: confirm the enum sits inside the property dict, key lower-case "enum":
#        "currency": {"type": "string", "enum": ["USD", "EUR", "GBP"]}
#
# PITFALL 4 — Boolean vs string confusion.
#   Symptom: {"in_stock": "true"} instead of {"in_stock": true}.
#   Cause: property typed as "string" when it should be "boolean"; or the
#          model emits the word true and the FSM, forced to a string, wraps it
#          in quotes.
#   Fix: type the field as "boolean": {"type": "boolean"}. The FSM then only
#        allows the bare tokens true / false, never quoted.
#
# PITFALL 5 — Combining json_schema with regex/ebnf on the same gen call.
#   Symptom: ValueError or unexpected output shape.
#   Cause: sgl.gen accepts AT MOST ONE constraint. Passing two is undefined.
#   Fix: pick one. For an object use json_schema; for a flat format (date,
#        phone) use regex; for a custom grammar use ebnf. Never combine.
#
# PITFALL 6 — Forgetting required means "must be present", not "non-empty".
#   Symptom: a required string field is present but "".
#   Cause: "required" only forces the KEY to exist with a value of the right
#          type; an empty string is a valid string.
#   Fix: add "minLength": 1 to the property if emptiness must be forbidden:
#        "vendor": {"type": "string", "minLength": 1}
#
# DEBUGGING CHECKLIST:
#   1. Does json.loads(raw) succeed? If no -> raise max_tokens (truncation).
#   2. Are all required keys present? If no -> check the "required" array.
#   3. Are values populated (not "" / 0)? If no -> strengthen the prompt.
#   4. Does an enum field hold only allowed values? If no -> check enum casing
#      and that it is nested inside the property, not at the top level.
#   5. Did you pass more than one of json_schema/regex/ebnf? If yes -> keep one.

# =============================================================================
# SECTION 8 — CHEAT SHEET
# =============================================================================
#
# sgl.gen("name", json_schema=schema_dict)        # constrain output to schema
# sgl.gen("name", json_schema=schema, max_tokens=N)  # always set max_tokens
#
# Schema skeleton:
#   {"type": "object",
#    "properties": {"k": {"type": "string"|"integer"|"number"|"boolean"}},
#    "required": ["k"]}
# Nested object:    put a full {"type":"object",...} as a property value.
# Array:            {"type":"array","minItems":1,"items":{<per-element schema>}}
# Enum:             {"type":"string","enum":["a","b"]}
# Optional field:   list in "properties", omit from "required".
# Non-empty string: {"type":"string","minLength":1}
# One of N shapes:  {"oneOf":[{schema_a},{schema_b}]}
#
# Constraint backends (pick ONE per gen):
#   json_schema -> object/array shapes        (this card)
#   regex       -> flat string format         (dates, phone, ids)
#   ebnf        -> custom grammar             (DSLs, code)
#
# One FSM compile per program; per-token cost is a logits mask (flat in schema
# size). The constraint fixes STRUCTURE; the prompt fixes CONTENT.
#
# Failure modes (only two):
#   truncation  -> raise max_tokens, never hand-repair the string.
#   empty value -> strengthen the prompt, or add minLength / minItems.

# =============================================================================
# SECTION 9 — WHAT TO LEARN NEXT
# =============================================================================
#
# - Regex constraints (sgl.gen(..., regex=...)): enforce flat string formats
#   like ISO dates, phone numbers, and SKU patterns without a full object.
# - EBNF grammar constraints (sgl.gen(..., ebnf=...)): define a custom grammar
#   for DSLs, calculator expressions, or restricted code generation.
# - FSM compression / structured-output performance: how SGLang merges shared
#   prefixes across requests with the same schema to cut per-token overhead.
# - Pydantic integration: derive the json_schema from a Pydantic model with
#   model.model_json_schema() so your schema and your Python types stay in sync.
# - Prompt quality for structured outputs (Card 23): pairing the schema with a
#   well-seeded prompt so fields carry real values instead of empty strings.

# =============================================================================
# (End of card — no closing marker in shipped docs; this comment is dev-only.)
# =============================================================================
