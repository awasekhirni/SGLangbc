#!/usr/bin/env python3
# =============================================================================
# CARD 49 — SGLang Anthropic-Compatible API
# Category: Advanced Features - Anthropic Compatibility
# Skill Level: Intermediate
# Maturity: Emerging
# Reference: https://docs.sglang.io/
# =============================================================================
# This file is a runnable Python client for the SGLang Anthropic-compatible
# API. SGLang can speak the Anthropic Messages API format (including tool use
# and reasoning parsers) so Claude-style clients can drive open models.

# =============================================================================
# SECTION 1 — WHAT IS THE ANTHROPIC-COMPATIBLE API? (ELI5)
# =============================================================================
#
# Picture a hotel whose front desk speaks many languages. A guest who only
# speaks French walks in, asks for the breakfast time in French, and the desk
# answers in perfect French. Behind the desk, a translator silently turns the
# French into the hotel internal language and back again, so the guest never
# notices the staff actually speak something else.
#
# The French-speaking guest is an Anthropic SDK client (code written for the
# Claude API). The hotel staff are SGLang serving an open model like
# Qwen2.5-7B-Instruct. The translator is the Anthropic-compatible endpoint:
# it accepts Anthropic-style messages.create requests, the Anthropic tools
# schema, and tool_use blocks, and maps them onto the same SGLang engine that
# also serves the OpenAI format. From the client side nothing changes except
# the base_url.
#
# This matters when an application was already written against the Claude API
# (using the Anthropic Python SDK, the messages format, and tool_use blocks)
# and you want to move it to self-hosted open models without rewriting every
# request. The Anthropic schema also differs from OpenAI: tools are listed at
# the top level, results come back as structured content blocks of type
# "tool_use", and you reply with content blocks of type "tool_result".
#
# So in code, that means: launch SGLang with a tool-call parser if you need
# tool use, then point an Anthropic-style client at the SGLang base_url and
# call messages.create with the Anthropic tools schema.

# =============================================================================
# SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
# =============================================================================
#
# Applications built on the Anthropic API use a specific message and tool
# format that differs from OpenAI: messages carry a list of content blocks,
# tools live at the top level (not inside a chat call), and tool results are
# "tool_result" blocks rather than a separate "tool" role. Porting such an app
# to an open model used to mean rewriting every request and response handler.
#
# BEFORE — an Anthropic-SDK app hardcoded to api.anthropic.com; switching to a
# self-hosted open model means rewriting all calls to the OpenAI shape:

# from anthropic import Anthropic
# client = Anthropic()  # defaults to https://api.anthropic.com
# resp = client.messages.create(
#     model="claude-3-5-sonnet-20241022",
#     max_tokens=256,
#     messages=[{"role": "user", "content": "What is my account balance?"}],
# )
# # To move to a self-hosted open model you must rewrite to OpenAI format:
# #   client = OpenAI(base_url=...); client.chat.completions.create(...)
# #   rewrite tool_use blocks to tool_calls, tool_result to role:"tool", etc.
# # Every call site and every response parser changes.

# AFTER — point the same Anthropic client at SGLang; the request and response
# shapes stay identical, only the base_url and model change:

# client = Anthropic(base_url="http://localhost:30000")
# resp = client.messages.create(
#     model="Qwen/Qwen2.5-7B-Instruct",
#     max_tokens=256,
#     messages=[{"role": "user", "content": "What is my account balance?"}],
#     tools=[...],
# )
# # tool_use blocks arrive exactly as the Anthropic SDK expects; the app code
# # is unchanged.

# What improved: an existing Anthropic-SDK application ports to self-hosted
# open models with a one-line base_url change, keeping the messages format,
# the tools schema, and the tool_use/tool_result block handling intact.

# =============================================================================
# SECTION 3 — CORE MENTAL MODEL
# =============================================================================
#
# - SGLang exposes the Anthropic Messages API on the same HTTP server that
#   serves the OpenAI format; the client just hits the Anthropic-style path
#   with Anthropic-shaped JSON.
# - messages.create takes a list of messages; each message content can be a
#   plain string OR a list of typed blocks (text, tool_use, tool_result).
# - tools are declared at the top level of the request (not nested under a
#   chat call) using the Anthropic input_schema format.
# - When the model wants to call a tool, the response content list includes a
#   block of type "tool_use" with an id, a name, and a parsed input dict.
# - You reply by appending a user-role message whose content is a
#   {"type":"tool_result","tool_use_id":...,"content":...} block, then call
#   messages.create again so the model can use the result.
# - Tool-use parsing is powered server-side by --tool-call-parser (the same
#   parsers as the OpenAI path: llama3, qwen, gemma4, ...), so model coverage
#   matches the OpenAI-compatible tool calling card.
#
# The round-trip in Anthropic shape:
#
#   messages.create(tools=[...]) -> resp.content = [TextBlock, ToolUseBlock]
#        |
#        v
#   extract tool_use: {id, name, input}
#        |
#        v
#   execute the function with input
#        |
#        v
#   messages += [{role:"user", content:[{"type":"tool_result",
#                                        "tool_use_id":id, "content":result}]}]
#        |
#        v
#   messages.create() -> final text answer grounded in the result
#
# Common misconceptions:
# - "SGLang hosts Claude." No. SGLang serves OPEN models (Qwen, Llama, Gemma)
#   behind an Anthropic-shaped API. You bring the open model.
# - "The OpenAI and Anthropic schemas are interchangeable." No. Anthropic uses
#   content blocks and tool_use/tool_result; OpenAI uses tool_calls and a
#   "tool" role. Mixing them per-request breaks.
# - "Tool use works without a parser." No. The model emits text in its trained
#   tool-call format; SGLang needs --tool-call-parser to convert it to
#   tool_use blocks. Without it, tool_use blocks never appear.

# =============================================================================
# SECTION 4 — APPLICATION SCENARIOS
# =============================================================================

# ---------------------------------------------------------------------------
# Scenario 4A — Migrate a banking chatbot from Claude to a self-hosted Qwen
# Problem: Meridian Bank built a balance-inquiry chatbot on the Anthropic API.
# Data residency rules now require self-hosting. They want to keep the existing
# Anthropic-SDK code and only change where it points.
# Why this fits: SGLang speaks the Anthropic Messages format, so the existing
# client code keeps working against a self-hosted open model.
# ---------------------------------------------------------------------------

# Launch the server (run in a shell):
#   python -m sglang.launch_server \
#     --model-path Qwen/Qwen2.5-7B-Instruct \
#     --host 127.0.0.1 --port 30000

from anthropic import Anthropic

# Point the Anthropic SDK at the local SGLang server. The api_key is required
# by the SDK constructor but unused by SGLang unless --api-key is set.
client = Anthropic(base_url="http://localhost:30000", api_key="sglang-local")

resp = client.messages.create(
    model="Qwen/Qwen2.5-7B-Instruct",
    max_tokens=256,
    messages=[{"role": "user", "content": "Explain in one sentence how a savings account APR works."}],
)
# resp.content is a list of typed blocks; the first is usually text.
print(resp.content[0].text)
# Expected output (abridged):
#   A savings account APR is the yearly interest rate the bank pays on your
#   balance, expressed as a percentage.

# ---------------------------------------------------------------------------
# Scenario 4B — Tool use with the Anthropic tools schema (account balance)
# Problem: Meridian Bank's chatbot must call get_account_balance(account_id)
# for live data. The original code used Anthropic tool_use blocks; they want to
# keep that exact shape on the self-hosted model.
# Why this fits: SGLang returns tool_use blocks in the Anthropic format when
# launched with the right --tool-call-parser, so the existing block-handling
# code is unchanged.
# ---------------------------------------------------------------------------

# Launch with a parser matching the model family (Qwen):
#   python -m sglang.launch_server \
#     --model-path Qwen/Qwen2.5-7B-Instruct \
#     --tool-call-parser qwen \
#     --host 127.0.0.1 --port 30000

import json

client = Anthropic(base_url="http://localhost:30000", api_key="sglang-local")

def get_account_balance(account_id: str) -> dict:
    # Real impl would query the core banking system; here a deterministic stub.
    ledger = {"ACCT-1001": 4820.55, "ACCT-1002": 12990.00}
    return {"account_id": account_id, "balance_usd": ledger.get(account_id, 0.0)}

# Anthropic tools schema uses input_schema (JSON schema) instead of parameters.
tools_balance = [{
    "name": "get_account_balance",
    "description": "Get the current USD balance for a bank account id.",
    "input_schema": {
        "type": "object",
        "properties": {"account_id": {"type": "string"}},
        "required": ["account_id"],
    },
}]

def run_balance_bot(question: str) -> str:
    messages = [{"role": "user", "content": question}]
    resp = client.messages.create(
        model="Qwen/Qwen2.5-7B-Instruct", max_tokens=512,
        messages=messages, tools=tools_balance,
    )
    # Collect tool_use blocks from the response content list.
    tool_uses = [b for b in resp.content if b.type == "tool_use"]
    if not tool_uses:
        # No tool call: return the text the model produced directly.
        return "".join(b.text for b in resp.content if b.type == "text")
    # Append the assistant turn (with its tool_use blocks) to the history.
    messages.append({"role": "assistant", "content": resp.content})
    for tu in tool_uses:
        result = get_account_balance(**tu.input)
        # Reply with a tool_result block tied back by tool_use_id.
        messages.append({"role": "user", "content": [{
            "type": "tool_result", "tool_use_id": tu.id,
            "content": json.dumps(result),
        }]})
    resp2 = client.messages.create(
        model="Qwen/Qwen2.5-7B-Instruct", max_tokens=512, messages=messages,
    )
    return "".join(b.text for b in resp2.content if b.type == "text")

print(run_balance_bot("What is the balance of account ACCT-1002 right now?"))
# Expected output (abridged):
#   The balance of account ACCT-1002 is $12,990.00 USD.

# ---------------------------------------------------------------------------
# Scenario 4C — Loan payment calculator using a structured tool
# Problem: Atlas Credit wants a chatbot that computes monthly loan payments.
# It must call calculate_loan_payment(principal, annual_rate, months) and
# return a dollar figure. The original Anthropic-SDK code already exists.
# Why this fits: the Anthropic input_schema forces the model to produce
# validated numeric arguments; the result flows back as a tool_result block.
# ---------------------------------------------------------------------------

def calculate_loan_payment(principal: float, annual_rate: float, months: int) -> dict:
    # Standard amortized monthly payment formula.
    r = annual_rate / 12 / 100
    if r == 0:
        payment = principal / months
    else:
        payment = principal * r / (1 - (1 + r) ** (-months))
    return {"monthly_payment_usd": round(payment, 2),
            "principal": principal, "months": months}

tools_loan = [{
    "name": "calculate_loan_payment",
    "description": "Compute the fixed monthly payment for an amortized loan.",
    "input_schema": {
        "type": "object",
        "properties": {
            "principal": {"type": "number", "description": "Loan amount in USD"},
            "annual_rate": {"type": "number", "description": "Annual interest rate in percent"},
            "months": {"type": "integer", "description": "Loan term in months"},
        },
        "required": ["principal", "annual_rate", "months"],
    },
}]

def run_loan_bot(question: str) -> str:
    messages = [{"role": "user", "content": question}]
    resp = client.messages.create(
        model="Qwen/Qwen2.5-7B-Instruct", max_tokens=512,
        messages=messages, tools=tools_loan,
    )
    tool_uses = [b for b in resp.content if b.type == "tool_use"]
    if not tool_uses:
        return "".join(b.text for b in resp.content if b.type == "text")
    messages.append({"role": "assistant", "content": resp.content})
    for tu in tool_uses:
        result = calculate_loan_payment(**tu.input)
        messages.append({"role": "user", "content": [{
            "type": "tool_result", "tool_use_id": tu.id,
            "content": json.dumps(result),
        }]})
    resp2 = client.messages.create(
        model="Qwen/Qwen2.5-7B-Instruct", max_tokens=512, messages=messages,
    )
    return "".join(b.text for b in resp2.content if b.type == "text")

print(run_loan_bot("What is the monthly payment for a $25000 loan at 7.5% APR over 60 months?"))
# Expected output (abridged):
#   The monthly payment is about $500.94 USD for that loan.

# =============================================================================
# SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
# =============================================================================

# ---------------------------------------------------------------------------
# STEP 1 — Minimal: a plain messages.create call (no tools)
# ---------------------------------------------------------------------------
# What this does: starts the server, sends one user message, prints the text
# block from the response. Establishes the base_url swap.

import subprocess, time, requests

def start_server(parser: str, port: int) -> subprocess.Popen:
    args = ["python", "-m", "sglang.launch_server",
            "--model-path", "Qwen/Qwen2.5-7B-Instruct",
            "--host", "127.0.0.1", "--port", str(port)]
    if parser:
        args += ["--tool-call-parser", parser]
    proc = subprocess.Popen(args)
    for _ in range(120):
        try:
            if requests.get(f"http://127.0.0.1:{port}/health", timeout=2).status_code == 200:
                return proc
        except Exception:
            pass
        time.sleep(1)
    proc.terminate()
    raise RuntimeError("server did not become healthy")

proc = start_server("", 8010)
client = Anthropic(base_url="http://localhost:8010", api_key="sglang-local")
resp = client.messages.create(
    model="Qwen/Qwen2.5-7B-Instruct", max_tokens=128,
    messages=[{"role": "user", "content": "In one sentence, what is compound interest?"}],
)
print(resp.content[0].text)
proc.terminate()
# What changed: nothing extra; this is the baseline Anthropic-shaped call.
# Run + expected: a one-sentence definition of compound interest.
# Predict before you run: does resp.content come back as a string? No. It is a
# list of typed blocks; index [0] and read .text to get the prose.

# ---------------------------------------------------------------------------
# STEP 2 — Edge A: no tool_use blocks when the model can answer directly
# ---------------------------------------------------------------------------
# What changed: we pass tools but ask a question the model answers from
# knowledge, so resp.content has only a text block and no tool_use.
# Why: tool calls are optional; your handler must treat tool_use as absent.

proc = start_server("qwen", 8011)
client = Anthropic(base_url="http://localhost:8011", api_key="sglang-local")
resp = client.messages.create(
    model="Qwen/Qwen2.5-7B-Instruct", max_tokens=128,
    messages=[{"role": "user", "content": "What does APR stand for?"}],
    tools=tools_balance,
)
tool_uses = [b for b in resp.content if b.type == "tool_use"]
print("tool_use count:", len(tool_uses))
print("".join(b.text for b in resp.content if b.type == "text"))
proc.terminate()
# Run + expected: "tool_use count: 0" then a definition of APR.
# Predict before you run: will the model call get_account_balance here? No;
# the question needs no live data, so the model answers in text.

# ---------------------------------------------------------------------------
# STEP 3 — Edge B: handle multiple tool_use blocks in one response
# ---------------------------------------------------------------------------
# What changed: the question asks for two balances, so the model may emit two
# tool_use blocks; we must execute each and reply with matching tool_result
# blocks in one user message.
# Why: the Anthropic format groups all tool results for a turn into one
# user-role message with several tool_result content blocks.

proc = start_server("qwen", 8012)
client = Anthropic(base_url="http://localhost:8012", api_key="sglang-local")
messages = [{"role": "user",
             "content": "Compare the balances of ACCT-1001 and ACCT-1002."}]
resp = client.messages.create(
    model="Qwen/Qwen2.5-7B-Instruct", max_tokens=512,
    messages=messages, tools=tools_balance,
)
tool_uses = [b for b in resp.content if b.type == "tool_use"]
print("tool_use count:", len(tool_uses))
messages.append({"role": "assistant", "content": resp.content})
# Build one user message carrying every tool_result block for this turn.
results = []
for tu in tool_uses:
    result = get_account_balance(**tu.input)
    results.append({"type": "tool_result", "tool_use_id": tu.id,
                    "content": json.dumps(result)})
messages.append({"role": "user", "content": results})
resp2 = client.messages.create(
    model="Qwen/Qwen2.5-7B-Instruct", max_tokens=512, messages=messages,
)
print("".join(b.text for b in resp2.content if b.type == "text"))
proc.terminate()
# Run + expected: "tool_use count: 2", then a comparison citing both balances.
# Predict before you run: what if you send each tool_result in a separate user
# message? The API expects them grouped; splitting can cause a 400.

# ---------------------------------------------------------------------------
# STEP 4 — Harden: validate tool input and cap the loop
# ---------------------------------------------------------------------------
# What changed: we validate each tool_use input against required fields,
# return an error string for bad/unknown tools, and cap turns so a stuck model
# cannot loop forever.
# Why: production models occasionally emit malformed input or re-call.

proc = start_server("qwen", 8013)
client = Anthropic(base_url="http://localhost:8013", api_key="sglang-local")
registry = {"get_account_balance": get_account_balance,
            "calculate_loan_payment": calculate_loan_payment}
required = {"get_account_balance": ["account_id"],
            "calculate_loan_payment": ["principal", "annual_rate", "months"]}
all_tools = tools_balance + tools_loan

def safe_run(tu):
    name = tu.name
    if name not in registry:
        return json.dumps({"error": f"unknown tool {name}"})
    inp = dict(tu.input)
    missing = [k for k in required[name] if k not in inp]
    if missing:
        return json.dumps({"error": f"missing fields: {missing}"})
    try:
        return json.dumps(registry[name](**inp))
    except TypeError as e:
        return json.dumps({"error": f"wrong field types: {e}"})

messages = [{"role": "user", "content": "What is the balance of ACCT-1001?"}]
final = None
for _ in range(4):
    resp = client.messages.create(
        model="Qwen/Qwen2.5-7B-Instruct", max_tokens=512,
        messages=messages, tools=all_tools,
    )
    tool_uses = [b for b in resp.content if b.type == "tool_use"]
    if not tool_uses:
        final = "".join(b.text for b in resp.content if b.type == "text")
        break
    messages.append({"role": "assistant", "content": resp.content})
    results = []
    for tu in tool_uses:
        results.append({"type": "tool_result", "tool_use_id": tu.id,
                        "content": safe_run(tu)})
    messages.append({"role": "user", "content": results})
print(final if final else "could not complete")
proc.terminate()
# Run + expected: a grounded balance answer, or "could not complete".
# Predict before you run: if the model omits account_id, what happens? The
# safe_run returns a missing-fields error as the tool_result; the model gets a
# chance to correct on the next turn instead of crashing the app.

# =============================================================================
# SECTION 6 — EXERCISES (EXACTLY 3) + SOLUTIONS
# =============================================================================
#
# EXERCISE 1 (EASY) — Send a plain message and read the text block
# Title: Ask a self-hosted Qwen a question via the Anthropic SDK
# Problem: Launch SGLang with Qwen2.5-7B-Instruct, point an Anthropic client
# at it, ask "What is a routing number?" and print the text from the response.
# Acceptance criteria: the printed text answers the question and you access it
# via resp.content[0].text (not a bare string).
#
# Starter code:
#
# from anthropic import Anthropic
# client = Anthropic(base_url="http://localhost:30000", api_key="sglang-local")
# # TODO: call messages.create with one user message
# # TODO: print the text block correctly
#
# # <details><summary>Hint</summary>
# # resp.content is a list of typed blocks. Filter or index for type == "text"
# # and read .text. model is the open model id, e.g. "Qwen/Qwen2.5-7B-Instruct".
# # </details>
#
# # <details><summary>Show solution</summary>
# from anthropic import Anthropic
# client = Anthropic(base_url="http://localhost:30000", api_key="sglang-local")
# resp = client.messages.create(
#     model="Qwen/Qwen2.5-7B-Instruct",
#     max_tokens=128,
#     messages=[{"role": "user", "content": "What is a bank routing number?"}],
# )
# text = "".join(b.text for b in resp.content if b.type == "text")
# print(text)
# # Why this works: SGLang serves the Anthropic Messages shape; the SDK returns
# # typed content blocks, and joining the text blocks yields the prose answer.
# # Expected output: a one-or-two-sentence definition of a routing number.
# # </details>
#
# EXERCISE 2 (MEDIUM) — Complete a tool_use round-trip
# Title: Call get_account_balance and return the grounded answer
# Problem: Launch SGLang with --tool-call-parser qwen. Define the
# get_account_balance tool in Anthropic input_schema form. Ask for the balance
# of ACCT-1001, execute the tool_use block the model returns, reply with a
# tool_result block, and print the final text answer.
# Acceptance criteria: the final answer cites $4,820.55, and you appended the
# assistant turn (with its tool_use block) before the tool_result reply.
#
# Starter code:
#
# tools = [{
#     "name": "get_account_balance",
#     # TODO: description and input_schema with account_id
# }]
# def get_account_balance(account_id): ...  # returns {"balance_usd": ...}
# # TODO: messages.create with the question and tools
# # TODO: find tool_use blocks; if any, execute and append tool_result
# # TODO: call messages.create again and print final text
#
# # <details><summary>Hint</summary>
# # Tool_use blocks have .id, .name, and .input. Append the assistant turn as
# # {"role":"assistant","content":resp.content} so the history is consistent,
# # then a user message whose content is a list of tool_result dicts keyed by
# # tool_use_id.
# # </details>
#
# # <details><summary>Show solution</summary>
# import json
# from anthropic import Anthropic
# client = Anthropic(base_url="http://localhost:30000", api_key="sglang-local")
# def get_account_balance(account_id):
#     return {"account_id": account_id, "balance_usd": 4820.55}
# tools = [{
#     "name": "get_account_balance",
#     "description": "Get the USD balance for a bank account id.",
#     "input_schema": {"type": "object",
#                      "properties": {"account_id": {"type": "string"}},
#                      "required": ["account_id"]},
# }]
# messages = [{"role": "user", "content": "What is the balance of ACCT-1001?"}]
# resp = client.messages.create(model="Qwen/Qwen2.5-7B-Instruct", max_tokens=512,
#                               messages=messages, tools=tools)
# tool_uses = [b for b in resp.content if b.type == "tool_use"]
# messages.append({"role": "assistant", "content": resp.content})
# results = []
# for tu in tool_uses:
#     results.append({"type": "tool_result", "tool_use_id": tu.id,
#                     "content": json.dumps(get_account_balance(**tu.input))})
# messages.append({"role": "user", "content": results})
# resp2 = client.messages.create(model="Qwen/Qwen2.5-7B-Instruct", max_tokens=512,
#                                messages=messages)
# print("".join(b.text for b in resp2.content if b.type == "text"))
# # Why this works: the assistant turn (with its tool_use block) is preserved
# # in history so the model can match tool_result blocks back by id; the second
# # call grounds the final answer in the returned balance.
# # Expected output: a sentence citing $4,820.55 as the ACCT-1001 balance.
# # </details>
#
# EXERCISE 3 (CHALLENGING) — Migrate an OpenAI-shaped tool app to Anthropic
# Title: Port a multi-tool loan/balance agent from OpenAI format to Anthropic
# Problem: An existing app uses OpenAI tool_calls and a "tool" role. Rewrite it
# to the Anthropic tool_use/tool_result block format against SGLang, supporting
# BOTH get_account_balance and calculate_loan_payment, with a 4-turn cap and
# defensive input validation. Edge case: the model may emit a tool name that is
# not registered; surface a clear error as the tool_result instead of crashing.
# Acceptance criteria: a balance question and a loan question both return
# grounded answers; an unknown tool name yields an error tool_result, not an
# exception; the loop never exceeds 4 turns.
#
# Starter code:
#
# registry = {"get_account_balance": ..., "calculate_loan_payment": ...}
# tools = [ # both tools in input_schema form ]
# # TODO: Anthropic-shaped loop, max 4 turns
# # TODO: handle unknown tool name with an error tool_result
# # TODO: validate required fields before calling
#
# # <details><summary>Hint</summary>
# # Convert OpenAI "parameters" to Anthropic "input_schema" (same JSON schema).
# # In the loop, group ALL tool_result blocks for a turn into one user message.
# # Wrap each function call in try/except TypeError for type mismatches.
# # </details>
#
# # <details><summary>Show solution</summary>
# import json
# from anthropic import Anthropic
# client = Anthropic(base_url="http://localhost:30000", api_key="sglang-local")
# MODEL = "Qwen/Qwen2.5-7B-Instruct"
# def get_account_balance(account_id):
#     return {"account_id": account_id, "balance_usd": 4820.55}
# def calculate_loan_payment(principal, annual_rate, months):
#     r = annual_rate / 12 / 100
#     payment = principal * r / (1 - (1 + r) ** (-months)) if r else principal / months
#     return {"monthly_payment_usd": round(payment, 2)}
# registry = {"get_account_balance": get_account_balance,
#             "calculate_loan_payment": calculate_loan_payment}
# required = {"get_account_balance": ["account_id"],
#             "calculate_loan_payment": ["principal", "annual_rate", "months"]}
# tools = [
#     {"name": "get_account_balance", "description": "Get the USD balance for an account id.",
#      "input_schema": {"type": "object",
#                       "properties": {"account_id": {"type": "string"}},
#                       "required": ["account_id"]}},
#     {"name": "calculate_loan_payment", "description": "Compute the monthly payment for a loan.",
#      "input_schema": {"type": "object",
#                       "properties": {"principal": {"type": "number"},
#                                      "annual_rate": {"type": "number"},
#                                      "months": {"type": "integer"}},
#                       "required": ["principal", "annual_rate", "months"]}},
# ]
# def run(question):
#     messages = [{"role": "user", "content": question}]
#     for _ in range(4):
#         resp = client.messages.create(model=MODEL, max_tokens=512,
#                                       messages=messages, tools=tools)
#         tool_uses = [b for b in resp.content if b.type == "tool_use"]
#         if not tool_uses:
#             return "".join(b.text for b in resp.content if b.type == "text")
#         messages.append({"role": "assistant", "content": resp.content})
#         results = []
#         for tu in tool_uses:
#             if tu.name not in registry:
#                 results.append({"type": "tool_result", "tool_use_id": tu.id,
#                                 "content": json.dumps({"error": f"unknown tool {tu.name}"})})
#                 continue
#             inp = dict(tu.input)
#             missing = [k for k in required[tu.name] if k not in inp]
#             if missing:
#                 results.append({"type": "tool_result", "tool_use_id": tu.id,
#                                 "content": json.dumps({"error": f"missing {missing}"})})
#                 continue
#             try:
#                 results.append({"type": "tool_result", "tool_use_id": tu.id,
#                                 "content": json.dumps(registry[tu.name](**inp))})
#             except TypeError as e:
#                 results.append({"type": "tool_result", "tool_use_id": tu.id,
#                                 "content": json.dumps({"error": str(e)})})
#         messages.append({"role": "user", "content": results})
#     return "could not complete"
# print(run("What is the balance of ACCT-1001?"))
# print(run("Monthly payment for a $25000 loan at 7.5% APR over 60 months?"))
# # Why this works: both tools share one Anthropic-shaped loop; unknown tool
# # names and missing/wrong fields become error tool_result blocks so the model
# # can self-correct instead of crashing the app; the 4-turn cap prevents
# # infinite re-calling. Porting from OpenAI only changed the schema key name
# # (parameters -> input_schema) and the result block shape (tool_result with
# # tool_use_id instead of role:"tool" with tool_call_id).
# # Expected output: a balance answer citing $4,820.55 and a loan answer citing
# # about $500.94, or a clean "could not complete" if the model never converges.
# # </details>

# =============================================================================
# SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
# =============================================================================
#
# PITFALL 1 — No tool_use blocks ever appear
# Symptom: resp.content has only text blocks, tools are ignored.
# Cause: the server was launched without --tool-call-parser, or the parser does
# not match the model (qwen parser on a Llama model).
# Fix: launch with the parser matching the model family.
#   python -m sglang.launch_server --model-path Qwen/Qwen2.5-7B-Instruct --tool-call-parser qwen
#
# PITFALL 2 — 400 error "tool_result without matching tool_use"
# Symptom: the second messages.create call returns a validation 400.
# Cause: you did not append the assistant turn (with its tool_use block) before
# the tool_result, or the tool_use_id does not match.
# Fix: append the full assistant turn, then group tool_result blocks with
# matching tool_use_id values.
#   messages.append({"role":"assistant","content":resp.content})
#   messages.append({"role":"user","content":[{"type":"tool_result","tool_use_id":tu.id,...}]})
#
# PITFALL 3 — AttributeError: 'str' has no attribute 'text'
# Symptom: crash when reading the response.
# Cause: you treated resp.content as a string; it is a list of typed blocks.
# Fix: index or filter for type == "text" and read .text.
#   text = "".join(b.text for b in resp.content if b.type == "text")
#
# PITFALL 4 — Tool input parsed as a string instead of a dict
# Symptom: TypeError when unpacking tu.input into the function.
# Cause: assuming input is JSON text; in the Anthropic SDK it is already a dict.
# Fix: pass tu.input directly as kwargs (do not json.loads it).
#   result = get_account_balance(**tu.input)
#
# PITFALL 5 — Splitting tool_result blocks across multiple user messages
# Symptom: 400 error on a multi-tool turn.
# Cause: Anthropic expects all tool_result blocks for one assistant turn in a
# SINGLE user message.
# Fix: collect every tool_result into one list and append once.
#   messages.append({"role":"user","content":[r1, r2, ...]})
#
# DEBUGGING CHECKLIST:
# 1. Confirm base_url points at SGLang and the model is an open model id.
# 2. Confirm --tool-call-parser matches the model family when using tools.
# 3. Confirm you append the assistant turn before tool_result replies.
# 4. Confirm every tool_result has a tool_use_id matching a tool_use block.
# 5. Confirm you read resp.content as typed blocks, not a bare string.

# =============================================================================
# SECTION 8 — CHEAT SHEET
# =============================================================================
#
# Server launch (no tools):
#   python -m sglang.launch_server --model-path Qwen/Qwen2.5-7B-Instruct --port 30000
#
# Server launch (with tools):
#   python -m sglang.launch_server --model-path Qwen/Qwen2.5-7B-Instruct \
#     --tool-call-parser qwen --port 30000
#
# Client wiring (Anthropic SDK):
#   client = Anthropic(base_url="http://localhost:30000", api_key="sglang-local")
#
# Plain call:
#   resp = client.messages.create(model=MODEL, max_tokens=256,
#                                 messages=[{"role":"user","content":"..."}])
#   text = "".join(b.text for b in resp.content if b.type == "text")
#
# Tool schema (Anthropic uses input_schema, not parameters):
#   {"name":"get_account_balance","description":"...",
#    "input_schema":{"type":"object","properties":{...},"required":[...]}}
#
# Tool-use round-trip:
#   resp = messages.create(..., tools=[...])
#   tool_uses = [b for b in resp.content if b.type == "tool_use"]
#   messages.append({"role":"assistant","content":resp.content})
#   results = [{"type":"tool_result","tool_use_id":tu.id,"content":json.dumps(...)} for tu]
#   messages.append({"role":"user","content":results})
#   resp2 = messages.create(...)  # final grounded answer
#
# Key differences from OpenAI shape:
#   content blocks (text/tool_use/tool_result) vs role:"tool"
#   input_schema vs parameters
#   tool_use_id vs tool_call_id
#   group all tool_results in one user message

# =============================================================================
# SECTION 9 — WHAT TO LEARN NEXT
# =============================================================================
#
# - OpenAI-compatible tool calling (card 48): the sibling API; compare the two
#   schemas and decide which fits your existing client code.
# - --tool-call-parser selection: the parsers (llama3, qwen, gemma4) that make
#   both the OpenAI and Anthropic tool-use paths work across model families.
# - Reasoning parsers (--reasoning-parser): strip reasoning blocks from the
#   final content before you parse tool_use, for models that emit both.
# - Anthropic streaming and stop reasons: handle stop_reason "tool_use" vs
#   "end_turn" to know whether to execute a tool or finish the turn.
# - Structured outputs (json_schema/regex): a parser-free alternative when you
#   only need a fixed JSON shape and do not need function dispatch.
