#!/usr/bin/env python3
# =============================================================================
# CARD 48 — SGLang Tool Calling (OpenAI-Compatible)
# Category: Advanced Features - Tool Calling
# Skill Level: Intermediate
# Reference: https://docs.sglang.io/docs/advanced_features/tool_parser
# =============================================================================
# This file is a runnable Python client for the SGLang OpenAI-compatible tool
# calling API. The server launch command appears in comments and via
# subprocess so the whole flow is reproducible from one file.

# =============================================================================
# SECTION 1 — WHAT IS TOOL CALLING? (ELI5)
# =============================================================================
#
# Imagine a busy office manager who can write and reason but cannot leave the
# desk. Whenever a question needs live information, the manager does not guess.
# Instead the manager writes a precise note: "Page the accountant and ask for
# the Q3 revenue figure," then slides the note across the desk for you to act
# on. You walk to the accountant, bring the number back, and hand it to the
# manager, who now finishes the answer.
#
# The manager is the language model. The specialists are tools: real Python
# functions you define, such as get_stock_price(ticker) or
# schedule_meeting(time, attendees). When the model cannot answer from its
# training alone, it emits a structured tool call (the note) instead of
# free text. Your code reads that note, actually calls the function, and
# feeds the result back as a "tool" message. The model then produces the final
# reply with the real data in it.
#
# SGLang makes this work with open models (Llama, Qwen, Gemma) by attaching a
# tool-call parser to the server. The parser knows the exact text format the
# model was trained to emit (for example, the special tag format Llama-3 uses)
# and converts it into the same structured tool_calls objects the OpenAI API
# returns, so any OpenAI-style client works unchanged.
#
# So in code, that means: launch SGLang with --tool-call-parser matching your
# model, then drive a request -> tool_call -> execute -> result -> reply loop
# with the openai SDK pointed at SGLang.

# =============================================================================
# SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
# =============================================================================
#
# Without structured tool calling, the model has to be cajoled with prompt
# tricks into emitting "call function X with argument Y", and you then parse
# that free text with fragile regex. The model invents its own format, drops
# arguments, wraps output in prose, and breaks the moment you swap models.
#
# BEFORE — prompt-bribing the model and parsing prose with regex:

# prompt = (
#     "You can call get_weather(city). Reply ONLY as JSON like "
#     '{"tool":"get_weather","args":{"city":"London"}}. '
#     "What is the weather in London?"
# )
# resp = client.chat.completions.create(model=..., messages=[{"role":"user","content":prompt}])
# text = resp.choices[0].message.content
# # Model often returns: "Sure! Here is the call: ```json {...}```"
# # Now strip code fences, pray the JSON is valid, handle missing fields:
# import re, json
# m = re.search(r"\{.*\}", text)
# parsed = json.loads(m.group(0)) if m else {}
# city = parsed.get("args", {}).get("city")   # None if model forgot a field
# # One model swap and the regex misses; one missing key and you crash.

# AFTER — declare tools in OpenAI schema, let the parser return structured
# tool_calls; your code dispatches by name and validates arguments:

# tools = [{"type":"function","function":{"name":"get_weather","parameters":{
#     "type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]
# resp = client.chat.completions.create(
#     model=..., messages=[...], tools=tools, tool_choice="auto",
#     tool_call_parser hint handled server-side)
# for call in resp.choices[0].message.tool_calls:
#     args = json.loads(call.function.arguments)   # already validated JSON
#     result = get_weather(**args)
#     messages.append({"role":"tool","tool_call_id":call.id,"content":json.dumps(result)})
# # Model-agnostic: swap Llama for Qwen, only the --tool-call-parser changes.

# What improved: the model emits a guaranteed-parseable tool call, arguments
# arrive as validated JSON keyed by the schema, and the same client code works
# across Llama, Qwen, and Gemma with only the server-side parser flag changing.

# =============================================================================
# SECTION 3 — CORE MENTAL MODEL
# =============================================================================
#
# - A tool is a function described in JSON schema (name, description,
#   parameters). The schema is what the model sees; it never sees your code.
# - tool_choice controls behavior: "auto" lets the model decide, "none"
#   forbids calls, "required" forces at least one, or {"type":"function",
#   "function":{"name":"..."}} forces a specific tool.
# - The server-side --tool-call-parser converts the model raw text into the
#   structured tool_calls array. Each parser (llama3, qwen, gemma4, ...) knows
#   the tag/format that model was trained to emit. Wrong parser = no calls.
# - A tool call round has four legs: user message -> model tool_calls ->
#   your function execution -> tool message with the result -> final reply.
# - tool_call_id ties each result back to the specific call that requested it,
#   which matters when the model issues several calls in one turn.
#
# The round-trip:
#
#   user: "What is the weather in London and Paris?"
#        |
#        v
#   model -> tool_calls: [get_weather(London), get_weather(Paris)]
#        |
#        v
#   your code: dispatch each, collect results
#        |
#        v
#   messages += [{role:"tool", tool_call_id, content:result} for each]
#        |
#        v
#   model -> final answer using the two real weather readings
#
# Common misconceptions:
# - "The model calls the function itself." No. The model only emits a
#   structured request; YOUR code executes the real function and returns the
#   result. The model has no network or filesystem access.
# - "I need to write a parser in my client." No. SGLang parses server-side via
#   --tool-call-parser; the client receives ready-made tool_calls objects.
# - "tool_choice auto always calls a tool." No. If the model can answer from
#   its own knowledge, it returns plain text and tool_calls is None.

# =============================================================================
# SECTION 4 — APPLICATION SCENARIOS
# =============================================================================

# ---------------------------------------------------------------------------
# Scenario 4A — Financial assistant that fetches live stock prices
# Problem: Meridian Capital wants a chatbot that answers portfolio questions
# with real prices instead of hallucinated numbers. It must call
# get_stock_price(ticker) for any symbol the user names.
# Why this fits: tool calling keeps the model as the natural-language reasoner
# while a deterministic function supplies the authoritative numbers.
# ---------------------------------------------------------------------------

# Launch the server (run in a shell, or via subprocess as shown further down):
#   python -m sglang.launch_server \
#     --model-path meta-llama/Llama-3.1-8B-Instruct \
#     --tool-call-parser llama3 \
#     --host 127.0.0.1 --port 8000

import json
import os
from openai import OpenAI

# Point the OpenAI SDK at the local SGLang server. The API key is unused by
# SGLang unless --api-key is set, but the SDK requires a non-empty string.
client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="sglang-local")

# Real tool implementation (in production this hits a market data API).
def get_stock_price(ticker: str) -> dict:
    prices = {"AAPL": 189.42, "MSFT": 412.65, "NVDA": 880.15}
    price = prices.get(ticker.upper())
    if price is None:
        return {"ticker": ticker, "error": "unknown symbol"}
    return {"ticker": ticker.upper(), "price_usd": price}

# Tool description in OpenAI function schema. The model sees only this.
TOOLS_FINANCE = [{
    "type": "function",
    "function": {
        "name": "get_stock_price",
        "description": "Get the latest US dollar price for a stock ticker symbol.",
        "parameters": {
            "type": "object",
            "properties": {"ticker": {"type": "string", "description": "Symbol like AAPL"}},
            "required": ["ticker"],
        },
    },
}]

# Registry maps the tool name the model emits to the real function.
TOOL_REGISTRY = {"get_stock_price": get_stock_price}

def run_finance_assistant(question: str) -> str:
    messages = [{"role": "user", "content": question}]
    # First turn: let the model decide whether to call the tool.
    resp = client.chat.completions.create(
        model="meta-llama/Llama-3.1-8B-Instruct",
        messages=messages, tools=TOOLS_FINANCE, tool_choice="auto",
    )
    msg = resp.choices[0].message
    messages.append(msg)
    # If the model emitted tool calls, execute each and feed results back.
    if msg.tool_calls:
        for call in msg.tool_calls:
            args = json.loads(call.function.arguments)
            result = TOOL_REGISTRY[call.function.name](**args)
            messages.append({
                "role": "tool", "tool_call_id": call.id,
                "content": json.dumps(result),
            })
        # Second turn: model produces the final answer with real data.
        resp = client.chat.completions.create(
            model="meta-llama/Llama-3.1-8B-Instruct", messages=messages,
        )
        return resp.choices[0].message.content
    return msg.content

print(run_finance_assistant("What is NVDA trading at right now in USD?"))
# Expected output (abridged):
#   NVIDIA (NVDA) is currently trading at $880.15 USD.

# ---------------------------------------------------------------------------
# Scenario 4B — Travel planner that checks weather before recommending
# Problem: Coastline Tours lets customers ask "Should I pack a rain jacket for
# Lisbon this weekend?" The model must call get_weather(city) before advising.
# Why this fits: the recommendation depends on live data the model cannot know;
# the tool call guarantees the advice is grounded in a real reading.
# ---------------------------------------------------------------------------

def get_weather(city: str) -> dict:
    # In production this calls a real weather API; here a deterministic stub.
    table = {"Lisbon": {"temp_c": 17, "condition": "rain"},
             "Paris": {"temp_c": 12, "condition": "cloudy"},
             "Tokyo": {"temp_c": 21, "condition": "clear"}}
    return table.get(city, {"city": city, "error": "no data"})

TOOLS_TRAVEL = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}]

def run_travel_advisor(question: str) -> str:
    messages = [{"role": "user", "content": question}]
    resp = client.chat.completions.create(
        model="meta-llama/Llama-3.1-8B-Instruct",
        messages=messages, tools=TOOLS_TRAVEL, tool_choice="auto",
    )
    msg = resp.choices[0].message
    messages.append(msg)
    if msg.tool_calls:
        for call in msg.tool_calls:
            args = json.loads(call.function.arguments)
            # Dispatch through a local registry that knows get_weather.
            result = {"get_weather": get_weather}[call.function.name](**args)
            messages.append({"role": "tool", "tool_call_id": call.id,
                             "content": json.dumps(result)})
        resp = client.chat.completions.create(
            model="meta-llama/Llama-3.1-8B-Instruct", messages=messages,
        )
        return resp.choices[0].message.content
    return msg.content

print(run_travel_advisor("Should I pack a rain jacket for Lisbon this weekend?"))
# Expected output (abridged):
#   Yes, pack a rain jacket. Lisbon is 17C with rain this weekend.

# ---------------------------------------------------------------------------
# Scenario 4C — Calendar assistant that schedules a meeting
# Problem: Atlas Operations needs an assistant that, given a natural-language
# request, calls schedule_meeting(time, attendees, title) and confirms. The
# model must produce multiple structured fields from one sentence.
# Why this fits: the schema forces the model to extract time, attendees, and a
# title into validated JSON rather than free text, which the calendar API needs.
# ---------------------------------------------------------------------------

def schedule_meeting(time: str, attendees: list, title: str) -> dict:
    # Real impl would write to a calendar API; here we echo back confirmation.
    return {"status": "scheduled", "time": time,
            "attendees": attendees, "title": title}

TOOLS_CALENDAR = [{
    "type": "function",
    "function": {
        "name": "schedule_meeting",
        "description": "Schedule a meeting at a specific time with attendees.",
        "parameters": {
            "type": "object",
            "properties": {
                "time": {"type": "string", "description": "ISO 8601 like 2026-12-09T14:00"},
                "attendees": {"type": "array", "items": {"type": "string"}},
                "title": {"type": "string"},
            },
            "required": ["time", "attendees", "title"],
        },
    },
}]

def run_calendar_agent(question: str) -> str:
    messages = [{"role": "user", "content": question}]
    resp = client.chat.completions.create(
        model="meta-llama/Llama-3.1-8B-Instruct",
        messages=messages, tools=TOOLS_CALENDAR, tool_choice="required",
    )
    msg = resp.choices[0].message
    messages.append(msg)
    for call in msg.tool_calls:
        args = json.loads(call.function.arguments)
        result = schedule_meeting(**args)
        messages.append({"role": "tool", "tool_call_id": call.id,
                         "content": json.dumps(result)})
    resp = client.chat.completions.create(
        model="meta-llama/Llama-3.1-8B-Instruct", messages=messages,
    )
    return resp.choices[0].message.content

print(run_calendar_agent(
    "Book a 2pm meeting tomorrow (2026-12-09) with ana@atlas.com and li@atlas.com titled Q4 review."))
# Expected output (abridged):
#   Done. I scheduled "Q4 review" for 2026-12-09T14:00 with 2 attendees.

# =============================================================================
# SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
# =============================================================================

# ---------------------------------------------------------------------------
# STEP 1 — Minimal: one tool, one round-trip
# ---------------------------------------------------------------------------
# What this does: starts the server, declares one tool, asks one question,
# executes the returned call, and prints the final answer.

import subprocess, time, requests

def start_server(parser: str, port: int) -> subprocess.Popen:
    proc = subprocess.Popen([
        "python", "-m", "sglang.launch_server",
        "--model-path", "meta-llama/Llama-3.1-8B-Instruct",
        "--tool-call-parser", parser,
        "--host", "127.0.0.1", "--port", str(port),
    ])
    for _ in range(120):
        try:
            if requests.get(f"http://127.0.0.1:{port}/health", timeout=2).status_code == 200:
                return proc
        except Exception:
            pass
        time.sleep(1)
    proc.terminate()
    raise RuntimeError("server did not become healthy")

proc = start_server("llama3", 8010)
client = OpenAI(base_url="http://127.0.0.1:8010/v1", api_key="sglang-local")

def get_stock_price(ticker: str) -> dict:
    return {"ticker": ticker.upper(), "price_usd": 189.42}

tools = [{"type": "function", "function": {
    "name": "get_stock_price",
    "description": "Get the latest USD price for a stock ticker.",
    "parameters": {"type": "object",
                   "properties": {"ticker": {"type": "string"}},
                   "required": ["ticker"]}}}]

messages = [{"role": "user", "content": "What is the AAPL price in USD?"}]
r1 = client.chat.completions.create(model="meta-llama/Llama-3.1-8B-Instruct",
                                    messages=messages, tools=tools, tool_choice="auto")
messages.append(r1.choices[0].message)
for c in r1.choices[0].message.tool_calls:
    args = json.loads(c.function.arguments)
    messages.append({"role": "tool", "tool_call_id": c.id,
                     "content": json.dumps(get_stock_price(**args))})
r2 = client.chat.completions.create(model="meta-llama/Llama-3.1-8B-Instruct", messages=messages)
print(r2.choices[0].message.content)
proc.terminate()
# What changed: nothing extra; this is the canonical loop.
# Run + expected: a sentence stating AAPL is at $189.42.
# Predict before you run: if tool_choice were "none", would r1.tool_calls be
# set? No. The model would answer from memory (likely wrong) and skip the tool.

# ---------------------------------------------------------------------------
# STEP 2 — Edge A: model emits multiple tool calls in one turn
# ---------------------------------------------------------------------------
# What changed: the question mentions two symbols, so a good model emits two
# tool_calls in one response; we must execute ALL and append each with its
# own tool_call_id before the next turn.
# Why: many models batch parallel calls; handling only the first drops data.

proc = start_server("llama3", 8011)
client = OpenAI(base_url="http://127.0.0.1:8011/v1", api_key="sglang-local")
messages = [{"role": "user", "content": "Compare AAPL and NVDA prices in USD."}]
r1 = client.chat.completions.create(model="meta-llama/Llama-3.1-8B-Instruct",
                                    messages=messages, tools=tools, tool_choice="auto")
messages.append(r1.choices[0].message)
print("tool_calls count:", len(r1.choices[0].message.tool_calls or []))
for c in r1.choices[0].message.tool_calls:
    args = json.loads(c.function.arguments)
    messages.append({"role": "tool", "tool_call_id": c.id,
                     "content": json.dumps(get_stock_price(**args))})
r2 = client.chat.completions.create(model="meta-llama/Llama-3.1-8B-Instruct", messages=messages)
print(r2.choices[0].message.content)
proc.terminate()
# Run + expected: "tool_calls count: 2", then a comparison citing both prices.
# Predict before you run: what if you append only the first result? The second
# turn sees an unanswered tool_call and the model usually refuses or repeats.

# ---------------------------------------------------------------------------
# STEP 3 — Edge B: tool_choice="required" forces a call
# ---------------------------------------------------------------------------
# What changed: tool_choice="required" guarantees a tool call even when the
# question is vague. Useful when the workflow must ground in live data.
# Why: for grounding-sensitive apps you do not want the model answering from
# memory.

proc = start_server("llama3", 8012)
client = OpenAI(base_url="http://127.0.0.1:8012/v1", api_key="sglang-local")
messages = [{"role": "user", "content": "Tell me about Microsoft stock."}]
r1 = client.chat.completions.create(model="meta-llama/Llama-3.1-8B-Instruct",
                                    messages=messages, tools=tools, tool_choice="required")
assert r1.choices[0].message.tool_calls is not None, "required should force a call"
proc.terminate()
# Run + expected: tool_calls is non-None even though the question is open-ended.
# Predict before you run: will the model pick a reasonable ticker? Usually yes,
# it maps "Microsoft" to MSFT via the description, but you should still validate.

# ---------------------------------------------------------------------------
# STEP 4 — Harden: validate arguments defensively and cap turns
# ---------------------------------------------------------------------------
# What changed: we validate each call against the registry, catch bad JSON,
# and cap the loop so a model stuck re-calling cannot loop forever.
# Why: production models occasionally emit malformed arguments or re-call.

proc = start_server("llama3", 8013)
client = OpenAI(base_url="http://127.0.0.1:8013/v1", api_key="sglang-local")
registry = {"get_stock_price": get_stock_price}

def safe_call(call):
    name = call.function.name
    if name not in registry:
        return json.dumps({"error": f"unknown tool {name}"})
    try:
        args = json.loads(call.function.arguments)
    except Exception as e:
        return json.dumps({"error": f"bad arguments: {e}"})
    try:
        return json.dumps(registry[name](**args))
    except TypeError as e:
        return json.dumps({"error": f"wrong arguments: {e}"})

messages = [{"role": "user", "content": "What is the GOOGL price?"}]
for _ in range(3):  # cap turns to avoid infinite re-calling
    r = client.chat.completions.create(model="meta-llama/Llama-3.1-8B-Instruct",
                                       messages=messages, tools=tools, tool_choice="auto")
    msg = r.choices[0].message
    messages.append(msg)
    if not msg.tool_calls:
        break
    for c in msg.tool_calls:
        messages.append({"role": "tool", "tool_call_id": c.id, "content": safe_call(c)})
print(messages[-1].content if messages[-1].role == "assistant" else "no final reply")
proc.terminate()
# Run + expected: a grounded price answer, or a clean error string.
# Predict before you run: if the model emits a tool name not in the registry,
# what does the user see? The "unknown tool" JSON, not a crash.

# =============================================================================
# SECTION 6 — EXERCISES (EXACTLY 3) + SOLUTIONS
# =============================================================================
#
# EXERCISE 1 (EASY) — Add a second tool to the finance assistant
# Title: Add convert_currency(amount, to) alongside get_stock_price
# Problem: Extend the finance assistant so it can also convert a USD price to
# another currency. Register both tools, ask "What is NVDA in EUR?", and ensure
# the model can chain or choose the right tool.
# Acceptance criteria: the answer cites a converted EUR figure, and both tools
# appear in the TOOLS list.
#
# Starter code:
#
# def convert_currency(amount: float, to: str) -> dict:
#     # TODO: return {"amount": ..., "currency": to}
#     pass
#
# TOOLS = [
#     # TODO: get_stock_price definition
#     # TODO: convert_currency definition
# ]
# # TODO: run the round-trip for "What is NVDA in EUR?"
#
# # <details><summary>Hint</summary>
# # Add a second dict to TOOLS with name "convert_currency" and parameters
# # amount (number) and to (string). Put both functions in a registry dict and
# # dispatch by call.function.name. The model may call get_stock_price then
# # convert_currency in sequence; your loop must handle both turns.
# # </details>
#
# # <details><summary>Show solution</summary>
# def convert_currency(amount: float, to: str) -> dict:
#     rates = {"EUR": 0.92, "GBP": 0.79, "JPY": 151.0}
#     rate = rates.get(to.upper(), 1.0)
#     return {"amount": round(amount * rate, 2), "currency": to.upper()}
#
# TOOLS = [
#     {"type": "function", "function": {
#         "name": "get_stock_price",
#         "description": "Get the latest USD price for a stock ticker.",
#         "parameters": {"type": "object",
#                        "properties": {"ticker": {"type": "string"}},
#                        "required": ["ticker"]}}},
#     {"type": "function", "function": {
#         "name": "convert_currency",
#         "description": "Convert a USD amount to another currency.",
#         "parameters": {"type": "object",
#                        "properties": {"amount": {"type": "number"},
#                                       "to": {"type": "string"}},
#                        "required": ["amount", "to"]}}},
# ]
# registry = {"get_stock_price": get_stock_price, "convert_currency": convert_currency}
# messages = [{"role": "user", "content": "What is NVDA in EUR?"}]
# for _ in range(4):
#     r = client.chat.completions.create(model=MODEL, messages=messages,
#                                        tools=TOOLS, tool_choice="auto")
#     msg = r.choices[0].message
#     messages.append(msg)
#     if not msg.tool_calls:
#         break
#     for c in msg.tool_calls:
#         args = json.loads(c.function.arguments)
#         messages.append({"role": "tool", "tool_call_id": c.id,
#                          "content": json.dumps(registry[c.function.name](**args))})
# print(messages[-1].content)
# # Why this works: both tools are registered and described; the loop runs until
# # the model stops calling tools, so a chained price-then-convert flow
# # completes. Each result is tied back by tool_call_id.
# # Expected output: a sentence like "NVDA is about 809.74 EUR."
# # </details>
#
# EXERCISE 2 (MEDIUM) — Force a specific tool with tool_choice
# Title: Always call get_weather for any travel question
# Problem: A travel app must always ground answers in a live weather reading,
# even for chatty questions. Use tool_choice to force get_weather, then run the
# round-trip and confirm a tool call happened regardless of phrasing.
# Acceptance criteria: tool_calls is non-None for the vague prompt "Tell me
# about Tokyo," and the final answer references the weather reading.
#
# Starter code:
#
# tools = [  # get_weather definition ]
# forced = {"type": "function", "function": {"name": "get_weather"}}
# # TODO: create with tool_choice=forced for "Tell me about Tokyo."
# # TODO: assert r1.choices[0].message.tool_calls is not None
# # TODO: complete the round-trip and print the final answer
#
# # <details><summary>Hint</summary>
# # tool_choice can be a dict {"type":"function","function":{"name":"..."}} to
# # force one specific tool. After forcing, you still must execute the call and
# # send the result back for the model to phrase the answer.
# # </details>
#
# # <details><summary>Show solution</summary>
# def get_weather(city: str) -> dict:
#     return {"city": city, "temp_c": 21, "condition": "clear"}
# tools = [{"type": "function", "function": {
#     "name": "get_weather", "description": "Get the current weather for a city.",
#     "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
#                    "required": ["city"]}}}]
# forced = {"type": "function", "function": {"name": "get_weather"}}
# messages = [{"role": "user", "content": "Tell me about Tokyo."}]
# r1 = client.chat.completions.create(model=MODEL, messages=messages,
#                                     tools=tools, tool_choice=forced)
# assert r1.choices[0].message.tool_calls, "forced call did not happen"
# messages.append(r1.choices[0].message)
# for c in r1.choices[0].message.tool_calls:
#     args = json.loads(c.function.arguments)
#     messages.append({"role": "tool", "tool_call_id": c.id,
#                      "content": json.dumps(get_weather(**args))})
# r2 = client.chat.completions.create(model=MODEL, messages=messages)
# print(r2.choices[0].message.content)
# # Why this works: tool_choice=forced overrides "auto" so the model always
# # emits a get_weather call even for an open prompt; grounding is guaranteed.
# # Expected output: an answer that mentions Tokyo's 21C / clear weather.
# # </details>
#
# EXERCISE 3 (CHALLENGING) — Handle a malformed tool call without crashing
# Title: Build a resilient agent that survives bad arguments and re-prompts
# Problem: In production a model sometimes emits a tool call with a missing
# required field or non-JSON arguments. Write a loop that, when a call fails to
# validate, returns a structured error as the tool message and lets the model
# correct itself on the next turn, instead of crashing. Cap at 4 turns. Edge
# case: the model may also call a tool name that is not registered; handle that
# too and surface a clear message.
# Acceptance criteria: a deliberately malformed call (simulate by injecting a
# bad arguments string) does not raise; the loop either recovers with a valid
# final answer or exits cleanly with a clear "could not complete" message.
#
# Starter code:
#
# def get_stock_price(ticker: str) -> dict: ...
# registry = {"get_stock_price": get_stock_price}
# # TODO: loop up to 4 turns
# # TODO: on bad JSON or missing field, append a tool message with an error
# # TODO: on unknown tool name, append an error tool message
# # TODO: if no final answer after 4 turns, print "could not complete"
#
# # <details><summary>Hint</summary>
# # Wrap json.loads in try/except. Use the schema's "required" list to check
# # missing keys before calling the function. Return {"error": "..."} as the
# # tool content so the model sees the problem and can fix it next turn.
# # </details>
#
# # <details><summary>Show solution</summary>
# import json
# from openai import OpenAI
# client = OpenAI(base_url="http://127.0.0.1:8014/v1", api_key="sglang-local")
# MODEL = "meta-llama/Llama-3.1-8B-Instruct"
# def get_stock_price(ticker: str) -> dict:
#     return {"ticker": ticker.upper(), "price_usd": 189.42}
# registry = {"get_stock_price": get_stock_price}
# schema_required = {"get_stock_price": ["ticker"]}
# tools = [{"type": "function", "function": {
#     "name": "get_stock_price", "description": "Get the latest USD price for a ticker.",
#     "parameters": {"type": "object", "properties": {"ticker": {"type": "string"}},
#                    "required": ["ticker"]}}}]
# messages = [{"role": "user", "content": "What is the price of AAPL?"}]
# final = None
# for _ in range(4):
#     r = client.chat.completions.create(model=MODEL, messages=messages,
#                                        tools=tools, tool_choice="auto")
#     msg = r.choices[0].message
#     messages.append(msg)
#     if not msg.tool_calls:
#         final = msg.content
#         break
#     for c in msg.tool_calls:
#         name = c.function.name
#         if name not in registry:
#             content = json.dumps({"error": f"unknown tool {name}"})
#         else:
#             try:
#                 args = json.loads(c.function.arguments)
#             except Exception as e:
#                 content = json.dumps({"error": f"bad arguments: {e}"})
#             else:
#                 missing = [k for k in schema_required[name] if k not in args]
#                 if missing:
#                     content = json.dumps({"error": f"missing fields: {missing}"})
#                 else:
#                     content = json.dumps(registry[name](**args))
#         messages.append({"role": "tool", "tool_call_id": c.id, "content": content})
# print(final if final else "could not complete")
# # Why this works: every failure path returns an error as a tool message
# # instead of raising, so the model gets a chance to correct on the next turn;
# # the 4-turn cap prevents infinite re-calling; unknown tools and missing
# # fields are both caught and surfaced. The simulate-bad-arguments case lands
# # in the try/except and the loop continues rather than crashing.
# # Expected output: either a grounded price answer, or "could not complete"
# # if the model never converges, but never an unhandled exception.
# # </details>

# =============================================================================
# SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
# =============================================================================
#
# PITFALL 1 — tool_calls is always None
# Symptom: the model answers in prose, never calls a tool.
# Cause: the server was launched without --tool-call-parser, or the parser does
# not match the model (e.g., llama3 parser on a Qwen model).
# Fix: launch with the parser matching the model family.
#   python -m sglang.launch_server --model-path <llama> --tool-call-parser llama3
#   python -m sglang.launch_server --model-path <qwen>  --tool-call-parser qwen
#
# PITFALL 2 — Only the first tool call of a multi-call turn is executed
# Symptom: the model emits two calls but the answer only uses one result.
# Cause: the loop appended one tool message and called create() immediately.
# Fix: iterate over ALL tool_calls and append each with its own tool_call_id.
#   for c in msg.tool_calls:
#       messages.append({"role":"tool","tool_call_id":c.id,"content":...})
#
# PITFALL 3 — "tool not found" or wrong function dispatched
# Symptom: a KeyError when you index a dict by call.function.name.
# Cause: the registry does not include every tool declared in the tools list.
# Fix: keep tools and registry in sync; dispatch by name with a safe lookup.
#   registry = {t["function"]["name"]: func for t, func in paired}
#
# PITFALL 4 — Infinite re-calling (model never stops calling tools)
# Symptom: the loop runs forever, each turn issuing another call.
# Cause: the tool result is ambiguous or the model is stuck; no turn cap.
# Fix: cap the loop and break when tool_calls is None or the cap is hit.
#   for _ in range(4):
#       if not msg.tool_calls: break
#
# PITFALL 5 — Arguments parsed as a string, not a dict
# Symptom: TypeError when unpacking **args into the function.
# Cause: call.function.arguments is a JSON string, not a dict; forgetting
# json.loads passes the raw string.
# Fix: always json.loads the arguments before dispatching.
#   args = json.loads(call.function.arguments)
#
# DEBUGGING CHECKLIST:
# 1. Confirm the server has --tool-call-parser matching the model family.
# 2. Confirm tools is a list of {"type":"function","function":{...}} dicts.
# 3. Confirm you append msg.tool_calls results with correct tool_call_id.
# 4. Confirm tool_choice is "auto"/"required"/forced, not a stray string.
# 5. Confirm the registry has an entry for every tool name in tools.

# =============================================================================
# SECTION 8 — CHEAT SHEET
# =============================================================================
#
# Server launch:
#   python -m sglang.launch_server \
#     --model-path meta-llama/Llama-3.1-8B-Instruct \
#     --tool-call-parser llama3
#
# Parser by family:
#   llama3  -> Llama-3 / Llama-3.1
#   qwen    -> Qwen2 / Qwen2.5
#   gemma4  -> Gemma
#
# Client wiring (openai SDK):
#   client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="sglang-local")
#
# Tool schema:
#   {"type":"function","function":{
#       "name":"get_stock_price",
#       "description":"...",
#       "parameters":{"type":"object","properties":{...},"required":[...]}}}
#
# tool_choice values:
#   "auto"      -> model decides
#   "none"      -> no tools
#   "required"  -> at least one call
#   {"type":"function","function":{"name":"x"}} -> force tool x
#
# Round-trip:
#   create(tools=...) -> msg.tool_calls
#   for c in tool_calls: execute, append {role:"tool",tool_call_id:c.id,content:...}
#   create() -> final answer
#
# Key fields:
#   call.id                  tie result back to the call
#   call.function.name       which tool to run
#   call.function.arguments  JSON string -> json.loads -> kwargs

# =============================================================================
# SECTION 9 — WHAT TO LEARN NEXT
# =============================================================================
#
# - Tool-call parser internals: how llama3/qwen/gemma4 parsers map raw model
#   text to structured tool_calls, and why a wrong parser yields None.
# - Multi-turn agent loops: extending the single round-trip into a planner that
#   chains several tools with turn caps and retry logic.
# - Structured outputs (json_schema/regex): a lighter alternative when you only
#   need a fixed JSON shape and do not need function dispatch.
# - Reasoning parsers (--reasoning-parser): for models that emit reasoning
#   blocks, separate reasoning from the tool call before dispatching.
# - Anthropic-compatible API (card 49): the same tool-use idea expressed in the
#   Anthropic message format with tool_use blocks instead of tool_calls.
