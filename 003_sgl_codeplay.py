# =============================================================================
# SGLang Quickstart: First Server and Request
# =============================================================================
# A complete learn-by-coding guide.
#
# PROGRAMMING LANGUAGE / STACK : Python 3.10+
# TARGET AUDIENCE SKILL LEVEL  : Beginner
# ASSUMED PRIOR KNOWLEDGE      : Basic Python (functions, imports, HTTP concepts)
# TOOLS & ENVIRONMENT          : Python 3.10+, NVIDIA GPU (or CPU with flags),
#                                `sglang` package, `openai` package (optional)
# ESTIMATED TIME TO COMPLETE   : 45-60 minutes
#
# WHAT THIS FILE IS
# -----------------
# This is a single Python file that doubles as a documentation guide.
# The documentation lives in comments; the executable code lives in
# functions at the bottom. Read top-to-bottom, then run the file.
#
# QUICK RUN
# ---------
#   pip install sglang openai
#   python sglang_quickstart.py
#
# The script will:
#   1. Launch an SGLang server in a subprocess.
#   2. Wait for the server to become healthy.
#   3. Send a chat-completion request via the OpenAI-compatible client.
#   4. Send a structured (JSON) request.
#   5. Optionally demonstrate the native frontend (if installed).
#   6. Shut the server down cleanly.
#
# NOTE: You need a model checkpoint available locally or on Hugging Face.
#       The default is "Qwen/Qwen2.5-0.5B-Instruct" to keep VRAM low.
# =============================================================================


# =============================================================================
# SECTION 1 — WHAT IS SGLANG? (ELI5)
# =============================================================================
"""
SGLang is a *serving framework* for large language models.

THE ELI5 ANALOGY: THE RESTAURANT
---------------------------------
Imagine you walk into a restaurant.

- The **kitchen** has all the ingredients and the chef (the model weights).
- The **waiter** takes your order, carries it to the kitchen, and brings back
  your food (the server process).
- You, the customer, do not need to know how the kitchen works. You just read
  the menu, say what you want, and the waiter handles the rest.

SGLang is the restaurant.

1. You **start the server** — that is like opening the restaurant and turning
   on the kitchen. It takes a little while because the chef has to prep
   ingredients (load the model into GPU memory).

2. You **send a request** — that is like telling the waiter your order.

3. You **get a response** — that is your meal.

You do not cook the food yourself. You do not even need to see the kitchen.
You just talk to the waiter. And because the waiter speaks **OpenAI's
language**, any tool that already knows how to order from OpenAI can order
from SGLang without changing a single line.

SO IN CODE, THAT MEANS...
...you launch a server process, point a normal OpenAI client at it, and call
`client.chat.completions.create(...)` exactly as you would for OpenAI.
"""
# =============================================================================


# =============================================================================
# SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
# =============================================================================
"""
WITHOUT SGLANG
--------------
Before SGLang, running an open-weight model meant writing custom inference
code: loading weights, tokenizing by hand, managing the KV cache, handling
batching, and building your own HTTP layer. A minimal "before" looks like
this (pseudo-code — this is why people use a serving framework):

    # BEFORE: hand-rolled inference (painful, incomplete)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")

    prompt = "List 3 countries and their capitals."
    inputs = tokenizer(prompt, return_tensors="pt")
    output = model.generate(**inputs, max_new_tokens=128)
    print(tokenizer.decode(output[0], skip_special_tokens=True))

    # Missing: batching, streaming, concurrency, a stable HTTP API,
    #          structured output, and a way for other services to call it.

WITH SGLANG (the "after")
-------------------------
SGLang gives you a production-grade HTTP server with an OpenAI-compatible
API. The same request becomes:

    # AFTER: talk to a running SGLang server
    from openai import OpenAI

    client = OpenAI(base_url="http://localhost:30000/v1", api_key="EMPTY")
    response = client.chat.completions.create(
        model="Qwen/Qwen2.5-7B-Instruct",
        messages=[{"role": "user", "content": "List 3 countries and their capitals."}],
    )
    print(response.choices[0].message.content)

WHAT IMPROVED
-------------
You get concurrency, batching, streaming, structured output, and a standard
API for free. Your application code no longer depends on GPU internals — it
depends on HTTP. You can swap models without rewriting the client.
"""
# =============================================================================


# =============================================================================
# SECTION 3 — CORE MENTAL MODEL
# =============================================================================
"""
MENTAL MODEL IN 5 BULLETS
--------------------------
1. SGLang is TWO things: a **server** (the kitchen) and a **client**
   (the waiter). You almost always start with the server.
2. The server exposes **HTTP endpoints**, most importantly
   `/v1/chat/completions`, which is **OpenAI-compatible**.
3. The client does not need to be SGLang-aware. Any HTTP client or the
   official `openai` Python package works.
4. SGLang also has a **native frontend** (a Python DSL: `sgl.gen`,
   `@sgl.function`) for structured programs. It is optional for a first
   request but useful later.
5. The server must be **healthy** before you send a request. Model loading
   is the slow part; after that, requests are fast.

ASCII DIAGRAM
-------------
    +-------------------+        HTTP         +---------------------+
    |   Your Python     |  POST /v1/chat/... |   SGLang Server     |
    |   client code     | ------------------> |   (separate process)|
    |   (openai.Client) | <------------------ |   GPU + model       |
    +-------------------+      JSON response  +---------------------+
              |                                        |
              |  you write this                        |  you launch this once
              v                                        v
    client.chat.completions.create(...)       python -m sglang.launch_server ...

COMMON MISCONCEPTIONS (CORRECTED)
----------------------------------
- **Misconception 1:** "I need to install the OpenAI SDK to use SGLang."
  Correction: You can use `curl`, `requests`, or any HTTP library. The
  `openai` package is convenient, not required.

- **Misconception 2:** "The server and client must be on the same machine."
  Correction: They can be on different machines. The client only needs
  network access to the server's host and port.

- **Misconception 3:** "`api_key` must be a real secret."
  Correction: For a local server, the key is a placeholder. SGLang accepts
  `"EMPTY"`, `"None"`, or any string unless you explicitly start the
  server with `--api-key`.
"""
# =============================================================================


# =============================================================================
# SECTION 4 — APPLICATION SCENARIOS
# =============================================================================
"""
SCENARIO 1 — VERIFYING A FRESH INSTALLATION
--------------------------------------------
PROBLEM: You just installed SGLang and want to know it works before building
anything real.

WHY SGLANG FITS: The OpenAI-compatible endpoint gives you a one-function
smoke test with zero custom code.

CODE (runnable — see `scenario_1_smoke_test` at the bottom of this file):

    from openai import OpenAI

    client = OpenAI(base_url="http://localhost:30000/v1", api_key="EMPTY")
    response = client.chat.completions.create(
        model="Qwen/Qwen2.5-0.5B-Instruct",
        messages=[{"role": "user", "content": "Say exactly: hello world"}],
        temperature=0,
        max_tokens=16,
    )
    print(response.choices[0].message.content)

EXPECTED OUTPUT (approximately):

    hello world


SCENARIO 2 — STRUCTURED JSON EXTRACTION
---------------------------------------
PROBLEM: An e-commerce backend needs to extract product details from free
text and store them as JSON. Free-form model output breaks the parser.

WHY SGLANG FITS: SGLang supports constrained decoding via `json_schema`,
`regex`, or `ebnf`. The model output is *guaranteed* to match the schema.

CODE (runnable — see `scenario_2_structured_json`):

    from openai import OpenAI

    client = OpenAI(base_url="http://localhost:30000/v1", api_key="EMPTY")

    response = client.chat.completions.create(
        model="Qwen/Qwen2.5-0.5B-Instruct",
        messages=[{
            "role": "user",
            "content": (
                "Extract the product name and price from: "
                "'The Aurora Desk Lamp costs $49.99.' "
                "Return JSON with keys 'product' and 'price'."
            ),
        }],
        temperature=0,
        max_tokens=128,
        extra_body={
            "regex": r'\{\s*"product":\s*"[^"]+",\s*"price":\s*[0-9.]+\s*\}'
        },
    )
    print(response.choices[0].message.content)

EXPECTED OUTPUT (approximately):

    {"product": "Aurora Desk Lamp", "price": 49.99}


SCENARIO 3 — MULTI-TURN SUPPORT BOT
-----------------------------------
PROBLEM: A customer-support bot must remember the conversation and answer
follow-up questions coherently.

WHY SGLANG FITS: The `messages` array supports multi-turn chat natively,
and the server applies the model's chat template automatically.

CODE (runnable — see `scenario_3_multi_turn`):

    from openai import OpenAI

    client = OpenAI(base_url="http://localhost:30000/v1", api_key="EMPTY")

    response = client.chat.completions.create(
        model="Qwen/Qwen2.5-0.5B-Instruct",
        messages=[
            {"role": "system", "content": "You are a concise support agent."},
            {"role": "user", "content": "My order #A100 is late. What do I do?"},
            {"role": "assistant", "content": "Check the tracking link in your email."},
            {"role": "user", "content": "The tracking link says 'pending'. Now what?"},
        ],
        temperature=0.2,
        max_tokens=128,
    )
    print(response.choices[0].message.content)

EXPECTED OUTPUT (approximately):

    Wait 24 hours, then contact the carrier with your order number if it
    still shows pending.
"""
# =============================================================================


# =============================================================================
# SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
# =============================================================================
"""
We will build ONE script incrementally: a health-checked client that
launches the server, waits for it, and sends a prompt.

STEP 1 — MINIMAL WORKING VERSION
--------------------------------
Goal: launch the server and send one request. No error handling, no waiting.

    import subprocess
    from openai import OpenAI

    # Launch the server as a background process.
    server = subprocess.Popen([
        "python", "-m", "sglang.launch_server",
        "--model-path", "Qwen/Qwen2.5-0.5B-Instruct",
        "--host", "0.0.0.0",
        "--port", "30000",
    ])

    # Give the server a moment to start (fragile — fixed in Step 2).
    import time
    time.sleep(10)

    client = OpenAI(base_url="http://localhost:30000/v1", api_key="EMPTY")
    resp = client.chat.completions.create(
        model="Qwen/Qwen2.5-0.5B-Instruct",
        messages=[{"role": "user", "content": "Say hello"}],
    )
    print(resp.choices[0].message.content)
    server.terminate()

WHAT CHANGED AND WHY: Nothing — this is the floor. The `time.sleep(10)` is
a guess. On a fast GPU with a small model it might be enough; on a cold
cache it will fail.

PREDICT BEFORE YOU RUN: Will 10 seconds be enough on your machine? What
error do you get if it is not?


STEP 2 — ADD A HEALTH CHECK (EDGE CASE A)
------------------------------------------
Goal: replace the fixed sleep with a real readiness probe.

    import subprocess, time, urllib.request
    from openai import OpenAI

    server = subprocess.Popen([
        "python", "-m", "sglang.launch_server",
        "--model-path", "Qwen/Qwen2.5-0.5B-Instruct",
        "--host", "0.0.0.0",
        "--port", "30000",
    ])

    # Poll the health endpoint until it responds or we time out.
    deadline = time.time() + 120
    while time.time() < deadline:
        try:
            urllib.request.urlopen("http://localhost:30000/health", timeout=2)
            break
        except Exception:
            time.sleep(2)
    else:
        server.terminate()
        raise RuntimeError("Server did not become healthy in 120s")

    client = OpenAI(base_url="http://localhost:30000/v1", api_key="EMPTY")
    resp = client.chat.completions.create(
        model="Qwen/Qwen2.5-0.5B-Instruct",
        messages=[{"role": "user", "content": "Say hello"}],
    )
    print(resp.choices[0].message.content)
    server.terminate()

WHAT CHANGED AND WHY: A fixed sleep is a race condition. Polling
`/health` makes the script correct regardless of model size or disk speed.

PREDICT BEFORE YOU RUN: What happens if the server crashes during startup?
Does the loop exit with a clear error? (Answer: yes, after the deadline.)


STEP 3 — ADD STRUCTURED OUTPUT (EDGE CASE B)
--------------------------------------------
Goal: force the model to return parseable JSON.

    import subprocess, time, urllib.request, json
    from openai import OpenAI

    server = subprocess.Popen([
        "python", "-m", "sglang.launch_server",
        "--model-path", "Qwen/Qwen2.5-0.5B-Instruct",
        "--host", "0.0.0.0",
        "--port", "30000",
    ])

    # ... (same health-check loop as Step 2) ...

    client = OpenAI(base_url="http://localhost:30000/v1", api_key="EMPTY")
    resp = client.chat.completions.create(
        model="Qwen/Qwen2.5-0.5B-Instruct",
        messages=[{
            "role": "user",
            "content": "Return JSON with keys 'city' and 'country' for Paris.",
        }],
        temperature=0,
        max_tokens=64,
        extra_body={
            "regex": r'\{\s*"city":\s*"[^"]+",\s*"country":\s*"[^"]+"\s*\}'
        },
    )
    content = resp.choices[0].message.content
    data = json.loads(content)       # now safe to parse
    print(data["city"], "|", data["country"])
    server.terminate()

WHAT CHANGED AND WHY: The `extra_body` constraint guarantees the shape of
the output. `json.loads` can no longer blow up on a stray sentence.

PREDICT BEFORE YOU RUN: What if the regex is too narrow and the model
wants to add a third key? (Answer: the server will not allow it.)


STEP 4 — HARDEN: CLEANUP, TIMEOUTS, AND VALIDATION
---------------------------------------------------
Goal: make the script safe to run repeatedly and easy to debug.

    import subprocess, time, urllib.request, json, sys
    from openai import OpenAI

    MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
    PORT  = 30000
    BASE  = f"http://localhost:{PORT}/v1"

    def wait_healthy(url, timeout=180):
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                urllib.request.urlopen(url, timeout=2)
                return True
            except Exception:
                time.sleep(2)
        return False

    server = None
    try:
        server = subprocess.Popen([
            "python", "-m", "sglang.launch_server",
            "--model-path", MODEL,
            "--host", "0.0.0.0",
            "--port", str(PORT),
            "--log-level", "warning",
        ])

        if not wait_healthy(f"http://localhost:{PORT}/health"):
            raise RuntimeError("server never became healthy")

        client = OpenAI(base_url=BASE, api_key="EMPTY")
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            temperature=0,
            max_tokens=16,
            timeout=30,
        )
        text = resp.choices[0].message.content.strip()
        if not text:
            raise ValueError("empty response")
        print("OK:", text)

    finally:
        if server and server.poll() is None:
            server.terminate()
            server.wait(timeout=10)

WHAT CHANGED AND WHY: `try/finally` guarantees cleanup even on failure.
The client has its own `timeout` so a hung request does not hang the
script. The response is validated before being trusted.

PREDICT BEFORE YOU RUN: If the server process is killed externally while
the client is waiting, will `finally` still run? (Answer: yes.)
"""
# =============================================================================


# =============================================================================
# SECTION 6 — EXERCISES + SOLUTIONS
# =============================================================================
"""
EXERCISE 1 (EASY) — "Hello, Model"
-----------------------------------
PROBLEM: Write a script that launches the server, sends the prompt
"Reply with the single word: pong", and prints the response. Use
`temperature=0` so the answer is deterministic.

ACCEPTANCE CRITERIA:
- The script launches the server itself (does not assume it is already running).
- The server is terminated in a `finally` block.
- The printed output is `pong` (case-insensitive).

STARTER CODE:
    import subprocess, time, urllib.request
    from openai import OpenAI

    MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
    PORT  = 30000

    def main():
        server = subprocess.Popen([...])   # TODO: fill in launch args
        try:
            # TODO: wait for http://localhost:30000/health
            # TODO: create OpenAI client
            # TODO: send "Reply with the single word: pong"
            pass
        finally:
            # TODO: terminate the server
            pass

    if __name__ == "__main__":
        main()

<details><summary>Hint 1</summary>
The health URL is `http://localhost:30000/health`. Poll it with
`urllib.request.urlopen` inside a `try/except` loop.
</details>

<details><summary>Hint 2</summary>
The client needs `base_url="http://localhost:30000/v1"` and
`api_key="EMPTY"`.
</details>

<details><summary>Show solution</summary>

    import subprocess, time, urllib.request
    from openai import OpenAI

    MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
    PORT  = 30000

    def wait_healthy(url, timeout=180):
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                urllib.request.urlopen(url, timeout=2)
                return True
            except Exception:
                time.sleep(2)
        return False

    def main():
        server = subprocess.Popen([
            "python", "-m", "sglang.launch_server",
            "--model-path", MODEL,
            "--host", "0.0.0.0",
            "--port", str(PORT),
            "--log-level", "warning",
        ])
        try:
            if not wait_healthy(f"http://localhost:{PORT}/health"):
                raise RuntimeError("server did not start")
            client = OpenAI(base_url=f"http://localhost:{PORT}/v1",
                            api_key="EMPTY")
            resp = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user",
                           "content": "Reply with the single word: pong"}],
                temperature=0,
                max_tokens=8,
            )
            print(resp.choices[0].message.content.strip())
        finally:
            server.terminate()
            server.wait(timeout=10)

    if __name__ == "__main__":
        main()

KEY PARTS EXPLAINED:
- `subprocess.Popen` launches the server as a background child process.
- `wait_healthy` polls `/health` instead of guessing with `sleep`.
- `temperature=0` makes the sampling deterministic.
- `finally` guarantees the GPU process is released even on error.

EXPECTED OUTPUT:
    pong

WHY THIS WORKS: The server exposes an OpenAI-compatible route, so the
client needs no SGLang-specific code. The health gate removes the race
between server startup and the first request.
</details>


EXERCISE 2 (MEDIUM) — "Sentiment as a Number"
---------------------------------------------
PROBLEM: Send a product review to the model and constrain the output to a
single integer between 1 and 5 using a regex. Parse the integer and print
it.

ACCEPTANCE CRITERIA:
- Input review: `"The battery life is amazing but the screen is dim."`
- Output is exactly one digit 1–5.
- The script raises a clear error if parsing fails.

STARTER CODE:
    import subprocess, time, urllib.request, re
    from openai import OpenAI

    MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
    PORT  = 30000
    REVIEW = "The battery life is amazing but the screen is dim."

    def main():
        # TODO: launch + health-check (reuse Exercise 1)
        client = OpenAI(base_url=f"http://localhost:{PORT}/v1",
                        api_key="EMPTY")
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user",
                       "content": f"Rate this review 1-5: {REVIEW}"}],
            temperature=0,
            max_tokens=8,
            # TODO: add a regex constraint for a single digit 1-5
        )
        # TODO: extract the digit and print it
        pass

<details><summary>Hint 1</summary>
The constraint goes in `extra_body={"regex": "..."}`.
</details>

<details><summary>Hint 2</summary>
The regex `[1-5]` matches a single digit from 1 to 5.
</details>

<details><summary>Show solution</summary>

    import subprocess, time, urllib.request, re
    from openai import OpenAI

    MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
    PORT  = 30000
    REVIEW = "The battery life is amazing but the screen is dim."

    def wait_healthy(url, timeout=180):
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                urllib.request.urlopen(url, timeout=2)
                return True
            except Exception:
                time.sleep(2)
        return False

    def main():
        server = subprocess.Popen([
            "python", "-m", "sglang.launch_server",
            "--model-path", MODEL, "--host", "0.0.0.0",
            "--port", str(PORT), "--log-level", "warning",
        ])
        try:
            if not wait_healthy(f"http://localhost:{PORT}/health"):
                raise RuntimeError("server did not start")
            client = OpenAI(base_url=f"http://localhost:{PORT}/v1",
                            api_key="EMPTY")
            resp = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user",
                           "content": f"Rate this review 1-5: {REVIEW}"}],
                temperature=0,
                max_tokens=8,
                extra_body={"regex": r"[1-5]"},
            )
            text = resp.choices[0].message.content.strip()
            match = re.fullmatch(r"[1-5]", text)
            if not match:
                raise ValueError(f"unexpected model output: {text!r}")
            print(int(text))
        finally:
            server.terminate()
            server.wait(timeout=10)

    if __name__ == "__main__":
        main()

KEY PARTS EXPLAINED:
- `extra_body={"regex": r"[1-5]"}` tells SGLang's constrained-decoding
  engine to mask every token that would break the pattern.
- `re.fullmatch` asserts the entire response is one digit, not a digit
  buried in a sentence.

EXPECTED OUTPUT:
    4          # or another number 1-5; deterministic only in shape

WHY THIS WORKS: Constrained decoding removes the need for fragile
post-hoc parsing. The regex is enforced at generation time, not checked
after the fact.
</details>


EXERCISE 3 (CHALLENGING) — "Resilient Batch Scorer"
---------------------------------------------------
PROBLEM: Score THREE reviews in one script. The server must be launched
once. If one request fails (for example, the server returns an error), the
script must log the failure and continue with the remaining reviews,
printing a final summary line: `success=2 failure=1`.

ACCEPTANCE CRITERIA:
- One server launch for all three requests.
- Each request is wrapped in its own `try/except`.
- A failure does not abort the remaining reviews.
- The script always terminates the server.
- Exit code is 0 even if some reviews fail (summary communicates status).

STARTER CODE:
    import subprocess, time, urllib.request, re
    from openai import OpenAI

    MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
    PORT  = 30000
    REVIEWS = [
        "Fast shipping, great quality.",
        "Arrived broken and support ignored me.",
        "Exactly as described. Would buy again.",
    ]

    def main():
        # TODO: launch + health-check
        client = OpenAI(base_url=f"http://localhost:{PORT}/v1",
                        api_key="EMPTY")
        success = failure = 0
        for review in REVIEWS:
            try:
                # TODO: send a constrained 1-5 rating request
                # TODO: validate and print the score
                success += 1
            except Exception as exc:
                failure += 1
                print(f"FAILED: {exc}")
        print(f"success={success} failure={failure}")

<details><summary>Hint 1</summary>
You do not need to inject a failure — the point is the `try/except`
structure. If you want to test the failure path, temporarily pass an
invalid model name for one request.
</details>

<details><summary>Hint 2</summary>
Set a per-request `timeout=30` on the client call so one hung request
cannot stall the batch.
</details>

<details><summary>Show solution</summary>

    import subprocess, time, urllib.request, re, sys
    from openai import OpenAI

    MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
    PORT  = 30000
    REVIEWS = [
        "Fast shipping, great quality.",
        "Arrived broken and support ignored me.",
        "Exactly as described. Would buy again.",
    ]

    def wait_healthy(url, timeout=180):
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                urllib.request.urlopen(url, timeout=2)
                return True
            except Exception:
                time.sleep(2)
        return False

    def main():
        server = subprocess.Popen([
            "python", "-m", "sglang.launch_server",
            "--model-path", MODEL, "--host", "0.0.0.0",
            "--port", str(PORT), "--log-level", "warning",
        ])
        success = failure = 0
        try:
            if not wait_healthy(f"http://localhost:{PORT}/health"):
                print("SERVER FAILED TO START", file=sys.stderr)
                return 1

            client = OpenAI(base_url=f"http://localhost:{PORT}/v1",
                            api_key="EMPTY", timeout=30)

            for review in REVIEWS:
                try:
                    resp = client.chat.completions.create(
                        model=MODEL,
                        messages=[{
                            "role": "user",
                            "content": f"Rate 1-5: {review}",
                        }],
                        temperature=0,
                        max_tokens=8,
                        extra_body={"regex": r"[1-5]"},
                    )
                    text = resp.choices[0].message.content.strip()
                    if not re.fullmatch(r"[1-5]", text):
                        raise ValueError(f"bad output: {text!r}")
                    print(f"{text} | {review}")
                    success += 1
                except Exception as exc:
                    failure += 1
                    print(f"FAILED: {exc}")
        finally:
            server.terminate()
            server.wait(timeout=10)

        print(f"success={success} failure={failure}")
        return 0

    if __name__ == "__main__":
        sys.exit(main())

KEY PARTS EXPLAINED:
- `client = OpenAI(..., timeout=30)` bounds each request independently.
- The `try/except` is *inside* the loop, so one failure does not skip the
  rest of the reviews.
- `return 1` only when the server itself fails; individual request failures
  are reported in the summary but do not change the exit code.
- The outer `try/finally` still guarantees server cleanup.

EXPECTED OUTPUT (ratings vary):
    5 | Fast shipping, great quality.
    1 | Arrived broken and support ignored me.
    5 | Exactly as described. Would buy again.
    success=3 failure=0

WHY THIS WORKS: This is the smallest realistic production shape — a
long-lived server, a bounded client, per-item error isolation, and a
cleanup guarantee. It combines the quickstart request with an error
condition (the challenging-exercise requirement).
</details>
"""
# =============================================================================


# =============================================================================
# SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
# =============================================================================
"""
PITFALL 1 — "Connection refused" immediately after starting the server
----------------------------------------------------------------------
SYMPTOM: `openai.APIConnectionError: Connection error.`
CAUSE: The server is still loading the model. SGLang starts the HTTP
       listener before the model is ready to serve.
FIX: Poll `/health` and only send requests after it returns 200.

    # do not do this:
    time.sleep(5); client.chat.completions.create(...)

    # do this:
    while not healthy("http://localhost:30000/health"):
        time.sleep(2)


PITFALL 2 — "model not found" / 404 on the model name
-------------------------------------------------------
SYMPTOM: `Error code: 404 - {'error': 'model not found'}`
CAUSE: The `model=` string in the client does not match the
       `--model-path` the server loaded.
FIX: Use the exact same identifier in both places.

    MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

    # server:  --model-path Qwen/Qwen2.5-0.5B-Instruct
    # client:  model="Qwen/Qwen2.5-0.5B-Instruct"


PITFALL 3 — GPU out of memory during startup
---------------------------------------------
SYMPTOM: `torch.cuda.OutOfMemoryError` while loading weights.
CAUSE: The checkpoint is too large for the GPU, or another process is
       using VRAM.
FIX: Use a smaller model, quantize, or free the GPU.

    # check what is using VRAM
    # nvidia-smi

    # use a smaller checkpoint for the first run
    --model-path Qwen/Qwen2.5-0.5B-Instruct

    # or cap context length
    --max-model-len 4096


PITFALL 4 — structured output constraint rejected
--------------------------------------------------
SYMPTOM: 400 error saying multiple constraints were provided.
CAUSE: You passed `json_schema` and `regex` in the same request.
FIX: Use exactly ONE constraint per request.

    # WRONG
    extra_body={"regex": "...", "json_schema": {...}}

    # RIGHT (pick one)
    extra_body={"regex": r"[1-5]"}


PITFALL 5 — server process outlives the script
-----------------------------------------------
SYMPTOM: The Python script exits but `nvidia-smi` still shows the server
       consuming VRAM.
CAUSE: No cleanup block; `subprocess.Popen` does not automatically kill
       the child.
FIX: Use `try/finally` and `terminate()` + `wait()`.

    server = subprocess.Popen([...])
    try:
        ...
    finally:
        server.terminate()
        server.wait(timeout=10)


PITFALL 6 — `max_tokens` is deprecated
---------------------------------------
SYMPTOM: Deprecation warning in the response or logs.
CAUSE: OpenAI renamed the parameter.
FIX: Prefer `max_completion_tokens` for new code.

    resp = client.chat.completions.create(
        ...,
        max_completion_tokens=128,   # preferred
    )


DEBUGGING CHECKLIST (reuse this every time)
--------------------------------------------
[ ] 1. Is the server process alive? (`ps aux | grep sglang`)
[ ] 2. Does `curl http://localhost:30000/health` return 200?
[ ] 3. Does the `model=` string exactly match `--model-path`?
[ ] 4. Is the base URL `http://HOST:PORT/v1` (with `/v1`)?
[ ] 5. Did you pass only ONE structured-output constraint?
"""
# =============================================================================


# =============================================================================
# SECTION 8 — CHEAT SHEET
# =============================================================================
"""
LAUNCH THE SERVER
-----------------
python -m sglang.launch_server --model-path MODEL --host 0.0.0.0 --port 30000
# optional flags:
#   --tp N                  tensor parallelism (multi-GPU)
#   --max-model-len N       cap context length
#   --log-level warning     quieter logs
#   --api-key SECRET        require an API key (non-local deployments)

OPENAI-COMPATIBLE CLIENT
------------------------
from openai import OpenAI
client = OpenAI(base_url="http://localhost:30000/v1", api_key="EMPTY")
resp = client.chat.completions.create(
    model="MODEL",
    messages=[{"role": "user", "content": "..."}],
    temperature=0,
    max_completion_tokens=128,
)
print(resp.choices[0].message.content)

HEALTH CHECK
------------
curl http://localhost:30000/health
# or, in Python:
urllib.request.urlopen("http://localhost:30000/health", timeout=2)

STRUCTURED OUTPUT (OpenAI client)
----------------------------------
extra_body={"regex": r"[1-5]"}                         # regex
extra_body={"json_schema": {...}}                      # JSON schema
extra_body={"ebnf": "..."}                             # EBNF grammar

NATIVE FRONTEND (brief)
-----------------------
import sglang as sgl
from sglang import RuntimeEndpoint

backend = RuntimeEndpoint("http://localhost:30000")
sgl.set_default_backend(backend)

@sgl.function
def answer(s, question):
    s += sgl.user(question)
    s += sgl.assistant(sgl.gen("answer", max_tokens=128))

state = answer.run(question="What is SGLang?")
print(state["answer"])

CLEANUP
-------
server.terminate()
server.wait(timeout=10)
"""
# =============================================================================


# =============================================================================
# SECTION 9 — WHAT TO LEARN NEXT
# =============================================================================
"""
1. **Structured Outputs in depth** — JSON schema, regex, and EBNF
   constraints. Why it follows: you have seen one regex constraint; the
   full feature is the most common reason teams adopt SGLang.

2. **Streaming responses** — `stream=True` and server-sent events. Why it
   follows: the quickstart returns the whole answer at once; streaming is
   the next step for user-facing chat.

3. **The Native Frontend DSL** (`sgl.gen`, `@sgl.function`, `fork/join`) —
   Why it follows: it lets you express multi-step generation programs that
   plain chat completions cannot.

4. **Tensor parallelism and multi-GPU serving** (`--tp`) — Why it follows:
   once the single-GPU path works, scaling to larger models is the natural
   operational concern.

5. **Benchmarking and profiling** (TTFT, throughput, `sglang.bench`) —
   Why it follows: you can now make a request; the next question is
   "how fast is it, and where does the time go?"
"""
# =============================================================================


# =============================================================================
# EXECUTABLE CODE
# =============================================================================
# Everything below this line is runnable Python. The documentation above is
# intentionally kept in comments so the file remains a valid Python module.
# =============================================================================

import json
import re
import subprocess
import sys
import time
import urllib.request
from typing import Optional

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"   # small checkpoint for a first run
HOST = "0.0.0.0"
PORT = 30000
BASE_URL = f"http://localhost:{PORT}/v1"
HEALTH_URL = f"http://localhost:{PORT}/health"
STARTUP_TIMEOUT = 180                  # seconds
REQUEST_TIMEOUT = 30                   # seconds per client request


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def wait_for_server(url: str, timeout: int = STARTUP_TIMEOUT) -> bool:
    """
    Poll a health URL until it returns 200 or the timeout expires.

    Returns True if the server became healthy, False otherwise.
    """
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            urllib.request.urlopen(url, timeout=2)
            return True
        except Exception:
            time.sleep(2)
    return False


def launch_server() -> subprocess.Popen:
    """
    Launch SGLang as a child process and return the Popen handle.

    The caller is responsible for terminating the process.
    """
    cmd = [
        sys.executable, "-m", "sglang.launch_server",
        "--model-path", MODEL,
        "--host", HOST,
        "--port", str(PORT),
        "--log-level", "warning",
    ]
    return subprocess.Popen(cmd)


def make_client():
    """
    Create an OpenAI-compatible client pointed at the local SGLang server.

    `api_key="EMPTY"` is a placeholder. The local server ignores it unless
    it was started with `--api-key`.
    """
    from openai import OpenAI
    return OpenAI(base_url=BASE_URL, api_key="EMPTY", timeout=REQUEST_TIMEOUT)


def shutdown(server: Optional[subprocess.Popen]) -> None:
    """Terminate the server process and wait briefly for it to exit."""
    if server is not None and server.poll() is None:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()


# ---------------------------------------------------------------------------
# Scenario functions (mirroring Section 4)
# ---------------------------------------------------------------------------
def scenario_1_smoke_test(client) -> None:
    """Scenario 1: verify a fresh installation with one request."""
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": "Say exactly: hello world"}],
        temperature=0,
        max_completion_tokens=16,
    )
    print("[scenario 1] smoke test ->", resp.choices[0].message.content.strip())


def scenario_2_structured_json(client) -> None:
    """Scenario 2: constrained JSON extraction for a product parser."""
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{
            "role": "user",
            "content": (
                "Extract the product name and price from: "
                "'The Aurora Desk Lamp costs $49.99.' "
                "Return JSON with keys 'product' and 'price'."
            ),
        }],
        temperature=0,
        max_completion_tokens=128,
        extra_body={
            "regex": r'\{\s*"product":\s*"[^"]+",\s*"price":\s*[0-9.]+\s*\}'
        },
    )
    content = resp.choices[0].message.content.strip()
    data = json.loads(content)
    print(f"[scenario 2] structured JSON -> product={data['product']!r}, "
          f"price={data['price']}")


def scenario_3_multi_turn(client) -> None:
    """Scenario 3: a two-turn support conversation."""
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "You are a concise support agent."},
            {"role": "user", "content": "My order #A100 is late. What do I do?"},
            {"role": "assistant",
             "content": "Check the tracking link in your email."},
            {"role": "user",
             "content": "The tracking link says 'pending'. Now what?"},
        ],
        temperature=0.2,
        max_completion_tokens=128,
    )
    print("[scenario 3] multi-turn ->", resp.choices[0].message.content.strip())


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    """
    Launch the server once, run the scenarios, and guarantee cleanup.

    Returns a process exit code: 0 on success, 1 if the server fails to
    start.
    """
    server: Optional[subprocess.Popen] = None
    try:
        print(f"Launching SGLang with model {MODEL} on port {PORT}...")
        server = launch_server()

        if not wait_for_server(HEALTH_URL):
            print(f"ERROR: server did not become healthy within "
                  f"{STARTUP_TIMEOUT}s", file=sys.stderr)
            return 1

        print("Server is healthy. Creating OpenAI-compatible client.")
        client = make_client()

        scenario_1_smoke_test(client)
        scenario_2_structured_json(client)
        scenario_3_multi_turn(client)

        return 0

    except KeyboardInterrupt:
        print("\nInterrupted by user.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"Unexpected error: {exc}", file=sys.stderr)
        return 2
    finally:
        shutdown(server)


if __name__ == "__main__":
    sys.exit(main())
