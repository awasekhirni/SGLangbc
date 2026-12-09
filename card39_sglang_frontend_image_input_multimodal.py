# =============================================================================
# CARD 39 — SGLang Frontend: Image Input (Multimodal)
# Category:    Frontend - Multimodal
# Skill Level: Intermediate
# =============================================================================
#
# ELI5: You can give the model an image along with text, so it can answer
# questions about pictures.
#
# References:
#   https://docs.sglang.io/references/frontend/frontend_tutorial.html
# =============================================================================
#
# Documentation is comments; code blocks are runnable SGLang frontend code for a
# vision-language model. Launch a VLM server, e.g.:
#   python -m sglang.launch_server --model-path Qwen/Qwen2.5-VL-7B-Instruct \
#        --port 30000
# and `pip install sglang`.


# =============================================================================
# SECTION 1 — WHAT IS IMAGE INPUT? (ELI5)
# =============================================================================
#
# Imagine a friend who reads both picture books and regular books. You hand
# them a photo of a cake and ask "how many candles?" They look at the photo and
# the question together, then answer "five." They did not need you to describe
# the photo in words first — they took the picture in directly.
#
# A vision-language model is that friend. SGLang's sgl.image() lets you attach
# an image (a loaded PIL image, a file path string, or a URL) to a user turn
# alongside text. The server encodes the image into vision tokens, prepends or
# interleaves them with the text tokens, and the model reasons over both. The
# frontend treats the image like another piece of the prompt.
#
# So in code, that means: inside an @sgl.function you write
# sgl.user(sgl.image(img) + "your question") and the rest of the function
# (assistant turn, gen, select) works exactly as with a text-only prompt. One
# call, image + text in, generated answer out.


# =============================================================================
# SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
# =============================================================================
#
# Pain point: you want the model to answer questions about an image — a damaged
# package photo, a scanned invoice, an x-ray — but a text-only model cannot see
# it. Manually writing a caption first loses detail (the captioner may omit the
# exact number of candles) and adds a second inference step.
#
# --- BEFORE: two-step caption then answer --------------------------------
#
# caption = text_model.run(prompt="Describe this image in detail.")["caption"]
# answer = text_model.run(prompt=f"Based on: {caption}\nHow many candles?")["a"]
# # caption loses the count -> wrong answer; two round trips; two models.
#
# --- AFTER: one VLM call with the image attached ------------------------

import sglang as sgl
from sglang.srt.utils import load_image
from PIL import Image
import os
# (function defined just below)
#
# What improved: the model sees the raw pixels, so counts and visual details are
# preserved; one call replaces two; one model replaces a captioner + reader.
# The image becomes a first-class part of the prompt, composable with select,
# fork, and multi-turn structure.


# =============================================================================
# SECTION 3 — CORE MENTAL MODEL
# =============================================================================
#
# - sgl.image(x) accepts a PIL.Image, a local file path string, or a URL string.
# - It produces a special placeholder in the user turn that the server replaces
#   with encoded vision tokens when the request is built.
# - Image + text are concatenated in one user message; ordering matters (image
#   before text is the common convention; follow your model's template).
# - The rest of the function (assistant turn, gen, select, fork) is unchanged
#   from the text-only case.
# - Vision tokens consume context budget; large images cost more tokens, so
#   resize before sending when detail is not needed.
#
#   image (PIL/path/URL) -> server encodes vision tokens
#   user turn: [vision tokens] + "your question"
#   assistant turn: sgl.gen(...) -> answer
#
# Misconceptions corrected:
# 1. "sgl.image takes a file path always." It accepts a path OR a URL OR a
#    pre-loaded PIL.Image; load_image() is a convenient helper to normalize.
# 2. "Bigger images are always better." No — vision tokens scale with image
#    size; a 4K photo eats context and slows decoding. Resize to the detail
#    level the task needs.
# 3. "The image is sent separately from the text." No — it is part of the same
#    user turn; the model attends to image and text tokens together.


# =============================================================================
# SECTION 4 — APPLICATION SCENARIOS (AT LEAST 3)
# =============================================================================

# -----------------------------------------------------------------------------
# Scenario 4.1 — Visual question answering (Acme warehouse damage photo)
# Problem: Acme's warehouse receives a return with a damaged box. A VLM must
# count visible dents and flag severity from a phone photo.
# Why it fits: sgl.image + a counting question in one user turn.
# -----------------------------------------------------------------------------
@sgl.function
def count_dents(s, image_path):
    image = load_image(image_path)
    s += sgl.user(
        sgl.image(image)
        + "Count the visible dents on the shipping box and state a severity: minor, moderate, severe."
    )
    s += sgl.assistant(sgl.gen("report", max_tokens=64))

# state = count_dents.run(image_path="upload/damaged_box_1042.jpg")
# print(state["report"])
# Expected output: "3 visible dents on the top panel; severity: moderate."

# -----------------------------------------------------------------------------
# Scenario 4.2 — Document understanding (Riverside Clinic scanned intake form)
# Problem: The clinic scans paper intake forms. A VLM must extract the patient's
# age, chief complaint, and allergy list without a separate OCR pipeline.
# Why it fits: the model reads the scanned text as pixels and reasons over it.
# -----------------------------------------------------------------------------
@sgl.function
def extract_intake(s, image_path):
    image = load_image(image_path)
    s += sgl.user(
        sgl.image(image)
        + "Extract: patient age, chief complaint, and allergies. Reply as three labeled lines."
    )
    s += sgl.assistant(sgl.gen("intake", max_tokens=96))

# state = extract_intake.run(image_path="upload/intake_form_5531.png")
# print(state["intake"])
# Expected output:
# Age: 54
# Chief complaint: chest tightness, 2 hours
# Allergies: penicillin

# -----------------------------------------------------------------------------
# Scenario 4.3 — Multimodal chat with follow-up (Acme product photo Q&A)
# Problem: A customer support agent receives a photo of an Acme drill and asks
# follow-up questions: identify the model, then explain the LED indicator.
# Why it fits: a multi-turn function where the image stays in the conversation
# and the assistant answers successive questions.
# -----------------------------------------------------------------------------
@sgl.function
def product_qa(s, image_path, follow_up):
    image = load_image(image_path)
    s += sgl.user(sgl.image(image) + "Identify the Acme tool model in this photo.")
    s += sgl.assistant(sgl.gen("model", max_tokens=16))
    s += sgl.user(follow_up)            # second turn; image context persists
    s += sgl.assistant(sgl.gen("answer", max_tokens=64))

# state = product_qa.run(
#     image_path="upload/acme_drill.jpg",
#     follow_up="What does the red LED on the handle indicate?",
# )
# print(state["model"])
# print(state["answer"])
# Expected output:
# Acme D-20V
# The red LED indicates the battery is below 20% charge; recharge soon.


# =============================================================================
# SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
# =============================================================================

# Step 1 — Minimal: describe an image in one sentence.
@sgl.function
def step1_minimal(s, image_path):
    image = load_image(image_path)
    s += sgl.user(sgl.image(image) + "Describe this image in one sentence.")
    s += sgl.assistant(sgl.gen("description", max_tokens=64))
# What changed: the smallest VLM call — load image, attach, ask, generate.
# Why: establishes that image + text live in one user turn.
# Run: print(step1_minimal.run(image_path="upload/acme_drill.jpg")["description"])
# Expected output: A red Acme cordless drill rests on a workbench next to a battery pack.
# Predict before you run: will a larger image always give a more detailed caption?
# (Not necessarily — detail is bounded by max_tokens and the model's vision
# token budget; a huge image mainly costs more tokens.)

# Step 2 — Edge A: accept a URL instead of a local path.
@sgl.function
def step2_from_url(s, image_url):
    # sgl.image accepts a URL string directly; no manual download needed.
    s += sgl.user(sgl.image(image_url) + "Describe this image in one sentence.")
    s += sgl.assistant(sgl.gen("description", max_tokens=64))
# What changed: load_image removed; sgl.image takes the URL string.
# Why: many images live on object storage; fetching client-side is wasteful when
# the server can fetch once.
# Run: print(step2_from_url.run(image_url="https://cdn.acme.com/drill.jpg")["description"])
# Expected output: A red Acme cordless drill rests on a workbench next to a battery pack.
# Predict before you run: if the URL returns 404, what happens?
# (The server raises when it cannot fetch; surface the error to the caller.)

# Step 3 — Edge B: resize before sending to control token cost.
def load_resized(path, max_side=768):
    img = Image.open(path).convert("RGB")
    img.thumbnail((max_side, max_side))     # keeps aspect ratio, in place
    return img

@sgl.function
def step3_resized(s, image_path):
    image = load_resized(image_path, max_side=512)
    s += sgl.user(sgl.image(image) + "Describe this image in one sentence.")
    s += sgl.assistant(sgl.gen("description", max_tokens=64))
# What changed: image is downscaled before being passed to sgl.image.
# Why: vision tokens scale with resolution; for a one-sentence caption, 512px is
# enough and saves context budget for the answer.
# Run: print(step3_resized.run(image_path="upload/acme_drill.jpg")["description"])
# Expected output: A red Acme cordless drill on a workbench with a battery pack.
# Predict before you run: does resizing to 512px lose the model name printed on
# the drill? (Possibly — small text needs higher resolution; raise max_side for
# OCR-style tasks.)

# Step 4 — Harden: validate input, handle load failures, bound output.
@sgl.function
def step4_harden(s, image):
    s += sgl.user(sgl.image(image) + "Describe this image in one sentence.")
    s += sgl.assistant(sgl.gen("description", max_tokens=64))

def safe_describe(path_or_url):
    if isinstance(path_or_url, str) and path_or_url.startswith("http"):
        image = path_or_url                       # let the server fetch the URL
    elif isinstance(path_or_url, str) and os.path.exists(path_or_url):
        image = load_resized(path_or_url, max_side=768)
    else:
        raise ValueError(f"not a URL and not an existing file: {path_or_url!r}")
    state = step4_harden.run(image=image)
    desc = state["description"].strip()
    if not desc:
        raise ValueError("model returned an empty description")
    return desc
# What changed: input is normalized (URL vs file vs PIL), missing files raise,
# empty outputs raise.
# Why: callers should never silently get a blank caption for a missing image.
# Run: print(safe_describe("upload/acme_drill.jpg"))
# Expected output: A red Acme cordless drill on a workbench with a battery pack.
# Predict before you run: what does safe_describe("upload/missing.jpg") do?
# (Raises ValueError — the os.path.exists guard fails before any server call.)


# =============================================================================
# SECTION 6 — EXERCISES (EXACTLY 3) + SOLUTIONS
# =============================================================================

# ---- Exercise 1 (Easy) ----
# Title: One-sentence caption
# Acceptance criteria: write `caption(path)` that loads an image with load_image,
# attaches it, and returns a one-sentence description (max 48 tokens).
# Starter code:
# @sgl.function
# def caption(s, path):
#     # TODO: load image, user turn with image + instruction, gen "caption".
#     pass
#
# # <details><summary>Hint</summary>
# # image = load_image(path); s += sgl.user(sgl.image(image) + "Describe in one sentence.")
# # </details>
#
# # <details><summary>Hint</summary>
# # s += sgl.assistant(sgl.gen("caption", max_tokens=48)); read state["caption"].
# # </details>
#
# # <details><summary>Show solution</summary>
# @sgl.function
# def caption(s, path):
#     image = load_image(path)
#     s += sgl.user(sgl.image(image) + "Describe this image in one sentence.")
#     s += sgl.assistant(sgl.gen("caption", max_tokens=48))
#
# print(caption.run(path="upload/acme_drill.jpg")["caption"])
# # Expected output: A red Acme cordless drill on a workbench beside a battery.
# # Why this works: load_image normalizes path/URL/PIL into a form sgl.image
# # accepts; the user turn pairs the image with a concise instruction so the
# # assistant turn can generate a tight one-sentence caption.
# # </details>

# ---- Exercise 2 (Medium) ----
# Title: Counting question with a numeric guard
# Acceptance criteria: write `count_items(path, item)` that asks the VLM "How
# many {item} are visible?" and returns an int. If the model's text is not
# parseable as an int, return -1 (a sentinel for "uncertain").
# Starter code:
# @sgl.function
# def count_items(s, path, item):
#     # TODO: load image, ask how many {item}, gen "count_text".
#     pass
#
# def parse_count(text):
#     # TODO: extract an integer from text, or return -1.
#     pass
#
# # <details><summary>Hint</summary>
# # Use a regex r"\d+" to pull the first integer from the generated text; int()
# # the match, or return -1 if no match.
# # </details>
#
# # <details><summary>Hint</summary>
# # Ask the model to answer with a single number to make parsing reliable:
# # "Reply with only the number."
# # </details>
#
# # <details><summary>Show solution</summary>
# import re
#
# @sgl.function
# def count_items(s, path, item):
#     image = load_image(path)
#     s += sgl.user(sgl.image(image) + f"How many {item} are visible? Reply with only the number.")
#     s += sgl.assistant(sgl.gen("count_text", max_tokens=8))
#
# def parse_count(text):
#     m = re.search(r"\d+", text or "")
#     return int(m.group()) if m else -1
#
# state = count_items.run(path="upload/damaged_box_1042.jpg", item="dents")
# print(parse_count(state["count_text"]))
# # Expected output: 3
# # Why this works: the prompt forces a number-only reply so parsing is robust;
# # the regex + sentinel handles the rare case where the model adds words anyway.
# # The sentinel -1 lets downstream code treat "uncertain" distinctly from "zero".
# # </details>

# ---- Exercise 3 (Challenging) ----
# Title: Multi-turn VQA with image context and a constrained follow-up
# Acceptance criteria: write `damage_report(path)` that (1) generates a free-
# text description of damage, then (2) uses sgl.select to classify severity into
# ["minor", "moderate", "severe"] based on the description, all in one function.
# Returns {"description": ..., "severity": ...}. Handle the case where the image
# loads but the model produces an empty description by raising ValueError.
# Starter code:
# @sgl.function
# def damage_report(s, path):
#     # TODO: load image, gen "description", then select "severity".
#     pass
#
# # <details><summary>Hint</summary>
# # Two assistant turns: first sgl.gen("description", ...), then
# # sgl.select("severity", choices=[...], temperature=0.0). The select runs after
# # the description is part of the conversation.
# # </details>
#
# # <details><summary>Hint</summary>
# # Add a user turn before the select that asks the model to judge severity from
# # the description it just gave, so the select is grounded.
# # </details>
#
# # <details><summary>Show solution</summary>
# @sgl.function
# def damage_report(s, path):
#     image = load_image(path)
#     s += sgl.user(sgl.image(image) + "Describe the visible damage to the shipping box in one sentence.")
#     s += sgl.assistant(sgl.gen("description", max_tokens=64))
#     s += sgl.user("Based on your description, classify the severity as one word: minor, moderate, severe.")
#     s += sgl.assistant(
#         sgl.select("severity", choices=["minor", "moderate", "severe"],
#                    temperature=0.0)
#     )
#
# def run_report(path):
#     state = damage_report.run(path=path)
#     desc = (state.get("description") or "").strip()
#     if not desc:
#         raise ValueError("empty description from model")
#     sev = state["severity"]
#     assert sev in {"minor", "moderate", "severe"}
#     return {"description": desc, "severity": sev}
#
# print(run_report("upload/damaged_box_1042.jpg"))
# # Expected output: {'description': 'Three dents on the top panel and a torn
# # corner flap.', 'severity': 'moderate'}
# # Why this works: the first turn grounds the model in the actual pixels and
# # produces a concrete description; the second turn's select then constrains the
# # severity to a valid label, so downstream routing (refund, replace, inspect)
# # gets a clean key. The empty-description guard prevents a blank caption from
# # silently producing a severity label with no evidence behind it.
# # </details>


# =============================================================================
# SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
# =============================================================================
#
# Pitfall 1 — Symptom: server error "model does not support vision input".
#            Cause: you launched a text-only model, not a VLM.
#            Fix: launch a vision-language model (e.g., Qwen2.5-VL, Llama-3.2-Vision).
#
# Pitfall 2 — Symptom: image ignored; model answers as if text-only.
#            Cause: sgl.image was not inside the user turn, or the placeholder
#                   was concatenated after a string the model latched onto.
#            Fix: put sgl.image(image) first in the user turn, then the text.
#   s += sgl.user(sgl.image(image) + "your question")
#
# Pitfall 3 — Symptom: context overflow on large images.
#            Cause: high-resolution photos produce many vision tokens.
#            Fix: resize with PIL.thumbnail() before passing to sgl.image.
#
# Pitfall 4 — Symptom: load_image import fails.
#            Cause: importing from a private path that changed across versions.
#            Fix: import from sglang.srt.utils, or pass a path/URL string
#                 directly to sgl.image and skip the helper.
#
# Pitfall 5 — Symptom: URL image never arrives; request hangs.
#            Cause: server cannot reach the URL (network, expired presigned link).
#            Fix: fetch the URL yourself with requests, pass the PIL image, and
#                 surface fetch errors to the caller.
#
# Pitfall 6 — Symptom: small text in the image is misread.
#            Cause: resolution too low for OCR-style tasks.
#            Fix: raise max_side for documents (e.g., 1024+), or crop the region
#                 of interest before sending.
#
# Debugging checklist:
# 1. The launched model is actually a VLM (check the model card)?
# 2. sgl.image is placed inside the user turn, before the text?
# 3. Image resolution matches the task (small for captions, large for OCR)?
# 4. For URLs, the server can reach them (or fetch client-side)?
# 5. max_tokens is large enough for the expected answer?


# =============================================================================
# SECTION 8 — CHEAT SHEET
# =============================================================================
#
# sgl.image(x): x is a PIL.Image | local path str | URL str.
# from sglang.srt.utils import load_image          # normalize path/URL -> PIL
# s += sgl.user(sgl.image(image) + "your question")# image first, then text
# s += sgl.assistant(sgl.gen("answer", max_tokens=N))
# Resize before sending: img = Image.open(p).convert("RGB"); img.thumbnail((768,768))
# Vision tokens cost context budget; keep images as small as the task allows.
# Image context persists across turns in the same function for follow-up Qs.
# Launch a VLM server (Qwen2.5-VL, Llama-3.2-Vision, ...), not a text-only model.


# =============================================================================
# SECTION 9 — WHAT TO LEARN NEXT
# =============================================================================
#
# - Multi-image input: pass several sgl.image() in one user turn for comparison
#   tasks (before/after, diffing product photos).
# - Video understanding: a sequence of frames as image inputs for temporal
#   questions over short clips.
# - Constrained decoding with images: pair sgl.image with sgl.select or regex
#   gen so a VLM emits a valid label or structured field about the image.
# - Image preprocessing pipelines: crop, deskew, and denoise scanned documents
#   before sending to maximize OCR accuracy at lower token cost.
# - Evaluation: build a VQA eval harness over labeled image/question/answer
#   triples; deterministic outputs (select, regex) make scoring trivial.
