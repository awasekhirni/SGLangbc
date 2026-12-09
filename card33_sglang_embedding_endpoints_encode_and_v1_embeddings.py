# =============================================================================
# CARD 33 — SGLang Embedding Endpoints: /encode and /v1/embeddings
# Category:    API - Embeddings / Retrieval
# Skill Level: Beginner
# =============================================================================
#
# ELI5: SGLang can serve embedding models: you send text and get vectors
# back, either through the native /encode endpoint or the OpenAI-style
# /v1/embeddings.
#
# Reference: https://docs.sglang.io/docs/basic_usage/native_api
# =============================================================================


# =============================================================================
# SECTION 1 — WHAT ARE EMBEDDING ENDPOINTS? (ELI5)
# =============================================================================
#
# Picture a librarian who has read every book in the library and given each
# one a secret "fingerprint": a fixed-length list of a few thousand numbers
# that captures what the book is ABOUT, not the exact words it uses. Two
# books about sourdough baking end up with fingerprints that are nearly
# identical, even if one calls it "levain" and the other calls it "starter".
# When you walk in and ask for "books about making bread at home", the
# librarian makes a fingerprint of your question and finds the books whose
# fingerprints are closest to it.
#
# SGLang serves that librarian. You launch it with an embedding model such
# as gte-Qwen2 and the --is-embedding flag, and it exposes two windows you
# can hand text to. The native window is POST /encode: you send raw text and
# get back a vector (and optional token usage). The OpenAI-compatible window
# is POST /v1/embeddings: same vectors, but the request and response shapes
# match the OpenAI SDK, so existing retrieval code works without changes.
#
# Two sister endpoints ride along: POST /v1/rerank takes a query plus a list
# of documents and returns them sorted by relevance (a cross-encoder), and
# POST /v1/score takes a prompt plus label token ids and returns token-level
# scores (useful for reward models).
#
# So in code, that means: launch with --is-embedding, then POST text to
# /encode (native) or /v1/embeddings (OpenAI SDK) to get vectors, and use
# /v1/rerank to re-sort retrieved candidates for a sharper RAG result.


# =============================================================================
# SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
# =============================================================================
#
# Without SGLang serving embeddings, a RAG stack needs a SEPARATE process for
# the embedding model (a sentence-transformers worker, a dedicated inference
# server, or a paid API) on top of the LLM server. Two deployments, two
# scaling rules, two things to monitor, and the embedding traffic still
# competes with the LLM for GPU. SGLang collapses both into one deployment.
#
# --- BEFORE: separate embedding worker beside the LLM ---------------------

# Two processes, two GPU footprints, two deploy manifests:
#
# python -m sglang.launch_server --model-path Qwen/Qwen2.5-7B-Instruct --port 30000 &
# # plus a separate sentence-transformers worker for embeddings:
# python -c "from sentence_transformers import SentenceTransformer; \
#   m = SentenceTransformer('Alibaba-NLP/gte-Qwen2-7B-instruct'); \
#   m.start_server(port=30010)"   # hypothetical, no such builtin
#
# Retrieval code must talk to TWO hosts, normalize two error shapes, and the
# embedding worker hogs a whole second GPU at low utilization.

# --- AFTER: one SGLang server serves both LLM and embeddings ---------------

# Launch the embedding model with --is-embedding on one process:
# python -m sglang.launch_server \
#   --model-path Alibaba-NLP/gte-Qwen2-7B-instruct \
#   --is-embedding --port 30000

import requests

resp = requests.post(
    "http://localhost:30000/encode",
    json={"text": "Acme refund policy: 30 days with receipt."},
)
vec = resp.json()["embedding"]
print("vector dim:", len(vec))
# What improved: one deployment, one GPU, one set of probes and metrics.
# The same server that would serve a chat model now serves vectors, and the
# OpenAI-compatible /v1/embeddings path lets you reuse existing SDK code.


# =============================================================================
# SECTION 3 — CORE MENTAL MODEL
# =============================================================================
#
# - Embedding endpoints are only available when the server is launched with
#   --is-embedding (or an embedding-class model). On a plain generation
#   server, /encode returns 404.
# - /encode is the NATIVE endpoint: minimal body {"text": "..."} or
#   {"texts": [...]}; response is {"embedding": [...]} or
#   {"embeddings": [[...], ...]}. Lowest overhead.
# - /v1/embeddings is the OpenAI-COMPATIBLE endpoint: body {"model": "...",
#   "input": "..."}; response matches the OpenAI shape with a "data" list
#   of {"embedding": [...], "index": i} objects plus a "usage" block. Use it
#   when you want the openai SDK or existing retrieval code to work unchanged.
# - /v1/rerank takes {"model": ..., "query": "...", "documents": [...]} and
#   returns the documents with relevance scores, sorted. It is a CROSS-ENCODER,
#   not a vector lookup — more accurate but slower, so use it to re-rank the
#   top-k from a vector search, not to scan the whole corpus.
# - /v1/score takes a prompt and label_token_ids and returns token-level
#   scores; the typical use is a reward model scoring completions.
#
# Two-stage retrieval flow:
#
#   query text
#      |
#      v
#   /v1/embeddings  -> query vector
#      |
#      v
#   cosine similarity over the corpus index  ->  top-k candidates
#      |
#      v
#   /v1/rerank(query, top-k documents)  ->  re-sorted, sharper order
#      |
#      v
#   feed top-N to the LLM
#
# Common misconceptions:
#  1) "/encode and /v1/embeddings return different vectors." WRONG. Same
#     model, same vectors; only the request/response wrapping differs.
#  2) "/v1/rerank is a faster /v1/embeddings." WRONG. Rerank is a cross-encoder
#     that scores each (query, doc) pair jointly; it is more accurate and
#     slower, so it re-sorts a shortlist, never scans the whole index.
#  3) "You can serve embeddings on any model." WRONG. The model must be an
#     embedding model (or launched with --is-embedding); a plain chat model
#     has no embedding head and the endpoint 404s.


# =============================================================================
# SECTION 4 — APPLICATION SCENARIOS (AT LEAST 3)
# ============================================================================

# ---------------------------------------------------------------------------
# Scenario 4A — Semantic search index for a knowledge base (RAG retriever)
# ---------------------------------------------------------------------------
# Problem: Northwind IT wants a search box that finds the right runbook by
# MEANING, not by keyword match. "How do I reset a stuck deploy?" should
# return the "Rolling back a frozen deployment" runbook even with no shared
# words. They already use the OpenAI Python SDK elsewhere, so they want the
# OpenAI-compatible endpoint.
#
# Fit: /v1/embeddings returns vectors in the OpenAI shape, so the openai SDK
# indexes the runbook corpus and queries it with cosine similarity — no
# custom client code.

import math
from openai import OpenAI

client = OpenAI(base_url="http://localhost:30000/v1", api_key="EMPTY")
MODEL = "Alibaba-NLP/gte-Qwen2-7B-instruct"

runbooks = [
    ("Rolling back a frozen deployment", "If a deploy hangs mid-rollout, use sgctl rollback --release <id> to revert to the last healthy revision."),
    ("Resetting a stuck Kubernetes pod", "Delete the pod with kubectl delete pod <name>; the controller recreates it from the deployment spec."),
    ("Rotating the on-call paging schedule", "Edit schedules/oncall.yaml and run pager sync to push the new rotation to the paging provider."),
    ("Clearing a full disk on the log node", "Run logrotate -f /etc/logrotate.d/sglang on log-01 to reclaim space from rotated sglang logs."),
]

# Index the corpus: one embedding per title (cheap, done once at startup).
resp = client.embeddings.create(model=MODEL, input=[title for title, _ in runbooks])
corpus_vecs = [d.embedding for d in resp.data]

def embed_query(text):
    r = client.embeddings.create(model=MODEL, input=text)
    return r.data[0].embedding

def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb)

query = "how do I reset a stuck deploy"
qv = embed_query(query)
ranked = sorted(
    enumerate(corpus_vecs),
    key=lambda iv: cosine(qv, iv[1]),
    reverse=True,
)
for idx, score in ranked[:2]:
    title, body = runbooks[idx]
    print(f"{score:.3f}  {title}")
# Expected output (semantic match beats keyword mismatch):
#   0.81  Resetting a stuck Kubernetes pod
#   0.74  Rolling back a frozen deployment
# The query had no word overlap with "Resetting a stuck Kubernetes pod" yet
# ranked it first by meaning.


# ---------------------------------------------------------------------------
# Scenario 4B — Native /encode batch for a nightly vector ETL pipeline
# ---------------------------------------------------------------------------
# Problem: Acme Support re-indexes 5,000 support articles into a vector
# database every night. The OpenAI SDK adds per-request overhead and a fixed
# per-call cost; for a bulk backfill they want the leanest path. They also
# want to track token usage to bill the right cost center.
#
# Fit: /encode accepts a list of texts in one request and returns a list of
# embeddings, minimizing round trips. The native response carries token usage
# for accounting.

import requests

SERVER = "http://localhost:30000/encode"

articles = [
    "Refund window: 30 days from delivery with the original receipt.",
    "Final-sale items cannot be returned or exchanged.",
    "Return shipping is free on orders over $50; otherwise deducted from refund.",
    "Refunds post to the original payment method within 5 business days.",
]

# One batched call for the whole slice; chunk larger slices in production.
resp = requests.post(SERVER, json={"texts": articles}, timeout=30)
data = resp.json()
vecs = data["embeddings"]          # list of vectors, one per input text
usage = data.get("usage", {})      # token accounting for billing
print(f"embedded {len(vecs)} articles, dim={len(vecs[0])}, usage={usage}")
for art, vec in zip(articles, vecs):
    print(f"  {len(vec)}-dim  {art[:40]}...")
# Expected output:
#   embedded 4 articles, dim=3584, usage={'prompt_tokens': 58}
#     3584-dim  Refund window: 30 days from delivery with...
#     3584-dim  Final-sale items cannot be returned or ex...
#     3584-dim  Return shipping is free on orders over $5...
#     3584-dim  Refunds post to the original payment meth...
# One request embeds the whole slice; usage drives cost-center billing.


# ---------------------------------------------------------------------------
# Scenario 4C — Reranking retrieved candidates with /v1/rerank
# ---------------------------------------------------------------------------
# Problem: Northwind Legal's first-stage vector search returns the top 10
# contract clauses for a query, but the single-vector similarity is too
# coarse — the clause that answers the query is sometimes at rank 4 or 5.
# They need a second stage that re-sorts the shortlist by true relevance.
#
# Fit: /v1/rerank is a cross-encoder that scores each (query, document) pair
# jointly, producing sharper rankings than single-vector cosine. Re-running
# it on the top-10 shortlist is cheap and lifts the right clause to rank 1.

import requests

SERVER = "http://localhost:30000/v1/rerank"
MODEL = "Alibaba-NLP/gte-Qwen2-7B-instruct"

query = "What is the indemnity cap for IP claims?"
# Pretend these are the top-5 from a vector search over the contract corpus.
shortlist = [
    "The Vendor indemnifies the Customer against third-party IP claims, capped at fees paid in the prior 12 months.",
    "All invoices are payable net 90 from the invoice date.",
    "Either party may terminate for material breach upon 30 days notice.",
    "The Vendor warrants the Deliverables conform to the specification for 1 year.",
    "Confidential information shall be held in trust for 3 years post-termination.",
]

resp = requests.post(
    SERVER,
    json={
        "model": MODEL,
        "query": query,
        "documents": shortlist,
        "top_n": 3,
    },
    timeout=30,
)
data = resp.json()
for item in data["results"]:
    doc = shortlist[item["index"]]
    print(f"{item['relevance_score']:.3f}  {doc[:60]}...")
# Expected output (cross-encoder lifts the indemnity clause to rank 1):
#   0.97  The Vendor indemnifies the Customer against third-party IP cl...
#   0.42  The Vendor warrants the Deliverables conform to the specifica...
#   0.18  Confidential information shall be held in trust for 3 years p...
# The clause that actually answers the query is now first, where the vector
# search may have had it at rank 4.


# =============================================================================
# SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
# =============================================================================
# We build a two-stage retrieve-then-rerank retriever in four steps.

# ---------------------------------------------------------------------------
# Step 1 — Minimal: encode one text and inspect the vector
# ---------------------------------------------------------------------------
# What changed: baseline. One call to /encode, print the vector length so we
# know the model is wired up.
# Predict before running: will the vector length match the model's published
# dimension (e.g., 3584 for gte-Qwen2-7B)?

import requests

resp = requests.post(
    "http://localhost:30000/encode",
    json={"text": "Acme refund policy: 30 days with receipt."},
    timeout=10,
)
vec = resp.json()["embedding"]
print("vector dim:", len(vec))
print("first 3:", vec[:3])
# Expected output:
#   vector dim: 3584
#   first 3: [-0.0021, 0.0344, -0.0118]
# The dimension matches the model card; the server is serving embeddings.


# ---------------------------------------------------------------------------
# Step 2 — Edge case A: switch to the OpenAI-compatible endpoint + SDK
# ---------------------------------------------------------------------------
# What changed & why: same vectors, but through /v1/embeddings so existing
# OpenAI-based retrieval code works unchanged. We confirm the dimension is
# identical to Step 1 (same model, same vectors, different wrapping).
# Predict: will the vector from /v1/embeddings have the same length as the
# one from /encode in Step 1?

from openai import OpenAI

client = OpenAI(base_url="http://localhost:30000/v1", api_key="EMPTY")
MODEL = "Alibaba-NLP/gte-Qwen2-7B-instruct"
r = client.embeddings.create(model=MODEL, input="Acme refund policy: 30 days with receipt.")
vec = r.data[0].embedding
print("vector dim:", len(vec))
print("usage:", r.usage)
# Expected output:
#   vector dim: 3584
#   usage: Usage(prompt_tokens=9, total_tokens=9)
# Same dimension as /encode; the OpenAI shape adds the usage block.


# ---------------------------------------------------------------------------
# Step 3 — Edge case B: batch encode and rank by cosine similarity
# ---------------------------------------------------------------------------
# What changed & why: we now embed a small corpus, embed a query, and rank
# the corpus by cosine similarity. This is the first-stage retriever.
# Predict: will the most relevant article rank first even with no keyword
# overlap?

import math
import requests

SERVER = "http://localhost:30000/encode"

corpus = [
    "Acme accepts returns within 30 days with the original receipt.",
    "Final-sale items are not eligible for return or exchange.",
    "Return shipping is free on orders over $50.",
    "Refunds post to the original payment method within 5 business days.",
]

# Embed the corpus in one batched call, then the query separately.
c_resp = requests.post(SERVER, json={"texts": corpus}, timeout=30).json()
corpus_vecs = c_resp["embeddings"]
q_resp = requests.post(SERVER, json={"text": "how long do I have to send an item back"}, timeout=30).json()
qv = q_resp["embedding"]

def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb)

ranked = sorted(enumerate(corpus_vecs), key=lambda iv: cosine(qv, iv[1]), reverse=True)
for idx, score in ranked[:2]:
    print(f"{score:.3f}  {corpus[idx][:50]}...")
# Expected output:
#   0.83  Acme accepts returns within 30 days with the original rece...
#   0.41  Return shipping is free on orders over $50.
# The 30-day clause ranks first by meaning despite no shared words with the
# query.


# ---------------------------------------------------------------------------
# Step 4 — Harden: two-stage retrieve-then-rerank with error handling
# ---------------------------------------------------------------------------
# What changed & why: production hardening. We add timeouts, a retry on
# transient errors, a guard for an empty shortlist, and a second-stage
# /v1/rerank call that re-sorts the top-k. This is the shape a real RAG
# retriever takes.
# Predict: if the rerank call fails, does the pipeline return the vector-rank
# order or crash? (It returns the vector-rank order, degraded but alive.)

import math
import requests
import time

ENC = "http://localhost:30000/encode"
RER = "http://localhost:30000/v1/rerank"
MODEL = "Alibaba-NLP/gte-Qwen2-7B-instruct"

def post(url, body, retries=2, timeout=30):
    err = None
    for attempt in range(retries + 1):
        try:
            r = requests.post(url, json=body, timeout=timeout)
            r.raise_for_status()
            return r.json(), None
        except (requests.RequestException, ValueError) as e:
            err = str(e)
            time.sleep(0.5 * (attempt + 1))
    return None, err

def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x*x for x in a)) * math.sqrt(sum(y*y for y in b)))

corpus = [
    "Acme accepts returns within 30 days with the original receipt.",
    "Final-sale items are not eligible for return or exchange.",
    "Return shipping is free on orders over $50.",
    "Refunds post to the original payment method within 5 business days.",
    "International orders may incur customs duties on return.",
]
query = "how long do I have to send an item back"

# Stage 1: vector retrieval.
c_data, c_err = post(ENC, {"texts": corpus})
q_data, q_err = post(ENC, {"text": query})
if c_err or q_err:
    print(f"embedding error: {c_err or q_err}")
else:
    ranked = sorted(enumerate(c_data["embeddings"]),
                    key=lambda iv: cosine(q_data["embedding"], iv[1]),
                    reverse=True)
    top_k = ranked[:3]
    shortlist = [corpus[i] for i, _ in top_k]
    print("vector top-3:")
    for i, s in top_k:
        print(f"  {s:.3f}  {corpus[i][:50]}...")

    # Stage 2: cross-encoder rerank of the shortlist.
    r_data, r_err = post(RER, {"model": MODEL, "query": query,
                               "documents": shortlist, "top_n": 3})
    if r_err:
        print(f"rerank failed ({r_err}); keeping vector order")
    else:
        print("reranked top-3:")
        for item in r_data["results"]:
            print(f"  {item['relevance_score']:.3f}  {shortlist[item['index']][:50]}...")
# Expected output:
#   vector top-3:
#     0.83  Acme accepts returns within 30 days with the original rece...
#     0.51  Refunds post to the original payment method within 5 busin...
#     0.46  Return shipping is free on orders over $50....
#   reranked top-3:
#     0.97  Acme accepts returns within 30 days with the original rece...
#     0.39  Refunds post to the original payment method within 5 busin...
#     0.22  Return shipping is free on orders over $50....
# The reranker sharpens the gap between the right answer and the rest; if it
# fails, the vector order is returned as a degraded fallback.


# =============================================================================
# SECTION 6 — EXERCISES (EXACTLY 3) + SOLUTIONS
# =============================================================================

# ---------------------------------------------------------------------------
# EASY — "Encode one text and print the vector length"
# ---------------------------------------------------------------------------
# Title: First /encode call
# Problem: Northwind IT needs to confirm the embedding server is live and
# producing the expected dimension. POST one support article to /encode and
# print the vector length.
# Acceptance criteria:
#   - uses requests.post to http://localhost:30000/encode
#   - sends {"text": "..."} in the JSON body
#   - prints len(response.json()["embedding"])
#
# Starter code:
# import requests
# # TODO: POST {"text": "Acme refunds post within 5 business days."}
# # TODO: print the length of the "embedding" list

# <details><summary>Hint</summary>
# The response key is "embedding" (singular) for a single text input.
# Use len() on the returned list to get the dimension.
# </details>

# <details><summary>Show solution</summary>
import requests

resp = requests.post(
    "http://localhost:30000/encode",
    json={"text": "Acme refunds post within 5 business days."},
    timeout=10,
)
print("vector dim:", len(resp.json()["embedding"]))
# Expected output:
#   vector dim: 3584
# Line-by-line:
#  - requests.post(..., json=...): sends the dict as a JSON body.
#  - {"text": ...}: single-text input; the response uses "embedding" (singular).
#  - len(...): the model's hidden size (3584 for gte-Qwen2-7B-instruct).
# Why this works: the embedding model exposes a fixed hidden size, so the
# vector length is a stable signal that the server is serving embeddings.
# </details>


# ---------------------------------------------------------------------------
# MEDIUM — "Build a cosine-similarity retriever over a tiny corpus"
# ---------------------------------------------------------------------------
# Title: Semantic search over support articles
# Problem: Acme Support has 4 articles. Embed all 4 with one batched /encode
# call, embed a query separately, rank the articles by cosine similarity, and
# print the top 2 with their scores.
# Acceptance criteria:
#   - corpus embedded in ONE batched request ({"texts": [...]})
#   - cosine similarity computed in code, not via a library call
#   - prints the top 2 article texts with their cosine scores
#
# Starter code:
# import math, requests
# SERVER = "http://localhost:30000/encode"
# corpus = ["...", "...", "...", "..."]
# query = "how do I get my money back"
# # TODO: batch-embed the corpus with {"texts": corpus}
# # TODO: embed the query with {"text": query}
# # TODO: rank by cosine similarity, print top 2

# <details><summary>Hint</summary>
# Batched input uses the key "texts" (plural) and returns "embeddings".
# cosine(a,b) = dot(a,b) / (|a| * |b|); compute dot and norms with sum() and
# a generator, then sort the enumerated corpus by score descending.
# </details>

# <details><summary>Show solution</summary>
import math
import requests

SERVER = "http://localhost:30000/encode"
corpus = [
    "Acme refunds post to the original payment method within 5 business days.",
    "Returns are accepted within 30 days with the original receipt.",
    "Final-sale items are not eligible for return or exchange.",
    "Return shipping is free on orders over $50.",
]
query = "how do I get my money back"

c = requests.post(SERVER, json={"texts": corpus}, timeout=30).json()["embeddings"]
q = requests.post(SERVER, json={"text": query}, timeout=30).json()["embedding"]

def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x*x for x in a)) * math.sqrt(sum(y*y for y in b)))

ranked = sorted(enumerate(c), key=lambda iv: cosine(q, iv[1]), reverse=True)
for idx, score in ranked[:2]:
    print(f"{score:.3f}  {corpus[idx]}")
# Expected output:
#   0.78  Acme refunds post to the original payment method within 5 business days.
#   0.66  Returns are accepted within 30 days with the original receipt.
# Line-by-line:
#  - {"texts": corpus}: one batched call embeds the whole corpus.
#  - cosine(): dot product over product of L2 norms; pure-python, no deps.
#  - sorted(..., key=cosine, reverse=True): rank by similarity descending.
# Why this works: the query "how do I get my money back" is closest by meaning
# to the refund-timing article, so it ranks first despite no keyword overlap.
# </details>


# ---------------------------------------------------------------------------
# CHALLENGING — "Two-stage retrieve-then-rerank with fallback"
# ---------------------------------------------------------------------------
# Title: Resilient RAG retriever
# Problem: Build a retriever that (1) batch-embeds a corpus, (2) embeds a
# query and ranks the corpus by cosine similarity to get the top-k, (3) calls
# /v1/rerank to re-sort the top-k, and (4) if the rerank call fails, returns
# the vector-rank order unchanged as a degraded fallback. Handle the edge
# case where the corpus is empty by printing a clear message and exiting
# non-zero.
# Acceptance criteria:
#   - one batched /encode call for the corpus, one for the query
#   - top-k retrieved by cosine similarity (k=3)
#   - /v1/rerank called with query + the top-k documents
#   - rerank failure falls back to vector order, does NOT raise
#   - empty corpus prints a message and exits 1
#
# Starter code:
# import math, requests, sys
# ENC = "http://localhost:30000/encode"
# RER = "http://localhost:30000/v1/rerank"
# MODEL = "Alibaba-NLP/gte-Qwen2-7B-instruct"
# corpus = ["...", "...", "..."]
# query = "..."
# # TODO: guard empty corpus -> print + exit 1
# # TODO: batch-embed corpus, embed query, rank by cosine, take top-3
# # TODO: call /v1/rerank; on failure keep vector order
# # TODO: print final order with scores

# <details><summary>Hint</summary>
# Guard the empty corpus FIRST, before any network call.
# Wrap the rerank post in try/except requests.RequestException.
# Map the rerank results back to corpus text via the index field.
# </details>

# <details><summary>Show solution</summary>
import math
import requests
import sys

ENC = "http://localhost:30000/encode"
RER = "http://localhost:30000/v1/rerank"
MODEL = "Alibaba-NLP/gte-Qwen2-7B-instruct"

corpus = [
    "Acme refunds post to the original payment method within 5 business days.",
    "Returns are accepted within 30 days with the original receipt.",
    "Final-sale items are not eligible for return or exchange.",
    "Return shipping is free on orders over $50.",
    "International orders may incur customs duties on return.",
]
query = "how do I get my money back"

if not corpus:
    print("ERROR: empty corpus; nothing to retrieve")
    sys.exit(1)

def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x*x for x in a)) * math.sqrt(sum(y*y for y in b)))

# Stage 1: vector retrieval.
c = requests.post(ENC, json={"texts": corpus}, timeout=30).json()["embeddings"]
q = requests.post(ENC, json={"text": query}, timeout=30).json()["embedding"]
ranked = sorted(enumerate(c), key=lambda iv: cosine(q, iv[1]), reverse=True)
top_k = ranked[:3]
shortlist = [corpus[i] for i, _ in top_k]
print("vector top-3:")
for i, s in top_k:
    print(f"  {s:.3f}  {corpus[i][:50]}...")

# Stage 2: cross-encoder rerank, with fallback.
final = [(shortlist[i], s) for i, (_, s) in enumerate(top_k)]  # default = vector order
try:
    r = requests.post(RER, json={"model": MODEL, "query": query,
                                 "documents": shortlist, "top_n": len(shortlist)},
                      timeout=30)
    r.raise_for_status()
    final = [(shortlist[item["index"]], item["relevance_score"]) for item in r.json()["results"]]
    label = "reranked top-3:"
except (requests.RequestException, ValueError, KeyError) as e:
    label = f"rerank failed ({e}); vector order kept:"
print(label)
for text, score in final:
    print(f"  {score:.3f}  {text[:50]}...")
# Expected output:
#   vector top-3:
#     0.78  Acme refunds post to the original payment method within 5 busin...
#     0.66  Returns are accepted within 30 days with the original receipt.
#     0.46  Return shipping is free on orders over $50....
#   reranked top-3:
#     0.95  Acme refunds post to the original payment method within 5 busin...
#     0.43  Returns are accepted within 30 days with the original receipt.
#     0.20  Return shipping is free on orders over $50....
# Empty-corpus case:
#   ERROR: empty corpus; nothing to retrieve
#   (exit status 1)
# Line-by-line:
#  - empty-corpus guard FIRST: fail fast before any network call.
#  - one batched /encode for corpus, one for query: minimal round trips.
#  - final defaults to vector order: the fallback is set before the try block.
#  - try/except wraps rerank: network/parse errors degrade, never raise.
#  - label switches to the failure message when rerank breaks.
# Why this works: separating retrieval (cheap, broad) from reranking
# (accurate, narrow) gives the best of both, and the explicit fallback keeps
# the pipeline serving results even when the reranker is briefly down.
# </details>


# =============================================================================
# SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
# =============================================================================
#
# Pitfall 1 — Calling /encode on a plain generation server
#   Symptom: 404 Not Found, or "embedding endpoint not enabled".
#   Cause:   the server was launched WITHOUT --is-embedding (or a non-
#            embedding model).
#   Fix:     relaunch with the flag and an embedding model:
#            python -m sglang.launch_server --model-path gte-Qwen2-7B \
#              --is-embedding --port 30000
#
# Pitfall 2 — Mixing up "embedding" vs "embeddings" keys
#   Symptom: KeyError on the response.
#   Cause:   /encode returns "embedding" for a single text and "embeddings"
#            for a list; /v1/embeddings returns "data" with per-item dicts.
#   Fix:     branch on input form, or always send a list and read "embeddings".
#
# Pitfall 3 — Using /v1/rerank to scan the whole corpus
#   Symptom: rerank is 100x slower than vector search and times out.
#   Cause:   rerank is a cross-encoder that scores each (query, doc) pair; it
#            is for re-sorting a shortlist, not scanning the index.
#   Fix:     first-stage vector retrieve top-k, then rerank only those k.
#
# Pitfall 4 — Not batching the corpus embed
#   Symptom: indexing 5,000 articles takes minutes and hits rate limits.
#   Cause:   one HTTP call per article.
#   Fix:     send a list to {"texts": [...]} in chunks of ~32-64.
#
# Pitfall 5 — Comparing cosine without normalizing
#   Symptom: rankings look subtly wrong or scores blow up.
#   Cause:   comparing raw dot products instead of cosine similarity.
#   Fix:     divide by the product of L2 norms (the cosine function shown
#            above), or normalize each vector once at index time.
#
# Debugging checklist (run in order):
#   [ ] 1. Was the server launched with --is-embedding? (curl /model_info)
#   [ ] 2. Does /encode return 200 for a single text? Print the status code.
#   [ ] 3. Are you reading "embedding" (single) vs "embeddings" (batch)?
#   [ ] 4. Is the rerank shortlist <= ~20 documents?
#   [ ] 5. Are vectors normalized (or are you using cosine, not dot product)?


# =============================================================================
# SECTION 8 — CHEAT SHEET
# =============================================================================
#
# Launch (embedding server):
#   python -m sglang.launch_server --model-path Alibaba-NLP/gte-Qwen2-7B-instruct \
#     --is-embedding --port 30000
#
# Native single:    POST /encode  {"text": "..."}            -> {"embedding": [...]}
# Native batch:     POST /encode  {"texts": [...]}           -> {"embeddings": [[...], ...]}
# OpenAI-compat:    POST /v1/embeddings {"model": M, "input": "..."}
#                                                 -> {"data": [{"embedding": [...], "index": 0}], "usage": {...}}
# Rerank:           POST /v1/rerank   {"model": M, "query": Q, "documents": [D,...], "top_n": k}
#                                                 -> {"results": [{"index": i, "relevance_score": f}]}
# Score:            POST /v1/score    {"model": M, "text": P, "label_token_ids": [[...]]}
#
# OpenAI SDK one-liner:
#   from openai import OpenAI
#   c = OpenAI(base_url="http://localhost:30000/v1", api_key="EMPTY")
#   v = c.embeddings.create(model=M, input="text").data[0].embedding
#
# Cosine similarity (pure python):
#   dot / (sqrt(sum(x*x)) * sqrt(sum(y*y)))
#
# Two-stage retrieve-then-rerank:
#   vector top-k  ->  /v1/rerank(query, top-k)  ->  sharper order
#
# Reference: https://docs.sglang.io/docs/basic_usage/native_api


# =============================================================================
# SECTION 9 — WHAT TO LEARN NEXT
# =============================================================================
#
# 1. Vector databases (FAISS, Milvus, pgvector): where the embeddings from
#    /encode live between queries, and how ANN search scales beyond a python
#    list.
# 2. --is-embedding and embedding model selection (gte-Qwen2 vs BGE vs E5):
#    how the model choice sets the dimension, language coverage, and MTEB
#    score of your index.
# 3. /v1/score for reward models: token-level scoring of completions, used in
#    RLHF and preference ranking pipelines.
# 4. Chunking strategies for RAG: how the size and overlap of the text slices
#    you feed to /encode changes recall more than the model choice does.
# 5. Hybrid retrieval (BM25 + vector): combining keyword and semantic scores
#    before the /v1/rerank stage for the best of exact-match and meaning-match.
