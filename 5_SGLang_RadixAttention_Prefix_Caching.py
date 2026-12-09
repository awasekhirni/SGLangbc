# =============================================================================
# File: 5_SGLang_RadixAttention_Prefix_Caching.py
# =============================================================================
"""
TECHNICAL CARD #5 — SGLang RadixAttention & Prefix Caching (Conceptual)
=======================================================================
Category      : Core Architecture — Caching
Skill level   : Beginner
Language      : Python 3.10+ (standard library only — no SGLang install needed)
Runtime       : `python 5_SGLang_RadixAttention_Prefix_Caching.py`

WHAT THIS FILE IS
-----------------
A learn-by-coding technical card. All documentation lives in comments and
docstrings (this is a .py file, not a .md file). Every code block is real,
runnable Python that SIMULATES RadixAttention's bookkeeping so you can see
cache hits, prefix reuse, LRU eviction, and hit-rate metrics without a GPU.

The simulation is faithful to the *idea* of RadixAttention, not to SGLang's
C++/CUDA internals. Real SGLang snippets appear as comments and are marked
"requires sglang".

CARD METADATA (from the source card)
------------------------------------
Frameworks / classes : RadixAttention, sglang.RadixCache
Key hyperparameters  : mem_fraction_static, radix_eviction_policy (LRU on leaves)
Complexity           : O(prefix_length) radix-tree lookup, which AVOIDS
                       redundant O(prefix_length x model_depth) prefill compute.
Pros                 : automatic; fine-grained at arbitrary prefix boundaries;
                       works with branching (tree) structures; no app changes.
Cons                 : tree lookup/eviction overhead; a hit requires an EXACT
                       prefix match (tenant/LoRA isolation via extra_key).
Benchmark metrics    : prefix cache hit rate (%), TTFT reduction (%),
                       prefill FLOPs saved.
References           : Zheng et al. 2024, "SGLang: Efficient Execution of
                       Structured Language Model Programs" (arXiv:2312.07104).
Run order            : sections are executed top-to-bottom by main().
"""

# =============================================================================
# SECTION 1 — WHAT IS RadixAttention & PREFIX CACHING? (ELI5)
# =============================================================================
# Imagine a library where the librarian must COPY a book out loud, word by word,
# before anyone can read it. Many books start with the SAME foreword.
#
# Without prefix caching: every request copies the whole book again, foreword
# included, from word one.
#
# With RadixAttention: the library keeps one special shelf. The first time any
# foreword is copied, it is filed on that shelf — and it is filed like a family
# tree: all books that start with the same words share the same branch, and the
# shelf splits into a new branch only at the exact word where two books differ.
#
# Next time someone asks for a book whose foreword is already on the shelf, the
# librarian starts copying from the FIRST WORD THAT IS NEW. Shared beginnings
# are never copied twice. When the shelf gets full, the librarian throws away
# the branch nobody has touched for the longest time (least recently used).
#
# So in code, that means: the KV cache is stored as a radix tree keyed by token
# prefixes, and each request only prefills the suffix it does not already share.

def section_1_eli5() -> None:
    """No computation here — this is the narrative bridge to code."""
    # The analogy in one line:
    analogy = "library shelf of shared forewords, branching where books differ"
    code_meaning = "a radix tree over tokens; prefill only the unmatched suffix"
    print(f"[S1] analogy      : {analogy}")
    print(f"[S1] in code      : {code_meaning}")


# =============================================================================
# SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
# =============================================================================
# The pain: LLM inference has two phases. PREFILL turns the prompt tokens into
# KV cache (compute-bound, expensive). DECODE generates new tokens. If every
# request re-prefills its full prompt, you burn GPU FLOPs on text the server
# has already processed many times — and time-to-first-token (TTFT) suffers.

def section_2_before() -> int:
    """BEFORE: every request prefills the whole prompt. No reuse at all."""
    def prefill_cost(tokens):        # toy cost model: 1 unit per prompt token
        return len(tokens)

    SYS = ("You", "are", "a", "support", "agent", ".")          # 6 shared tokens
    Q1 = ("Reset", "password", "?")
    Q2 = ("Where", "is", "my", "order", "?")
    requests = [SYS + Q1, SYS + Q1, SYS + Q2, SYS + Q2]

    total = 0
    for prompt in requests:
        total += prefill_cost(prompt)   # full prompt, every single time
    print(f"[S2] BEFORE prefill work = {total} token-units")
    return total


def section_2_after() -> int:
    """AFTER: remember prompts already prefilled (exact match, dumb version)."""
    def prefill_cost(tokens):
        return len(tokens)

    SYS = ("You", "are", "a", "support", "agent", ".")
    Q1 = ("Reset", "password", "?")
    Q2 = ("Where", "is", "my", "order", "?")
    requests = [SYS + Q1, SYS + Q1, SYS + Q2, SYS + Q2]

    seen = set()                    # exact-prompt cache (the crude ancestor)
    total = 0
    for prompt in requests:
        hit = len(prompt) if prompt in seen else 0   # all-or-nothing hit
        total += len(prompt) - hit                   # only prefill the rest
        seen.add(prompt)
    print(f"[S2] AFTER  prefill work = {total} token-units")
    return total


# Why this improves things:
# Readability: the cache decision is one line, not scattered through call sites.
# Performance: 50% of prefill work disappears even with this CRUDE exact-match
# cache. Real traffic is almost never byte-identical — but it almost ALWAYS
# shares a *prefix* (system prompt, few-shot block, retrieved document). That is
# exactly the gap the radix tree closes in Section 3.
#
# Expected output:
#   [S2] BEFORE prefill work = 56 token-units
#   [S2] AFTER  prefill work = 28 token-units


# =============================================================================
# SECTION 3 — CORE MENTAL MODEL
# =============================================================================
# 1. The cache IS a radix tree: one node per token, children keyed by the NEXT
#    token. (Production SGLang path-compresses edges into token spans; the
#    lookup semantics are identical.)
# 2. A node exists  <=>  its KV cache entry is resident. Deleting a node throws
#    away its KV — and a node can only be deleted when it has no children.
# 3. Lookup is O(prefix_length): walk down from the root while children exist,
#    stop at the first miss. Everything walked = "already prefilled".
# 4. Insert stores the whole path; only the suffix nodes are new work.
# 5. Eviction is LRU over LEAVES (the eviction policy from the card):
#    drop the least-recently-touched leaf, then its parent may become a leaf.
#
# ASCII view of a cache after 3 chat requests sharing a system prompt:
#
#   root
#    └── "<sys>" ─ You ─ are ─ a ─ support ─ agent ─ "."
#                                            │
#                                            ├── How ─ do ─ I ─ reset ─ my ─ password ─ "?"
#                                            │                              └── <asst> ─ Click ...
#                                            └── Where ─ is ─ my ─ order ─ "?"
#
#   A request for "<sys> You are a support agent . Where is my order ?"
#   walks 8 nodes (the shared branch) and prefills only the 5-token suffix.
#
# COMMON MISCONCEPTIONS (corrected):
#   * "A similar prompt hits the cache."  -> NO. Tokens must match EXACTLY,
#     left to right, from the very first token.
#   * "The cache survives a server restart." -> NO. It lives in GPU memory of
#     that server process; restart = cold cache.
#   * "Prefix caching is free." -> NO. Tree lookup + eviction cost something.
#     It wins when prefixes are long and reused; it can lose on unique traffic.

MODEL_DEPTH = 32                 # toy transformer depth (layers)
FLOPS_PER_TOKEN_PER_LAYER = 2    # illustrative constant: 2 matmuls per layer


def prefill_flops(n_tokens: int) -> int:
    """Turn 'tokens prefilled' into a toy FLOP number for the benchmark metric."""
    return n_tokens * MODEL_DEPTH * FLOPS_PER_TOKEN_PER_LAYER


class RadixCache:
    """
    Token-level radix tree (trie) mirroring SGLang's RadixAttention bookkeeping.

    This is the shared toolkit used by Sections 4 and 5. It is intentionally
    small: nodes are dicts, tokens are strings (real tokens are ints — anything
    hashable works).
    """

    def __init__(self, capacity_tokens: int) -> None:
        self.capacity = capacity_tokens                 # max cached tokens
        self.root = {"tok": None, "kids": {}, "t": 0, "parent": None}
        self.size = 0                                   # nodes below root
        self.clock = 0                                  # logical LRU clock
        self.matched_total = 0                          # cached tokens served
        self.requested_total = 0                        # tokens asked for

    # ---------- read path ----------
    def match_prefix(self, tokens) -> int:
        """Return how many leading tokens are already resident in the cache."""
        node, matched = self.root, 0
        path = [self.root]
        for tok in tokens:
            child = node["kids"].get(tok)               # O(1) child lookup
            if child is None:                           # first miss ends the walk
                break
            node = child
            path.append(node)
            matched += 1
        self.clock += 1
        for n in path:                                  # LRU touch on the hit path
            n["t"] = self.clock
        self.matched_total += matched
        self.requested_total += len(tokens)
        return matched

    # ---------- write path ----------
    def insert(self, tokens) -> None:
        """Store the full token path; new nodes == newly prefilled tokens."""
        self.clock += 1
        node = self.root
        for tok in tokens:
            child = node["kids"].get(tok)
            if child is None:
                child = {"tok": tok, "kids": {}, "t": self.clock, "parent": node}
                node["kids"][tok] = child
                self.size += 1                          # one more cached token
            child["t"] = self.clock
            node = child
        self._evict()                                   # enforce the budget

    # ---------- eviction: LRU over leaves ----------
    def _evict(self) -> None:
        while self.size > self.capacity:
            leaf = self._lru_leaf()
            if leaf is None:                            # nothing left to evict
                break
            del leaf["parent"]["kids"][leaf["tok"]]     # drop the KV entry
            self.size -= 1

    def _lru_leaf(self):
        """Oldest-touched leaf node, or None if the tree is empty."""
        best, stack = None, [self.root]
        while stack:
            n = stack.pop()
            if n["parent"] is not None and not n["kids"]:   # a real leaf
                if best is None or n["t"] < best["t"]:
                    best = n
            stack.extend(n["kids"].values())
        return best

    @property
    def hit_rate(self) -> float:
        if self.requested_total == 0:
            return 0.0
        return self.matched_total / self.requested_total


# =============================================================================
# SECTION 4 — APPLICATION SCENARIOS
# =============================================================================

BASE_MS = 5.0           # fixed per-request overhead (scheduling, batching)
MS_PER_TOKEN = 0.8      # toy prefill cost per token (drives TTFT)


# -----------------------------------------------------------------------------
# SCENARIO 4A — Multi-turn chat with a fixed system prompt (web / API)
# -----------------------------------------------------------------------------
# Problem: every turn of every conversation resends the same system prompt, and
# every follow-up turn resends the entire prior conversation.
# Why RadixAttention fits: the shared prefix is huge and grows monotonically, so
# the second turn onwards prefills only the NEW user message.
def scenario_4a_multi_turn_chat() -> None:
    SYSTEM = ("<sys>", "You", "are", "a", "support", "agent", ".", "<end>")
    Q1 = ("How", "do", "I", "reset", "my", "password", "?")
    A1 = ("<asst>", "Click", "the", "reset", "link", ".")     # model's turn-1 answer
    Q2 = ("My", "invoice", "is", "missing", ".")
    Q3 = ("Where", "is", "my", "order", "?")

    requests = [
        ("turn 1", SYSTEM + Q1),                    # 15 tokens, cache cold
        ("turn 2", SYSTEM + Q1 + A1 + Q2),          # 26 tokens, 15 already cached
        ("new chat", SYSTEM + Q3),                  # 13 tokens, system prompt cached
    ]

    cache = RadixCache(capacity_tokens=1024)
    naive_ms = cached_ms = 0.0

    for label, toks in requests:
        matched = cache.match_prefix(toks)          # walk the radix tree
        prefilled = len(toks) - matched             # only the suffix costs compute
        cache.insert(toks)                          # store what we just computed
        t_naive = BASE_MS + MS_PER_TOKEN * len(toks)
        t_cached = BASE_MS + MS_PER_TOKEN * prefilled
        naive_ms += t_naive
        cached_ms += t_cached
        print(f"{label:<10} tokens={len(toks):>2}  cached={matched:>2}  "
              f"prefilled={prefilled:>2}  ttft {t_naive:>4.1f}ms -> {t_cached:>4.1f}ms")

    print(f"total ttft {naive_ms:.1f}ms -> {cached_ms:.1f}ms  "
          f"(hit rate {cache.hit_rate * 100:.1f}%, "
          f"flops saved {prefill_flops(cache.matched_total)})")

    # Expected output:
    # turn 1     tokens=15  cached= 0  prefilled=15  ttft 17.0ms -> 17.0ms
    # turn 2     tokens=26  cached=15  prefilled=11  ttft 25.8ms -> 13.8ms
    # new chat   tokens=13  cached= 8  prefilled= 5  ttft 15.4ms ->  9.0ms
    # total ttft 58.2ms -> 39.8ms  (hit rate 42.6%, flops saved 1472)


# -----------------------------------------------------------------------------
# SCENARIO 4B — Few-shot batch classification (data processing)
# -----------------------------------------------------------------------------
# Problem: 10 identical few-shot examples precede every document in a batch job.
# Why RadixAttention fits: the shared prefix ends at an ARBITRARY boundary —
# exactly after "Review:" — and the tree still reuses it. A whole-prompt cache
# would miss on every document.
def scenario_4b_few_shot_batch() -> None:
    FEWSHOT = ("<shot>", "Review:", "great", "->", "POS",
               "<shot>", "Review:", "awful", "->", "NEG")     # 10 tokens
    docs = [
        ("battery", "died", "after", "a", "day"),
        ("screen", "is", "gorgeous"),
        ("refund", "never", "arrived"),
        ("works", "great", "so", "far"),
    ]

    cache = RadixCache(capacity_tokens=4096)
    total_tokens = total_prefilled = 0

    for i, doc in enumerate(docs, start=1):
        # Every prompt = FEWSHOT + "Review:" + document words + "->"
        prompt = FEWSHOT + ("Review:",) + doc + ("->",)
        matched = cache.match_prefix(prompt)            # 0, then 11, 11, 11
        prefilled = len(prompt) - matched
        cache.insert(prompt)
        total_tokens += len(prompt)
        total_prefilled += prefilled
        print(f"doc {i}: tokens={len(prompt):>2} cached={matched:>2} "
              f"prefilled={prefilled:>2}")

    saved = (1 - total_prefilled / total_tokens) * 100
    print(f"prefill work: {total_tokens} -> {total_prefilled} tokens "
          f"({saved:.1f}% saved)")

    # Expected output:
    # doc 1: tokens=17 cached= 0 prefilled=17
    # doc 2: tokens=15 cached=11 prefilled= 4
    # doc 3: tokens=15 cached=11 prefilled= 4
    # doc 4: tokens=16 cached=11 prefilled= 5
    # prefill work: 63 -> 30 tokens (52.4% saved)


# -----------------------------------------------------------------------------
# SCENARIO 4C — RAG CLI with tenant isolation (CLI / automation)
# -----------------------------------------------------------------------------
# Problem: a CLI answers many questions about the SAME retrieved document, so
# the document context is a perfect shared prefix. But the service is multi-
# tenant: tenant A must never reuse tenant B's private document KV cache.
# Why RadixAttention fits: reuse the context prefix, and put the tenant key in
# the cache key (SGLang's `extra_key`) so prefixes never cross tenants.
def scenario_4c_rag_cli(isolate_tenants: bool) -> dict:
    CONTEXT = ("<doc>", "Refunds", "are", "processed", "within",
               "30", "days", ".", "<end>")                       # 9 tokens
    QUESTIONS = [
        ("How", "long", "do", "refunds", "take", "?"),
        ("Can", "I", "get", "store", "credit", "?"),
        ("What", "about", "partial", "refunds", "?"),
    ]

    def make_key(tenant: str, question) -> tuple:
        """Tenant marker is part of the key -> the tree branches per tenant."""
        tenant_tag = (f"<tenant:{tenant}>",) if isolate_tenants else ()
        return tenant_tag + CONTEXT + question

    cache = RadixCache(capacity_tokens=4096)
    prefilled_total = 0
    for q in QUESTIONS:
        toks = make_key("acme", q)
        matched = cache.match_prefix(toks)
        prefilled_total += len(toks) - matched
        cache.insert(toks)

    acme_hit = cache.hit_rate                    # measured before the probe
    globex_tokens = make_key("globex", QUESTIONS[0])
    globex_matched = cache.match_prefix(globex_tokens)   # must be 0 if isolated

    return {
        "isolate": isolate_tenants,
        "prefilled": prefilled_total,
        "hit_rate": acme_hit,
        "globex_reused": globex_matched,
    }

    # Expected output (see main() for the printed comparison):
    # isolate=True  : acme prefilled=27 tokens, hit rate=42.6%, globex reused=0
    # isolate=False : acme prefilled=26 tokens, hit rate=40.9%, globex reused=9  <-- LEAK


# =============================================================================
# SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
# =============================================================================
# Build a prefix cache in four steps. Each step is complete and runnable.

# -----------------------------------------------------------------------------
# STEP 1 — the smallest thing that saves work: exact-prompt memoisation
# -----------------------------------------------------------------------------
class CacheStep1:
    """Remembers WHOLE prompts only. Zero tree, zero partial reuse."""

    def __init__(self) -> None:
        self.seen = set()                       # full token tuples already prefilled

    def match_prefix(self, tokens) -> int:
        key = tuple(tokens)
        return len(key) if key in self.seen else 0   # all-or-nothing

    def insert(self, tokens) -> None:
        self.seen.add(tuple(tokens))


def step_1() -> None:
    cache = CacheStep1()
    prompt = ("You", "are", "a", "support", "agent", ".")
    for i in (1, 2):
        hit = cache.match_prefix(prompt)
        print(f"req{i}: tokens={len(prompt)} cached={hit} prefilled={len(prompt) - hit}")
        cache.insert(prompt)

    longer = prompt + ("Hi",)
    print(f"req3 (prompt + 'Hi'): cached={cache.match_prefix(longer)} "
          f"prefilled={len(longer) - cache.match_prefix(longer)}")

    # How to run: python 5_SGLang_RadixAttention_Prefix_Caching.py
    # Expected output:
    # req1: tokens=6 cached=0 prefilled=6
    # req2: tokens=6 cached=6 prefilled=0
    # req3 (prompt + 'Hi'): cached=0 prefilled=7
    #
    # PREDICT BEFORE YOU RUN: why does req3 get 0 instead of 6?
    # (Answer: it is not an exact key. Real traffic is almost never identical —
    #  that miss is what Step 2 fixes.)


# -----------------------------------------------------------------------------
# STEP 2 — a token trie: match ANY cached prefix, not just whole prompts
# -----------------------------------------------------------------------------
class CacheStep2:
    """Token-level radix tree: shared prefixes are matched token by token."""

    def __init__(self) -> None:
        self.root = {"tok": None, "kids": {}}
        self.size = 0                            # number of cached tokens

    def match_prefix(self, tokens) -> int:
        node, matched = self.root, 0
        for tok in tokens:
            node = node["kids"].get(tok)         # follow the child for this token
            if node is None:                     # miss -> stop, return what we got
                break
            matched += 1
        return matched

    def insert(self, tokens) -> None:
        node = self.root
        for tok in tokens:
            child = node["kids"].get(tok)
            if child is None:                    # new token -> new cached node
                child = {"tok": tok, "kids": {}}
                node["kids"][tok] = child
                self.size += 1
            node = child


def step_2() -> None:
    SYS = ("You", "are", "a", "support", "agent", ".")
    P1 = SYS + ("Reset", "password", "?")
    P2 = SYS + ("Reset", "password", "?", "Thanks")
    P3 = SYS + ("Where", "is", "my", "order", "?")

    cache = CacheStep2()
    for label, prompt in (("P1", P1), ("P2", P2), ("P3", P3)):
        matched = cache.match_prefix(prompt)
        cache.insert(prompt)
        print(f"{label:<3}: cached={matched:>2} prefilled={len(prompt) - matched:>2} "
              f"size={cache.size:>2}")

    # Expected output:
    # P1 : cached= 0 prefilled= 9 size= 9
    # P2 : cached= 9 prefilled= 1 size=10
    # P3 : cached= 6 prefilled= 5 size=15
    #
    # PREDICT BEFORE YOU RUN: P3 shares only the 6-token system prompt with P1.
    # Which node does P3 branch from? (Answer: the "." node — the tree splits
    # exactly where the prompts diverge.)
    #
    # NOTE: real SGLang compresses single-child chains into one edge holding a
    # token span, so a radix node can cover many tokens. Lookup is unchanged.


# -----------------------------------------------------------------------------
# STEP 3 — add LRU-over-leaves eviction so the cache respects a token budget
# -----------------------------------------------------------------------------
class CacheStep3:
    """Step 2 + a capacity budget and least-recently-used leaf eviction."""

    def __init__(self, capacity_tokens: int) -> None:
        self.capacity = capacity_tokens
        self.root = {"tok": None, "kids": {}, "t": 0, "parent": None}
        self.size = 0
        self.clock = 0

    def match_prefix(self, tokens) -> int:
        node, matched = self.root, 0
        path = [self.root]
        for tok in tokens:
            child = node["kids"].get(tok)
            if child is None:
                break
            node = child
            path.append(node)
            matched += 1
        self.clock += 1
        for n in path:                           # refresh recency on the hit path
            n["t"] = self.clock
        return matched

    def insert(self, tokens) -> None:
        self.clock += 1
        node = self.root
        for tok in tokens:
            child = node["kids"].get(tok)
            if child is None:
                child = {"tok": tok, "kids": {}, "t": self.clock, "parent": node}
                node["kids"][tok] = child
                self.size += 1
            child["t"] = self.clock
            node = child
        self._evict()

    def _evict(self) -> None:
        while self.size > self.capacity:         # over budget -> keep dropping
            leaf = self._lru_leaf()
            if leaf is None:
                break
            del leaf["parent"]["kids"][leaf["tok"]]
            self.size -= 1

    def _lru_leaf(self):
        best, stack = None, [self.root]
        while stack:
            n = stack.pop()
            if n["parent"] is not None and not n["kids"]:
                if best is None or n["t"] < best["t"]:
                    best = n
            stack.extend(n["kids"].values())
        return best


def step_3() -> None:
    SYS = ("You", "are", "a", "support", "agent", ".")
    P1 = SYS + ("Reset", "password", "?")
    P2 = SYS + ("Reset", "password", "?", "Thanks")
    P3 = SYS + ("Where", "is", "my", "order", "?")

    cache = CacheStep3(capacity_tokens=12)       # tight budget on purpose
    for label, prompt in (("P1", P1), ("P2", P2), ("P3", P3), ("P2 (again)", P2)):
        matched = cache.match_prefix(prompt)
        cache.insert(prompt)
        print(f"{label:<10} cached={matched:>2}  prefilled={len(prompt) - matched:>2}  "
              f"size={cache.size:>2}")

    # Expected output:
    # P1         cached= 0  prefilled= 9  size= 9
    # P2         cached= 9  prefilled= 1  size=10
    # P3         cached= 6  prefilled= 5  size=12
    # P2 (again) cached= 7  prefilled= 3  size=12
    #
    # PREDICT BEFORE YOU RUN: why does the final P2 only hit 7 tokens even
    # though it hit 9 earlier? (Answer: P3 overflowed the budget, so LRU evicted
    # the tail of the P1/P2 branch — "password", "?", "Thanks" — leaving only
    # the system prompt plus "Reset".)


# -----------------------------------------------------------------------------
# STEP 4 — harden: validation, iterable support, and hit-rate statistics
# -----------------------------------------------------------------------------
class CacheStep4(CacheStep3):
    """Step 3 + input validation + the metrics you actually report."""

    def __init__(self, capacity_tokens: int) -> None:
        if not isinstance(capacity_tokens, int) or capacity_tokens <= 0:
            raise ValueError(
                f"capacity_tokens must be a positive int, got {capacity_tokens!r}")
        super().__init__(capacity_tokens)
        self.requests = 0
        self.requested_tokens = 0
        self.matched_tokens = 0

    @staticmethod
    def _validate(tokens) -> tuple:
        tokens = tuple(tokens)                       # accept lists / generators
        if not tokens:
            raise ValueError("token sequence must not be empty")
        for tok in tokens:
            try:
                hash(tok)                            # tokens are dict keys
            except TypeError:
                raise TypeError(f"token {tok!r} is not hashable") from None
        return tokens

    def match_prefix(self, tokens) -> int:
        tokens = self._validate(tokens)
        matched = super().match_prefix(tokens)
        self.requests += 1
        self.requested_tokens += len(tokens)
        self.matched_tokens += matched
        return matched

    def insert(self, tokens) -> None:
        super().insert(self._validate(tokens))

    def stats(self) -> str:
        rate = (0.0 if self.requested_tokens == 0
                else self.matched_tokens / self.requested_tokens)
        return (f"requests={self.requests} matched={self.matched_tokens} "
                f"requested={self.requested_tokens} hit_rate={rate * 100:.1f}%")


def step_4() -> None:
    try:
        CacheStep4(capacity_tokens=0)                # reject a nonsense budget
    except ValueError as exc:
        print(f"ValueError: {exc}")

    cache = CacheStep4(capacity_tokens=64)
    cache.insert(("a", "b", "c", "d"))
    print("match_1 =", cache.match_prefix(("a", "b", "c", "d", "e")))   # 4
    print("match_2 =", cache.match_prefix(("a", "b", "x")))             # 2

    for bad in ((), (["bad"],)):                     # empty, then unhashable
        try:
            cache.insert(bad)
        except (ValueError, TypeError) as exc:
            print(f"{type(exc).__name__}: {exc}")

    print("stats:", cache.stats())

    # Expected output:
    # ValueError: capacity_tokens must be a positive int, got 0
    # match_1 = 4
    # match_2 = 2
    # ValueError: token sequence must not be empty
    # TypeError: token ['bad'] is not hashable
    # stats: requests=2 matched=6 requested=8 hit_rate=75.0%
    #
    # PREDICT BEFORE YOU RUN: after the failed insert attempts, is the cache
    # still usable? (Answer: yes — validation happens BEFORE any tree mutation,
    # so a rejected request never corrupts the cache.)


# =============================================================================
# SECTION 6 — EXERCISES + SOLUTIONS
# =============================================================================

# -----------------------------------------------------------------------------
# EXERCISE 1 (EASY) — "Measure the shared prefix"
# -----------------------------------------------------------------------------
# Problem statement
#   Given a trie that has already stored three prompts, implement
#   `cached_len(tokens)` so it returns how many leading tokens are resident.
# Acceptance criteria
#   * Stops at the first token with no matching child (no exceptions).
#   * Returns 0 for a completely unseen prompt.
#   * Does not mutate the trie.
# Starter code
def exercise_1_starter() -> None:
    class Trie:
        def __init__(self) -> None:
            self.root = {"kids": {}}

        def insert(self, tokens) -> None:
            node = self.root
            for tok in tokens:
                node = node["kids"].setdefault(tok, {"kids": {}})

        def cached_len(self, tokens) -> int:
            # TODO: walk from self.root following `tokens`.
            # TODO: stop at the first token with no child.
            # TODO: return the number of tokens successfully walked.
            raise NotImplementedError

    trie = Trie()
    for prompt in (("You", "are", "a", "bot", "."),
                   ("You", "are", "a", "bot", ".", "Hi"),
                   ("Summarize", ":", "refunds")):
        trie.insert(prompt)

    for query in (("You", "are", "a", "bot", ".", "Bye"),
                  ("You", "are", "a", "helper"),
                  ("Summarize", ":", "invoices"),
                  ("Totally", "new")):
        print(trie.cached_len(query))


# Hints
# <details><summary>Hint 1</summary>
# Keep two variables: `node` (current position) and `n` (tokens matched so far).
# </details>
# <details><summary>Hint 2</summary>
# `node["kids"].get(tok)` returns None on a miss — that is your stop condition.
# </details>
# <details><summary>Hint 3</summary>
# A miss means the CURRENT token is not cached, so do not increment `n` for it.
# </details>

def exercise_1_solution() -> None:
    """Full solution — independent and runnable on its own."""

    class Trie:
        def __init__(self) -> None:
            self.root = {"kids": {}}

        def insert(self, tokens) -> None:
            node = self.root
            for tok in tokens:
                node = node["kids"].setdefault(tok, {"kids": {}})

        def cached_len(self, tokens) -> int:
            node, n = self.root, 0
            for tok in tokens:                        # walk token by token
                node = node["kids"].get(tok)          # descend or get None
                if node is None:                      # first miss ends the match
                    break
                n += 1                                # this token IS cached
            return n                                  # read-only: no mutation

    trie = Trie()
    for prompt in (("You", "are", "a", "bot", "."),
                   ("You", "are", "a", "bot", ".", "Hi"),
                   ("Summarize", ":", "refunds")):
        trie.insert(prompt)

    for query in (("You", "are", "a", "bot", ".", "Bye"),
                  ("You", "are", "a", "helper"),
                  ("Summarize", ":", "invoices"),
                  ("Totally", "new")):
        print(trie.cached_len(query))

    # Expected output:
    # 5
    # 3
    # 2
    # 0
    #
    # Line-by-line, the key parts:
    #   node, n = self.root, 0        -> start above the first token
    #   node["kids"].get(tok)         -> O(1) child lookup per token
    #   if node is None: break        -> first divergence ends the shared prefix
    #   n += 1                        -> only counted AFTER a successful descent
    #
    # Why this works: every stored prompt shares one root-to-leaf path, so the
    # number of consecutive successful descents IS the cached prefix length.
    # The walk is O(prefix length) and touches nothing but the path.


# -----------------------------------------------------------------------------
# EXERCISE 2 (MEDIUM) — "Add LRU leaf eviction under a token budget"
# -----------------------------------------------------------------------------
# Problem statement
#   The cache below enforces no capacity. Implement `_evict()` so that after
#   every insert, `size <= capacity`. Evict least-recently-touched LEAVES first,
#   cascading upward when a parent becomes a leaf.
# Acceptance criteria
#   * After every `insert`, `self.size <= self.capacity`.
#   * The least-recently-touched leaf path is the one dropped.
#   * Eviction never deletes a node that still has children.
# Starter code
def exercise_2_starter() -> None:
    class LruCache:
        def __init__(self, capacity: int) -> None:
            self.capacity = capacity
            self.root = {"tok": None, "kids": {}, "t": 0, "parent": None}
            self.size = 0
            self.clock = 0

        def match_prefix(self, tokens) -> int:
            node, matched, path = self.root, 0, [self.root]
            for tok in tokens:
                child = node["kids"].get(tok)
                if child is None:
                    break
                node = child
                path.append(node)
                matched += 1
            self.clock += 1
            for n in path:
                n["t"] = self.clock
            return matched

        def insert(self, tokens) -> None:
            self.clock += 1
            node = self.root
            for tok in tokens:
                child = node["kids"].get(tok)
                if child is None:
                    child = {"tok": tok, "kids": {}, "t": self.clock, "parent": node}
                    node["kids"][tok] = child
                    self.size += 1
                child["t"] = self.clock
                node = child
            self._evict()

        def _evict(self) -> None:
            # TODO: while self.size > self.capacity, find the LRU leaf,
            # TODO: unlink it from its parent, and decrement self.size.
            raise NotImplementedError

        def _lru_leaf(self):
            # TODO: DFS the tree, collect leaves (nodes with no kids, not root),
            # TODO: return the one with the smallest ["t"].
            raise NotImplementedError

    cache = LruCache(capacity=8)
    A = ("a1", "a2", "a3", "a4", "a5")
    B = ("b1", "b2", "b3", "b4")
    C = ("c1", "c2", "c3")
    cache.insert(A)
    cache.insert(B)
    print(f"after A+B: size={cache.size}, A={cache.match_prefix(A)}, "
          f"B={cache.match_prefix(B)}")
    cache.insert(C)
    print(f"after C:   size={cache.size}, A={cache.match_prefix(A)}, "
          f"B={cache.match_prefix(B)}")


# Hints
# <details><summary>Hint 1</summary>
# Unlinking a leaf is `del leaf["parent"]["kids"][leaf["tok"]]`.
# </details>
# <details><summary>Hint 2</summary>
# After deleting a leaf its parent may now have zero children — the while loop
# in `_evict` handles that automatically if you re-scan each iteration.
# </details>
# <details><summary>Hint 3</summary>
# Guard against an empty tree: `_lru_leaf` must return None so `_evict` can stop.
# </details>

def exercise_2_solution() -> None:
    """Full solution — independent and runnable on its own."""

    class LruCache:
        def __init__(self, capacity: int) -> None:
            self.capacity = capacity
            self.root = {"tok": None, "kids": {}, "t": 0, "parent": None}
            self.size = 0
            self.clock = 0

        def match_prefix(self, tokens) -> int:
            node, matched, path = self.root, 0, [self.root]
            for tok in tokens:
                child = node["kids"].get(tok)
                if child is None:
                    break
                node = child
                path.append(node)
                matched += 1
            self.clock += 1
            for n in path:                       # LRU touch
                n["t"] = self.clock
            return matched

        def insert(self, tokens) -> None:
            self.clock += 1
            node = self.root
            for tok in tokens:
                child = node["kids"].get(tok)
                if child is None:
                    child = {"tok": tok, "kids": {}, "t": self.clock, "parent": node}
                    node["kids"][tok] = child
                    self.size += 1               # newly cached token
                child["t"] = self.clock
                node = child
            self._evict()                        # budget is enforced on write

        def _evict(self) -> None:
            while self.size > self.capacity:
                leaf = self._lru_leaf()
                if leaf is None:                 # empty tree: nothing to drop
                    break
                del leaf["parent"]["kids"][leaf["tok"]]   # unlink the leaf
                self.size -= 1

        def _lru_leaf(self):
            best, stack = None, [self.root]
            while stack:
                n = stack.pop()
                if n["parent"] is not None and not n["kids"]:
                    if best is None or n["t"] < best["t"]:
                        best = n                 # keep the oldest leaf
                stack.extend(n["kids"].values())
            return best

    cache = LruCache(capacity=8)
    A = ("a1", "a2", "a3", "a4", "a5")
    B = ("b1", "b2", "b3", "b4")
    C = ("c1", "c2", "c3")
    cache.insert(A)
    cache.insert(B)
    print(f"after A+B: size={cache.size}, A={cache.match_prefix(A)}, "
          f"B={cache.match_prefix(B)}")
    cache.insert(C)
    print(f"after C:   size={cache.size}, A={cache.match_prefix(A)}, "
          f"B={cache.match_prefix(B)}")

    # Expected output:
    # after A+B: size=8, A=4, B=4
    # after C:   size=8, A=2, B=4
    #
    # Line-by-line, the key parts:
    #   while self.size > self.capacity   -> repeat until back in budget
    #   del leaf["parent"]["kids"][tok]   -> removes the KV entry + the node
    #   self.size -= 1                    -> one cached token gone per deletion
    #   n["parent"] is not None and not n["kids"]  -> a real leaf, not the root
    #
    # Why this works: a node's KV is only discardable when no child depends on
    # it, so evicting leaves bottom-up is always safe. Re-scanning each pass
    # naturally cascades: after dropping "a5", "a4" becomes the next LRU leaf.


# -----------------------------------------------------------------------------
# EXERCISE 3 (CHALLENGING) — "Tenant-isolated cache with edge-case hardening"
# -----------------------------------------------------------------------------
# Problem statement
#   Build `TenantCache` where tenant A can never match tenant B's prefix, and
#   which survives adversarial inputs.
# Acceptance criteria
#   * `match(tenant, tokens)` returns the cached prefix length FOR THAT TENANT.
#   * Same tokens from a different tenant return 0.
#   * Empty token sequence raises ValueError.
#   * Unhashable tokens raise TypeError with a clear message.
#   * A request longer than the whole capacity still works and leaves
#     `size <= capacity` afterwards.
# Starter code
def exercise_3_starter() -> None:
    class TenantCache:
        def __init__(self, capacity_tokens: int) -> None:
            # TODO: validate capacity_tokens > 0
            # TODO: initialise root / size / clock like the previous exercise
            raise NotImplementedError

        def _key(self, tenant: str, tokens) -> tuple:
            # TODO: validate non-empty, build (f"<tenant:{tenant}>", *tokens),
            # TODO: validate every element is hashable.
            raise NotImplementedError

        def add(self, tenant, tokens) -> None:
            # TODO: insert _key(tenant, tokens)
            raise NotImplementedError

        def match(self, tenant, tokens) -> int:
            # TODO: return the cached prefix length for _key(tenant, tokens)
            raise NotImplementedError

    cache = TenantCache(capacity_tokens=8)
    cache.add("acme", ("Refunds", "take", "30", "days"))
    print("acme   match =", cache.match("acme", ("Refunds", "take", "30", "days", "?")))
    print("globex match =", cache.match("globex", ("Refunds", "take", "30", "days", "?")))
    cache.add("acme", tuple(f"t{i}" for i in range(20)))
    print("size after stress =", cache.size, "(capacity", str(cache.capacity) + ")")
    print("acme prefix survives =", cache.match("acme", ("Refunds", "take", "30", "days", "?")))
    for bad in ((), (["bad"],)):
        try:
            cache.add("acme", bad)
        except (ValueError, TypeError) as exc:
            print(f"{type(exc).__name__}: {exc}")


# Hints
# <details><summary>Hint 1</summary>
# The simplest isolation trick: make the tenant part of the token sequence, e.g.
# `(f"<tenant:acme>",) + tuple(tokens)`. Different tenants then diverge on the
# very first token, so their matches never overlap.
# </details>
# <details><summary>Hint 2</summary>
# `hash(tok)` raises TypeError for lists/dicts/sets — catch it and re-raise with
# `from None` so the traceback stays readable.
# </details>
# <details><summary>Hint 3</summary>
# Validate BEFORE touching the tree. A rejected request must leave the cache
# byte-for-byte identical.
# </details>

def exercise_3_solution() -> None:
    """Full solution — independent and runnable on its own."""

    class TenantCache:
        def __init__(self, capacity_tokens: int) -> None:
            if not isinstance(capacity_tokens, int) or capacity_tokens <= 0:
                raise ValueError("capacity_tokens must be a positive int")
            self.capacity = capacity_tokens
            self.root = {"tok": None, "kids": {}, "t": 0, "parent": None}
            self.size = 0
            self.clock = 0

        def _key(self, tenant: str, tokens) -> tuple:
            tokens = tuple(tokens)
            if not tokens:
                raise ValueError("token sequence must not be empty")
            key = (f"<tenant:{tenant}>",) + tokens     # tenant is token #0
            for tok in key:
                try:
                    hash(tok)                          # tokens become dict keys
                except TypeError:
                    raise TypeError(f"token {tok!r} is not hashable") from None
            return key

        def add(self, tenant, tokens) -> None:
            key = self._key(tenant, tokens)            # validate FIRST
            self.clock += 1
            node = self.root
            for tok in key:
                child = node["kids"].get(tok)
                if child is None:
                    child = {"tok": tok, "kids": {}, "t": self.clock, "parent": node}
                    node["kids"][tok] = child
                    self.size += 1
                child["t"] = self.clock
                node = child
            self._evict()

        def match(self, tenant, tokens) -> int:
            key = self._key(tenant, tokens)            # validate FIRST
            node, matched, path = self.root, 0, [self.root]
            for tok in key:
                child = node["kids"].get(tok)
                if child is None:
                    break
                node = child
                path.append(node)
                matched += 1
            self.clock += 1
            for n in path:
                n["t"] = self.clock                    # LRU touch
            return matched

        def _evict(self) -> None:
            while self.size > self.capacity:
                leaf = self._lru_leaf()
                if leaf is None:
                    break
                del leaf["parent"]["kids"][leaf["tok"]]
                self.size -= 1

        def _lru_leaf(self):
            best, stack = None, [self.root]
            while stack:
                n = stack.pop()
                if n["parent"] is not None and not n["kids"]:
                    if best is None or n["t"] < best["t"]:
                        best = n
                stack.extend(n["kids"].values())
            return best

    cache = TenantCache(capacity_tokens=8)
    cache.add("acme", ("Refunds", "take", "30", "days"))
    print("acme   match =", cache.match("acme", ("Refunds", "take", "30", "days", "?")))
    print("globex match =", cache.match("globex", ("Refunds", "take", "30", "days", "?")))
    cache.add("acme", tuple(f"t{i}" for i in range(20)))     # blows the budget
    print("size after stress =", cache.size, "(capacity", str(cache.capacity) + ")")
    print("acme prefix survives =",
          cache.match("acme", ("Refunds", "take", "30", "days", "?")))
    for bad in ((), (["bad"],)):
        try:
            cache.add("acme", bad)
        except (ValueError, TypeError) as exc:
            print(f"{type(exc).__name__}: {exc}")

    # Expected output:
    # acme   match = 5
    # globex match = 0
    # size after stress = 8 (capacity 8)
    # acme prefix survives = 1
    # ValueError: token sequence must not be empty
    # TypeError: token ['bad'] is not hashable
    #
    # Line-by-line, the key parts:
    #   (f"<tenant:{tenant}>",) + tokens -> divergence at token #0 isolates tenants
    #   hash(tok) inside try/except      -> fail fast on unhashable input
    #   key = self._key(...) BEFORE insert -> rejected input never mutates state
    #   _evict() after every add         -> size <= capacity is an invariant
    #
    # Why this works: putting the tenant in the token sequence reuses the radix
    # tree for isolation instead of adding a second data structure — the same
    # trick SGLang uses with `extra_key`. The stress case shows the honest cost:
    # a huge unique prompt evicts the older branch, so only the tenant marker
    # survives, which is exactly what LRU promises.


# =============================================================================
# SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
# =============================================================================
# PITFALL 1 — "Similar prompt" gets a hit.
#   Symptom : hit rate near 0 despite "identical" prompts.
#   Cause   : a timestamp / UUID / shuffled JSON key sits at the START of the
#             prompt, so token #3 already diverges.
#   Fix     : keep the volatile parts at the END of the prompt.
#     # before: (timestamp, "<sys>", ...)        -> never matches
#     # after : ("<sys>", ..., timestamp)        -> prefix matches
#
# PITFALL 2 — Whole-prompt caching instead of prefix caching.
#   Symptom : you only see hits on byte-identical retries.
#   Cause   : you keyed your cache by the full prompt hash.
#   Fix     : walk the tree; count the matched prefix, not an equality check.
#     matched = cache.match_prefix(tokens)   # 11, not 0 or 15
#
# PITFALL 3 — Unbounded cache / thrash.
#   Symptom : size grows forever, or hit rate collapses under load.
#   Cause   : capacity far above (OOM) or far below (constant eviction) working set.
#   Fix     : size the budget, watch the metric, retune `mem_fraction_static`.
#     cache = RadixCache(capacity_tokens=4096)   # then measure hit_rate
#
# PITFALL 4 — Cross-tenant prefix leakage.
#   Symptom : tenant B's request is suspiciously fast right after tenant A's.
#   Cause   : cache keyed by tokens only.
#   Fix     : add the tenant/LoRA key to the token sequence (see Exercise 3).
#     key = (f"<tenant:{tenant}>",) + tokens
#
# PITFALL 5 — Treating the cache as durable.
#   Symptom : benchmark passes warm, production looks slow after a deploy.
#   Cause   : the cache is per-process GPU memory; restart = cold start.
#   Fix     : warm the cache with the system prompt at boot; benchmark COLD.
#     # warm: send the bare system prompt once before serving traffic
#
# PITFALL 6 — Benchmarking without a baseline.
#   Symptom : "TTFT improved" with no number attached.
#   Cause   : measuring only the cached path.
#   Fix     : report hit rate, TTFT delta, and prefill FLOPs saved together.
#     print(f"hit={hit_rate*100:.1f}%  flops_saved={prefill_flops(matched)}")
#
# DEBUGGING CHECKLIST (reuse every time)
#   1. Is the FIRST token of the prompt stable across requests? (dump it)
#   2. Does `match_prefix` return > 0 for the second identical request?
#   3. Is capacity_tokens at least as large as the shared prefix you expect?
#   4. Is the tenant/LoRA key part of the cache key?
#   5. Are you reporting hit rate AND TTFT AND prefill FLOPs, on a COLD start?


# =============================================================================
# SECTION 8 — CHEAT SHEET
# =============================================================================
# CACHE OPERATIONS (this simulation, mirrors RadixAttention semantics)
#   match_prefix(tokens) -> int   longest resident prefix length, O(prefix)
#   insert(tokens)                store the path; only new suffix nodes are work
#   _evict()                      LRU over leaves until size <= capacity
#   hit_rate                      matched_tokens / requested_tokens
#
# CAPACITY / POLICY KNOBS
#   capacity_tokens               token budget for the tree
#   eviction policy               LRU over LEAVES (parents survive, children go)
#   mem_fraction_static           SGLang: share of GPU memory reserved for cache
#
# WHAT COUNTS AS A HIT
#   exact token match, left to right, from token 0          -> hit
#   same words, different whitespace/tokenisation           -> miss
#   same tokens, different tenant (no extra_key)            -> miss (correct!)
#
# REAL SGLANG (requires `pip install sglang` — NOT executed in this file)
#   # 1) launch a server; RadixAttention is on by default
#   # python -m sglang.launch_server --model-path meta-llama/Llama-3.1-8B-Instruct \
#   #     --mem-fraction-static 0.85 --port 30000
#   #
#   # 2) client
#   # import sglang as sgl
#   # sgl.set_default_backend(sgl.RuntimeEndpoint("http://localhost:30000"))
#   # state = sgl.function(...)  # send two requests with the same system prompt
#   #
#   # 3) isolation: pass a tenant key so prefixes never cross tenants
#   # sampling_params = {"extra_key": "tenant-acme"}
#   #
#   # 4) observe: TTFT of request #2 should drop; watch the prefix-cache metrics
#
# METRICS TO REPORT
#   prefix cache hit rate (%)     matched / requested tokens
#   TTFT reduction (%)            (ttft_naive - ttft_cached) / ttft_naive
#   prefill FLOPs saved           matched_tokens * depth * flops_per_token


# =============================================================================
# SECTION 9 — WHAT TO LEARN NEXT
# =============================================================================
# 1. PagedAttention / vLLM prefix caching — the same idea with block-paged KV
#    memory; follows naturally because RadixAttention assumes paged KV underneath.
# 2. Continuous batching & request scheduling — prefix hits change how you order
#    the queue; study this next to see why cache-aware scheduling matters.
# 3. Speculative decoding — another prefill/decode optimisation that stacks
#    cleanly on top of a warm prefix cache.
# 4. Structured generation (SGLang frontend DSL) — RadixAttention was built for
#    programs that branch, which is exactly what the DSL produces.
# 5. KV cache quantisation / offloading — the next lever once prefix reuse is
#    maxed out and you still need memory back.


# =============================================================================
# MAIN — runs every section in order
# =============================================================================
def main() -> None:
    banner = lambda n, t: print(f"\n{'=' * 74}\nSECTION {n} — {t}\n{'=' * 74}")

    banner(1, "WHAT IS IT (ELI5)")
    section_1_eli5()

    banner(2, "WHY IT MATTERS")
    section_2_before()
    section_2_after()

    banner(3, "CORE MENTAL MODEL — shared RadixCache toolkit")
    demo = RadixCache(capacity_tokens=16)
    print("matched:", demo.match_prefix(("You", "are")))          # 0, cold
    demo.insert(("You", "are", "a", "bot"))
    print("matched:", demo.match_prefix(("You", "are", "a", "bot", "!")))  # 4
    print("size after eviction pressure:", demo.size, "/", demo.capacity)

    banner(4, "APPLICATION SCENARIOS")
    print("-- 4A multi-turn chat (web/API) --")
    scenario_4a_multi_turn_chat()
    print("\n-- 4B few-shot batch classification (data processing) --")
    scenario_4b_few_shot_batch()
    print("\n-- 4C RAG CLI with tenant isolation (CLI/automation) --")
    for isolate in (True, False):
        r = scenario_4c_rag_cli(isolate_tenants=isolate)
        flag = "" if isolate else "   <-- LEAK: globex reused acme's context"
        print(f"isolate={str(r['isolate']):<5}: acme prefilled={r['prefilled']:>2} tokens, "
              f"hit rate={r['hit_rate'] * 100:>4.1f}%, "
              f"globex reused={r['globex_reused']}{flag}")

    banner(5, "GUIDED WALKTHROUGH (4 steps)")
    for label, fn in (("STEP 1", step_1), ("STEP 2", step_2),
                      ("STEP 3", step_3), ("STEP 4", step_4)):
        print(f"\n-- {label} --")
        fn()

    banner(6, "EXERCISES — EASY")
    exercise_1_solution()
    print("\n-- MEDIUM --")
    exercise_2_solution()
    print("\n-- CHALLENGING --")
    exercise_3_solution()

    banner(7, "PITFALLS & DEBUGGING CHECKLIST")
    print("See the commented checklist above — 6 pitfalls, 5 debugging steps.")

    banner(8, "CHEAT SHEET")
    print("See the compact reference table above.")

    banner(9, "WHAT TO LEARN NEXT")
    print("PagedAttention -> continuous batching -> speculative decoding ->")
    print("SGLang DSL -> KV cache quantisation/offloading.")


if __name__ == "__main__":
    main()
