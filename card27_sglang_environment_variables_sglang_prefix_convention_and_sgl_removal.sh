#!/bin/bash
# =============================================================================
# CARD 27 — SGLang Environment Variables: SGLANG_ Prefix Convention and SGL_ Removal
# Category: Environment Variables - Naming Convention (SGLang 1.0 migration)
# Skill Level: Beginner
# Reference: https://docs.sglang.io/docs/references/environment_variables
# =============================================================================
# This file is documentation-as-code. The lint/grep/sed blocks run safely and
# print useful state. Blocks that launch `python -m sglang.launch_server`
# require a GPU node with SGLang installed; read and copy them in a GPU
# terminal rather than executing the whole file top to bottom.

# =============================================================================
# SECTION 1 — WHAT IS THE SGLANG_ PREFIX CONVENTION? (ELI5)
# =============================================================================
#
# Imagine a library re-cataloged every book so each call number now starts with
# "SGLANG-" instead of the old "SGL-" prefix. When the library moved to the new
# catalog (version 1.0), it took down the old signs. If you walk in and ask for
# "SGL-301", the librarian does not silently guess; they stop you at the desk
# and say "that call number is now SGLANG-301, shelf 3", and they will not
# fetch the book until you use the new number. That stop-at-the-desk moment is
# on purpose, so you never grab the wrong book by accident.
#
# A few special collections in the same building keep their own labels
# (MOONCAKE-*, ASCEND-*) because they belong to other libraries sharing the
# shelves, so the librarian leaves those alone.
#
# SGLang did the same with environment variables:
#   - Every SGLang-owned env var now starts with SGLANG_ (for example
#     SGLANG_HOST_IP, SGLANG_PORT, SGLANG_CACHE_DIR, SGLANG_USE_MODELSCOPE).
#   - The old SGL_ prefix stopped working in SGLang 1.0.
#   - If a server starts while an unsupported SGL_* variable is set, the
#     server STOPS and names the correct SGLANG_* replacement, instead of
#     silently ignoring it.
#   - A handful of variables keep upstream/vendor prefixes (MOONCAKE_*,
#     ASCEND_*) and are NOT renamed.
#
# So in code, that means you replace `export SGL_HOST_IP=...` with
# `export SGLANG_HOST_IP=...`, and you rely on the startup stop to catch any
# leftover SGL_* variable you missed.

# =============================================================================
# SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
# =============================================================================
#
# The pain: teams that ran pre-1.0 SGLang scattered `SGL_*` variables across
# shell profiles, Docker env-files, Kubernetes ConfigMaps and CI secrets. After
# upgrading to 1.0, those variables are no longer read. If SGLang silently
# ignored them, a server that used to pin host 0.0.0.0 and port 30000 would
# quietly fall back to defaults, bind the wrong interface, and break callers
# with no error message. Configuration drift becomes invisible.
#
# BEFORE — legacy SGL_ variables, silently dead after a 1.0 upgrade:

# # acme-pre-1.0.env
# export SGL_HOST_IP=0.0.0.0
# export SGL_PORT=30000
# export SGL_USE_MODELSCOPE=true
# # After upgrading to SGLang 1.0 these are NOT read; the server binds
# # defaults and callers time out. No error explains why.

# AFTER — SGLANG_ prefix everywhere; a leftover SGL_ is caught at startup:

# # acme-1.0.env
# export SGLANG_HOST_IP=0.0.0.0
# export SGLANG_PORT=30000
# export SGLANG_USE_MODELSCOPE=true
# # If a stale SGL_PORT lingers, the server stops and prints:
# # "Unsupported environment variable SGL_PORT; use SGLANG_PORT instead."

# What improved: one canonical prefix makes configuration greppable and
# unambiguous, and the startup stop turns invisible drift into an explicit,
# named failure you can fix in seconds.

# =============================================================================
# SECTION 3 — CORE MENTAL MODEL
# =============================================================================
#
# - In SGLang 1.0+, SGLang-owned environment variables uniformly start with
#   SGLANG_. The legacy SGL_ prefix is removed and no longer honored.
# - The rename is mechanical for most variables: SGL_FOO becomes SGLANG_FOO
#   (SGL_HOST_IP -> SGLANG_HOST_IP, SGL_PORT -> SGLANG_PORT, and so on).
# - If the server starts while an unsupported SGL_* variable is set in the
#   environment, it STOPS and names the correct SGLANG_* variable. This is a
#   fail-loud guard, not a silent ignore.
# - A few variables keep upstream/vendor prefixes (MOONCAKE_*, ASCEND_*) and
#   are NOT renamed, because they configure shared vendor/upstack components.
# - Environment variable names are case-sensitive: SGL_PORT and sgl_port are
#   different names; only the exact SGLANG_* spelling is recognized.
#
# Rename flow at startup:
#
#   process starts
#        |
#        v
#   scan environment for SGL_* (vendor prefixes excluded)
#        |
#        v
#   any found?  -- no --> continue booting normally
#        | yes
#        v
#   STOP and print: "Unsupported SGL_<name>; use SGLANG_<name> instead."
#
# Common misconceptions:
# - "Old SGL_ variables are silently ignored in 1.0." No. The server stops and
#   names the replacement, so you cannot miss it.
# - "Every env var must start with SGLANG_." No. Vendor/upstream variables such
#   as MOONCAKE_* and ASCEND_* keep their own prefixes and are intentionally
#   left alone.
# - "You can keep using SGL_ and SGLANG_ together for the same setting." No.
#   Only SGLANG_ is read in 1.0+; the SGL_ twin is dead and will trip the
#   startup guard.

# =============================================================================
# SECTION 4 — APPLICATION SCENARIOS
# =============================================================================

# ---------------------------------------------------------------------------
# Scenario 4A — Migrate an Acme deploy repo from SGL_ to SGLANG_ (data/CLI)
# Problem: Acme upgraded to SGLang 1.0. Dozens of scripts and env-files still
# say SGL_HOST_IP, SGL_PORT, SGL_USE_MODELSCOPE. Ops needs a reproducible sweep
# that renames them and PROVES none remain.
# Why this fits: the rename is mechanical (SGL_ -> SGLANG_), so a scripted
# sweep plus a verification grep is safe and auditable.
# ---------------------------------------------------------------------------

# 1) Find every legacy SGL_ reference in the repo (exclude vendor prefixes).
#    -- SGL_ followed by an uppercase letter; MOONCAKE_/ASCEND_ are not SGL_.
grep -rnE '\bSGL_[A-Z]' /opt/acme/sglang-deploy 2>/dev/null | head
# Expected output (before migration, example):
# /opt/acme/sglang-deploy/acme.env:1:export SGL_HOST_IP=0.0.0.0
# /opt/acme/sglang-deploy/acme.env:2:export SGL_PORT=30000
# /opt/acme/sglang-deploy/run.sh:12:  export SGL_USE_MODELSCOPE=true

# 2) Rename SGL_ -> SGLANG_ in place, skipping vendor-prefixed lines.
#    The substitution only touches the SGL_ token, leaving values intact.
SED_TARGETS=$(find /opt/acme/sglang-deploy -type f \( -name '*.env' -o -name '*.sh' \))
for f in $SED_TARGETS; do
  # Replace a standalone SGL_ (not part of another word) with SGLANG_.
  sed -i -E 's/\bSGL_([A-Z])/SGLANG_\1/g' "$f"
done

# 3) Verify: no SGL_ references remain; SGLANG_ references are present.
if grep -rnE '\bSGL_[A-Z]' /opt/acme/sglang-deploy 2>/dev/null; then
  echo "MIGRATION INCOMPLETE: legacy SGL_ still present" >&2
else
  echo "MIGRATION OK: no SGL_ references remain"
fi
grep -rnE '\bSGLANG_[A-Z]' /opt/acme/sglang-deploy 2>/dev/null | head
# Expected output:
# MIGRATION OK: no SGL_ references remain
# /opt/acme/sglang-deploy/acme.env:1:export SGLANG_HOST_IP=0.0.0.0
# /opt/acme/sglang-deploy/acme.env:2:export SGLANG_PORT=30000

# ---------------------------------------------------------------------------
# Scenario 4B — Debug a failed startup caused by a leftover SGL_ var (API)
# Problem: After migration, the Acme chat API still fails to boot. The log
# shows the server stopping early. You must read the stop message, map the bad
# variable to its SGLANG_ replacement, and restart.
# Why this fits: the startup stop NAMES the correct replacement, so the fix is
# a one-line env edit once you capture the message.
# ---------------------------------------------------------------------------

# A stale env-file still exports a legacy variable (missed by the sweep).
export SGL_PORT=30000          # legacy, unsupported in 1.0
export SGLANG_HOST_IP=0.0.0.0  # correct

# Launch and capture stderr so the stop message is not lost in a log firehose.
# (Requires SGLang 1.0+ installed; the stop is the behavior under test.)
python -m sglang.launch_server --model-path Qwen/Qwen2.5-0.5B-Instruct 2>/tmp/sglang_boot.err
BOOT_RC=$?

# Inspect the captured startup error for the unsupported-variable message.
grep -E 'Unsupported.*SGL_|use SGLANG_' /tmp/sglang_boot.err || true
# Expected output (example, wording may vary by release):
# Unsupported environment variable SGL_PORT is set; use SGLANG_PORT instead.

# Apply the named fix: drop the legacy var, set the SGLANG_ twin.
unset SGL_PORT
export SGLANG_PORT=30000
echo "RC was $BOOT_RC; applied fix -> SGLANG_PORT=30000, SGL_PORT unset"
# Expected output:
# Unsupported environment variable SGL_PORT is set; use SGLANG_PORT instead.
# RC was 1; applied fix -> SGLANG_PORT=30000, SGL_PORT unset

# ---------------------------------------------------------------------------
# Scenario 4C — Pre-flight self-test that blocks launch on any SGL_ var (testing)
# Problem: QA wants to GUARD against regressions: if anyone reintroduces an
# SGL_ variable, the deploy should refuse to launch and print guidance, BEFORE
# the server ever tries to load a model.
# Why this fits: a shell pre-flight can reproduce the server's stop-and-name
# rule locally, so a bad env is caught in dev and CI, not only in production.
# ---------------------------------------------------------------------------

# sglang_env_lint: emulate the server startup rule for testing.
#   Scans the environment for SGL_* variables (vendor prefixes excluded),
#   maps each to its SGLANG_* replacement, prints guidance, and returns
#   non-zero if any are found. The real server does this at boot; this
#   function reproduces the rule so it can be unit-tested without a GPU.
sglang_env_lint() {
  local bad=0
  local name newname
  # Walk every exported variable name in the environment.
  while IFS='=' read -r name _; do
    # Match names starting with SGL_ and an uppercase letter.
    [[ "$name" =~ ^SGL_[A-Z] ]] || continue
    # Derive the SGLANG_ replacement (SGL_FOO -> SGLANG_FOO).
    newname="SGLANG_${name#SGL_}"
    echo "Unsupported variable: $name -> use $newname instead" >&2
    bad=1
  done < <(env)
  if [ "$bad" -ne 0 ]; then
    echo "Refusing to launch: legacy SGL_* variables present (SGLang 1.0)." >&2
    return 1
  fi
  echo "Env lint OK: no legacy SGL_* variables."
  return 0
}

# Demonstrate: a clean environment passes the lint.
unset SGL_HOST_IP SGL_PORT SGL_USE_MODELSCOPE 2>/dev/null || true
export SGLANG_HOST_IP=0.0.0.0
export SGLANG_PORT=30000
sglang_env_lint
# Expected output:
# Env lint OK: no legacy SGL_* variables.

# Demonstrate: a leftover SGL_ variable fails the lint with guidance.
export SGL_USE_MODELSCOPE=true   # legacy, should be SGLANG_USE_MODELSCOPE
sglang_env_lint; lint_rc=$?
echo "lint rc=$lint_rc"
unset SGL_USE_MODELSCOPE
# Expected output:
# Unsupported variable: SGL_USE_MODELSCOPE -> use SGLANG_USE_MODELSCOPE instead
# Refusing to launch: legacy SGL_* variables present (SGLang 1.0).
# lint rc=1

# =============================================================================
# SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
# =============================================================================
#
# We build `sglang_env_lint` into a real pre-flight guard, one concern at a
# time: detect, map, exclude vendor prefixes, then fail-loud + tested.

# STEP 1 — minimal: list any SGL_* variables currently set
# ---------------------------------------------------------------------------

# env_lint.sh — step 1
while IFS='=' read -r name _; do
  [[ "$name" =~ ^SGL_[A-Z] ]] && echo "found legacy: $name"
done < <(env)
# What changed: a scan that prints every legacy SGL_* variable in the env.
# Why: establish detection before adding mapping or policy.
# Run: SGL_PORT=30000 bash env_lint.sh
# Expected: "found legacy: SGL_PORT"
# Predict before you run: does this catch SGLANG_PORT? No; the regex requires
# SGL_ followed by an uppercase letter, and SGLANG_ does not match ^SGL_.

# STEP 2 — add feature A: map each SGL_ to its SGLANG_ replacement
# ---------------------------------------------------------------------------

# env_lint.sh — step 2
while IFS='=' read -r name _; do
  [[ "$name" =~ ^SGL_[A-Z] ]] || continue
  echo "Unsupported variable: $name -> use SGLANG_${name#SGL_} instead"
done < <(env)
# What changed: each detected variable is paired with its SGLANG_ replacement.
# Why: the message must be actionable, like the real server stop.
# Run: SGL_HOST_IP=0.0.0.0 bash env_lint.sh
# Expected: "Unsupported variable: SGL_HOST_IP -> use SGLANG_HOST_IP instead"
# Predict: what is printed for SGL_CACHE_DIR? "use SGLANG_CACHE_DIR instead".

# STEP 3 — add feature B: exclude vendor prefixes and return a status code
# ---------------------------------------------------------------------------

# env_lint.sh — step 3
# Vendor/upstream prefixes that are intentionally NOT renamed.
sglang_env_lint() {
  local bad=0 name
  while IFS='=' read -r name _; do
    [[ "$name" =~ ^SGL_[A-Z] ]] || continue
    echo "Unsupported variable: $name -> use SGLANG_${name#SGL_} instead" >&2
    bad=1
  done < <(env)
  [ "$bad" -eq 0 ] && echo "Env lint OK: no legacy SGL_* variables."
  return "$bad"
}
sglang_env_lint
# What changed: vendor prefixes are naturally excluded (MOONCAKE_*/ASCEND_* do
# not match ^SGL_), and the function returns a usable exit status.
# Why: a clean env returns 0 so the guard can gate a launch with `&&`.
# Run: env -i MOONCAKE_CONFIG=1 ASCEND_HOME=/opt/ascend bash env_lint.sh
# Expected: "Env lint OK..." (vendor vars are left alone).
# Predict: does ASCEND_HOME trip the lint? No; it does not start with SGL_.

# STEP 4 — harden: fail-loud gate + a self-test of the rule
# ---------------------------------------------------------------------------

# env_lint.sh — step 4 (final)
set -uo pipefail
sglang_env_lint() {
  local bad=0 name
  while IFS='=' read -r name _; do
    [[ "$name" =~ ^SGL_[A-Z] ]] || continue
    echo "Unsupported variable: $name -> use SGLANG_${name#SGL_} instead" >&2
    bad=1
  done < <(env)
  if [ "$bad" -ne 0 ]; then
    echo "Refusing to launch: legacy SGL_* variables present (SGLang 1.0)." >&2
    return 1
  fi
  echo "Env lint OK: no legacy SGL_* variables."
  return 0
}

# Self-test: prove the guard catches a bad var and passes a clean one.
selftest_sglang_env_lint() {
  # Clean case.
  ( env -i SGLANG_PORT=30000 bash -c "$(declare -f sglang_env_lint); sglang_env_lint" ) \
    && echo "selftest clean: PASS"
  # Bad case.
  ( env -i SGL_PORT=30000 bash -c "$(declare -f sglang_env_lint); sglang_env_lint" ) >/dev/null 2>&1 \
    && { echo "selftest bad: FAIL (should have rejected)"; return 1; }
  echo "selftest bad: PASS"
}
selftest_sglang_env_lint

# Gate the real launch behind the lint.
if sglang_env_lint; then
  python -m sglang.launch_server --model-path Qwen/Qwen2.5-0.5B-Instruct
else
  echo "Launch aborted by env lint." >&2; exit 2
fi
# What changed: a built-in self-test and a launch gate so a bad env can never
# reach the server.
# Why: catch regressions in dev/CI, where a GPU may not even be present.
# Run: SGL_PORT=30000 bash env_lint.sh
# Expected: "Unsupported variable: SGL_PORT -> use SGLANG_PORT instead",
# "Refusing to launch...", "Launch aborted by env lint.", exit 2.
# Predict: what happens with a clean env plus vendor vars? The lint passes
# (vendor prefixes excluded) and the server is allowed to launch.

# =============================================================================
# SECTION 6 — EXERCISES (EXACTLY 3) + SOLUTIONS
# =============================================================================

# ---------------------------------------------------------------------------
# EXERCISE 1 (EASY) — Rename one legacy variable and clear the startup stop
# ---------------------------------------------------------------------------
# Title: Fix a server that stops because SGL_HOST_IP is set
# Problem: The server refuses to boot with "Unsupported environment variable
# SGL_HOST_IP; use SGLANG_HOST_IP instead." Rename the variable so the server
# boots, and confirm with a grep that no SGL_ variable remains in your env.
# Acceptance criteria: after the fix, `env | grep '^SGL_'` prints nothing and
# `env | grep '^SGLANG_HOST_IP'` prints the value.
#
# Starter code:

# export SGL_HOST_IP=0.0.0.0   # TODO: this is the legacy, unsupported name
# # TODO: unset the legacy var and set the SGLANG_ twin
# # TODO: launch and verify with env | grep
#
# # <details><summary>Hint</summary>
# # `unset SGL_HOST_IP` removes the bad name; `export SGLANG_HOST_IP=0.0.0.0`
# # sets the recognized one. Grep anchors on the start of the line (^).
# # </details>
#
# # <details><summary>Show solution</summary>
# unset SGL_HOST_IP
# export SGLANG_HOST_IP=0.0.0.0
# env | grep '^SGL_' || echo "no SGL_ vars (good)"
# env | grep '^SGLANG_HOST_IP'
# # Why this works: 1.0 reads only SGLANG_HOST_IP; removing the SGL_ twin clears
# # the startup guard, and the grep proves the environment is clean.
# # Expected:
# # no SGL_ vars (good)
# # SGLANG_HOST_IP=0.0.0.0
# # </details>

# ---------------------------------------------------------------------------
# EXERCISE 2 (MEDIUM) — Repo-wide migration that spares vendor prefixes
# ---------------------------------------------------------------------------
# Title: Rewrite SGL_ -> SGLANG_ across .env and .sh files, keep MOONCAKE_*/ASCEND_*
# Problem: Write a migration script that, for every *.env and *.sh file under a
# directory, replaces standalone SGL_ tokens with SGLANG_ but leaves
# MOONCAKE_* and ASCEND_* untouched. Then assert no SGL_ remains.
# Acceptance criteria: after the run, `grep -rnE '\bSGL_[A-Z]' <dir>` is empty,
# while MOONCAKE_* and ASCEND_* lines are unchanged.
#
# Starter code:

# DIR="${1:-./deploy}"
# # TODO: sed-replace SGL_ -> SGLANG_ for *.env and *.sh files
# # TODO: verify no SGL_ remains
#
# # <details><summary>Hint</summary>
# # `sed -i -E 's/\bSGL_([A-Z])/SGLANG_\1/g'` renames the token. The word
# # boundary \b prevents matching SGLANG_ itself or ASCEND_. Use `find ... -name`.
# # </details>
#
# # <details><summary>Show solution</summary>
# set -uo pipefail
# DIR="${1:-./deploy}"
# while IFS= read -r f; do
#   sed -i -E 's/\bSGL_([A-Z])/SGLANG_\1/g' "$f"
# done < <(find "$DIR" -type f \( -name '*.env' -o -name '*.sh' \))
# if grep -rnE '\bSGL_[A-Z]' "$DIR" 2>/dev/null; then
#   echo "INCOMPLETE: SGL_ still present" >&2; exit 1
# fi
# echo "Migration OK; vendor prefixes preserved:"
# grep -rnE '\b(MOONCAKE|ASCEND)_[A-Z]' "$DIR" 2>/dev/null | head
# # Why this works: the \b boundary renames only standalone SGL_ tokens, so
# # MOONCAKE_/ASCEND_ lines (which never matched SGL_) are untouched, and the
# # post-check proves the sweep was complete.
# # Expected: "Migration OK..." then any preserved vendor-prefixed lines.
# # </details>

# ---------------------------------------------------------------------------
# EXERCISE 3 (CHALLENGING) — Strict pre-flight guard for unknown SGL_ vars
# ---------------------------------------------------------------------------
# Title: Block launch on ANY SGL_ var, including ones with no known mapping
# Problem: Extend sglang_env_lint with a --strict mode. In default mode it maps
# known SGL_ vars (HOST_IP, PORT, CACHE_DIR, USE_MODELSCOPE) to SGLANG_ and
# exits 1. In --strict mode it ALSO exits 1 on any SGL_ var NOT in the known
# map, printing "Unknown legacy SGL_<name>; no SGLANG_ equivalent — remove it."
# Edge case: SGL_EXPERIMENTAL_KNOB is set; it has no SGLANG_ twin (the feature
# was removed, not renamed). Default mode maps the four known ones and ignores
# the unknown; --strict mode must reject it.
# Acceptance criteria: known SGL_ vars always map and fail; unknown SGL_ vars
# fail ONLY in --strict; vendor prefixes never fail in either mode.
#
# Starter code:

# # Known SGL_ -> SGLANG_ map (space-separated pairs).
# KNOWN="HOST_IP PORT CACHE_DIR USE_MODELSCOPE"
# # TODO: default mode -> map known, exit 1 if any known found
# # TODO: --strict mode -> also exit 1 on unknown SGL_ vars
# # TODO: never fail on MOONCAKE_*/ASCEND_*
#
# # <details><summary>Hint</summary>
# # For each SGL_* var, strip the SGL_ stem and check membership in KNOWN. If a
# # member, print the SGLANG_ mapping; if not and --strict, print the unknown
# # message. Track a `bad` flag and return it.
# # </details>
#
# # <details><summary>Show solution</summary>
# set -uo pipefail
# KNOWN="HOST_IP PORT CACHE_DIR USE_MODELSCOPE"
# sglang_env_lint_strict() {
#   local strict="${1:-}"; shift 2>/dev/null || true
#   local bad=0 name stem known
#   while IFS='=' read -r name _; do
#     [[ "$name" =~ ^SGL_([A-Z_]+)$ ]] || continue
#     stem="${BASH_REMATCH[1]}"
#     known=0
#     for k in $KNOWN; do [ "$k" = "$stem" ] && known=1 && break; done
#     if [ "$known" -eq 1 ]; then
#       echo "Unsupported: $name -> use SGLANG_$stem instead" >&2
#       bad=1
#     elif [ "$strict" = "--strict" ]; then
#       echo "Unknown legacy $name; no SGLANG_ equivalent - remove it." >&2
#       bad=1
#     fi
#   done < <(env)
#   [ "$bad" -eq 0 ] && echo "Env lint OK ($strict)." || \
#     echo "Refusing to launch (SGLang 1.0)." >&2
#   return "$bad"
# }
# # Default: known SGL_ fails, unknown is allowed.
# ( env -i SGL_EXPERIMENTAL_KNOB=1 bash -c \
#   "$(declare -f sglang_env_lint_strict); sglang_env_lint_strict" ) && \
#   echo "default unknown: allowed (PASS)"
# # Strict: unknown SGL_ fails too.
# ( env -i SGL_EXPERIMENTAL_KNOB=1 bash -c \
#   "$(declare -f sglang_env_lint_strict); sglang_env_lint_strict --strict" ) >/dev/null 2>&1 \
#   && echo "strict unknown: FAIL" || echo "strict unknown: rejected (PASS)"
# # Vendor: never fails.
# ( env -i ASCEND_HOME=/opt/ascend bash -c \
#   "$(declare -f sglang_env_lint_strict); sglang_env_lint_strict --strict" ) && \
#   echo "vendor strict: allowed (PASS)"
# # Why this works: membership in KNOWN drives mapping; --strict adds rejection
# # for unmapped SGL_ stems; vendor prefixes never match ^SGL_ so they are
# # immune in both modes. Expected: three PASS lines as annotated.
# # </details>

# =============================================================================
# SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
# =============================================================================
#
# PITFALL 1 — Assuming old SGL_ vars are silently ignored
# Symptom: server stops early with an "unsupported variable" message.
# Cause: in 1.0 the legacy prefix is not ignored; it trips a startup guard.
# Fix: rename SGL_ -> SGLANG_ (or unset the variable if it has no equivalent).
#   unset SGL_PORT; export SGLANG_PORT=30000
#
# PITFALL 2 — Renaming vendor-prefixed variables by mistake
# Symptom: MOONCAKE_* or ASCEND_* config stops working after a "helpful" sweep.
# Cause: a too-greedy sed renamed every SGL-like token including vendor vars.
# Fix: scope the rename to ^SGL_ with a word boundary; leave vendor prefixes.
#   sed -i -E 's/\bSGL_([A-Z])/SGLANG_\1/g' file   # ASCEND_/MOONCAKE_ untouched
#
# PITFALL 3 — Case mismatch (SGL_ vs sgl_)
# Symptom: the guard does not flag a lower-case sgl_port, but the server also
# does not read it, so the setting has no effect.
# Cause: env var names are case-sensitive; only SGLANG_ (upper) is recognized.
# Fix: use the exact SGLANG_ spelling; audit with a case-sensitive grep.
#   grep -rnE '\bSGL_[A-Z]' . ; grep -rnE '\bsgl_[a-z]' .
#
# PITFALL 4 — Migrating only one of several env sources
# Symptom: server still stops after you fixed the shell profile.
# Cause: the same SGL_ var also lives in a Docker --env-file or a ConfigMap.
# Fix: grep every source (profile, env-files, compose, manifests) at once.
#   grep -rnE '\bSGL_[A-Z]' profiles/ compose/ manifests/
#
# PITFALL 5 — Editing the env-file but not reloading it
# Symptom: you renamed the var in acme.env but the running shell still has SGL_.
# Cause: the file was edited, not re-sourced; the old env is still in memory.
# Fix: re-source the file (or restart the container/CI step) after editing.
#   set -a; . ./acme.env; set +a
#
# DEBUGGING CHECKLIST:
# 1. List legacy vars: `env | grep -E '^SGL_[A-Z]'`.
# 2. Capture the stop message: redirect stderr to a file and grep for SGL_.
# 3. Check the rename target: `grep -rnE '\bSGL_[A-Z]'` across all env sources.
# 4. Confirm vendor exclusion: MOONCAKE_/ASCEND_ lines are unchanged.
# 5. Re-source and re-launch after every edit (env does not auto-reload).

# =============================================================================
# SECTION 8 — CHEAT SHEET
# =============================================================================
#
# Prefix rule (SGLang 1.0+):
#   SGLang-owned env vars  -> SGLANG_*   (e.g. SGLANG_HOST_IP, SGLANG_PORT)
#   legacy SGL_*           -> REMOVED    (server stops and names the replacement)
#   vendor/upstream        -> unchanged  (MOONCAKE_*, ASCEND_*)
#
# Mechanical rename:
#   SGL_HOST_IP        -> SGLANG_HOST_IP
#   SGL_PORT           -> SGLANG_PORT
#   SGL_CACHE_DIR      -> SGLANG_CACHE_DIR
#   SGL_USE_MODELSCOPE -> SGLANG_USE_MODELSCOPE
#
# Migration one-liner (scoped, vendor-safe):
#   sed -i -E 's/\bSGL_([A-Z])/SGLANG_\1/g' *.env *.sh
#
# Verify migration:
#   grep -rnE '\bSGL_[A-Z]' .          # must be empty
#   grep -rnE '\bSGLANG_[A-Z]' .       # the renamed set
#
# Startup guard (what the server does):
#   SGL_* set at boot -> STOP + "use SGLANG_<name> instead"
#
# Pre-flight lint (test without a GPU):
#   env | grep -E '^SGL_[A-Z]' && echo "legacy present" || echo "clean"

# =============================================================================
# SECTION 9 — WHAT TO LEARN NEXT
# =============================================================================
#
# - SGLANG_HOST_IP and SGLANG_PORT (Cards 26, 29): the two most-used variables
#   under the new prefix; configure server binding with them.
# - SGLANG_CACHE_DIR (Card 28): another renamed variable; controls where kernel
#   and weights caches land.
# - SGLANG_USE_MODELSCOPE (Card 30): the renamed model-source switch; pairs
#   naturally with the cache dir for region-optimized downloads.
# - SGLang 1.0 release notes: the broader set of breaking changes that arrived
#   alongside the prefix removal, so migrations are not half-done.
# - Vendor-prefix variables (MOONCAKE_*, ASCEND_*): learn what these upstream
#   knobs do so you do not mistake them for SGLang-owned config.
