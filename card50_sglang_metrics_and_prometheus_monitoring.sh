#!/bin/bash
# =============================================================================
# CARD 50 — SGLang Metrics and Prometheus Monitoring
# Category: Advanced Features - Observability
# Skill Level: Intermediate
# Reference: https://docs.sglang.io/docs/advanced_features/observability
# =============================================================================

# =============================================================================
# SECTION 1 — WHAT IS SGLANG METRICS? (ELI5)
# =============================================================================
#
# Imagine driving a car with no dashboard. You cannot see how fast you are
# going, how much fuel is left, or whether the engine is overheating, until
# the car suddenly stops. A car dashboard fixes this with gauges that read
# numbers off the engine and show them to you in real time.
#
# SGLang is the engine, and --enable-metrics turns on its dashboard port. The
# server starts publishing numbers about its own health: how many requests are
# in flight, how long each one took, how big the batches were, how often the
# cache saved work, and (optionally) how hard the GPU is working. These
# numbers are written in a text format at the /metrics endpoint.
#
# Prometheus is a mechanic with a clipboard. Every few seconds it walks over
# to /metrics, copies down all the numbers, and stores them in a time-series
# database. Grafana is the screen on the wall that turns those stored numbers
# into charts and alerts. Together they let you watch the engine from the
# outside, catch slowdowns before users notice, and prove to your team that
# the service meets its latency promises.
#
# So in code, that means: launch SGLang with --enable-metrics, point a
# Prometheus scrape job at /metrics, then build dashboards and alerts on the
# collected series.

# =============================================================================
# SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
# =============================================================================
#
# Without metrics, production LLM serving is a black box. You learn about
# slowdowns from angry users, you cannot tell a cache-hit regression from a
# GPU saturation spike, and capacity planning becomes guesswork. Logs tell you
# what one request did; they do not tell you the rate or the distribution.
#
# BEFORE — no metrics, debugging by log-grepping after the fact:

# python -m sglang.launch_server --model-path meta-llama/Meta-Llama-3-8B-Instruct --port 8000
# # Users report "it got slow at 3pm". You grep logs:
# #   grep "duration" /var/log/sglang.log | awk ...
# # Logs are per-request text, not aggregates. You cannot reconstruct the
# # request rate, the cache hit ratio, or the p99 latency curve. You cannot
# # alert before users notice. Capacity planning is a guess.

# AFTER — metrics published at /metrics, scraped by Prometheus, visualized:

# python -m sglang.launch_server \
#   --model-path meta-llama/Meta-Llama-3-8B-Instruct \
#   --enable-metrics --enable-mfu-metrics --port 8000
# # Prometheus scrapes http://host:8000/metrics every 15s.
# # Grafana shows request rate, p50/p99 latency, cache hit ratio, batch size,
# # and GPU MFU. An alert fires when p99 latency exceeds 800ms for 5 minutes.

# What improved: every production signal becomes a queryable time series, so
# regressions are visible in seconds, alerts fire before users complain, and
# capacity decisions rest on measured rate and latency instead of guesswork.

# =============================================================================
# SECTION 3 — CORE MENTAL MODEL
# =============================================================================
#
# - --enable-metrics turns on the /metrics endpoint, which emits Prometheus
#   text format: lines like sglang:num_requests_running 4 and
#   sglang:gen_throughput 123.45 with HELP/TYPE headers.
# - Metrics are of three kinds: GAUGE (a current value like in-flight
#   requests), COUNTER (a monotonically increasing total like total tokens),
#   and HISTOGRAM (a latency distribution with bucketed _bucket, _count, _sum).
# - --enable-mfu-metrics adds Model FLOPs Utilization: the fraction of the
#   GPU peak compute the model actually uses, useful for right-sizing GPUs.
# - Prometheus PULLS metrics: it scrapes /metrics on a fixed interval. SGLang
#   does not push. Configure the scrape target in prometheus.yml.
# - --tokenizer-metrics-custom-labels-header lets you tag every request with a
#   tenant or team label carried in an HTTP header, so dashboards can break
#   latency down by customer.
#
# The data path:
#
#   SGLang engine  --(internal counters)-->  /metrics  (Prometheus text)
#        ^
#        |  scrape every 15s
#   prometheus.yml:  job: sglang, target host:8000
#        |
#        v
#   Prometheus TSDB  --(query: PromQL)-->  Grafana dashboards / Alertmanager
#
# Common misconceptions:
# - "SGLang pushes metrics to Prometheus." No. Prometheus pulls from /metrics;
#   you only configure the scrape target on the Prometheus side.
# - "/metrics shows history." No. It shows the current snapshot. Prometheus
#   stores the history by scraping repeatedly.
# - "Histograms give you p99 directly." No. They give buckets; you compute p99
#   with histogram_quantile() in PromQL over the buckets.

# =============================================================================
# SECTION 4 — APPLICATION SCENARIOS
# =============================================================================

# ---------------------------------------------------------------------------
# Scenario 4A — Production monitoring for an e-commerce recommendation LLM
# Problem: Northwind Shop runs a Meta-Llama-3-8B model that writes product
# recommendations. The on-call team needs request rate, latency, and cache hit
# ratio on a dashboard, and an alert when p99 latency exceeds 800ms.
# Why this fits: --enable-metrics exposes exactly these series; Prometheus
# scrapes and Grafana visualizes them with PromQL alerts.
# ---------------------------------------------------------------------------

# Launch the recommendation model with metrics on.
# --enable-metrics turns on /metrics; --enable-mfu-metrics adds GPU utilization.
python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3-8B-Instruct \
  --enable-metrics \
  --enable-mfu-metrics \
  --host 0.0.0.0 --port 8000 &
PID=$!
for i in $(seq 1 120); do curl -fs http://127.0.0.1:8000/health >/dev/null 2>&1 && break; sleep 1; done

# Confirm /metrics is live and contains SGLang series.
curl -s http://127.0.0.1:8000/metrics | grep -E "^sglang:" | head -15
# Expected output (abridged):
#   sglang:num_requests_running 0
#   sglang:num_requests_waiting 0
#   sglang:gen_throughput 0.0
#   sglang:cache_hit_rate 0.0
#   sglang:mfu 0.0

# Prometheus scrape target (add to prometheus.yml on the Prometheus host):
cat <<'YAML'
# prometheus.yml (excerpt)
scrape_configs:
  - job_name: sglang_recommender
    scrape_interval: 15s
    metrics_path: /metrics
    static_configs:
      - targets: ["10.0.20.15:8000"]
YAML

kill "$PID" 2>/dev/null
# Expected output: the sglang:* series and the prometheus.yml excerpt above.

# ---------------------------------------------------------------------------
# Scenario 4B — Latency SLO alerting for a support summarizer
# Problem: Acme Support runs a summarizer with a 500ms p50 / 800ms p99 SLO.
# On-call must be paged if p99 exceeds 800ms for 5 consecutive minutes.
# Why this fits: the e2e_request_latency histogram lets PromQL compute p99
# over a rolling window and Alertmanager page on a threshold breach.
# ---------------------------------------------------------------------------

# Launch with metrics. The model handles support-ticket summarization.
python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3-8B-Instruct \
  --enable-metrics \
  --host 0.0.0.0 --port 8001 &
PID=$!
for i in $(seq 1 120); do curl -fs http://127.0.0.1:8001/health >/dev/null 2>&1 && break; sleep 1; done

# The latency series is a histogram with _bucket, _count, _sum suffixes.
curl -s http://127.0.0.1:8001/metrics | grep -E "^sglang:e2e_request_latency" | head -8
# Expected output (abridged):
#   sglang:e2e_request_latency_bucket{le="0.1"} 12
#   sglang:e2e_request_latency_bucket{le="0.5"} 48
#   sglang:e2e_request_latency_bucket{le="1.0"} 60
#   sglang:e2e_request_latency_bucket{le="+Inf"} 60
#   sglang:e2e_request_latency_count 60
#   sglang:e2e_request_latency_sum 23.41

# Alert rule (PromQL): p99 over 5 minutes exceeds 800ms.
# NOTE: alert text has no word-internal apostrophes so single quotes are safe.
cat <<'RULE'
# alerts.yml (Prometheus rule)
groups:
  - name: sglang_slo
    rules:
      - alert: SGLangHighP99Latency
        expr: histogram_quantile(0.99, sum by (le) (rate(sglang:e2e_request_latency_bucket[5m]))) > 0.8
        for: 5m
        labels:
          severity: page
        annotations:
          summary: "SGLang p99 latency above 800ms for 5 minutes"
          description: "The summarizer p99 latency exceeded the 800ms SLO."
RULE

kill "$PID" 2>/dev/null
# Expected output: the histogram bucket lines and the alert rule above.

# ---------------------------------------------------------------------------
# Scenario 4C — Per-tenant latency breakdown with custom labels
# Problem: Northwind Shop serves three tenants (acme, meridian, coastline) on
# one SGLang instance and needs per-tenant p99 latency on the dashboard.
# Why this fits: --tokenizer-metrics-custom-labels-header copies a request
# header value onto every metric as a label, so dashboards can group by tenant.
# ---------------------------------------------------------------------------

# Launch with metrics and a custom-labels header named X-Tenant.
python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3-8B-Instruct \
  --enable-metrics \
  --tokenizer-metrics-custom-labels-header X-Tenant \
  --host 0.0.0.0 --port 8002 &
PID=$!
for i in $(seq 1 120); do curl -fs http://127.0.0.1:8002/health >/dev/null 2>&1 && break; sleep 1; done

# Send one request per tenant, tagging each with the X-Tenant header.
# Payloads contain no word-internal apostrophes.
for T in acme meridian coastline; do
  curl -s http://127.0.0.1:8002/v1/chat/completions \
    -H "Content-Type: application/json" \
    -H "X-Tenant: $T" \
    -d '{"model":"meta-llama/Meta-Llama-3-8B-Instruct","messages":[{"role":"user","content":"Recommend one camping stove for a weekend trip."}],"max_tokens":40}' \
    >/dev/null
done

# The latency histogram now carries a tenant label per bucket.
curl -s http://127.0.0.1:8002/metrics | grep -E "^sglang:e2e_request_latency_bucket.*tenant=" | head -6
# Expected output (abridged): bucket lines with a {tenant="acme"} etc. label:
#   sglang:e2e_request_latency_bucket{le="1.0",tenant="acme"} 1
#   sglang:e2e_request_latency_bucket{le="1.0",tenant="meridian"} 1
#   sglang:e2e_request_latency_bucket{le="1.0",tenant="coastline"} 1

# Per-tenant p99 in PromQL:
cat <<'PROMQL'
# Per-tenant p99 latency over 5 minutes:
histogram_quantile(0.99, sum by (le, tenant) (rate(sglang:e2e_request_latency_bucket[5m])))
PROMQL

kill "$PID" 2>/dev/null
# Expected output: bucket lines tagged with tenant labels and the PromQL query.

# =============================================================================
# SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
# =============================================================================

# ---------------------------------------------------------------------------
# STEP 1 — Minimal: enable metrics and read /metrics
# ---------------------------------------------------------------------------
# What this does: launches with --enable-metrics and dumps the series.

python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3-8B-Instruct \
  --enable-metrics \
  --host 127.0.0.1 --port 8010 &
PID=$!
for i in $(seq 1 120); do curl -fs http://127.0.0.1:8010/health >/dev/null 2>&1 && break; sleep 1; done

# Print the first sglang series plus their HELP/TYPE headers.
curl -s http://127.0.0.1:8010/metrics | grep -E "^(# HELP sglang|# TYPE sglang|sglang:num_requests_running|sglang:cache_hit_rate)" | head -10

kill "$PID" 2>/dev/null
# What changed: nothing extra; this is the baseline.
# Run + expected: HELP/TYPE lines for sglang series plus the running-requests
# and cache-hit-rate gauges.
# Predict before you run: is /metrics available before --enable-metrics? No.
# Without the flag the endpoint returns 404.

# ---------------------------------------------------------------------------
# STEP 2 — Edge A: confirm MFU appears only with --enable-mfu-metrics
# ---------------------------------------------------------------------------
# What changed: we add --enable-mfu-metrics and grep for the mfu series.
# Why: MFU computation has overhead; it is opt-in, so confirm the toggle.

python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3-8B-Instruct \
  --enable-metrics \
  --enable-mfu-metrics \
  --host 127.0.0.1 --port 8011 &
PID=$!
for i in $(seq 1 120); do curl -fs http://127.0.0.1:8011/health >/dev/null 2>&1 && break; sleep 1; done

# MFU series should now be present (0.0 when idle, rises under load).
curl -s http://127.0.0.1:8011/metrics | grep -E "sglang:mfu" | head -5

kill "$PID" 2>/dev/null
# Run + expected: at least one sglang:mfu line (often 0.0 at idle).
# Predict before you run: will MFU read 1.0 at idle? No. With no requests the
# GPU is not doing model work, so MFU stays near 0.

# ---------------------------------------------------------------------------
# STEP 3 — Edge B: drive load, then read the latency histogram
# ---------------------------------------------------------------------------
# What changed: we fire several requests, then read the latency buckets so the
# histogram is non-zero. This is how you confirm metrics reflect real traffic.
# Why: an idle server shows empty counters; you must generate load to validate.

python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3-8B-Instruct \
  --enable-metrics \
  --host 127.0.0.1 --port 8012 &
PID=$!
for i in $(seq 1 120); do curl -fs http://127.0.0.1:8012/health >/dev/null 2>&1 && break; sleep 1; done

# Fire 6 short requests to populate the latency histogram.
for i in $(seq 1 6); do
  curl -s http://127.0.0.1:8012/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{"model":"meta-llama/Meta-Llama-3-8B-Instruct","messages":[{"role":"user","content":"Name one benefit of a sleeping bag stuff sack."}],"max_tokens":20}' \
    >/dev/null &
done
wait

# Read the histogram count and a couple of buckets.
curl -s http://127.0.0.1:8012/metrics | grep -E "sglang:e2e_request_latency_(count|sum|bucket.*le=\"0.5\")" | head -6

kill "$PID" 2>/dev/null
# Run + expected: a count of ~6, a sum > 0, and a le="0.5" bucket >= 0.
# Predict before you run: if all 6 finish under 500ms, will the le="+Inf"
# bucket equal the count? Yes, every request falls in +Inf, so it equals count.

# ---------------------------------------------------------------------------
# STEP 4 — Harden: wire Prometheus + a Grafana-ready alert
# ---------------------------------------------------------------------------
# What changed: we generate a complete prometheus.yml scrape config and a
# latency alert rule, then validate the rule expression parses with promtool.
# Why: a /metrics endpoint alone is not observability; the scrape + alert
# pipeline is what productionizes it.

# monitor_sglang.sh
set -euo pipefail
cat > /tmp/prometheus.yml <<'YML'
global:
  scrape_interval: 15s
scrape_configs:
  - job_name: sglang
    metrics_path: /metrics
    static_configs:
      - targets: ["127.0.0.1:8013"]
YML

cat > /tmp/sglang_alerts.yml <<'RULES'
groups:
  - name: sglang_slo
    rules:
      - alert: SGLangHighP99Latency
        expr: histogram_quantile(0.99, sum by (le) (rate(sglang:e2e_request_latency_bucket[5m]))) > 0.8
        for: 5m
        labels: { severity: page }
        annotations:
          summary: "SGLang p99 latency above 800ms for 5 minutes"
      - alert: SGLangLowCacheHit
        expr: avg_over_time(sglang:cache_hit_rate[10m]) < 0.3
        for: 10m
        labels: { severity: ticket }
        annotations:
          summary: "SGLang cache hit rate below 30 percent for 10 minutes"
RULES

# Validate the alert rules parse (promtool ships with Prometheus).
if command -v promtool >/dev/null 2>&1; then
  promtool check rules /tmp/sglang_alerts.yml
else
  echo "promtool not installed; skipping rule validation (rules written to /tmp/sglang_alerts.yml)"
fi
# Launch the server so the scrape target is real.
python -m sglang.launch_server \
  --model-path meta-llama/Meta-Llama-3-8B-Instruct \
  --enable-metrics --host 127.0.0.1 --port 8013 &
PID=$!
trap 'kill $PID 2>/dev/null || true' EXIT
for i in $(seq 1 120); do curl -fs http://127.0.0.1:8013/health >/dev/null 2>&1 && break; sleep 1; done
echo "scrape target ready at http://127.0.0.1:8013/metrics"
# Run + expected: promtool prints "SUCCESS: 2 rules found" (or the skip
# message), then "scrape target ready at http://127.0.0.1:8013/metrics".
# Predict before you run: if the scrape target were down, would Prometheus
# mark the series as up? No, it would record up=0 for that target.

# =============================================================================
# SECTION 6 — EXERCISES (EXACTLY 3) + SOLUTIONS
# =============================================================================

# ---------------------------------------------------------------------------
# EXERCISE 1 (EASY) — Enable metrics and confirm key series exist
# ---------------------------------------------------------------------------
# Title: Launch with --enable-metrics and assert the cache-hit-rate gauge
# Problem: Launch the server with metrics, wait for /health, then assert that
# /metrics contains a line starting with sglang:cache_hit_rate.
# Acceptance criteria: the script prints PASS and exits 0 when the series is
# present, and FAIL with a non-zero exit when it is absent.
#
# Starter code:

# MODEL="meta-llama/Meta-Llama-3-8B-Instruct"
# python -m sglang.launch_server --model-path "$MODEL" --enable-metrics --host 127.0.0.1 --port 8020 &
# # TODO: wait for /health
# # TODO: curl /metrics and grep for sglang:cache_hit_rate
# # TODO: print PASS/FAIL and exit accordingly
#
# # <details><summary>Hint</summary>
# # Poll /health first. Use curl -s .../metrics | grep -q "^sglang:cache_hit_rate"
# # and branch on the grep exit code with if/then.
# # </details>
#
# # <details><summary>Show solution</summary>
# set -uo pipefail
# MODEL="meta-llama/Meta-Llama-3-8B-Instruct"
# python -m sglang.launch_server --model-path "$MODEL" --enable-metrics --host 127.0.0.1 --port 8020 &
# PID=$!
# trap 'kill $PID 2>/dev/null || true' EXIT
# for i in $(seq 1 120); do curl -fs http://127.0.0.1:8020/health >/dev/null 2>&1 && break; sleep 1; done
# if curl -s http://127.0.0.1:8020/metrics | grep -q "^sglang:cache_hit_rate"; then
#   echo "PASS: cache_hit_rate series present"
#   exit 0
# else
#   echo "FAIL: cache_hit_rate series missing"
#   exit 1
# fi
# # Why this works: --enable-metrics publishes the gauge at /metrics; grep -q
# # checks for the line without printing it; the exit code drives PASS/FAIL.
# # Expected output: "PASS: cache_hit_rate series present".
# # </details>

# ---------------------------------------------------------------------------
# EXERCISE 2 (MEDIUM) — Compute p99 latency from the histogram with PromQL
# ---------------------------------------------------------------------------
# Title: Write a PromQL query and alert for p99 latency above the SLO
# Problem: Given the sglang:e2e_request_latency_bucket histogram, write the
# PromQL expression for p99 latency over a 5-minute window, and an alert rule
# that fires when it exceeds 0.8 seconds for 5 minutes. Validate the rule with
# promtool if available.
# Acceptance criteria: the PromQL uses histogram_quantile over rate(bucket),
# the alert has for: 5m, and promtool (if installed) reports the rule valid.
#
# Starter code:

# cat > /tmp/alerts.yml <<'EOF'
# groups:
#   - name: sglang
#     rules:
#       - alert: SGLangHighP99
#         # TODO: expr = p99 over 5m of the latency histogram, threshold 0.8
#         # TODO: for: 5m
#         # TODO: labels and annotations
# EOF
# # TODO: promtool check rules /tmp/alerts.yml
#
# # <details><summary>Hint</summary>
# # histogram_quantile(0.99, sum by (le) (rate(..._bucket[5m]))) > 0.8. The
# # sum by (le) collapses per-target buckets into one histogram before quantile.
# # </details>
#
# # <details><summary>Show solution</summary>
# cat > /tmp/alerts.yml <<'EOF'
# groups:
#   - name: sglang
#     rules:
#       - alert: SGLangHighP99
#         expr: histogram_quantile(0.99, sum by (le) (rate(sglang:e2e_request_latency_bucket[5m]))) > 0.8
#         for: 5m
#         labels:
#           severity: page
#         annotations:
#           summary: "SGLang p99 latency above 800ms for 5 minutes"
# EOF
# if command -v promtool >/dev/null 2>&1; then
#   promtool check rules /tmp/alerts.yml
# else
#   echo "promtool not installed; rule written to /tmp/alerts.yml"
# fi
# # Why this works: rate() converts the bucket counter to a per-second rate
# # over the window; sum by (le) aligns buckets; histogram_quantile(0.99, ...)
# # interpolates the p99 from the cumulative buckets; for: 5m holds the breach
# # before firing so a single slow request does not page.
# # Expected output: "SUCCESS: 1 rules found" from promtool, or the skip line.
# # </details>

# ---------------------------------------------------------------------------
# EXERCISE 3 (CHALLENGING) — Diagnose a cache-hit regression from metrics
# ---------------------------------------------------------------------------
# Title: Detect and explain a cache-hit-rate drop using PromQL queries
# Problem: Northwind Shop notices recommendation latency rising. The cache hit
# rate series shows a drop. Write a script that: (1) launches SGLang with
# metrics, (2) sends 10 repeated identical prompts (high cache hit) then 10
# distinct prompts (low cache hit), (3) scrapes /metrics before and after each
# batch, and (4) prints the cache_hit_rate delta with a one-line diagnosis.
# Edge case to handle: /metrics is a snapshot, not history, so you must scrape
# at each phase and store the value yourself; do not assume Prometheus is
# running. Acceptance criteria: prints the cache hit value after the repeated
# batch and after the distinct batch, and a sentence stating which batch
# caused the drop and why.
#
# Starter code:

# MODEL="meta-llama/Meta-Llama-3-8B-Instruct"
# python -m sglang.launch_server --model-path "$MODEL" --enable-metrics --host 127.0.0.1 --port 8021 &
# # TODO: function cache_hit() that scrapes /metrics and prints the value
# # TODO: send 10 identical prompts, scrape, print
# # TODO: send 10 distinct prompts, scrape, print
# # TODO: print a one-line diagnosis
#
# # <details><summary>Hint</summary>
# # Scrape with curl -s .../metrics | grep "^sglang:cache_hit_rate" | awk "{print \$2}".
# # Identical prompts share a prefix and reuse the KV cache (high hit). Distinct
# # prompts with no shared prefix get no reuse (low hit). Compare the two values.
# # </details>
#
# # <details><summary>Show solution</summary>
# set -uo pipefail
# MODEL="meta-llama/Meta-Llama-3-8B-Instruct"
# PORT=8021
# URL="http://127.0.0.1:$PORT"
# python -m sglang.launch_server --model-path "$MODEL" --enable-metrics --host 127.0.0.1 --port "$PORT" &
# PID=$!
# trap 'kill $PID 2>/dev/null || true' EXIT
# for i in $(seq 1 120); do curl -fs "$URL/health" >/dev/null 2>&1 && break; sleep 1; done
#
# cache_hit() {
#   curl -s "$URL/metrics" | grep "^sglang:cache_hit_rate" | awk "{print \$2}"
# }
#
# # Warmup so the first batch is not all cold.
# curl -s "$URL/v1/chat/completions" -H "Content-Type: application/json" \
#   -d '{"model":"'"$MODEL"'","messages":[{"role":"user","content":"Recommend a camping stove for weekend trips."}],"max_tokens":20}' >/dev/null
#
# # Batch 1: 10 identical prompts (shared prefix -> high cache reuse).
# for i in $(seq 1 10); do
#   curl -s "$URL/v1/chat/completions" -H "Content-Type: application/json" \
#     -d '{"model":"'"$MODEL"'","messages":[{"role":"user","content":"Recommend a camping stove for weekend trips."}],"max_tokens":20}' >/dev/null
# done
# HIT_REPEATED=$(cache_hit)
#
# # Batch 2: 10 distinct prompts (no shared prefix -> low reuse).
# for i in $(seq 1 10); do
#   curl -s "$URL/v1/chat/completions" -H "Content-Type: application/json" \
#     -d '{"model":"'"$MODEL"'","messages":[{"role":"user","content":"Tell me about product number '"$i"' in your catalog."}],"max_tokens":20}' >/dev/null
# done
# HIT_DISTINCT=$(cache_hit)
#
# echo "cache_hit after repeated prompts: $HIT_REPEATED"
# echo "cache_hit after distinct prompts:  $HIT_DISTINCT"
# python -c "print('Diagnosis: the distinct-prompt batch caused the drop because no shared prefix means no KV cache reuse.')"
# # Why this works: /metrics is a live snapshot, so scraping after each batch
# # captures the cache hit rate at that phase. Identical prompts share a prefix
# # and reuse cached KV blocks (high hit); distinct prompts share nothing and
# # force re-computation (low hit). The delta isolates the cause without needing
# # a running Prometheus. The diagnosis ties the measured drop to the
# # cache-reuse mechanism, which is what on-call needs to act on it.
# # Expected output: two numbers (the repeated higher, the distinct lower) and
# # the one-line diagnosis naming KV cache reuse as the cause.
# # </details>

# =============================================================================
# SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
# =============================================================================
#
# PITFALL 1 — /metrics returns 404
# Symptom: curl .../metrics gives a 404 or empty body.
# Cause: --enable-metrics was not passed at launch.
# Fix: relaunch with the flag.
#   python -m sglang.launch_server --model-path <m> --enable-metrics
#
# PITFALL 2 — Prometheus shows up=0 for the target
# Symptom: the sglang job target is DOWN in Prometheus.
# Cause: wrong host/port in prometheus.yml, or the server bound to 127.0.0.1
# while Prometheus runs on another host.
# Fix: bind to a reachable address and use it as the scrape target.
#   python -m sglang.launch_server --host 0.0.0.0 --port 8000 --enable-metrics
#   targets: ["10.0.20.15:8000"]
#
# PITFALL 3 — p99 alert never fires even when latency is high
# Symptom: users complain about latency but the alert stays silent.
# Cause: the expr used the _sum/_count average instead of histogram_quantile
# over the _bucket series, so it reported mean not p99.
# Fix: use histogram_quantile over rate(bucket).
#   histogram_quantile(0.99, sum by (le) (rate(sglang:e2e_request_latency_bucket[5m])))
#
# PITFALL 4 — MFU series missing
# Symptom: grep for sglang:mfu returns nothing.
# Cause: --enable-mfu-metrics was not passed (MFU is opt-in due to overhead).
# Fix: add the flag.
#   python -m sglang.launch_server --enable-metrics --enable-mfu-metrics
#
# PITFALL 5 — Custom tenant label does not appear
# Symptom: buckets have no tenant= label after sending X-Tenant headers.
# Cause: --tokenizer-metrics-custom-labels-header name does not match the
# header the client actually sent, or the header was sent in the wrong case.
# Fix: match the exact header name (case-sensitive on some gateways).
#   --tokenizer-metrics-custom-labels-header X-Tenant
#   curl -H "X-Tenant: acme" ...
#
# PITFALL 6 — High-cardinality label explodes the TSDB
# Symptom: Prometheus memory balloons after adding a custom label.
# Cause: the label was set to a per-request value (request id, prompt hash)
#   instead of a small fixed set (tenant, team).
# Fix: label only low-cardinality dimensions like tenant or model.
#
# DEBUGGING CHECKLIST:
# 1. Confirm --enable-metrics is set and curl .../metrics returns sglang:* lines.
# 2. Confirm the Prometheus target shows up=1 (host/port reachable).
# 3. Confirm latency alerts use histogram_quantile over rate(_bucket), not mean.
# 4. Confirm --enable-mfu-metrics is set if you need the MFU series.
# 5. Confirm custom-label header names match what clients send, and are low-cardinality.

# =============================================================================
# SECTION 8 — CHEAT SHEET
# =============================================================================
#
# Launch with metrics:
#   python -m sglang.launch_server \
#     --model-path <m> --enable-metrics --enable-mfu-metrics --port 8000
#
# Read the snapshot:
#   curl -s http://host:8000/metrics | grep "^sglang:"
#
# Prometheus scrape target (prometheus.yml):
#   scrape_configs:
#     - job_name: sglang
#       metrics_path: /metrics
#       scrape_interval: 15s
#       static_configs:
#         - targets: ["host:8000"]
#
# Key series:
#   sglang:num_requests_running      gauge, in-flight requests
#   sglang:num_requests_waiting      gauge, queued requests
#   sglang:gen_throughput            tokens/sec
#   sglang:cache_hit_rate            0..1 KV cache reuse
#   sglang:e2e_request_latency_bucket histogram -> p50/p99
#   sglang:mfu                       model FLOPs utilization (opt-in)
#
# p99 latency over 5m (PromQL):
#   histogram_quantile(0.99, sum by (le) (rate(sglang:e2e_request_latency_bucket[5m])))
#
# Per-tenant labels:
#   --tokenizer-metrics-custom-labels-header X-Tenant
#   then group by (tenant) in PromQL
#
# Flags:
#   --enable-metrics                       turn on /metrics
#   --enable-mfu-metrics                   add GPU MFU series
#   --tokenizer-metrics-custom-labels-header HDR  copy HDR value as a label

# =============================================================================
# SECTION 9 — WHAT TO LEARN NEXT
# =============================================================================
#
# - Grafana dashboarding for Prometheus: turn the sglang:* series into p50/p99
#   panels, cache-hit-rate graphs, and throughput heatmaps.
# - Alertmanager routing: page the right on-call for severity=page vs ticket,
#   and silence alerts during deploy windows.
# - KV cache internals and --mem-fraction-static: the mechanism behind the
#   cache_hit_rate series, and how to raise it by tuning cache size and prefix
#   sharing.
# - GPU profiling beyond MFU: nvidia-smi DCGM metrics for memory, power, and
#   SM occupancy alongside the SGLang series.
# - Structured logging and tracing: pair metrics (rates and distributions)
#   with per-request traces for root-cause analysis when an alert fires.
