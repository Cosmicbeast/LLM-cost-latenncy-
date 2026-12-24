# 06. Evaluation

## 1. Question to answer

When do caching, routing and fallback still reduce **cost per correct answer** at **equal quality** once prefix caching is on, how much does each layer add, and what happens to latency?

## 2. Fix these before running experiments

1. Dataset list and splits (train/validation/test, no leakage).
2. Quality metric per dataset.
3. Quality tolerance, for example "no more than X points below baseline".
4. Model set and exact versions.
5. Cost-model weights and prices.
6. Random seeds and sampling parameters.
7. Latency targets (TTFT and end to end) used for goodput.
8. Serving engine, version and settings: batching limits, prefix caching, quantization, speculative decoding.

Changing any of these after seeing results invalidates the comparison.

## 3. Datasets (candidates)

| Purpose | Candidate | Note |
|---|---|---|
| Router and cascade, offline | RouterBench | precomputed outcomes for many models, so no inference cost for router experiments |
| Router, newer comparisons | LLMRouterBench | large unified benchmark; check license and format |
| General QA and reasoning | public QA, math and knowledge sets | choose ones with gold answers |
| Code | a small executable-test set | allows task-check verification |
| Cache | a workload with controlled repetition and paraphrases | build synthetic plus a real-traffic replay if available |
| Multi-turn | conversations or agent runs with full history | needed for per-conversation routing (04, section 11); RouterBench-style single prompts cannot test it |

Choose the single-turn set in Phase 0 and the multi-turn set at the start of Phase 3. Record dataset versions.

## 4. Quality measurement

| Task type | Method |
|---|---|
| Closed-form answers | exact match or normalized match |
| Code | unit tests |
| Open-ended text | fixed judge model with a written rubric, plus human spot-check |

For judge-based scoring: use one fixed judge version, randomize answer order, report agreement with human labels on a sample, and avoid using the large model under test as the sole judge of its own outputs where possible.

## 5. Baselines and arms

| Arm | Description |
|---|---|
| A | always large |
| A-low | always large, at low reasoning effort (if supported) |
| B | always small |
| C | exact + semantic cache, then always large |
| D | router only |
| D-rand | random split with the same small-tier share as D |
| D-msg | router only, re-deciding on every message (multi-turn data) |
| E | fallback only |
| F | router + fallback |
| G | full pipeline (cache + router + fallback) |
| R | external systems: vLLM Semantic Router (required), RouteLLM and cascadeflow (where feasible) |

**Keep the baseline fair.** Arm A must use the same engine settings as the other arms, including prefix caching and continuous batching. Otherwise the gateway gets credit for savings that a well-configured server already gives.

**Beat the simple options too.** A-low shows whether turning down effort saves as much as adding a small model. D-rand shows whether the router's choices matter, or only the share of traffic it moves. If D does not beat D-rand, the router has learned nothing useful.

**Run the cheap arms first.** A, A-low, B and D-rand need no trained router. D-rand can be computed offline by mixing the saved outputs of A and B. Run them before building a learned router, because they set the bar it has to clear.

**Score whole conversations.** On multi-turn data, arm D pins a tier per conversation. Compare it with D-msg, and report cost and success per conversation, not per message.

Use the same prompt trimming and output limits in every arm. Report batch-API savings separately, because they come from waiting rather than from the gateway's decisions.

## 6. Ablations

Turn each component on and off and report the marginal effect on cost per correct answer, latency, and quality. Include different router types, verifier strategies, and cache thresholds.

## 7. Metrics

| Metric | Notes |
|---|---|
| Cost per correct answer | primary |
| Quality delta vs arm A | must stay within tolerance |
| Latency p50, p95, p99 | end to end, split by path (hit, small, escalated, large) |
| TTFT and ITL, p50 and p95 | streamed requests; same split by path |
| Throughput | total output tokens per second across all requests, at a stated load |
| Goodput | requests per second that meet the latency targets; high throughput with late answers does not count |
| Cost per good answer | secondary; correct and on time (02, section 3) |
| Cache hit and wrong-hit rate | per threshold |
| Router accuracy, under- and over-routing | against hindsight labels |
| Escalation rate | fraction of small-tier attempts that fail verification |
| Overhead | time spent in embedding, routing and verification |

## 8. Statistics

- Run each arm with multiple seeds where sampling is stochastic.
- Report bootstrap confidence intervals and use paired comparisons (same prompts across arms).
- Avoid claiming savings smaller than the confidence interval.
- Report cost-quality curves instead of single points.

## 9. Reproducibility

- One command to reproduce each table.
- Pin dependency versions and model versions.
- Store raw decision records and outputs so results can be re-scored.
- Record hardware and server settings for local runs, even though the gateway is hardware-agnostic, because measured times depend on them.

## 10. Report template

1. Setup (models, prices, datasets, tolerance).
2. Main table: arms A to G, including A-low, D-rand and D-msg, plus R, on cost per correct answer, quality delta, latency.
3. Cost-quality curves.
4. Ablations.
5. Error analysis: where routing, caching and verification failed.
6. Limitations and threats to validity.

## 11. Threats to validity

- Judge bias and label noise.
- Benchmark contamination in public datasets.
- Workloads that are not representative of real traffic.
- Overfitting thresholds to the validation set.
- Using cache hit rates from synthetic repetition that real traffic may not show.

## 12. Load testing

Requests sent one at a time show best-case latency only. Batching, queueing and escalation behave differently under load, so test quality and load separately:

1. **Quality runs:** fixed prompts, any speed. These give accuracy, pass rates and token counts.
2. **Load runs:** the same mix of requests, replayed at controlled arrival rates.

For load runs:

- Use an open-loop generator, where requests arrive on schedule (for example Poisson arrivals) even if earlier ones are unfinished. A client that waits for each response slows down with the server and hides queueing delay.
- Sweep the arrival rate and plot goodput and p95 latency against it. Report the highest rate at which a fixed share of requests (for example 95%) still meets the targets.
- Keep the real mix of prompt and output lengths, since prefill-heavy and decode-heavy traffic stress the server differently.
- Discard a warm-up period.
- Control cache state. Clear the response cache and the engine's prefix cache between arms, or warm both the same way, and record which. Without this, later arms benefit from earlier ones.
- For hosted APIs, load and cache state are outside your control. Interleave arms over the same time period and stay within rate limits.
