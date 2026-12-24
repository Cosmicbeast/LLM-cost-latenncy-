# 08. Roadmap

Each phase has deliverables and exit criteria. Do not start the next phase until the exit criteria are met.

## Phase 0: Foundations

> **In short:** choose one type of traffic and two models, then test always-large (A), large at low effort (A-low), always-small (B) and a random split (D-rand). These results decide whether a learned router is worth building.

**Deliverables**
- One target workload and two models, chosen first.
- Frozen single-turn dataset, quality metric, tolerance (see 06) and a spending cap.
- Evaluation script that runs arms A (always large), A-low and B (always small), and saves every answer with its tokens, cost and latency.
- Basic token-cost calculation (02, section 1, tokens term only), needed for cost per correct answer.
- D-rand (random split) computed from the saved outputs of A and B.
- TTFT and end-to-end latency at one stated concurrency. Load testing waits for Phase 1.

**Exit criteria**
- Results for A, A-low, B and D-rand reproducible from one command.
- `c_s / c_l` measured on the chosen workload; written note on whether routing is likely to help in this setup.
- Enough questions that the confidence interval on the quality difference is narrower than the tolerance.

## Phase 1: Gateway and telemetry

> **Status:** built and tested against a pretend model, see [gateway/](../gateway/README.md). Still open: model profiles, `c_s / c_l` under load and the prefix-cache check, which need real calls, and the time, latency and swap cost terms.

**Deliverables**
- `ModelBackend` interface and config schema.
- OpenAI-compatible gateway with one backend adapter.
- Decision-record logging (JSON lines), including TTFT, ITL and cached input tokens where the backend reports them.
- Context-window check before dispatch.
- Open-loop load generator.
- Full cost model (time, latency and swap terms), extending the Phase 0 token cost.
- Measured model profiles: TTFT, ITL, throughput at several concurrency levels, context window, precision.
- Latency targets and frozen engine settings (see 06).

**Exit criteria**
- Gateway overhead (no optimization enabled) is negligible versus model latency.
- Cost terms in logs match manual calculations on a sample.
- `c_s / c_l` measured for prefill-heavy and decode-heavy requests, at a stated load.
- Prompts reach the backend unchanged, confirmed by equal prefix-cache hits with and without the gateway.

## Phase 2: Caching

> **Status:** built and tested offline before Phase 1, results in [phase2/](../phase2/README.md). It now runs in the gateway. Still open: comparing against prefix caching on long prompts. The test queries are too short for prefix caching to apply.

**Deliverables**
- Exact cache, then semantic cache with a static threshold.
- Paraphrase and near-miss test set.
- Hit rate vs wrong-hit curves.

**Exit criteria**
- A chosen threshold with a measured wrong-hit rate inside budget.
- Net saving positive after counting embedding cost, against a baseline with prefix caching on.

## Phase 3: Routing

**Deliverables**
- Multi-turn dataset, frozen before any routing experiment (see 06).
- Rule-based router (v0) first; learned router (v1) only if the Phase 0 results leave room for a gain.
- Per-conversation routing: pin a tier, allow at most one switch (04, section 11).
- Comparison of per-conversation and per-message routing on the multi-turn set.
- Cost-quality curves versus always-large and always-small.
- Comparison to vLLM Semantic Router, a RouteLLM-style baseline, D-rand and arm A-low.

**Exit criteria**
- Router improves cost per correct answer over arms A, A-low and D-rand within the quality tolerance, or a documented finding that it does not in this setup.

## Phase 4: Fallback

**Deliverables**
- At least two verifier strategies (one task check, one model-based).
- Calibration plots and chosen cutoffs.
- Escalation-rate and latency analysis, with escalation reasons.
- Verifier cost with a cold and a warm prefix cache.

**Exit criteria**
- Combined router + fallback meets the quality tolerance on the test set.
- p95 latency and goodput impact documented under load.

## Phase 5: Integration and publication

**Deliverables**
- Full pipeline ablations, showing how much each layer adds with prefix caching on.
- Full pipeline compared with vLLM Semantic Router on the same workload.
- Adaptive cache thresholds (if time allows).
- Report using the template in 06; reproduction scripts; sample configs.

**Exit criteria**
- Another person can reproduce the main table from the README.

## Later ideas

- Multi-tier cascades.
- Model-swap-aware scheduling for local models.
- Optional energy plugin.
- Streaming-aware verification.
- Large-to-small handoff based on predicted remaining turns (04, section 11).
- Load-aware tier routing (04, section 9).
- Batch-API path for requests marked `deferrable`.
- KV-aware replica routing for tiers with several servers.
- Quantized large model as a `mid` tier.

## Risk register

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Verifier too noisy to protect quality | medium | high | task checks first; calibrate; sample judge audits |
| Wrong cache hits | medium | high | conservative threshold, exclusion rules, shadow sampling |
| Escalation raises p95 latency | medium | medium | measure early; offer router-only mode |
| Small-tier overload spills onto the large tier | medium | high | cap timeout escalations; shed load; test beyond expected peak |
| Savings overstated by a weak baseline | medium | high | same engine settings in every arm; prefix caching on in arm A |
| Tiers do not fit in GPU memory together | medium | medium | check memory in Phase 0; quantize or host one tier |
| Small gap between small and large cost locally | medium | medium | measure in Phase 0; focus on cache if routing gives little |
| Existing projects already cover the same features | high | medium | lead with the joint measurement, not the feature list; compare against them directly |
| Judge bias | medium | medium | fixed judge, human spot-checks |
| Benchmarks do not match real traffic | high | medium | include a replay of the user's own workload |
| Scope creep | high | medium | enforce exit criteria |
