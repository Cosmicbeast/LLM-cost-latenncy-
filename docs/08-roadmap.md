# 08. Roadmap

Each phase has deliverables and exit criteria. Do not start the next phase until the exit criteria are met.

## Phase 0: Foundations

**Deliverables**
- Frozen dataset list, quality metrics, tolerance (see 06).
- `ModelBackend` interface and config schema.
- Evaluation harness that runs arm A (always large) and records full decision records.
- Measured model profiles for the chosen models: TTFT, ITL, throughput at several concurrency levels, context window, precision.
- Latency targets and frozen engine settings (see 06).
- Simple savings applied and measured first (02, section 9), including arm A-low.

**Exit criteria**
- Baseline results reproducible from one command.
- `c_s / c_l` measured for prefill-heavy and decode-heavy requests, at a stated load; written note on whether routing is likely to help in this setup.

## Phase 1: Gateway and telemetry

**Deliverables**
- OpenAI-compatible gateway with one backend adapter.
- Decision-record logging (JSON lines), including TTFT, ITL and cached input tokens where the backend reports them.
- Context-window check before dispatch.
- Open-loop load generator.
- Cost model implementation.

**Exit criteria**
- Gateway overhead (no optimization enabled) is negligible versus model latency.
- Cost terms in logs match manual calculations on a sample.
- Prompts reach the backend unchanged, confirmed by equal prefix-cache hits with and without the gateway.

## Phase 2: Caching

**Deliverables**
- Exact cache, then semantic cache with a static threshold.
- Paraphrase and near-miss test set.
- Hit rate vs wrong-hit curves.

**Exit criteria**
- A chosen threshold with a measured wrong-hit rate inside budget.
- Net saving positive after counting embedding cost, against a baseline with prefix caching on.

## Phase 3: Routing

**Deliverables**
- Rule-based router (v0), learned router (v1).
- Cost-quality curves versus always-large and always-small.
- Comparison to a RouteLLM-style baseline, a random split (D-rand) and arm A-low.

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
- Full pipeline ablations.
- Adaptive cache thresholds (if time allows).
- Report using the template in 06; reproduction scripts; sample configs.

**Exit criteria**
- Another person can reproduce the main table from the README.

## Later ideas

- Multi-tier cascades.
- Model-swap-aware scheduling for local models.
- Optional energy plugin.
- Streaming-aware verification.
- Router that conditions on conversation history.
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
| Judge bias | medium | medium | fixed judge, human spot-checks |
| Benchmarks do not match real traffic | high | medium | include a replay of the user's own workload |
| Scope creep | high | medium | enforce exit criteria |
