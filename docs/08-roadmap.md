# 08. Roadmap

Each phase has deliverables and exit criteria. Do not start the next phase until the exit criteria are met.

## Phase 0: Foundations

**Deliverables**
- Frozen dataset list, quality metrics, tolerance (see 06).
- `ModelBackend` interface and config schema.
- Evaluation harness that runs arm A (always large) and records full decision records.
- Measured model profiles for the chosen models.

**Exit criteria**
- Baseline results reproducible from one command.
- `c_s / c_l` measured; written note on whether routing is likely to help in this setup.

## Phase 1: Gateway and telemetry

**Deliverables**
- OpenAI-compatible gateway with one backend adapter.
- Decision-record logging (JSON lines).
- Cost model implementation.

**Exit criteria**
- Gateway overhead (no optimization enabled) is negligible versus model latency.
- Cost terms in logs match manual calculations on a sample.

## Phase 2: Caching

**Deliverables**
- Exact cache, then semantic cache with a static threshold.
- Paraphrase and near-miss test set.
- Hit rate vs wrong-hit curves.

**Exit criteria**
- A chosen threshold with a measured wrong-hit rate inside budget.
- Net saving positive after counting embedding cost.

## Phase 3: Routing

**Deliverables**
- Rule-based router (v0), learned router (v1).
- Cost-quality curves versus always-large and always-small.
- Comparison to a RouteLLM-style baseline.

**Exit criteria**
- Router improves cost per correct answer over arm A within the quality tolerance, or a documented finding that it does not in this setup.

## Phase 4: Fallback

**Deliverables**
- At least two verifier strategies (one task check, one model-based).
- Calibration plots and chosen cutoffs.
- Escalation-rate and latency analysis.

**Exit criteria**
- Combined router + fallback meets the quality tolerance on the test set.
- p95 latency impact documented.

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

## Risk register

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Verifier too noisy to protect quality | medium | high | task checks first; calibrate; sample judge audits |
| Wrong cache hits | medium | high | conservative threshold, exclusion rules, shadow sampling |
| Escalation raises p95 latency | medium | medium | measure early; offer router-only mode |
| Small gap between small and large cost locally | medium | medium | measure in Phase 0; focus on cache if routing gives little |
| Judge bias | medium | medium | fixed judge, human spot-checks |
| Benchmarks do not match real traffic | high | medium | include a replay of the user's own workload |
| Scope creep | high | medium | enforce exit criteria |
