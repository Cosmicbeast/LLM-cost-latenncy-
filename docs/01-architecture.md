# 01. Architecture

## 1. Design principles

1. **Cheapest path that meets the quality bar.** Try the cheapest option first; escalate only when needed.
2. **Software-only and hardware-agnostic.** No GPU or vendor assumptions. Everything is measured through the API boundary.
3. **Bring your own models.** Models are config, not code.
4. **Every decision is logged and explainable.**
5. **Fail safe toward quality.** On any component error, fall through to the large model.

## 2. Request lifecycle

```
receive request
  -> normalize + build cache key
  -> exact cache lookup            (hit: return + telemetry)
  -> semantic cache lookup         (hit: return + telemetry)
  -> router.predict(prompt)        -> starting tier + score
  -> for tier in [starting tier .. large]:
       backend.generate(tier)
       if tier is last or verifier.check(answer) passes: break
       # otherwise log failed attempt and escalate to next tier
  -> cache.write (if cacheable and accepted: verifier passed or tier is last)
  -> telemetry.emit(decision_record)   (on every path, including hits and errors)
```

Any exception in cache or router is caught, logged, and treated as "skip this stage" (defaulting to the large tier on router failure). A verifier exception is treated as a fail and triggers escalation (fail safe toward quality). Only a backend failure on the last tier surfaces as an error to the client.

## 3. Core interfaces (draft, language-agnostic)

```python
class ModelBackend:
    name: str
    tier: str                      # small | mid | large
    def generate(self, request) -> Generation: ...
    def profile(self) -> ModelProfile: ...     # speed, failure rate, prices

class Generation:
    text: str
    input_tokens: int
    output_tokens: int
    latency_s: float
    ttft_s: float | None
    logprobs: list | None          # only if backend provides them
    finish_reason: str

class Cache:
    def get(self, key, embedding=None) -> CacheHit | None: ...
    def put(self, key, embedding, response, meta) -> None: ...

class Router:
    def predict(self, request) -> RouteDecision: ...   # tier + score + reason

class Verifier:
    def check(self, request, generation) -> Verdict: ... # pass/fail + score + cost
```

All four are plugin points. A plugin registers by name in config.

## 4. Decision record (one per request)

```json
{
  "request_id": "...",
  "cache": {"exact": "miss", "semantic": {"outcome": "miss", "best_similarity": 0.81}},
  "router": {"strategy": "learned", "score": 0.74, "chosen_tier": "small"},
  "attempts": [
    {"tier": "small", "latency_s": 0.9, "in_tok": 220, "out_tok": 140,
     "verifier": {"strategy": "self_verify", "score": 0.42, "passed": false}},
    {"tier": "large", "latency_s": 3.1, "in_tok": 220, "out_tok": 160}
  ],
  "final_tier": "large",
  "cost_terms": {"tokens": 0.0031, "time": 0.0007, "latency": 0.0, "swap": 0.0},
  "total_latency_s": 4.2,
  "cached_write": true
}
```

This record is the training data for the router and the evidence for every evaluation metric.

## 5. Streaming

Verification after generation conflicts with streaming. Options, in order of simplicity:

| Option | Behavior | Trade-off |
|---|---|---|
| A. Buffer small-model output, verify, then stream | Safe quality; adds the small model's full generation time before first byte | Loses time-to-first-token benefit |
| B. Stream directly, verify only non-streamed requests | Simple | No fallback for streamed traffic |
| C. Stream the small model, verify with a streaming check, abort and restart on the large model on failure | Best latency when it passes | User may see a retraction; complex |

**Decision for v1:** Option B for streamed requests plus Option A as an opt-in. Revisit after measuring.

## 6. Concurrency and resource handling

- Async I/O for backend calls; bounded concurrency per backend to avoid overloading a local server.
- Per-backend timeout and retry budget; a timeout counts as a failed attempt and triggers escalation.
- Loop guard: at most one escalation per tier; the last tier never escalates.

## 7. Failure modes and responses

| Failure | Response |
|---|---|
| Embedding service down | Skip semantic cache, continue |
| Vector store error | Skip semantic cache, log |
| Router error | Default to the large tier |
| Verifier error | Treat as fail, escalate |
| Small model timeout | Escalate |
| Large model error | Retry per policy, then return error |

## 8. Multi-tenancy and privacy (cache)

- Cache keys include a tenant or user namespace by default; cross-tenant sharing is opt-in.
- Responses derived from private context must not be served to other namespaces.
- Provide a purge API and per-entry TTL.

## 9. Extensibility

New backends, caches, routers and verifiers are added by implementing the interface and registering a name. No core changes required.
