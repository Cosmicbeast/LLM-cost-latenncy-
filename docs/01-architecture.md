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
  -> if the conversation already has a tier: use it as the starting tier
     else: router.predict(prompt)  -> starting tier + score   (see 04, section 11)
  -> drop tiers that cannot fit input + max output tokens in their context window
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
    def profile(self) -> ModelProfile: ...     # speed, failure rate, prices, context window

class Generation:
    text: str
    input_tokens: int
    cached_input_tokens: int | None  # input tokens served from the engine's or provider's prefix cache
    cache_write_tokens: int | None   # input tokens written to the provider's prefix cache, if billed separately
    output_tokens: int
    latency_s: float               # end to end, including queueing
    ttft_s: float | None           # time to first token; streaming backends only
    itl_s: float | None            # mean inter-token latency; streaming backends only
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
  "conversation": {"id": "...", "turn": 3, "pinned_tier": "small", "switches": 0},
  "cache": {"exact": "miss", "semantic": {"outcome": "miss", "best_similarity": 0.81}},
  "router": {"strategy": "learned", "score": 0.74, "chosen_tier": "small"},
  "attempts": [
    {"tier": "small", "latency_s": 0.9, "ttft_s": 0.15, "in_tok": 220, "cached_in_tok": 180, "cache_write_tok": 0, "out_tok": 140,
     "verifier": {"strategy": "self_verify", "score": 0.42, "passed": false}},
    {"tier": "large", "latency_s": 3.1, "ttft_s": 0.4, "in_tok": 220, "cached_in_tok": 0, "cache_write_tok": 0, "out_tok": 160}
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

Two numbers describe how a stream feels. **Time to first token (TTFT)** is when it starts, and **inter-token latency (ITL)** is how smoothly it continues. Option A mostly hurts TTFT:

```
TTFT(A, small accepted) = L_small + L_verify
TTFT(A, escalated)      = L_small + L_verify + TTFT_large
```

Report TTFT separately for each path; an average hides the escalated case.

## 6. Concurrency and resource handling

- Async I/O for backend calls; bounded concurrency per backend to avoid overloading a local server.
- Per-backend timeout and retry budget; a timeout counts as a failed attempt and triggers escalation.
- Loop guard: at most one escalation per tier; the last tier never escalates.
- Overload guard: cap the share of traffic that may escalate because of timeouts. When the small tier is overloaded, timeouts would otherwise push all its traffic onto the large tier and overload that too. Beyond the cap, shed load or return an error.
- Tune the concurrency bound by measurement. Larger batches raise throughput, but past some point they also raise the latency of each request.

## 7. Failure modes and responses

| Failure | Response |
|---|---|
| Embedding service down | Skip semantic cache, continue |
| Vector store error | Skip semantic cache, log |
| Router error | Default to the large tier |
| Verifier error | Treat as fail, escalate |
| Small model timeout | Escalate |
| Small tier overloaded (many timeouts) | Escalate up to the cap in section 6, then shed load |
| Prompt too long for the chosen tier | Skip to the next tier that fits; if none fits, return a clear error |
| Large model error | Retry per policy, then return error |

## 8. Multi-tenancy and privacy (cache)

- Cache keys include a tenant or user namespace by default; cross-tenant sharing is opt-in.
- Responses derived from private context must not be served to other namespaces.
- Provide a purge API and per-entry TTL.

## 9. Extensibility

New backends, caches, routers and verifiers are added by implementing the interface and registering a name. No core changes required.

## 10. Boundary with the serving engine

The gateway decides **whether** to call a model and **which** one. The serving engine (or hosted provider) decides **how** that call runs on hardware. The gateway does not implement the techniques below, but they change the numbers it measures.

| Engine technique | What it does | Why the gateway cares |
|---|---|---|
| KV cache | Keeps the keys and values of earlier tokens so they are not recomputed | Uses GPU memory, which limits concurrency |
| Paged attention | Stores the KV cache in small blocks instead of one large reservation | Less wasted memory, so more concurrent requests |
| Continuous batching | Admits and retires requests at every step instead of waiting for a whole batch | Cost and latency of a request depend on current load |
| Prefix caching | Reuses the KV cache for prompts that start the same way | Prompt layout affects cost (see 03) |
| Quantization | Stores weights in fewer bits | A quantized model is a different model: profile and evaluate it separately |
| Speculative decoding | A draft model proposes tokens and the target model checks them | Speeds up one tier, and can narrow the latency gap between tiers |
| Tensor parallelism | Splits each layer's matrices across GPUs | Needed when a model does not fit on one GPU; needs fast links |
| Expert parallelism | Places a mixture-of-experts model's experts on different GPUs | Uneven expert load can make latency less predictable |
| Disaggregated serving | Runs prefill and decode on separate GPUs | Less interference between them, at the cost of moving the KV cache |

### Tier routing and replica routing are separate

- **Tier routing** (04) picks the model, based on difficulty and cost.
- **Replica routing** picks a server among copies of the same model. Plain round robin spreads requests with a shared prefix across servers and loses prefix-cache hits. KV-aware routing prefers the server that already holds the prefix, balanced against its load.

**Decision for v1:** one endpoint per tier. If a tier has several replicas, put a KV-aware load balancer behind that endpoint, so the gateway does not need to track engine state.
