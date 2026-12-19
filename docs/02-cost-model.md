# 02. Cost Model

## 1. What "cost" means here

The gateway must work for hosted APIs and for local models, using only software-measurable signals.

```
cost(req, model) =
    w_tokens  * (in_tok * price_in + out_tok * price_out)
  + w_time    * wall_seconds * seconds_price
  + w_latency * latency_penalty(wall_seconds)
  + w_swap    * load_seconds_if_not_resident
```

| Term | Used for | How it is obtained |
|---|---|---|
| tokens | hosted APIs | provider usage fields or a tokenizer (`price_in` / `price_out` are per token; if configured per 1M tokens, divide by `1_000_000`) |
| time | local models | wall-clock around the backend call |
| latency | user experience | optional penalty, for example a convex function above a target |
| swap | local models that load and unload | measured load time when a model is not resident |

Optional plugin: an `energy` term from hardware counters. It is off by default so the core stays hardware-agnostic.

## 2. Calibration

At startup or on demand, run a small fixed prompt set against each model and record:

- tokens per second (decode) and time to first token
- failure and timeout rate
- cold-start load time (local models)

Store results in a model profile. Recalibrate when the model, server, or machine changes.

## 3. Primary metric: cost per correct answer

```
cost_per_correct = total_cost / number_of_answers_judged_correct
```

Plain cost per request rewards cheap wrong answers. Cost per correct answer does not.

## 4. Break-even analysis

Let:
- `c_s`, `c_l` = cost of the small and large model for a request
- `c_v` = cost of the verifier call (0 if it reuses logprobs)
- `p` = probability the small model's answer is accepted (passed by the verifier)

Accepted-but-wrong answers do not trigger escalation cost; they lower accuracy instead, which is why `cost_per_correct` is the primary metric.

### Fallback only (small first, escalate on failure)

```
E[cost] = c_s + c_v + (1 - p) * c_l
```
Fallback beats "always large" when:
```
p > (c_s + c_v) / c_l
```
Example (illustrative): `c_s = 0.1`, `c_v = 0.05`, `c_l = 1.0` gives break-even `p > 0.15`. If the small model passes more than 15% of the time, the cost is lower.

### Latency is different from cost

```
E[latency] = L_s + L_v + (1 - p) * L_l
```
Unlike cost, escalation latency is additive, so fallback can lower average cost and still raise p95 latency. Track p95 separately.

### Router in front

With a router that sends a fraction `q` of requests to the large model directly (correctly or not):

```
E[cost] = q * c_l + (1 - q) * (c_s + c_v + (1 - p') * c_l)
```
where `p'` is the pass rate among requests the router sent to the small model. A good router raises `p'` and lowers wasted escalations. A router with low accuracy can make things worse than fallback alone, which is why ablations matter.

## 5. When routing may not help locally

If the large model already runs on the same machine with spare capacity, `c_l` and `c_s` may differ little in practice, and the break-even condition fails. Measure `c_s / c_l` on the target setup before investing in the router. A cache hit still saves all compute regardless.

## 6. Worked example (illustrative numbers only)

| Quantity | Value |
|---|---|
| Cache hit rate | 20% |
| Of misses, router sends to small | 60% |
| Small pass rate `p'` | 80% |
| `c_s / c_l` | 0.1 |
| `c_v / c_l` | 0.05 |

Per 100 requests, in units of `c_l` (excluding embedding and cache-lookup overhead): 20 hits cost about 0. Of 80 misses: 32 go direct to large (32.0); 48 go small, costing `48 * 0.15 = 7.2` plus `48 * 0.2 = 9.6` escalated to large. Total about 48.8 versus 100 for always-large (and always-large pays for the 20 hits too). The numbers are made up to show the mechanics. Real results depend on measured pass rates and quality.

## 7. Open questions

- How to set `seconds_price` for local compute fairly (amortized hardware, power, opportunity cost).
- Whether to include queueing delay in the latency term.
- How to price verifier calls that share a backend with generation.
