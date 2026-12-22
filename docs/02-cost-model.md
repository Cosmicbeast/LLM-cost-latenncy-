# 02. Cost Model

## 1. What "cost" means here

The gateway must work for hosted APIs and for local models, using only software-measurable signals.

```
cost(req, model) =
    w_tokens  * (uncached_in_tok * price_in + cache_write_tok * price_cache_write
                 + cached_in_tok * price_cached_in + out_tok * price_out)
  + w_time    * busy_seconds * seconds_price
  + w_latency * latency_penalty(wall_seconds)
  + w_swap    * load_seconds_if_not_resident * seconds_price
```

`wall_seconds` is what the user waits, including queueing and model loading. `busy_seconds` is the request's share of server time, excluding model loading, which the swap term covers (see section 8). For a hosted API set `w_time = w_swap = 0`; for a local model set `w_tokens = 0`. Otherwise the same work is charged twice.

Cache writes can cost more than normal input. As of December 2026, Anthropic and newer OpenAI models charge 1.25x the input price for short-lived writes, and more for longer lifetimes. A prefix that is written but never reused therefore costs more than no caching. Keep prices in config, since they change.

| Term | Used for | How it is obtained |
|---|---|---|
| tokens | hosted APIs | provider usage fields, or the model's own tokenizer as an estimate (`price_in` / `price_out` are per token; if configured per 1M tokens, divide by `1_000_000`). If the provider reports no prefix-cache usage, treat all input as uncached. The three input counts must not overlap: each input token is uncached, written to the cache, or read from it |
| time | local models | wall-clock around the backend call, adjusted for concurrency (section 8) |
| latency | user experience | optional penalty, for example a convex function above a target |
| swap | local models that load and unload | measured load time when a model is not resident |

Optional plugin: an `energy` term from hardware counters. It is off by default so the core stays hardware-agnostic.

## 2. Calibration

At startup or on demand, run a small fixed prompt set against each model and record:

- time to first token (TTFT) at a few prompt lengths, with a cold and a warm prefix cache
- inter-token latency (ITL)
- aggregate throughput: output tokens per second over all requests, at several concurrency levels
- context window, tokenizer, and weight precision (for example 16-bit or 4-bit)
- failure and timeout rate
- cold-start load time (local models)

Store results in a model profile. Recalibrate when the model, its quantization, the server or its settings, or the machine changes.

## 3. Primary metric: cost per correct answer

```
cost_per_correct = total_cost / number_of_answers_judged_correct
```

Plain cost per request rewards cheap wrong answers. Cost per correct answer does not.

A correct answer that arrives too late may still be useless, so also report a goodput-style version:

```
cost_per_good_answer = total_cost / number_of_answers_correct_and_within_latency_target
```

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
This has the same form as the cost equation, but the average is not what users feel. An escalated request waits for `L_s + L_v + L_l`, which is always slower than going straight to the large model. If escalated requests are the slowest ones and make up more than 5% of traffic, the p95 request is an escalated one. Fallback can therefore lower average cost, and even average latency, while raising p95. Track p95 separately.

### Router in front

With a router that sends a fraction `q` of requests to the large model directly (correctly or not):

```
E[cost] = q * c_l + (1 - q) * (c_s + c_v + (1 - p') * c_l)
```
where `p'` is the pass rate among requests the router sent to the small model. A good router raises `p'` and lowers wasted escalations. A router with low accuracy can make things worse than fallback alone, which is why ablations matter.

### Switching models inside a conversation

In a long conversation, most input is history that the current model already has in its prefix cache. A new model must read all of it again. The small model therefore has to beat the large model's **cached** price, not its list price.

Let:
- `H` = history tokens, `N` = remaining turns, including this one
- `r_l` = large model's cached-read price
- `w_s`, `r_s` = small model's price to first read the history (including any cache-write premium), and its cached-read price

Counting history tokens only:

```
stay on large   = N * H * r_l
switch to small = H * w_s + (N - 1) * H * r_s
```

If `r_l > r_s`, switching is cheaper when:

```
N > (w_s - r_s) / (r_l - r_s)
```

If `r_l <= r_s`, history alone never pays for the switch. Illustrative prices per 1M tokens, with `r_l = 0.30`:

| Small model | `w_s` | `r_s` | Break-even | Meaning |
|---|---|---|---|---|
| very cheap | 0.15 | 0.015 | 0.47 | pays from the first turn |
| moderately cheap | 1.00 | 0.10 | 4.5 | needs at least 5 more turns |

This leaves out output and new input tokens, which usually favor the small model, and failed answers, which do not. Switching back to the large model means paying for the full history again at its uncached or cache-write price. TurnCost (07) derives a similar rule for coding agents.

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

In this example 9.6% of all requests escalate, so p95 latency would probably be set by the escalated path even though cost falls by about half.

## 7. Open questions

- How to set `seconds_price` for local compute fairly (amortized hardware, power, opportunity cost).
- How to split queueing delay between the model that caused it and the request that waited.
- How to price verifier calls that share a backend with generation.

## 8. Time and memory on local models

### Where the time goes

```
wall_seconds ~= queue + TTFT_unqueued + (out_tok - 1) * ITL
```

- **Prefill** reads the whole prompt and is usually limited by compute. A longer prompt means a higher TTFT.
- **Decode** writes one token at a time and is usually limited by memory bandwidth. A longer answer means more ITL steps.

Long-prompt, short-answer requests (such as classifying a document) are dominated by prefill, and short-prompt, long-answer requests by decode. The small/large cost ratio can differ between the two, so measure `c_s / c_l` for both shapes.

### Pricing time under batching

With continuous batching, many requests share the GPU. Charging each one its full wall time counts the same GPU second several times. Two workable approximations:

```
busy_seconds ~= (wall_seconds - queue - load) / average_concurrent_requests
price_per_output_token ~= server_price_per_second / aggregate_output_tokens_per_second
```

The second is simpler, but it folds prompt cost into output tokens, so it only suits workloads with a stable prompt-to-output ratio. Illustrative: a server costing 2.00 per hour works out to about 0.56 per 1M tokens at 1,000 tokens/s, and about 5.56 at 100 tokens/s. Utilization can matter more than model choice, so always state the load at which a cost was measured.

### Memory decides which tiers stay resident

```
weight_bytes ~= parameters * bits_per_weight / 8
```

A 7B model needs about 14 GB at 16-bit and about 3.5 GB at 4-bit, for weights alone. The KV cache needs more on top, growing with context length and concurrent requests. If all tiers do not fit together, the swap term applies and can cancel the savings from routing. Quantizing may keep both tiers resident, but check quality with the evaluation in 06 first.

## 9. Savings to take before routing

These need no router or verifier and carry little quality risk, so apply them first and measure the gateway against what is left.

| Lever | Effect | Watch out for |
|---|---|---|
| Prefix caching | cheaper input and lower TTFT | write premium, minimum prompt length (03, section 11) |
| Batch API | 50% off at Anthropic and OpenAI (December 2026) for work that can wait up to 24 hours | not for interactive requests |
| Shorter input | fewer input tokens: drop unused tools, stale history and irrelevant retrieved text | editing early history breaks the prefix cache; check quality |
| Shorter output | fewer output tokens and less decode time: ask for concise or structured answers | a hard token cap set too low truncates answers, which must then be retried |
| Lower reasoning effort | fewer thinking tokens on models that support it | quality can drop on hard tasks; evaluate as its own arm (06) |

A large model at low effort can cost about as much per solved task as a smaller model at its default. Compute `c_s / c_l` from measured cost per request, not from list prices per token.

Let callers mark requests as `deferrable`, so the gateway can send them through a batch API.
