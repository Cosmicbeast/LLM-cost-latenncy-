# 03. Caching (Exact and Semantic)

## 1. Two tiers

| Tier | Match rule | Safety | Typical gain |
|---|---|---|---|
| Exact | hash of normalized request | very high, except for stale answers | repeated identical calls |
| Semantic | embedding similarity | depends on threshold | paraphrases and near-duplicates |

Exact cache runs first because it is nearly free and never confuses two different prompts. It can still return an **outdated** answer if the facts have changed, so TTLs and the exclusion rules in section 5 apply to it too.

Both tiers store **responses** and skip the model call completely. They are different from **prefix caching** inside the serving engine, which still runs the model (section 11).

## 2. Cache key (exact)

Include everything that changes the answer:

- requested model alias or quality policy (record the actual answering model tier/ID in entry metadata for invalidation, since lookup happens before routing)
- full message list after whitespace normalization
- system prompt hash and prompt-template version
- sampling parameters that matter (temperature, top_p, max_tokens, seed)
- tenant or user namespace

Skip caching when `temperature > 0` unless the user opts in, because the same prompt is allowed to give different answers.

## 3. Semantic cache mechanics

1. Embed the new prompt with the configured embedding model.
2. Search the vector index for the nearest cached prompts within the same namespace and template version.
3. Apply the similarity gate. If it passes, return the cached response; otherwise miss.
4. On an accepted response (verifier passed, or produced by the last tier), store prompt embedding, response, and metadata.

Metadata per entry: model ID, tier, timestamp, TTL, template version, verifier score, hit count, feedback counters.

## 4. The threshold problem

A single global similarity threshold gives no guarantee about error rate: some prompts are safe to match at 0.88, others are wrong at 0.97 (for example, prompts that differ by one number or one negation).

### Baseline (v0)
Global static threshold, tuned on a validation set to hit a target wrong-hit rate.

### Planned improvement (v1)
Per-entry adaptive thresholds, inspired by vCache:

- Each cached entry keeps observations: for similar incoming prompts, was the cached answer judged equivalent to a fresh answer?
- Fit a small model per entry (or per cluster) that estimates the probability a hit is correct at a given similarity.
- Serve the cached answer only when that probability meets the user's **maximum error rate**; otherwise call the model and record the outcome.

Note: this learning needs ground truth about whether a hit would have been correct. Options: occasional shadow calls (call the model anyway on a small sample of hits), user feedback, or a judge model. Each has a cost, so budget a shadow-sampling rate in config.

### Alternative to compare (v1)
Per-entry rules need labels for every entry before it can be reused, so they can be overcautious. *Semantic Caches for LLM Web Services Leave Their Error Budget Unspent* (arXiv 2611.02498) reports that vCache used only 12-55% of its allowed error on three query streams. Its method, Surplus, shares a risk score across clusters of paraphrases and reports 40% more hits than vCache on shuffled streams. Compare both designs at the same error budget before choosing one. These are the authors' own results.

### What to report
A later critique (source to be confirmed) argues that bounding disagreement with the LLM is not the same as bounding error against gold answers. The project should therefore report both **wrong-hit rate versus fresh model output** and **correctness versus gold labels** where gold exists.

## 5. Things that must not be cached or served from cache (default rules)

- time-sensitive prompts (words like "today", "now", "latest", configurable)
- prompts containing user-specific or private context from another namespace
- tool-calling or function-calling requests with side effects
- requests whose answer failed verification (write-time rule: do not store)
- later turns of a conversation, for the semantic tier only: consecutive turns share most of their text, so they look nearly identical even when the new question differs
- anything with `no_cache` set by the caller

## 6. Invalidation

- TTL per entry (default configurable).
- Version bump of the prompt template or system prompt invalidates related entries via the key.
- Model upgrade or change of quantization: entries tagged with the old model ID are demoted or purged by policy.
- Manual purge by namespace, prompt pattern, or entry ID.

## 7. Embedding model choice

User-supplied. Trade-offs: larger embedding models separate near-duplicates better but add latency and cost on every request. Because embedding runs on every exact-cache miss, measure its latency and include it in the cost model.

## 8. Metrics

| Metric | Definition |
|---|---|
| Hit rate | hits / eligible requests |
| Wrong-hit rate | hits judged not equivalent to a fresh answer / hits |
| Net saving | cost avoided on hits minus embedding and lookup cost on all semantic-cache lookups (exact-cache misses) |
| Added latency on miss | embedding + lookup time |
| Prefix-cache hit share | cached input tokens / total input tokens, reported per tier and separately from the hit rate above |

## 9. Test plan

- Build paraphrase and near-miss pairs (same wording with one changed number, entity, or negation) to stress false hits.
- Replay a workload with realistic repetition rates.
- Sweep thresholds; plot hit rate against wrong-hit rate.
- Compare static versus adaptive thresholds at the same wrong-hit budget.

## 10. Backends

Start with in-memory and SQLite for portability. Add pluggable vector stores (for example, a Redis-based or standalone vector database) behind the `Cache` interface once the logic is validated.

## 11. Working with the engine's prefix cache

| | Response cache (this doc) | Prefix cache (engine or provider) |
|---|---|---|
| Stores | final answers | KV cache of prompt tokens |
| Match | same request, or similar meaning | identical tokens from the start of the prompt |
| Saves | the whole call | part of prefill; decode still runs |
| Main benefit | cost and total latency | TTFT and input cost |
| Can return a wrong answer | yes (semantic tier) | no; the model still generates the answer |

They stack: a response-cache miss can still be a prefix-cache hit. To keep prefix hits high:

- Put stable content first (system prompt, tool definitions, few-shot examples) and variable content last (retrieved text, user message).
- Keep timestamps, request IDs and user names out of the system prompt. One changed token stops reuse from that point on.
- Serialize tools and JSON in a fixed order.
- Forward the prompt unchanged. Whitespace normalization is for the cache key only.
- Check the provider's minimum length. OpenAI, for example, requires at least 1,024 tokens, and more on some models. Shorter prompts get no discount, so do not count one for them.
- Each model has its own prefix cache, so an escalated request gets no benefit from the small tier's.

A response-cache hit saves less when prefix caching already makes the call cheaper. Compute net saving from the real cost of the avoided call, not from list price.
