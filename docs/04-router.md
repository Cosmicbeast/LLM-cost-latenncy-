# 04. Router

## 1. Problem statement

Given a prompt `x`, choose a tier before generating. The router estimates `s(x) = P(small model's answer is acceptable)` and sends `x` to the small tier when `s(x) >= tau`. The threshold `tau` controls the cost-quality trade-off.

The router cannot see the answer, so it is cheap but imperfect. The verifier (see 05) covers its mistakes.

This document covers choosing a **model tier**. Choosing a **server** among replicas of one model is a separate problem (01, section 10).

### Hard constraints come first

Before scoring, remove tiers that cannot serve the request:

- **Context window:** input tokens plus maximum output tokens must fit. Count with each model's own tokenizer, because the same text gives different counts.
- **Capabilities:** required features such as tool calling, structured output or image input.
- **Policy:** high-risk categories that must bypass the small tier (05, section 9).

If one tier remains, skip the router. Log these requests as `forced` and leave them out of router training and router accuracy.

## 2. Versions

### v0: rules
Features such as prompt length, presence of code or math, requested output format, number of constraints, keywords for multi-step reasoning. Transparent baseline and a sanity check for learned routers.

### v1: learned classifier
- Input: prompt embedding (from the same embedding model as the cache, so no extra cost) plus simple features.
- Output: `s(x)`.
- Model: logistic regression or a small MLP first; only go larger if it measurably helps.

### v2: preference or quality-trained routers
Reproduce approaches from the literature on the same data and compare:

- similarity-weighted ranking against labeled examples
- matrix factorization over (prompt, model) win data
- a fine-tuned small encoder classifier
- a small LLM used as a classifier

These variants come from RouteLLM; confirm exact definitions against the paper before implementing.

## 3. Training data

Sources, in order of preference:

1. **Your own traffic.** Decision records show whether the small model passed verification or needed escalation. This matches the real distribution.
2. **Offline benchmark outcomes.** Public datasets with per-model results let you train without paying for inference.
3. **Preference data.** Pairwise human or judge preferences between strong and weak model answers.

Label definition (must be fixed early):

```
label(x) = 1 if small-model answer is judged acceptable (quality >= large_quality - tolerance)
         = 0 otherwise
```

Beware label noise from weak judges. Use agreement checks and human spot-checks.

### Cold start
Before data exists: run v0 rules, log everything, optionally run shadow comparisons (call both models on a sample) to collect labels.

## 4. Threshold calibration

1. Hold out a validation set with labels.
2. Sweep `tau`; for each value compute the fraction of traffic sent to the small tier, accuracy, and quality loss.
3. Choose the largest small-tier share whose quality loss stays within the tolerance.
4. Re-run periodically because the traffic distribution changes.

Report a cost-quality curve, not a single point.

## 5. Router-specific metrics

| Metric | Meaning |
|---|---|
| Routing accuracy | agreement with hindsight-best tier |
| Under-routing rate | hard queries sent to small (cost: escalation or wrong answer) |
| Over-routing rate | easy queries sent to large (cost: wasted spend) |
| Cost-quality curve | quality as the small-tier share varies |
| Router latency | prediction time; must be tiny relative to model calls, and it adds directly to TTFT |

RouteLLM also reports metrics that describe how much of the quality gap between weak and strong models is recovered at a given call share; verify definitions in the paper if you reuse them.

## 6. Drift and maintenance

- Monitor the escalation rate and the router's calibration over time.
- Alarm when the small-tier pass rate drops below the level assumed by the cost model.
- Retrain on a schedule or when drift is detected.
- Keep v0 rules available as a fallback if the learned router misbehaves.

## 7. Interaction with the cache

Ideas to test (not assumptions):

- Use router difficulty to tighten the cache threshold for hard queries.
- Do not let router training data include cache hits, or the label distribution will skew easy.
- Changing tier in the middle of a conversation loses the engine's prefix cache, so the new model must prefill the whole history. Test keeping a conversation on its tier unless the expected saving exceeds that cost.

## 8. When a router may add little

If the cost ratio `c_s / c_l` is close to 1 on the target setup, or one model is best across all prompt types, a router adds complexity without savings. Check this in Phase 0 using measured profiles. One self-hosted study found routing helped only when the budget did not cover the strongest model's cost.

Published results also call for caution. LLMRouterBench (arXiv 2601.07206) found that many routing methods perform about the same under one evaluation, and that several, including commercial routers, do not reliably beat a simple baseline. A learned router must therefore beat both of these before it is adopted:

- a **random split** that sends the same share of traffic to the small tier
- the **large model at low reasoning effort**, where the model supports it

## 9. Load-aware routing (later)

`s(x)` depends only on the prompt, but the cost and latency of a tier also depend on its load. A possible extension:

```
choose the cheapest tier where
    s_tier(x) >= tau  and  predicted_TTFT(tier, prompt_tokens, queue) <= TTFT target
```

`s_tier(x)` is the acceptance estimate for that tier. The large tier is exempt from the quality test because it is the baseline. If no tier meets the latency target, keep the quality rule and accept the delay, in line with "fail safe toward quality".

Do not build this before the static router is evaluated. It makes routing depend on system state, so experiments are harder to reproduce.

## 10. Speculative decoding is not routing

Both pair a small model with a large one, but they solve different problems.

| | Routing and cascades | Speculative decoding |
|---|---|---|
| Unit of decision | whole request | a few tokens at a time |
| Large model runs | only for some requests | for every request |
| Output quality | can drop; needs a verifier | same as the large model's, when implemented correctly |
| Saves | cost and latency | mainly latency |
| Lives in | gateway | serving engine |

They can be combined. If the large tier uses speculative decoding, profile it that way: a faster large tier raises `c_s / c_l` and weakens the case for routing.
