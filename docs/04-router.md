# 04. Router

## 1. Problem statement

Given a prompt `x`, choose a tier before generating. The router estimates `s(x) = P(small model's answer is acceptable)` and sends `x` to the small tier when `s(x) >= tau`. The threshold `tau` controls the cost-quality trade-off.

The router cannot see the answer, so it is cheap but imperfect. The verifier (see 05) covers its mistakes.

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
| Router latency | prediction time; must be tiny relative to model calls |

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

## 8. When a router may add little

If the cost ratio `c_s / c_l` is close to 1 on the target setup, or one model is best across all prompt types, a router adds complexity without savings. Check this in Phase 0 using measured profiles. One self-hosted study found routing helped only when the budget did not cover the strongest model's cost.
