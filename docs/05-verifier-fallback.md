# 05. Verifier and Fallback

## 1. Purpose

After the small model answers, decide whether to trust it. If not, escalate. This catches the router's mistakes and protects quality.

## 2. Strategies

| Strategy | Signal | Extra cost | Needs | Best for |
|---|---|---|---|---|
| Token logprobs | mean or min token probability, entropy | none | backend returning logprobs | quick screen on open-source servers |
| Self-verification | small model checks its own answer against the prompt | one small call | none (black-box ok) | general text tasks |
| Task checks | JSON schema, regex, unit tests, SQL parse, arithmetic recheck | tiny | a checkable output | structured and code tasks |
| Judge model | stronger model rates the answer | large call | none | high-stakes, sampled use |
| Sample agreement | several small-model samples agree | N small calls | none | short factual answers |

Strategies can be chained: cheap checks first, costlier ones only when the cheap check is uncertain.

## 3. Task checks first

Wherever an output can be validated deterministically, do that before any model-based check. It is cheaper, and far more reliable.

## 4. Self-verification notes

Self-verification signals are noisy: models can be confidently wrong, and they can reject correct answers. The AutoMix line of work addresses this by treating the verification outcome as a noisy observation and learning a policy over it instead of using a fixed cutoff. A simple first version is a threshold on the verification score; a later version fits a small decision policy.

### Making the check cheap

A self-verification call repeats the prompt and the answer, so most of its input was already processed by the same model. With prefix caching enabled:

- Keep the original prompt byte-for-byte the same, followed by the answer, and put the verification instruction **last**. A different system prompt at the start loses the reuse.
- Ask for a very short output, such as one label or score, so decode is almost free.
- Send the check to the same replica that generated the answer.

Measure `c_v` with this layout before rejecting self-verification as too expensive. A judge on a different model gets none of this reuse.

## 5. Calibration

A confidence score is useful only if it matches reality.

1. Collect (score, correct?) pairs on a validation set.
2. Plot a reliability diagram; compute expected calibration error.
3. Fit a monotone mapping (for example isotonic or Platt scaling) from raw score to probability of acceptance.
4. Set the escalation cutoff on the calibrated probability so the accepted set meets the quality tolerance.

Recalibrate after changing the model, its quantization, the prompt template, or the verifier prompt. Quantization can shift logprobs even when the answers look the same.

## 6. Escalation policy

```
tiers = [small, mid?, large]
for tier in order from router choice:
    answer = generate(tier)         # timeout or error counts as failure
    if tier is last:
        return answer               # retry per policy, or surface error on failure
    if verifier.pass(answer): return answer
    # otherwise continue to next tier
```

Rules:
- Never escalate past the last tier; never loop.
- Carry along the failed attempt's metadata for logging, but do not show the failed answer to the next model unless an experiment calls for it ("critique and improve" variants).
- A timeout or malformed output counts as failure.
- Log the reason for each escalation (`low_score`, `failed_check`, `timeout`, `truncated`, `error`). Timeouts reflect load rather than difficulty, so do not use them as router labels.
- An answer cut off by the token limit (`finish_reason` is `length`) counts as failure when the limit was the tier's own. If the caller set the limit, escalating would not help.

## 7. Cost and latency accounting

Each attempt is billed: small generation, verifier, then large generation. Use the break-even condition in 02 to check that `p` (the small model acceptance / pass rate) is high enough. Report the escalation rate and the extra latency it causes, including p95.

An escalated request pays for prefill twice, because the large model cannot reuse the small model's KV cache. This makes failed attempts most costly on long prompts, so consider a higher `tau` for them.

If there is a latency target, check the remaining budget before trying the small tier. When a failed attempt would leave too little time for the large model, go straight to the large tier.

## 8. Streaming

See 01. Default: verify non-streamed requests; offer buffered verification as opt-in.

## 9. Safety notes

- Do not cache answers that failed verification.
- Log verifier scores; they are training data for the router.
- For high-risk categories (configurable), bypass the small tier entirely.

## 10. Experiments to run

- Compare each strategy on the same set: escalation rate, missed-bad-answer rate, false-escalation rate, added cost.
- Test chained verifiers (cheap then costly).
- Measure `c_v` and verifier latency with the prefix cache cold and warm.
- Measure how verifier quality changes the overall cost per correct answer. The cascade-routing literature identifies quality estimation as the critical factor, so expect this to dominate the final results.
