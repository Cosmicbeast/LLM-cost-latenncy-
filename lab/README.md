# Lab: proof for the 14 issues

Trains the per-task estimator and tests every issue from [the report](../llm_routing_layer_report.md). It costs $0.

```
uv run lab/fetch.py          # once: recorded agent runs, about 300 MB downloaded, 11 MB kept
uv run lab/prove.py --open   # about 2 minutes, no model calls
uv run --env-file .env lab/live.py   # issue 7: about 100 free Gemini calls, 7 minutes
uv run --env-file .env lab/live_chat.py   # issue 1 on real Gemini: about 100 free calls, up to 10 minutes
uv run --env-file .env lab/live_proxy.py   # the proxy's features on real Gemini: about 15 free calls, 1 minute
uv run lab/real_world.py     # 150 real-world tasks from that benchmark, 1 minute, no model calls
uv run lab/routerbench.py    # public benchmark, 1 minute; see ../docs/12-check-and-results.md for the data
uv run lab/train.py          # only after changing the features
```

## Results (2026-12-24)

| # | Issue | Status | Before | With the proxy |
|---|---|---|---|---|
| 1 | Switching models loses the prefix discount | **Solved** | $0.0349 per chat on one big model; $0.0327 when switches are not priced | $0.0322 per chat, within 1 point. On a free tier, tasks that lose the big model halfway: 8 of 8 before, 0 now |
| 2 | Routers hit a ceiling | Partly | Random split, and a router that reads only the first message | Agent runs: +2.2 points [+1.3 to +3.2] over random, but +0.2 points [-0.6 to +0.8] over first message. Agent steps: +1.0 points [+0.3 to +1.8] and +1.1 points [+0.4 to +2.0] |
| 3 | Too much sent to the big model | Partly | Easy work sent to the big model by a random split | Agent runs: -3.2 points [-6.5 to +0.4]. Agent steps: -1.4 points [-2.6 to -0.4] |
| 4 | Drift: models change | **Solved** | 223 requests on the bad model (plain counting) | 31 requests |
| 5 | Slow providers | **Solved** | Slowest 5% take 0.66 s | 0.48 s, with 5.0% extra calls |
| 6 | The first message hides the difficulty | Not yet | Deciding on the first message | Deciding later: +0.2 points [-0.6 to +0.8] |
| 7 | Overthinking | **Solved** | 1561 tokens, 84% right (high effort) | 205 tokens, 83% right (minimal), 122 questions |
| 8 | Opposite questions match in the cache | **Solved** | 7.1% of hits wrong (similarity only) | 0.0% wrong, budget 2% |
| 9 | Same words, different chat | **Solved** | - | 0 wrong hits in 200 questions |
| 10 | Out-of-date answers | **Solved** | 5.1% of hits out of date (fixed time limit) | 1.1%, at the same savings |
| 11 | The cache hides its own errors | **Solved** | Errors are never measured | Estimated 4.3%, true 4.3%; found 795 of 899 planted |
| 12 | Cache poisoning | **Solved** | 400 poisoning attempts | 0 reached the victim |
| 13 | Paying more when it does not help | **Solved** | Asking "is it wrong?" | Asking "would it help?": +1.7 points [+0.8 to +2.7] |
| 14 | Attacks and fragile gateways | **Solved** | Trigger text sends 99% of tasks to the big model | 38%. $0.0499 spent of a $0.05 cap, 0 other users affected |

**Solved** means that it reached the pass mark in [11-stories.md](../docs/11-stories.md), which was written before the first run. **Partly** means that it passed on one of its two datasets.

## What the results rest on

| Kind of test | Issues | How far to trust it |
|---|---|---|
| Recorded agent runs, 278 tasks | 2, 3, 6, 13 | Real agents and real costs, but models from 2025 |
| Labelled agent steps, 970 steps | 2, 3 | Real tasks. The gains are small |
| Real proxy, pretend providers | 1, 4, 5, 9, 12, 14 | Shows that the mechanism works, not how much you will save |
| Made-up question world, real cache | 8, 10, 11 | We know every true answer, but we also wrote the questions |
| Live calls to Gemini | 7 | Real, but small |

## Savings on recorded agent runs

Each setting was chosen on half of the tasks and scored on the other half.

| Cheap and big model | Always big | Ours | Saved | Tasks passed, compared with always big |
|---|---|---|---|---|
| gpt-4.1-mini, claude-3.7-sonnet | 61.5%, $0.439 | 61.2%, $0.187 | 57% | -0.3 points (-3.2 to +2.3) |
| gpt-4.1-mini, o4-mini | 57.2%, $0.070 | 54.3%, $0.032 | 54% | -2.9 points (-7.0 to +0.7) |
| o4-mini, claude-3.7-sonnet | 61.5%, $0.439 | 60.5%, $0.198 | 55% | -1.1 points (-4.2 to +1.9) |

"Within 1 point" is **not proven**: with 278 tasks, the uncertainty is about 3 points either way. For the second pair the rule was too careful with money and lost quality.

## Honest notes

- **Issue 6:** waiting until just before the agent changes something did not beat deciding at the start. The labelled steps do show a gain from reading the history (+1.1 points), but that was not the planned test.
- **Issue 6, second attempt, also failed:** a small model (`gemini-3.5-flash-lite`, low effort) read the rules, the chat and the planned change of 278 runs. Result: -0.03 points [-1.2 to +1.2] over deciding on the first message (`lab/judge.py`). It recognised failing runs worse (AUC 0.58; 0.5 is guessing) than our estimate from the first message (0.74). A stronger judge was not tested.
- **Issue 1 is a narrow pass:** pricing switches saved only 1.5% more than ignoring them. There is little more to win: even perfect hindsight adds 1 to 4 points ([details](../docs/12-check-and-results.md#issue-1-in-detail-prompt-caching-and-switching)).
- **Issue 4:** the learning speed (0.05) was chosen in the same simulation that tests it. All speeds from 0.03 to 0.15 passed.
- **Issue 7** used 122 multiple-choice questions, not agent tasks. Less thinking wrote 87% fewer tokens and scored -0.8 points. That is a narrow pass of the 1-point limit, and the range (-6.6 to +4.9) still allows a loss of 6 points.
- **Issue 11:** "same answer" is exact in the simulation. With a real model, two right answers can be worded differently. The proxy then compares numbers, negation and meaning, which has not been measured.
- **`worth = 10`** in `gateway.toml` comes from GPT-4.1 mini and Claude 3.7 Sonnet, where both halves of the tasks gave this value. The other two pairs gave very different values, so set it again once you have your own feedback.
- **vLLM Semantic Router** has not been run side by side. It needs about 12 GB of memory for its default model ([its requirements](https://vllm-sr.ai/docs/installation/)), more than Docker has on this computer (7.4 GB).
