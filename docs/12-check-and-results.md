# 12. How to check the router, and how each issue was solved

## Check it yourself

| Step | Command | What you should see |
|---|---|---|
| 1. Code works | `uv run pytest -q` | All tests pass |
| 2. The 14 issues | `uv run lab/prove.py --open` | A scorecard: 11 solved, 2 partly, 1 not yet. About 2 minutes, no model calls |
| 3. Public benchmark | `uv run lab/routerbench.py` | +4.6% accuracy over GPT-5 alone, 31.4% saved at the same accuracy |
| 4. Start the proxy | `uv run --env-file .env gateway/server.py` | Dashboard at <http://127.0.0.1:8080> |
| 5. Use it | Point your app at `http://127.0.0.1:8080/v1`, model `auto` | Normal answers. The header `x-gateway-model` names the model |
| 6. Real API | `uv run --env-file .env lab/live_proxy.py` | Every check passed. About 15 free calls, 1 minute. The check for a used-up big model is skipped while it has free calls |
| 7. Real caching | `uv run --env-file .env lab/live_chat.py --more` | Real discounts and costs for three ways of routing. About 100 free calls, up to 10 minutes. Adds to earlier results |

**Is it routing well in daily use?** Look at `gateway/logs/decisions.jsonl` (one line per request, no prompts):

| Field | Healthy | Problem |
|---|---|---|
| `model` | Easy questions on the small model, hard ones on the big one | Everything on one model |
| `why` | "best value for this task" | Many "failed" or "too few free calls": add a provider |
| `tokens.cache_read` | Large from the second turn of a long chat | Always 0: the start of the prompt changes every time |
| `cost_usd` against `before_usd` | Clearly lower | About the same |

The strongest check is your own work: send `POST /v1/feedback` with `ok: true` or `false`, and compare the share of good answers on `auto` with the same tasks on `gemini-helium`.

## How each issue was solved

Status is from [the scorecard](../lab/README.md). "Idea from" means that we built our own version of the idea, not the paper's code.

| # | Issue | Status | How | Idea from |
|---|---|---|---|---|
| 1 | Switching loses the prefix discount | Solved | Every switch, up or down, pays for reading the history again, at the discount measured from real bills. Tasks only start on a model with enough free calls to finish them. Short rate limits are waited out | [Whose Turn Is It?](https://arxiv.org/abs/2610.19292), [Relay-Router](https://arxiv.org/abs/2612.10269), [Don't Break the Cache](https://arxiv.org/abs/2601.06007). Free-call planning is ours |
| 2 | Router ceiling | Partly | Reads history and tool results, not only the question | [Routing Plateau](https://arxiv.org/abs/2606.07587), [Whose Turn Is It?](https://arxiv.org/abs/2610.19292) |
| 3 | Too much on the big model | Partly | One estimate per model and task. The big model must be worth its price | [Routers are Often Misguided](https://arxiv.org/abs/2610.02762), [Route-To-Reason](https://arxiv.org/abs/2505.19435) |
| 4 | Models change over time | Solved | Feedback corrects the estimates, and old feedback fades | [ParetoBandit](https://arxiv.org/abs/2604.00136) |
| 5 | Slow providers | Solved | A second call when the first is unusually slow, for at most 5% of requests | Known practice, no paper |
| 6 | First message hides the difficulty | **Not yet** | Decides again on every turn, but that did not beat deciding once. A small model as judge did not help either | [Handoff Curves](https://arxiv.org/abs/2610.15993), [SWE-Router](https://arxiv.org/abs/2607.00053) |
| 7 | Overthinking | Solved | Thinking effort is part of the choice | [Route-To-Reason](https://arxiv.org/abs/2505.19435) |
| 8 | Opposite questions match | Solved | Differences in numbers, names, negation and direction block a match | [SafeCache](https://arxiv.org/abs/2611.10418) |
| 9 | Same words, different chat | Solved | The whole history is part of the cache key | Known practice, no paper |
| 10 | Out-of-date answers | Solved | Each topic has its own learned lifetime | [FreshCache](https://arxiv.org/abs/2607.04281), [Many Steps into One](https://arxiv.org/abs/2610.17544) |
| 11 | Cache hides its errors | Solved | 5% of hits are checked against the model. Ranges with too many errors close | [Surplus](https://arxiv.org/abs/2611.02498) |
| 12 | Cache poisoning | Solved | Callers never share saved answers | [Cache poisoning defence](https://arxiv.org/abs/2609.35908) describes the attack. We separate users instead of filtering |
| 13 | Paying when it does not help | Solved | Asks "would the big model do better?", not "is this wrong?" | [Calibration Is Not Control](https://arxiv.org/abs/2606.21399), [RLCascadeRouter](https://arxiv.org/abs/2608.15817), [UCCI](https://arxiv.org/abs/2605.18796) |
| 14 | Attacks | Solved | Money is reserved before each call, limits are per caller, and one paragraph cannot force the big model | [RerouteGuard](https://arxiv.org/abs/2601.21380), [Denial-of-wallet](https://arxiv.org/abs/2609.28585), [Cooldown Landmines](https://arxiv.org/abs/2610.05089) |

Joining all of this under one cost rule is our own idea.

## Issue 1 in detail: prompt caching and switching

| Cause of lost discounts | Before | Now |
|---|---|---|
| A free tier runs out in the middle of a task | 8 of 8 tasks lost the big model halfway | 0 of 8 (simulation, `lab/prove.py`) |
| The router ignores the price of a switch | - | About 1% cheaper at the same quality (`lab/long_chats.py`) |
| The provider gives less discount than it says | Assumed 100% | Measured per model. Flash-Lite: about 80% of a repeated prompt. `gemini-4-hydrogen`: 39% and 50% in two chats |

**Why only 1%?** There is little to win. Both models usually keep their discount for 5 minutes, so a switch is paid about once per chat. Even perfect choices in hindsight save only 1 to 4 points more than ignoring the discount (`lab/switch_limit.py`). So this part is close to its limit, and more work on it is not worthwhile.

**On real Gemini calls** only one chat went through without an outage in all three ways: $0.0572 always on the big model, $0.0515 ignoring the discount, $0.0509 with our rule. A small model stood in for the big one, at the big one's price. One chat proves nothing about savings. A larger run needs a second provider or a quieter free tier.

## Public benchmark: LLMRouterBench

[LLMRouterBench](https://github.com/ynulihao/LLMRouterBench) (ACL 2026) has recorded answers of 13 models to 12,446 questions, so it is free to run. We followed its rules: Performance-Cost track, its five fixed splits, 70% for training.

| Router | Best accuracy compared with GPT-5 alone | Saved at GPT-5's accuracy |
|---|---|---|
| **Ours** | **+4.6%** | **31.4%** |
| Avengers-Pro | +4.0% | 31.7% |
| GraphRouter | +2.8% | none (19.7% dearer) |
| RouteLLM | +2.6% | 11.4% |
| FrugalGPT | -9.5% | not reached |
| HybridLLM | -12.7% | not reached |
| OpenRouter | -24.7% | not reached |

The other rows are the [published numbers](https://ynulihao.github.io/LLMRouterBench/?track=cost).

- **Not verified yet.** We computed our own row. It counts once the maintainers have checked a submission. `uv run lab/routerbench.py --export` and then `uv run lab/package.py` check all 392,385 decisions and write `submission.zip` and a draft `issue.md` to `lab/data/submission/`. Unpacked in another folder, the package gave exactly the same decisions.
- **It is a tie with Avengers-Pro, not a clear win.** Avengers-Pro is also better at very low budgets: 57.3% accuracy for $4.40, where our cheapest setting gives 51.8% for $8.19.
- **It tests the estimator and the cost rule** on single questions, after training them on the benchmark's own training part. It does not test chats, prompt caching, the answer cache or attacks.
- Our copy of the data gives GPT-5 65.87%; the paper says 65.96%. Six of ten datasets differ slightly, probably because the data was updated.
- Settings were compared on training data only, and the first choice was kept.
- **Failed calls cost $0 in the public data,** for every model. The table follows the benchmark's rules. If each failed call is given its model's average price instead, we save 28.3% rather than 31.4%.

## 150 real-world tasks

`uv run lab/real_world.py` compares GPT-5 for every task with our router, on 50 unseen tasks of each kind. The answers and costs were recorded by LLMRouterBench. You can see every task at <http://127.0.0.1:8080/questions>.

| Tasks | GPT-5, per task | Our router | Saved (95% range) | Right answers | Change in points (95% range) |
|---|---|---|---|---|---|
| **All 150** | $0.1084 | $0.0447 | **59%** (53 to 64) | 47.3% to 50.3% | +3 (-5 to +11) |
| GitHub issues (SWE-bench) | $0.0535 | $0.0190 | 65% (56 to 72) | 12% to 20% | +8 (-6 to +22) |
| Customer service (tau2) | $0.2336 | $0.0905 | 61% (55 to 67) | 64% to 56% | -8 (-24 to +8) |
| Real user prompts (Arena-Hard) | $0.0368 | $0.0243 | 34% (8 to 56) | 66% to 75% | +9 (-3 to +21) |

- **49% is the fairer number.** With the benchmark's five ways to split the data, all 459 unseen tasks saved 59%, 61%, 57%, 46% and 20%, on average 49%, with +3.8 points on average.
- **Second version.** The first saved 19% on these 150 tasks and 41% on average over the five splits (+4.6 points), and it cost more than GPT-5 on 36 tasks. Two changes were decided before the second run: a model that is expected to cost more than GPT-5 is never picked, and the setting is chosen on all training tasks instead of one fifth. It is now dearer on 11 tasks. The same tasks were used for both versions, so a fresh set could give a slightly lower number.
- **Repeated on five new random splits** (`--seeds 1 2 3 4 5`): 47% to 59% saved, 55% on average, with +3.9 points. The savings were not luck. The splits share tasks with each other, so they are not five independent tests.
- **Customer service gets worse:** -13 points on average over the new splits, while saving 55%. GitHub issues gain 14 points and real user prompts 3. The setting only protects the average of the three, so for customer service alone, GPT-5 is still the safer choice.
- The router was trained on other tasks of the same kinds. This is not the estimate that `auto` uses in the proxy.
- Tasks with a failed call (1 of 150) are left out of the cost.

## Other free benchmarks

| Benchmark | Fits | Cost for us |
|---|---|---|
| [TwinRouterBench](https://github.com/CommonstackAI/TwinRouterBench), offline part | Agent steps. Already used for issues 2 and 3 | $0 |
| TwinRouterBench leaderboard | The best match: real coding agents, with prompt caching in the price | Needs paid model calls |
| [RouterArena](https://github.com/RouteWorks/RouterArena) | About 40 routers on the leaderboard, single questions | About 8,400 real answers, so at least 17 days at 500 free calls a day |
