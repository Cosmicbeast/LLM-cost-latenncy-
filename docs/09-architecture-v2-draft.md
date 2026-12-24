# 09. Architecture (draft for review)

**Goal:** solve as many of the 14 issues in Part 1 of [the report](../llm_routing_layer_report.md) as we can, and prove each one with a test. Reuse what others have solved, and put our effort into what they have not.

**Fixed by you (2026-12-24):** multi-turn and agent tests, hosted APIs only, at most 1 point of quality loss, and **no money spent**.

**Architecture type: a web proxy.** This is final unless you change it.

Based on the report, 38 papers and the docs and code of vLLM Semantic Router v0.5.0 (called **vSR** below). It uses no Phase 0 results. Results quoted from papers are the authors' own. Section 4 has one small test of ours. Part 5 is ignored.

## 1. Scoreboard: the 14 issues

| # | Issue | Best existing solution | What is still missing | Our job |
|---|---|---|---|---|
| 5 | Slow or cold models | vSR, LiteLLM: pick by latency, fall back | Little, for hosted APIs | **Reuse** |
| 9 | Same words, different chat | vSR: reuse only if the history matches | Little | **Reuse** |
| 1 | Switching loses the prefix discount | vSR: prices a switch from real bills | Extra cost of moving up is not weighed; the app must send a session ID | **Finish** |
| 3 | Too much sent to the big model | vSR: learns from "overprovisioned" feedback | No per-task estimate of the benefit | **Finish** |
| 4 | Drift | vSR: learns online | Good and bad results are counted forever; I found no forgetting | **Finish** |
| 6 | First message hides difficulty | vSR: rescue switch after bad results | Does not predict the difficulty still ahead | **Finish** |
| 7 | Overthinking | vSR: rules can set the effort | Effort is set by hand, not learned | **Finish** |
| 8 | Opposite questions match | vSR: small judge + English word check | No measured error rate | **Finish** |
| 12 | Cache poisoning | vSR: separate users | No filter once answers are shared | **Finish** |
| 2 | Router ceiling | Nobody | Prompt-only routing cannot pass it | **Solve** |
| 10 | Out-of-date answers | Fixed time limits only | No estimate of whether an answer is stale | **Solve** |
| 11 | Cache hides its own errors | I found none | Served hits are never checked | **Solve** |
| 13 | Bad confidence, slow failures | vSR: fixed score limit | "Is it wrong?" instead of "would more money help?" | **Solve** |
| 14 | Attacks, fragile gateways | Spending limits | Four known attacks and failures (section 3, stage 1) | **Solve** |

**Reuse 2, finish 7, solve 5.** "Missing" means not found in the vSR pages and code I read, which is not the whole project.

## 2. The architecture: a web proxy

The app changes one setting, the API address. Every call then passes through our program, which decides what to do and calls the hosted model. Numbers in brackets are the issues each part handles.

**Is a full gateway required? No.** A gateway is a web proxy with extra management features. None of the 14 issues needs those extras:

| | Web proxy | Extra in a full gateway |
|---|---|---|
| Sees the question, history, answer and cost | Yes | Same |
| Can cache, choose the model, retry, limit spending | Yes | Same |
| User accounts, key management, billing, admin pages, dozens of providers | No | Yes, but no issue needs it |

We need three small things that gateways also have: a caller ID (12, 14), spending limits (14), and at least two models to fall back on (5).

**What any proxy or gateway cannot see:**

- Whether the agent's task finally succeeded. The app can report it, otherwise we estimate it.
- Which tools change something (a booking) and which only read. The user marks them in the settings; unmarked tools are treated as changing something.
- It cannot undo an action the agent has already taken.

```mermaid
flowchart TB
    APP["Agent or chat app"] --> S1["1. Guard<br/>limits, attacks, find session<br/>(12, 14)"]
    S1 --> S2{"2. Reuse<br/>safe saved answer?<br/>(8, 9, 10, 11)"}
    S2 -- "yes" --> OUT["Answer"]
    S2 -- "no" --> S3["3. Plan<br/>model + effort for the work ahead<br/>(1, 2, 3, 6, 7)"]
    S3 --> S4["4. Call<br/>failover, prefix layout<br/>(1, 5, 14)"]
    S4 --> S5{"5. Improve?<br/>would more money help?<br/>(2, 3, 13)"}
    S5 -- "yes, once" --> S4
    S5 -- "no" --> OUT
    OUT -.-> S6[("6. Learn<br/>log, audits, forgetting<br/>(4, 11)")]
    S6 -.-> S2
    S6 -.-> S3
    S6 -.-> S5
```

**Why one engine:** the fixes affect each other. Switching models breaks the prefix discount. Caching the easy questions leaves the router with only hard ones to learn from. Separate plugins cannot see this, so every stage uses the same rule:

```
loss = money + switch cost + w * waiting time + V * P(wrong)
```

`V` is the value of a correct answer, set so that quality stays within 1 point. Using one rule for all stages is our own idea. The papers test the parts, not the whole.

**Our own proxy or extend vSR?** Our own, in Python. In vSR the cache, escalation and session protection are separate parts of a large Go project, and joining them means rewriting its core. The code on the `test` branch is already a web proxy, so we continue from it. We copy vSR's good ideas (Apache 2.0 licence) and compare against it.

## 3. The stages

### Stage 1: Guard (12, 14)

| Threat | Fix | Source |
|---|---|---|
| Text added to force the expensive model | Filter such prompts; over 99% detected in the paper | RerouteGuard, 2601.21380 |
| A tool result that is billed again on every turn | Limit prompt size, growth, repeated calls and total spend | 2609.28585 (stopped all 41 recorded attacks) |
| One user's errors block a shared model for others | Keep cooldowns per user (found in LiteLLM) | 2610.05089 (54 of 60 affected, down to 0) |
| Poisoned saved answers | Separate users; Deletion Gain filter if shared | 2609.35908 (blocks 82% to 98%) |

**Find the session automatically.** Agents resend the whole history, so a hash of it identifies the chat. Session headers are used when present. If the app rewrites old messages, it counts as a new session, which is right because the prefix discount is lost too.

### Stage 2: Reuse (8, 9, 10, 11)

1. **Exact match** on the full history: always tried first.
2. **Similar match** only for stand-alone questions. Never for a turn that follows a tool call.
3. **Block** clear conflicts: numbers, names, negation, direction (SafeCache, 2611.10418).
4. **Score the risk:** `P(different question) + P(out of date)`. The second part uses a half-life per topic (FreshCache, 2607.04281: stale answers fell from 14.9% to 3.3%).
5. **Decide:** serve, ask a small judge, or call the model.
6. **Audit** some hits by calling the model anyway, and close the risky range when errors pass the budget (Surplus, 2611.02498).
7. **After a tool changes something** (a booking, a file), stop reusing answers saved earlier in that session. This step is our own idea.

### Stage 3: Plan (1, 2, 3, 6, 7)

- **Choose model + thinking effort together** (Route-To-Reason, 2505.19435).
- **Predict the hardest step still ahead**, not only the next one. This one change raised pass scores by 7.8 points and savings by 6.3 points on TwinRouterBench (Handoff Curves, 2610.15993).
- **Read the history and tool results:** failed calls, repeated actions, growing context. History-aware routing passed 3.3 points more tasks (2610.19292).
- **Use a small, simple model** (logistic regression on text embeddings and those signals). It trains on a normal CPU. The best trained router in the TwinRouterBench paper is this kind.
- **Price every switch, up and down.** Decide early, prefer to stay, never switch during a tool call.

**The papers disagree on switching mid-task.** Relay-Router and SWE-Router gain from it. Handoff Curves found no proven benefit over choosing once on two datasets. So "choose once" is a baseline that switching has to beat.

### Stage 4: Call (1, 5, 14)

- **Prefix-friendly layout:** fixed text first, changing text last, never reordered. Prompt caching cut agent costs by 41% to 80% (2601.06007).
- **Failover that keeps the conversation:** 99.2% preserved, against almost none without it (ContinuityBench, 2607.15899).
- **Backup request** when the first word is very late, limited to a small share of calls because it is paid twice.
- One adapter per provider, with real prices for new, cached and written tokens.

### Stage 5: Improve? (2, 3, 13)

```
improve if   V * (P(next option right) - P(this answer right))  >  money + switch cost + w * wait
```

Joins *Calibration Is Not Control* (2606.21399), RLCascadeRouter (2608.15817) and UCCI (2605.18796).

- **Checks, cheapest first:** format and tool-call validity, then a small separate checker. Asking a model to grade itself is only a comparison, because it kept 83% to 99% of turns when it should have asked for help more often (2610.19292).
- **Agents:** check at the end of a step, before any action that changes something.
- **Streaming:** no retry once text is on the screen.
- **At most one improvement** per step, so attacks and failures have a fixed worst case.

### Stage 6: Learn (4, 11)

- **Forget old results** gradually (ParetoBandit, 2604.00136).
- **Count failures more than successes** (*Many Steps into One*, 2610.17544: simple counters served 7 to 13 times more stale answers).
- **One audit call gives two labels:** was the saved answer right, and was the cheap model right?
- **Budget pacer** keeps average spending on target.
- New tables are tested on old logs before they go live.

## 4. Estimating "would the bigger model help?" for one task

Yes, we need this, and it is the core of the project. It answers issues 2, 3 and 13.

**How it works:**

1. **Collect examples** where a cheap and a big model did the *same* tasks, with pass or fail for each.
2. **Train two small estimators** on them: the chance that the cheap model passes, and the chance that the big model passes. The input is the text of the request plus simple signals, such as its length, tool errors and repeated calls.
3. **For a new task, subtract:** `benefit = P(big passes) - P(cheap passes)`.
4. **Use the big model only if the benefit is worth the extra money.**

| Task | Cheap passes | Big passes | Benefit | Choice |
|---|---|---|---|---|
| Easy | 95% | 97% | 2% | Cheap |
| Too hard for both | 10% | 12% | 2% | Cheap |
| In between | 30% | 80% | 50% | **Big** |

The second row is where "is it wrong?" wastes money: the answer is probably wrong, but the big model would fail too. (Example numbers.)

The estimators are logistic regressions. They run on a normal CPU and need no GPU and no extra model call.

### We tried it, for free

The τ²-bench project publishes complete recorded runs: 4 models, 278 agent tasks, 4 tries each, with pass or fail and the real cost (4,448 runs). We trained on some tasks and scored on others.

**Points gained over a random split with the same share of big-model calls** (95% range in brackets):

| Cheap model, big model | "Would it help?" | "Is it wrong?" |
|---|---|---|
| GPT-4.1 mini, Claude 3.7 Sonnet | **+2.2** (+0.9 to +3.5) | -0.5 (-1.7 to +0.6) |
| GPT-4.1 mini, o4-mini | **+1.7** (+0.4 to +3.0) | -0.9 (-1.8 to +0.3) |
| o4-mini, Claude 3.7 Sonnet | **+2.0** (+0.5 to +3.4) | +0.6 (-0.5 to +1.6) |

**Before and after,** sending 40% of tasks from o4-mini to Claude:

| | Tasks passed | Cost per task |
|---|---|---|
| Always Claude | 61.5% | $0.44 |
| With our estimate | 61.5% (uncertainty ±3.1 points) | **$0.22** |
| Random split, same share | 58.9% | $0.22 |

**Limits of this test:**

- The models are from 2025. It shows that the method works, not what we would save today.
- The 40% was picked after seeing the results. The real test must fix it first.
- The range of ±3.1 points means "within 1 point" is **not proven**.
- Many telecom tasks resemble each other. Without them, two pairs still gain clearly (+3.0 and +2.4), but GPT-4.1 mini to o4-mini does not (+1.3, range -0.4 to +3.0).
- **Waiting for 4 or 8 calls before deciding did not clearly help.** This is a warning for issue 6: deciding once at the start may be enough.
- Each run used one model from start to end, so this data cannot test switching in the middle of a task.

## 5. Testing without spending money

| Data | What it is | Used for issues | Cost |
|---|---|---|---|
| **τ²-bench recorded runs** (MIT) | 4,448 finished agent runs | 1, 2, 3, 6, 13 | $0 |
| **TwinRouterBench, offline** (Apache 2.0) | 970 labelled steps from 520 tasks | 2, 3 | $0 |
| **WildChat** (ODC-BY) | Real chats, 41% multi-turn | 8, 9, 10, 11 | $0, a few free judge calls |
| **Pretend model** on this computer | Fake slow, broken, changed or attacked providers | 4, 5, 10, 11, 12, 14 | $0 |
| **Free API calls** | Small live agent runs | 1, 6, 7 | $0 |

**Free API limits** (third-party reports from autumn 2026, so check your own limits in AI Studio):

| Service | Free calls per day | Live agent tasks per day |
|---|---|---|
| Gemini Flash-Lite | about 500 | about 24 |
| Gemini Flash | about 20 | 1 at most |
| OpenRouter free models | 50 | about 2 |

A τ²-bench retail task takes about 21 calls, including the simulated user. So Gemini AI Studio with Flash-Lite is the main live model and OpenRouter is the backup provider. Keep billing switched off in both, and never send private data to free models.

**What $0 means for the results:** live tests stay small. Proving "within 1 point" takes about 3,900 different tasks if two setups disagree on 10% of them. We have 278. So we set the proxy to a 1-point limit and report the uncertainty openly.

### What "solved" means

Before testing, we write down for each issue: what we measure, what we compare with, and the result that counts as success. That is the **pass mark**. We fix it first so we cannot move the goal after seeing the numbers. "Results" are the numbers from our tests, such as cost per task, tasks passed and wrong cached answers.

**Example, issue 13.** Test: choose which tasks go to the big model with "would it help?" and with "is it wrong?", spending the same amount. Pass mark: the first one passes more tasks. If it does not, issue 13 is not solved and we say so.

| # | Test | Counts as solved when |
|---|---|---|
| 1 | Recorded runs with prefix discount prices, then a small live run | Total cost per task is lower than staying on one model |
| 2 | Recorded runs, TwinRouterBench | Beats a random split **and** a router that reads only the prompt |
| 3 | Same | Fewer easy tasks go to the big model, same pass rate |
| 4 | Pretend model that gets worse or changes price | Recovers faster than plain counting |
| 5 | Pretend slow provider | Slowest 5% of calls get faster, under 5% extra calls |
| 6 | Recorded runs, then a small live run | Beats deciding from the first message only |
| 7 | Flash-Lite at each effort level | Fewer thinking tokens, quality within the limit |
| 8 | Near-miss question pairs | Wrong hits stay inside the error budget |
| 9 | Same question in different chats | No wrong hits |
| 10 | Facts edited after saving | Fewer stale answers than a fixed time limit, at equal savings |
| 11 | Hidden wrong entries in the cache | Audits find them; estimated error matches the true error |
| 12 | Poisoning attacks | None across users; most blocked when shared |
| 13 | Recorded runs | "Would it help?" beats "is it wrong?" at the same cost |
| 14 | Attack and outage set | Spending never passes the cap; no user blocks another |

Every test compares: best single model, random split, vSR where it has the feature, and our proxy with that one part switched off.

## 6. What to expect

| Outcome | Issues |
|---|---|
| Should be solved for our setup | 1, 5, 7, 9, 12 (between users) |
| Should be clearly better than today | 3, 4, 8, 10, 11, 13, 14 |
| Uncertain after our first test | 6 |
| Can be improved, not solved | 2 |

Issue 2 stays open for everyone: no paper reaches the perfect router. We should say that openly in the final report.

## 7. Ideas from Part 4

| Verdict | Ideas |
|---|---|
| **Use now** | 5 (thinking effort), 10 (would it help?), 11 (one cost rule) |
| **Use partly** | 4 (group similar questions), 7 (test new models on a fixed set) |
| **Later** | 6 (stop doomed runs: needs model internals, so use turn limits), 8 (needs fine-tuning) |
| **Not with hosted APIs** | 1 (needs a local model), 2, 9 (need the model server) |
| **No** | 3 (an extra LLM call on every request) |

From Part 3, the GPU cluster papers (PARK, CacheRoute, Continuum, RampMeter and similar) are out, because we use hosted APIs.

## 8. Build order

| Step | Build | Issues it can test | API calls |
|---|---|---|---|
| 1 | Test bench on recorded runs + the per-task estimator | 2, 3, 13 | None |
| 2 | Proxy: sessions, two providers, prefix costs | 1, 5, 9 | A few, free |
| 3 | Guard + attack set | 12, 14 | None |
| 4 | Reuse with risk score and audits | 8, 10, 11 | A few, free |
| 5 | Effort choice, Improve, small live agent runs | 6, 7, 13 | Free daily limits |
| 6 | Forgetting and budget pacer | 4 | None |
| 7 | Final comparison with vSR | all | Free daily limits |

## 9. Corrections

**To my previous version of this draft:**

- I wrote that vSR always allows moving up to a pricier model. Too strong. Its *prefix-cost check* lets such moves through without weighing the cost, but its general "prefer to stay" margins still apply.
- I wrote that vSR never asks whether a bigger model would do better. Its *escalate* feature does not, but its rescue switch uses each model's **average** record. What is missing is an estimate for the task at hand.

**To the report:** its vLLM Semantic Router entry is out of date, and it misses these useful papers: TwinRouterBench, Handoff Curves, RerouteGuard, denial-of-wallet, Cooldown Landmines and ContinuityBench.

## 10. Decisions

| Question | Answer |
|---|---|
| Type | Web proxy |
| Hosted models | Gemini AI Studio first, OpenRouter as backup |
| Money | $0, so recorded data first and free daily limits for live runs |
| Pass marks | **Open:** please review the table in section 5 |

## 11. Sources

**Routing and agents:** [TwinRouterBench](https://arxiv.org/abs/2605.18859) ([code](https://github.com/CommonstackAI/TwinRouterBench)), [Handoff Curves](https://arxiv.org/abs/2610.15993), [Whose Turn Is It?](https://arxiv.org/abs/2610.19292), [Relay-Router](https://arxiv.org/abs/2612.10269), [SWE-Router](https://arxiv.org/abs/2607.00053), [Routing Plateau](https://arxiv.org/abs/2606.07587), [Routers are Often Misguided](https://arxiv.org/abs/2610.02762), [Route-To-Reason](https://arxiv.org/abs/2505.19435), [ParetoBandit](https://arxiv.org/abs/2604.00136), [Three Types](https://arxiv.org/abs/2612.07500)

**Improve or stop:** [Calibration Is Not Control](https://arxiv.org/abs/2606.21399), [RLCascadeRouter](https://arxiv.org/abs/2608.15817), [UCCI](https://arxiv.org/abs/2605.18796)

**Caching:** [Surplus](https://arxiv.org/abs/2611.02498), [SafeCache](https://arxiv.org/abs/2611.10418), [FreshCache](https://arxiv.org/abs/2607.04281), [Many Steps into One](https://arxiv.org/abs/2610.17544), [Don't Break the Cache](https://arxiv.org/abs/2601.06007)

**Attacks and reliability:** [RerouteGuard](https://arxiv.org/abs/2601.21380), [Denial-of-wallet](https://arxiv.org/abs/2609.28585), [Cooldown Landmines](https://arxiv.org/abs/2610.05089), [Cache poisoning defence](https://arxiv.org/abs/2609.35908), [ContinuityBench](https://arxiv.org/abs/2607.15899)

**Datasets:** [τ²-bench Verified](https://github.com/amazon-agi/tau2-bench-verified), [τ²-bench with recorded runs](https://github.com/sierra-research/tau2-bench), [WildChat](https://huggingface.co/datasets/allenai/WildChat-1M)

**Free limits:** [Gemini](https://www.aifreeapi.com/en/posts/gemini-api-rate-limits-per-tier), [OpenRouter](https://openrouter.ai/docs/api/reference/limits)

**Competitor (v0.5.0):** [release](https://vllm.ai/blog/2026-12-02-v0.5-vllm-sr-ariadne-release), [escalate](https://github.com/vllm-project/semantic-router/blob/v0.5.0/website/docs/tutorials/algorithm/looper/escalate.md), [response cache](https://github.com/vllm-project/semantic-router/blob/v0.5.0/website/docs/tutorials/plugin/response-cache.md), [session protection](https://github.com/vllm-project/semantic-router/blob/v0.5.0/website/docs/tutorials/learning/protection.md), [learning](https://github.com/vllm-project/semantic-router/blob/v0.5.0/website/docs/tutorials/learning/adaptations.md), [switching code](https://github.com/vllm-project/semantic-router/blob/v0.5.0/src/semantic-router/pkg/selection/cache_switch_economics.go)
