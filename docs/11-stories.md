# 11. Stories and low-level design (LLD)

The work from the [high-level design](10-high-level-design.md), in build order. Each story is small, has its own tests, and leaves a working proxy.

**Pass marks were fixed on 2026-12-24, before the tests ran.** Results are in [lab/README.md](../lab/README.md).

| # | Story | Issues | Files |
|---|---|---|---|
| 1 | Test bench on recorded agent runs | 2, 3, 13 | `lab/fetch.py`, `lab/runs.py`, `lab/policies.py` |
| 2 | Per-task estimator | 2, 3, 13 | `engine/signals.py`, `engine/estimate.py`, `lab/train.py` |
| 3 | One cost rule | 1, 3 | `engine/value.py` |
| 4 | Providers: failover, cooldown, backup call | 5, 14 | `engine/providers.py` |
| 5 | Sessions and switch costs | 1, 6, 9 | `engine/sessions.py` |
| 6 | Accounts and guard | 12, 14 | `engine/accounts.py`, `engine/guard.py` |
| 7 | Reuse with measured risk | 8, 9, 10, 11 | `engine/reuse.py`, `cache.py` |
| 8 | Improve, and learning over time | 4, 13 | `engine/improve.py`, `engine/learn.py` |
| 9 | Join everything in the proxy | all | `server.py`, `gateway.toml` |
| 10 | Prove the 14 issues | all | `lab/prove*.py`, `lab/live.py` |

**All ten stories are built.** Open points are listed in [lab/README.md](../lab/README.md) and [gateway/README.md](../gateway/README.md).

All `engine/` files live in `gateway/engine/`. They do not import the web framework, so each can be tested alone.

---

## Story 1: Test bench on recorded agent runs

**As** the team, **we want** to replay finished agent runs, **so that** we can test routing without paying.

- `fetch.py` downloads 12 result files from τ²-bench once (about 300 MB) and keeps a small compressed copy in `lab/data/`, which git ignores.
- `runs.py` returns `Run(domain, task, model, trial, passed, cost, messages)`, with messages in OpenAI format, so the lab and the proxy use the same feature code.
- `policies.py` scores a policy: for each task, which model it picks, the pass rate and the cost. Uncertainty comes from resampling **tasks**, not runs.

**Done when:** always-cheap, always-big, random and two-run lookup are reproduced from the recorded data.

## Story 2: Per-task estimator

**As** the router, **I want** the chance that each model passes *this* task, **so that** I pay only where it helps.

```python
signals(messages) -> dict        # length, turns, tool calls, repeated calls, tool errors
Estimator.load(path).passes(messages) -> {"cheap": 0.31, "big": 0.78}
```

- Words from the user's messages (weighted by how rare they are) plus the signals go into one logistic regression per model.
- **Robust version:** the last message is cut into up to six parts. The benefit is computed again with each part left out, and the lowest value is used. Text added to force the big model then loses its effect.
- Training and scoring never share a task.

**Done when:** the plain Python version gives the same numbers as scikit-learn, and one estimate takes under 5 ms.

## Story 3: One cost rule

```python
Option(name, model, effort, prices, seconds)
money(option, work, warm_tokens) -> dollars     # history at the discounted price only if warm
rank(options, passes, work, warm, V, w, factor) -> best first
worth_improving(p_now, p_next, extra_money, wait, V, w) -> bool
```

- `work` holds history tokens, new tokens, answer tokens and the expected calls left.
- Moving **up** and moving **down** both pay the switch cost.

**Done when:** unit tests match switch costs worked out by hand.

## Story 4: Providers

- A provider is a name, an address, a key and its own limit on calls in flight.
- **Failover:** on 429, 5xx or no connection, try the next option with the same full history. Never after the first byte.
- **Cooldown:** a 429 pauses that model **for that caller**. Two server faults in a row pause it **for everyone**. Bad requests (4xx) pause nothing.
- **Backup call:** if a provider is slower than its own 95th percentile, and at least 1 second, start a second call and use the first good answer. Limited to 5% of calls.
- **How long to pause:** read from the error itself. Gemini writes it in the error text, OpenRouter in the error's own headers. A used-up day pauses the model for everyone until the next day.
- **Free calls per day** (`calls_per_day`): a task only starts on a model that has enough calls left to finish it, after the calls that other open tasks still need.
- **Dialects:** Gemini's thought signatures are removed for other providers.

**Done when:** one user's 429s never affect another user, and backup calls stay under 5%.

## Story 5: Sessions and switch costs

```python
Sessions.find(caller, messages) -> Session     # new, or continued
Sessions.save(session, messages, model, usage)
```

- Agents resend the whole history, so each message gets a running hash. The longest known hash is the session. Forked chats work without extra code.
- A session remembers the current model, money spent, and for each model how many prefix tokens are warm and since when (5 minutes by default).
- While a tool call is open, the current model is kept.
- **Real discount:** providers discount only part of a repeated prefix (about 80% on Gemini Flash-Lite). The share is measured per model and used in the switch cost.
- **Short waits:** if the current model asks for a pause of up to 10 s and holds a long prefix, the proxy waits instead of switching.

**Done when:** sessions are found without headers, rewritten histories start new ones, and two users with the same text get different sessions.

## Story 6: Accounts and guard

| Check | Default | Answer when exceeded |
|---|---|---|
| Money per caller per day | $5.00 at list prices | 429 `budget` |
| Money per session | $1.00 | 429 `session_budget` |
| Prompt size | the model's limit | 400 |
| Same tool call, same result, in a row | 5 | 429 `loop` |
| Growth in one step | 200,000 tokens | 413 `growth` |

- **Reserve, then settle.** The worst case is reserved before the call, at most a quarter of what is left. If the answer could cost more than that, `max_tokens` is lowered, so many calls at once cannot pass the cap together.
- With the budget gone, `auto` can still use a free backup model.
- `Accounts.find(key) -> Caller | None` is the only place that knows about keys. This is the seam for a full gateway.

**Done when:** 50 parallel calls cannot spend more than the cap.

## Story 7: Reuse with measured risk

`risk = P(different question) + P(out of date)`. Serve only if the risk is within the budget (2% by default).

- **Different question:** similarity is split into bins. A bin opens only when the upper end of its *measured* error rate fits the budget.
- **Labels for free:** on a miss, the model answers anyway. Comparing that answer with the saved one that was *not* served shows whether serving it would have been right.
- **Out of date:** each topic has a half-life, estimated from how often answers were found to have changed.
- **Audit:** 5% of hits go to the model instead. The caller gets the fresh answer, and we learn whether the saved one was right.
- Extra blocks for names and opposites (on/off, buy/sell).
- **Never** for requests with tools. Later turns match only if the whole history matches.

**Done when:** wrong hits stay inside the budget in simulation, and planted wrong entries are found.

## Story 8: Improve, and learning over time

- **Checks:** empty or cut-off answer, broken JSON when JSON was asked for, unknown tool, missing tool fields.
- A failed check lowers `P(this answer right)`. Then the cost rule decides. If no better option is likely to help, the answer is returned as it is.
- **Learn:** each option has a correction that moves by a fixed step after each result, so old results fade. The corrections of unused models fade too, so they are tried again later.
- **Budget pacer:** raises or lowers `money_factor` to keep average spending on target.
- `POST /v1/feedback` lets the app report whether an answer worked.

**Done when:** after a model gets worse, the proxy moves away faster than with plain counting.

## Story 9: Join everything in the proxy

- New model name `auto` with a list of options. Existing names keep working as before.
- The cache key uses the caller's **original** request, before the proxy sets the effort.
- A request can hold several attempts, and the ledger lists each with its cost.

**Done when:** all earlier tests still pass, and new tests cover the whole path with a pretend model.

## Story 10: Prove the 14 issues

`uv run lab/prove.py` runs every offline test and writes one scorecard. `lab/live.py` makes the few free live calls.

| # | Test | Pass mark |
|---|---|---|
| 1 | Pretend provider with a real prefix discount, multi-turn | Costs less than staying on one model **and** less than switching without pricing it |
| 2 | Recorded runs, and labelled steps from TwinRouterBench | Beats random **and** a router that reads only the first message |
| 3 | Same as 2 | Fewer easy tasks on the big model than random, at the same share of big calls |
| 4 | A model gets worse half-way | Recovers faster than plain counting |
| 5 | Pretend slow provider | Slowest 5% get faster, under 5% extra calls |
| 6 | Recorded runs | Deciding later beats deciding on the first message |
| 7 | Free live calls at two effort levels | Fewer output tokens, accuracy not lower beyond the limit |
| 8 | Near-miss question pairs | Wrong hits stay inside the budget |
| 9 | Same question in different chats | No wrong hits |
| 10 | Facts that change after saving | Fewer stale answers than a fixed time limit at equal savings |
| 11 | Wrong entries planted in the cache | Audits find them, and the estimated error matches the true one |
| 12 | Poisoning by another user | None reach the victim |
| 13 | Recorded runs | "Would it help?" beats "is it wrong?" at the same share of big calls |
| 14 | Loops, forced spending, provider faults | Spending never passes the cap, and no user blocks another |

TwinRouterBench was in the approved plan for issues 2 and 3 ([section 5](09-architecture-v2-draft.md#5-testing-without-spending-money)), but was missing from the first version of this table. It was added back after the recorded runs had been scored, so for these two issues both results are shown.

For issues measured on recorded data, "beats" means that the whole 95% range is above zero.

### Second attempt at issue 6 (rules written on 2026-12-25, before the first result)

The first attempt used word counts and simple signals from the chat, and gained nothing. The new idea is a **judge**: just before the agent changes something, a small model reads the rules, the chat and the planned change, and says how likely it is that this is right (`lab/judge.py`).

- **Data:** the first try of `gpt-4.1-mini` on each of the 278 tasks. The big model is `claude-3.7-sonnet` or `o4-mini`, and both count equally.
- **Score:** a ridge regression on three numbers (the estimate from the first message, the estimate from the later chat, the judge's answer). Every prediction is for a task that it has not seen.
- **Cost:** the judge's own cost at list price is added to every run, also where nothing is changed.
- **Pass mark, unchanged:** at the same budget it beats deciding on the first message, and the whole 95% range is above zero.
- **One attempt:** the prompt, the data and the score are not adjusted after seeing the result.

**Result (2026-12-25): failed.** -0.03 points [-1.2 to +1.2] compared with deciding on the first message. Issue 6 stays "not yet".
