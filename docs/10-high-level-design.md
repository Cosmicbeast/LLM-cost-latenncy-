# 10. High-level design (HLD)

The final architecture, built from [the reviewed draft](09-architecture-v2-draft.md). The work is split into small stories, each with its own low-level design, in [11-stories.md](11-stories.md).

## 1. What we are building

A **web proxy** between an app and hosted models. The app changes one setting, the API address. The proxy lowers cost and waiting time while keeping answers within **1 point** of the best single model.

| Decided | Value |
|---|---|
| Type | Web proxy, with room to grow into a full gateway (section 6) |
| Models | Hosted only: Gemini AI Studio first, OpenRouter as backup, OmniRoute optional |
| Money | $0. Recorded data, pretend models and free daily limits |
| Tests | Multi-turn and agents |
| "Solved" | An issue is marked solved when it reaches the pass mark written down before the test |

## 2. The system

```mermaid
flowchart TB
    APP["App or agent"] --> HTTP

    subgraph PROXY["Web proxy (gateway/server.py)"]
        HTTP["HTTP layer<br/>OpenAI-compatible, streaming"]
        HTTP --> ACC["Accounts<br/>who is calling?"]
        ACC --> GUARD["Guard<br/>limits, loops, spending"]
        GUARD --> REUSE{"Reuse<br/>safe saved answer?"}
        REUSE -- "no" --> PLAN["Plan<br/>model + effort"]
        PLAN --> CALL["Providers<br/>failover, cooldown, backup call"]
        CALL --> IMP{"Improve?<br/>would more money help?"}
        IMP -- "yes, once" --> CALL
    end

    CALL <--> P1["Gemini AI Studio"]
    CALL <--> P2["OpenRouter"]
    CALL <--> P3["OmniRoute (optional)"]
    REUSE -- "yes" --> OUT["Answer"]
    IMP -- "no" --> OUT

    OUT -.-> LEDGER[("Ledger<br/>one line per request")]
    LEDGER -.-> LEARN["Learn<br/>forgetting, budget pacer"]
    LEARN -.-> PLAN
    LAB["Lab (offline)<br/>trains and proves"] -. "estimator file" .-> PLAN
```

| Part | Job | Issues |
|---|---|---|
| **HTTP layer** | Speaks the OpenAI API, streams answers. Holds no decision logic | all |
| **Accounts** | Turns a key into a caller with limits | 12, 14 |
| **Guard** | Stops loops, runaway growth and overspending before any money is spent | 14 |
| **Sessions** | Recognises a chat and remembers which model holds its prefix discount | 1, 6, 9 |
| **Reuse** | Serves a saved answer only if its measured risk is low | 8, 9, 10, 11, 12 |
| **Plan** | Picks model + effort: "would the bigger model help on this task?" | 1, 2, 3, 6, 7 |
| **Providers** | Failover, cooldowns per user, backup call when a provider is slow | 5, 14 |
| **Improve** | Checks the answer, pays for a better one only if that is likely to help | 3, 13 |
| **Learn** | Corrects estimates over time and forgets old results | 4, 11 |
| **Ledger** | One record per request: cost before and after, path, caller | all |
| **Lab** | Trains the estimator and runs the 14 proofs. Never runs in the proxy | all |

## 3. The one rule

Every decision picks the option with the lowest expected loss:

```
loss = money_factor * (money for the rest of the task + switch cost)
     + w * waiting time
     + V * P(wrong)
```

| Symbol | Meaning | Where it comes from |
|---|---|---|
| money | Expected tokens times the provider's price | Settings + session history |
| switch cost | The history billed at full price instead of the discounted price | Sessions |
| `P(wrong)` | Chance that this option fails this task | Estimator, corrected by Learn |
| `V` | What a correct answer is worth: a multiple of the big model's price for the same work | Set by the lab so quality stays within 1 point |
| `w` | What a second of waiting costs | Settings |
| money_factor | Rises when spending runs ahead of the budget | Budget pacer |

## 4. Life of a request

```mermaid
sequenceDiagram
    participant A as App
    participant P as Proxy
    participant E as Engine
    participant M as Hosted model
    A->>P: chat request (full history)
    P->>E: who, which session, within limits?
    E-->>P: ok, budget reserved
    P->>E: safe saved answer?
    E-->>P: no
    P->>E: which model and effort?
    E-->>P: ordered list, best first
    P->>M: call the first
    M-->>P: error or too slow
    P->>M: call the next, same history
    M-->>P: answer
    P->>E: would a better model help?
    E-->>P: no
    P-->>A: answer
    P->>E: record cost, update session, cache and estimates
```

## 5. Rules that never bend

1. **Failures stay safe.** If the cache, estimator or session store breaks, the request still goes to a model.
2. **The caller's choice wins.** Smart routing only happens for the model name `auto`. Any other model name is passed through as asked.
3. **Nothing is retried once text has been shown.**
4. **At most one improvement per request**, so the worst case is fixed.
5. **No switching in the middle of a tool call**, unless the provider fails.
6. **Users never share answers, sessions or cooldowns.**
7. **The ledger never holds prompts or answers.**
8. **Each provider is used with your own account, inside its limits.** See section 7.

## 6. Growing into a full gateway later

The proxy keeps four seams so that this needs new modules, not a rewrite:

| Later feature | What is ready now | What would be added |
|---|---|---|
| User accounts and roles | Every request already carries a `Caller` with an ID, a role and limits. Only `accounts.py` knows where it comes from | A database version of `Accounts` |
| Billing | Every ledger line has caller, model, tokens and cost | A job that sums the ledger into invoices |
| Admin pages | The engine is separate from HTTP, and limits are plain data | `/admin` routes that check `caller.role` |
| More providers | A provider is a block in the settings file | More blocks, or an adapter for a non-OpenAI API |
| Several servers | Sessions, budgets and cooldowns sit behind small classes | Versions of them that use Redis |

## 7. Why there is no pool of family and friends' keys

I looked this up before designing for it:

- **Google:** you agree not to try to get around API limits, and to ask for consent if you need more ([terms, section 2d](https://developers.google.com/terms)).
- **OpenRouter:** its [terms](https://openrouter.ai/terms) ban multiple accounts for getting around limits. Its [docs](https://openrouter.ai/docs/api/reference/limits) also say that extra accounts or keys do not raise your limit.

The likely result is blocked accounts, including your friends'. The proxy therefore holds **one key per provider**. The allowed way to get more free calls is to add more *different* providers with your own account on each, directly or through OmniRoute.

## 8. Technology

Python, Starlette and SQLite, as in the existing code. The estimator is a small logistic regression saved as a JSON file and computed in plain Python, so the running proxy needs no GPU and no machine-learning library for routing. scikit-learn is used only in the lab.
