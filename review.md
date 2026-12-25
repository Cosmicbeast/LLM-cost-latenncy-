# Project Goal & Deviation Review

**Date:** 2026-12-25  
**Scope:** Full audit of `README.md`, `docs/01`–`12`, `llm_routing_layer_report.md`, `phase0/`, `phase2/`, `gateway/`, and `lab/` against the project's stated goal.  
**Status:** Read-only audit — no code or existing docs were changed.

---

## 1. The Project's Stated Goal

Across [README.md](file:///d:/learn/LLM-cost-latenncy-/README.md), [02-cost-model.md](file:///d:/learn/LLM-cost-latenncy-/docs/02-cost-model.md), [04-router.md](file:///d:/learn/LLM-cost-latenncy-/docs/04-router.md), [06-evaluation.md](file:///d:/learn/LLM-cost-latenncy-/docs/06-evaluation.md), [08-roadmap.md](file:///d:/learn/LLM-cost-latenncy-/docs/08-roadmap.md), and [10-high-level-design.md](file:///d:/learn/LLM-cost-latenncy-/docs/10-high-level-design.md), the core goal is:

1. **Lower cost per correct answer** (not just cost per request) while staying **within quality tolerance** (≤ 1 point below the large model) with **prefix caching kept on**.
2. **Respect multi-turn conversations** ([README.md](file:///d:/learn/LLM-cost-latenncy-/README.md#L29-L39), [04-router.md §11](file:///d:/learn/LLM-cost-latenncy-/docs/04-router.md#L131-L154)):
   - Choose one model on the first message and **pin** the conversation to it.
   - Allow **at most one switch** (small → large if an answer fails).
   - **Never switch back.**
3. **Measure fairly before claiming savings** ([06-evaluation.md](file:///d:/learn/LLM-cost-latenncy-/docs/06-evaluation.md), [08-roadmap.md](file:///d:/learn/LLM-cost-latenncy-/docs/08-roadmap.md)):
   - Finish Phase 0 (`A`, `A-low`, `B`, `D-rand`) before building complex routing.
   - Test with real quality checks, not assumed/hardcoded scores.
   - Don't claim a win smaller than the confidence interval or hide per-domain regressions behind an average.

---

## 2. How Much the Project Is *Actually* Achieving Right Now

| Area | Claimed / Documented | Actually Measured in Repo | Gap / Reality Check |
|---|---|---|---|
| **Phase 0 baseline** | "150 questions needed" ([phase0/README.md](file:///d:/learn/LLM-cost-latenncy-/phase0/README.md)) | **15–16 questions** per arm in `phase0/results/gemini/records.jsonl` (`A`: 16, `A-low`: 15, `B`: 16) | **10% complete.** `output_ratio_before = 2.50` in [gateway.toml](file:///d:/learn/LLM-cost-latenncy-/gateway/gateway.toml#L38) comes from only **7 questions**. |
| **Live proxy usage** | Working smart-routing proxy | **1 total request** in [decisions.jsonl](file:///d:/learn/LLM-cost-latenncy-/gateway/logs/decisions.jsonl) (`auto` → `gemini-3.5-flash-lite` after `gemini-helium:low` failed), **0 multi-turn sessions** | Zero real daily-traffic evidence of routing savings, switch rate, or cache hit rate. |
| **Semantic cache (Phase 2)** | 11.6% saved, ≤ 2% wrong hits ([phase2/README.md](file:///d:/learn/LLM-cost-latenncy-/phase2/README.md)) | 11.6% hit rate on 10,013 search queries; **1/294** reviewed wrong (upper 95% bound 1.88%); ~7.6 ms lookup ([results.json](file:///d:/learn/LLM-cost-latenncy-/phase2/results/results.json)) | **Solid offline result**, though tested on short English search queries only (no prefix caching, no multi-turn, 0/20 hand-written paraphrases matched at 0.99, dataset labels disagreed 14% of the time so Claude judged hits). |
| **Prompt caching / Issue 1** | "Solved" ([scorecard.json](file:///d:/learn/LLM-cost-latenncy-/lab/results/scorecard.json)) | Sim: `$0.0349` (big) → `$0.0327` (unpriced) → `$0.0322` (ours), **−1.5% vs ignoring discount**. Long chats (`long_chats.json`): **−1.2% to −1.6%**. Free-tier cutoffs: **8/8 → 0/8**. Live Gemini ([live_chat.json](file:///d:/learn/LLM-cost-latenncy-/lab/results/live_chat.json)): **1 clean matched chat** (`$0.0572` → `$0.0515` → `$0.0509`) | Free-tier quota reservation works well, **but** switch-pricing only adds ~1–1.5%, and on real Gemini `ours` **still switched 4 times in 8 turns** (`BBBSBSBB`). Even with 0 switches (`always big`), Gemini only returned `cache_read > 0` on 4/7, 4/7, 7/7, and 5/7 turns. |
| **Mid-task re-routing / Issue 6** | Marked "not yet" | Recorded runs ([routing.json](file:///d:/learn/LLM-cost-latenncy-/lab/results/routing.json)): **+0.15 pts [−0.63 to +0.83]** over deciding on the first message. Judge attempt ([judge.json](file:///d:/learn/LLM-cost-latenncy-/lab/results/judge.json)): **−0.03 pts [−1.17 to +1.24]** | Re-deciding every turn has **no proven accuracy gain** over picking once on turn 1, yet creates the risk of ping-ponging. |
| **Recorded agent runs (τ²-bench)** | ~54–57% saved ([lab/README.md](file:///d:/learn/LLM-cost-latenncy-/lab/README.md)) | 278 tasks, single-model runs: `gpt-4.1-mini → claude-3.7-sonnet` −0.3 pts [−3.2, +2.3]; `gpt-4.1-mini → o4-mini` **−2.9 pts [−7.0, +0.7]**; `o4-mini → claude-3.7-sonnet` −1.1 pts [−4.2, +1.9] | "Within 1 point" is **not proven** (±3 pt uncertainty). Also single-model transcripts — cannot test mid-chat switching. |
| **LLMRouterBench (overall)** | +4.6% acc, 31.4% saved vs GPT-5 ([routerbench.json](file:///d:/learn/LLM-cost-latenncy-/lab/results/routerbench.json)) | Same numbers (28.3% if failed calls are priced at average cost; self-scored, unverified) | Strong **single-turn** offline benchmark result, but does not test multi-turn chats, switching, or caching. |
| **150 real-world tasks** | 59% saved, +3.0 pts overall ([real_world.json](file:///d:/learn/LLM-cost-latenncy-/lab/results/real_world.json)) | Average across 5 splits: 49% saved, +3.8 pts. **Customer service (`tau2`) dropped on ALL 5 splits:** −9.5, −4.8, −19.0, −3.6, −2.4 pts (**−8.0 pts** on the 50-task sample; **−13 pts** avg on new seeds 1–5) | **Major quality regression hidden by an average.** |
| **Overthinking / Issue 7** | "Solved" ([live.json](file:///d:/learn/LLM-cost-latenncy-/lab/results/live.json)) | 122 MMLU-Pro MCQs: 1,561 → 205 output tokens (87% fewer), accuracy 83.6% → 82.8% (**−0.8 pts [−6.6, +4.9]**) | Narrow pass; wide CI on MCQs only, not coding/agent tasks. |
| **Issues 2 & 3 (router ceiling / over-routing)** | "Partly" ([scorecard.json](file:///d:/learn/LLM-cost-latenncy-/lab/results/scorecard.json)) | Agent runs: +0.2 pts [−0.6, +0.8] over first message; easy sent to big −3.2 pts [−6.5, +0.4]. Steps ([steps.json](file:///d:/learn/LLM-cost-latenncy-/lab/results/steps.json)): +1.1 pts, AUC varies wildly (`swebench` 0.66, `mtrag` 0.52, `bfcl` 0.41, `qmsum` 0.34) | Weak signal on several workloads; below 0.5 (worse than random) on `qmsum` and `bfcl`. |
| **Issues 4, 5, 8, 9, 10, 11, 12, 14** | "Solved" ([scorecard.json](file:///d:/learn/LLM-cost-latenncy-/lab/results/scorecard.json)) | Tested on **pretend providers** and a **synthetic question world** ([proxy.json](file:///d:/learn/LLM-cost-latenncy-/lab/results/proxy.json), [reuse.json](file:///d:/learn/LLM-cost-latenncy-/lab/results/reuse.json)) | Mechanisms work in unit/sim tests, not validated on real traffic or real paraphrased outputs. |

---

## 3. Every Deviation From the Project Goal

### Deviation 1 — **Critical:** Per-turn model ping-ponging replaced "pin once, switch at most once, never switch back"
- **Original rule:** [README.md](file:///d:/learn/LLM-cost-latenncy-/README.md#L34-L39) and [04-router.md §11](file:///d:/learn/LLM-cost-latenncy-/docs/04-router.md#L131-L154) explicitly specify:
  1. Route on turn 1 and **pin** the conversation.
  2. Allow **at most one switch** (small → large when an answer fails).
  3. **Never switch back.**
- **What was built instead:** [10-high-level-design.md](file:///d:/learn/LLM-cost-latenncy-/docs/10-high-level-design.md) dropped the pin/one-way-switch rule, and [server.py](file:///d:/learn/LLM-cost-latenncy-/gateway/server.py#L439-L476) re-runs `plan()` and `rank()` on **every single turn**. The only brakes are:
  - `in_tool_call(messages)` (only pauses switching while waiting for a tool result),
  - `switch_cost()` in [value.py](file:///d:/learn/LLM-cost-latenncy-/gateway/engine/value.py#L31-L34) (a dollar-only penalty),
  - `_can_finish()` (free-tier quota check).
- **Evidence:** In [live_chat.json](file:///d:/learn/LLM-cost-latenncy-/lab/results/live_chat.json), `ours` ping-ponged **4 times in 8 turns** (`BBBSBSBB`) on both clean chats and **5 times in 8 turns** (`BBSBSSBS`) on chat 3 — the exact same switch count as `ignores the discount`!
- **Why this deviates from the goal:** It risks breaking code coherence/reasoning continuity and throwing away prefix caches repeatedly, while re-deciding mid-task showed **zero proven accuracy gain** (`+0.15 pts [−0.63, +0.83]`) and switch-pricing only saves ~1–1.5%.

### Deviation 2 — **Critical:** No real answer/hallucination checking in live tests or streaming
- **Original goal:** Cost per **correct** answer, fail safe toward quality, verify outputs before trusting them ([02-cost-model.md §3](file:///d:/learn/LLM-cost-latenncy-/docs/02-cost-model.md#L45-L53), [05-verifier-fallback.md](file:///d:/learn/LLM-cost-latenncy-/docs/05-verifier-fallback.md), [06-evaluation.md §4](file:///d:/learn/LLM-cost-latenncy-/docs/06-evaluation.md#L39-L47)).
- **What was built instead:**
  - [live_chat.py](file:///d:/learn/LLM-cost-latenncy-/lab/live_chat.py#L77-L86) discards the model text and records a **hardcoded** `right = 0.95 if big else chance`. Hallucinations and wrong answers are completely invisible.
  - [improve.py](file:///d:/learn/LLM-cost-latenncy-/gateway/engine/improve.py) only catches structural errors (empty/cut-off, bad JSON, unknown tool, missing tool fields) — no factual or hallucination check, and no check at all for streamed responses.
  - [reuse.py](file:///d:/learn/LLM-cost-latenncy-/gateway/engine/reuse.py) audits check agreement between a *cached* answer and a *fresh* model answer — not whether the model hallucinated.
  - Notice `prove_proxy.py`'s `issue_1()` also uses hardcoded `<cheap_p 0.95>` strings (`SaysSo`).

### Deviation 3 — **High:** `tau2` (customer service) quality regression is hidden behind an equal-weight average and biased cost rescaling
- **Original goal:** Stay within quality tolerance on the target workload — don't silently sacrifice accuracy to look cheaper.
- **What actually happened in [real_world.py](file:///d:/learn/LLM-cost-latenncy-/lab/real_world.py) and [routerbench.py](file:///d:/learn/LLM-cost-latenncy-/lab/routerbench.py):**
  1. **Cross-subsidized tuning:** `worth` (`w`) is tuned on the 3-task average. Large gains over GPT-5 on `swe-bench` (−18.8 pts gap) and `arenahard` (−7.3 pts gap) keep `w` low (`0.71426` on 3/5 seeds), letting `tau2` (where GPT-5 leads the next best model by **+16.2 pts**) drop on **every single split** (−2.4 to −19.0 pts; −8.0 pts on the 50-task sample; −13 pts avg on seeds 1–5).
  2. **Global cost multiplier distortion:** [routerbench.py](file:///d:/learn/LLM-cost-latenncy-/lab/routerbench.py#L113-L115) multiplies `exp(Ridge.predict(X))` by one global ratio `cost.sum() / fitted.sum()` across all 10 datasets. On seed 42 `tau2`, GPT-5's raw prediction is `$0.2079` (actual: **`$0.2262`**), but the **1.63× global factor** inflates it to **`$0.3387` (+50%)**, pushing GPT-5 down to **10th out of 11 allowed models** in `w * right - dollars` (compare `deepseek-v3.1-terminus`: 1.22× factor, `kimi-k2-0905`: 1.33× factor).
  3. **Single global `w` vs 4.6×–5.9× cost spread:** Because `tau2` costs `$0.22/task` vs `$0.04–$0.05` for the other two, a single global `w` penalizes GPT-5 ~5× harder on `tau2` than on `swe-bench`/`arenahard`.
  4. **Duplicate boilerplate + tiny sample:** `tau2` is only 278 tasks (194 train/split, 2.2% of the 8,709 training rows), and 114 of 278 share just 3 opening templates (49 MMS, 36 Mobile Data, 29 No Service).

### Deviation 4 — **High:** Phase 0 exit criteria were skipped before building the full proxy
- [08-roadmap.md](file:///d:/learn/LLM-cost-latenncy-/docs/08-roadmap.md#L3-L23) explicitly says: *"Do not start the next phase until the exit criteria are met"* and finish 150 Phase 0 questions to measure `c_s / c_l`, `A`, `A-low`, `B`, and `D-rand` first.
- Reality: only ~15 Phase 0 questions were run (`output_ratio_before = 2.50` is based on 7 questions), yet Phases 1–4 were all built into a full proxy with borrowed estimates (`gpt-4.1-mini` / `claude-3.7-sonnet` heads standing in for Gemini models).

### Deviation 5 — **Medium:** Missing telemetry & switch tracking vs `01-architecture.md` and `06-evaluation.md`
- [01-architecture.md §4](file:///d:/learn/LLM-cost-latenncy-/docs/01-architecture.md#L70-L85) specified logging `conversation: {id, turn, pinned_tier, switches}`, `cache_write_tokens`, and escalation reason/turn.
- [server.py](file:///d:/learn/LLM-cost-latenncy-/gateway/server.py#L149-L163) logs `session`, `model`, `effort`, `why`, `attempts`, and `tokens`, **but omits `turn`, `pinned`, `switches`, and `cache_write_tokens`**.
- [long_chats.json](file:///d:/learn/LLM-cost-latenncy-/lab/results/long_chats.json) and [proxy.json](file:///d:/learn/LLM-cost-latenncy-/lab/results/proxy.json) also do **not** save switch counts per chat.

### Deviation 6 — **Medium:** Cache-write prices & provider prefix variability not modeled
- [02-cost-model.md §1](file:///d:/learn/LLM-cost-latenncy-/docs/02-cost-model.md#L18) calls out cache-write premiums (e.g., 1.25× input on Anthropic/newer OpenAI) and [03-semantic-cache.md §11](file:///d:/learn/LLM-cost-latenncy-/docs/03-semantic-cache.md#L114) notes minimum token thresholds and per-model prefix caches.
- [value.py](file:///d:/learn/LLM-cost-latenncy-/gateway/engine/value.py) only tracks `input`, `cache_read`, and `output` — no `cache_write` term.
- In real Gemini calls (`always big`, 0 switches), `cache_read` hit on only 4/7, 4/7, 7/7, and 5/7 turns, which means real prefix discounts are much noisier than the fixed 0.8 or 1.0 assumed in simulations.

### Deviation 7 — **Medium:** Docs contradict each other and over-label simulated wins as "Solved"
- [README.md](file:///d:/learn/LLM-cost-latenncy-/README.md#L34-L39) and [04-router.md §11](file:///d:/learn/LLM-cost-latenncy-/docs/04-router.md#L131-L154) promise **"never switch back"** / **"at most one switch"**.
- [10-high-level-design.md](file:///d:/learn/LLM-cost-latenncy-/docs/10-high-level-design.md) and [11-stories.md](file:///d:/learn/LLM-cost-latenncy-/docs/11-stories.md) silently replaced that with **"price every switch, up and down"**.
- [docs/README.md](file:///d:/learn/LLM-cost-latenncy-/docs/README.md#L5) says files 10–11 win where they disagree with older files, leaving the README directly contradicting the actual code.
- [scorecard.json](file:///d:/learn/LLM-cost-latenncy-/lab/results/scorecard.json) marks **Issue 1 "solved"** based on a 1.5% simulated delta while live Gemini still switched 4/7 times with only 1 clean chat, and marks **Issues 4, 5, 8, 9, 10, 11, 12, 14 "solved"** from pretend-provider / synthetic-world tests.
- [gateway.toml](file:///d:/learn/LLM-cost-latenncy-/gateway/gateway.toml#L58) hardcodes `worth = 10.0` (derived from `gpt-4.1-mini`/`claude-3.7-sonnet` where other model pairs disagreed wildly).

### Deviation 8 — **Low/Medium:** Benchmark evaluation caveats & unexecuted comparisons
- [06-evaluation.md](file:///d:/learn/LLM-cost-latenncy-/docs/06-evaluation.md#L56-L65) requires comparing `D` (pinned per conversation) vs `D-msg` (per message), `A-low`, `D-rand`, and `R` (vLLM Semantic Router).
  - `D` vs `D-msg` with **real multi-turn switch constraints** was never run with actual outputs.
  - `vLLM Semantic Router` was never run (needs ~12 GB RAM vs 7.4 GB available).
  - `OpenRouter` / `OmniRoute` have never been tested against live APIs.
  - `worth` and cost calibration were tuned on the same `real_world` split family across two versions ([12-check-and-results.md](file:///d:/learn/LLM-cost-latenncy-/docs/12-check-and-results.md#L96)).
- [llm_routing_layer_report.md](file:///d:/learn/LLM-cost-latenncy-/llm_routing_layer_report.md) is a broad landscape/research report that recommends features (e.g., session pinning `x-session-id`, cost per deterministically verified outcome, feedback DB) — several of which were softened or skipped in `gateway/`.

---

## 4. Summary of Root Causes

1. **Scope shift from "safe cost reduction" to "14-issue proxy showcase":** Once `09-architecture-v2-draft.md` reframed the project around closing 14 issues with pretend providers, Phase 0 discipline and the "pin once / never switch back" rule were replaced by a single turn-by-turn loss function.
2. **Every-turn re-ranking without stickiness:** `plan()` optimizes a single formula per turn with no switch budget, no hysteresis margin, and no one-way escalation lock — guaranteeing ping-ponging whenever estimates oscillate.
3. **Hardcoded/proxy quality signals:** Using `SaysSo` probabilities and synthetic `right` labels hides real-world quality loss and hallucinations when switching models.
4. **Global averaging in evaluation & calibration:** One global `worth` and one global Ridge cost-smearing ratio (`1.63×`) hide `tau2`'s −8 to −19 point drop behind gains on cheaper datasets.

---

## 5. Priority Order to Fix (See Implementation Plan)

1. **P0 — Enforce controlled switching** in `gateway/engine/sessions.py`, `gateway/server.py`, and `gateway/gateway.toml`: pin the session model, default to **upgrade-only with at most 1 switch** (never switch back), plus configurable hysteresis margin; log `turn`, `pinned`, `switches`, and `switch_reason`.
2. **P1 — Fix `routerbench.py` / `real_world.py` calibration & per-kind safety**: stop using one inflated global Ridge cost multiplier across all 10 datasets, and add per-kind `worth` or per-kind accuracy floor evaluation (plus report `D` vs `D-msg` clearly).
3. **P1 — Fix live test honesty & switch telemetry**: log real switch counts in `proxy.json` / `long_chats.json`, stop reporting hardcoded `right` as accuracy in `live_chat.py`, save responses for real checking/spot-checks, and label simulated/proxy pass marks honestly.
4. **P2 — Align docs with reality**: update `README.md`, `docs/08-roadmap.md`, `docs/10-high-level-design.md`, `docs/11-stories.md`, and `docs/12-check-and-results.md` so the switching policy, Phase 0 status, and "solved" claims match actual code and evidence.
5. **P2 — Complete real cost-reduction validation**: finish Phase 0 (150 questions or document the free-tier ceiling) and run multi-turn tests with pinned vs upgrade-only vs per-turn switching.
