# LLM Cost & Latency Optimizer

A **software-only, hardware-agnostic gateway** that reduces the cost and latency of LLM calls by combining **semantic caching**, **model routing**, and **confidence-based fallback**. It works with **models you bring yourself**: local servers (Ollama, llama.cpp, vLLM, LM Studio) and hosted APIs, all behind one OpenAI-compatible endpoint.

> **Earlier draft.** The numbered files in this folder are the current design and take precedence, especially [08-roadmap.md](08-roadmap.md).

> **Status:** Early planning. This README describes the intended design. Nothing here is implemented or benchmarked yet. Every performance claim below is a hypothesis to be tested, not a result.

> **In-depth design notes** live in [`docs/`](README.md): architecture, cost model, caching, router, verifier, evaluation, research notes and roadmap.

---

## Table of contents

1. [Problem](#1-problem)
2. [Goals and non-goals](#2-goals-and-non-goals)
3. [How it works](#3-how-it-works)
4. [Bring your own models](#4-bring-your-own-models)
5. [Cost model (software-measured)](#5-cost-model-software-measured)
6. [Components in detail](#6-components-in-detail)
7. [Configuration](#7-configuration)
8. [Project layout](#8-project-layout-planned)
9. [Evaluation plan](#9-evaluation-plan)
10. [Roadmap](#10-roadmap)
11. [Risks and open questions](#11-risks-and-open-questions)
12. [Related work](#12-related-work)
13. [Contributing and license](#13-contributing-and-license)

---

## 1. Problem

Sending every request to the largest available model wastes money and time. Many requests are either (a) near-duplicates of earlier ones, or (b) simple enough for a smaller, faster model.

With **hosted APIs**, the cost is dollars per token. With **local models**, per-token dollars are near zero, so the real costs are compute time, memory pressure, queueing, and model load/swap delays. This project defines "cost" so it covers both cases using only software-measurable signals.

## 2. Goals and non-goals

**Goals**

- Cut cost at **equal quality** versus an "always call the large model" baseline.
- Reduce end-to-end latency (cache hits, fast small-model paths).
- Work with any model reachable through an OpenAI-compatible API, with no hardware assumptions.
- Be transparent: every decision (hit, route, escalation) is logged with its reason.
- Be reproducible: published benchmark scripts, configs and seeds.

**Non-goals (for now)**

- Training or fine-tuning the underlying models.
- Replacing inference engines (vLLM, llama.cpp, etc.). The gateway sits in front of them.
- Hardware-specific energy optimization (may come later as an optional plugin).

## 3. How it works

```
Client (OpenAI-compatible request)
        │
        ▼
 ┌─────────────┐
 │   Gateway   │  auth, request ID, policy (quality tier, budget)
 └──────┬──────┘
        ▼
 1. Exact cache (hash of normalized request) ───── hit ──► return
        ▼ miss
 2. Semantic cache (embedding + similarity gate) ─ hit ──► return
        ▼ miss
 3. Router: predicts if the small model suffices
        ├── likely easy ──► Small model
        │                      ▼
        │                 4. Verifier / confidence check
        │                      ├── pass ──► return + write caches
        │                      └── fail ──► escalate to Large model
        └── likely hard ──► Large model ──► return + write caches
        ▼
 Telemetry: latency, tokens, decision, cost, cache outcome
```

**Router vs fallback.** The router decides *before* generation using only the prompt: cheap, but it cannot see the answer. The fallback decides *after* generation by checking the small model's answer: safer, but an escalated request pays for both models. This project uses both and measures how often each one fires.

## 4. Bring your own models

Models are declared in config; nothing is hard-coded to a vendor.

**Supported backends (planned, via a common adapter)**

| Backend type | Examples |
|---|---|
| OpenAI-compatible HTTP | vLLM, llama.cpp server, LM Studio, Ollama (OpenAI mode), hosted providers |
| Native adapters (later) | Ollama native API, Anthropic API, others |
| Custom | Any class implementing the `ModelBackend` interface |

**Model roles.** Each model gets a *tier* label, not a fixed identity:

- `small`: cheap, fast, tried first.
- `large`: strongest available, used for hard queries and escalations.
- `mid` (optional): enables multi-step cascades later.

**Model profile.** At startup (or on demand) the gateway can run a short calibration set against each model and record:

- tokens per second and time to first token
- observed failure and timeout rate
- optional per-token price (hosted) or per-second cost (self-hosted, user-defined)

These profiles feed the cost model and router, so swapping in a different model needs only a config change and a recalibration run.

## 5. Cost model (software-measured)

Cost is a configurable weighted sum of signals the gateway can measure without special hardware:

```
cost(request, model) =
    w_tokens  * (input_tokens * price_in + output_tokens * price_out) / 1_000_000  # hosted APIs (prices per 1M tokens)
  + w_time    * wall_clock_seconds * seconds_price                                  # self-hosted compute time
  + w_latency * latency_penalty                                                     # user-facing delay
  + w_swap    * model_load_time_if_not_resident                                     # local model swap cost
```

- Hosted models: set `price_in` / `price_out`; leave `seconds_price` at 0.
- Local models: set `seconds_price` to whatever a compute-second is worth to you; leave token prices at 0.
- Optional plugin (off by default): read GPU or CPU energy counters and add a `w_energy` term.

The primary metric is **cost per correct answer**, so cheap but wrong answers do not look like savings.

## 6. Components in detail

### 6.1 Exact cache
Hash of the normalized request (requested model alias/policy, messages, system prompt hash and prompt-template version, sampling parameters, tenant/user namespace). Near-free and always safe for deterministic settings. Skipped when `temperature > 0` unless the user opts in.

### 6.2 Semantic cache
- Embeds the prompt with a configurable embedding model (also user-supplied) and searches a vector index.
- **Baseline:** a single global similarity threshold.
- **Planned improvement:** per-entry thresholds that adapt from feedback, with a user-set maximum error rate (inspired by vCache).
- **Safety rules:** do not serve cached answers for time-sensitive, user-specific, or tool-using requests (configurable patterns); cache entries carry TTL, model ID and prompt-template version.
- Backends: in-memory and SQLite first; pluggable vector stores later.

### 6.3 Router
Input: the prompt (and optionally conversation features). Output: P(small model is sufficient).
- **v0 (baseline):** rule-based features (length, code/math markers, requested format).
- **v1:** a lightweight learned classifier on prompt embeddings, trained from labeled outcomes (did the small model's answer match or satisfy the check?).
- **v2:** preference-trained routers in the style of RouteLLM, then compared against v0 and v1.
- A threshold sets the share of traffic sent to the small model. It is calibrated against the quality budget.

### 6.4 Verifier and fallback
Decides whether the small model's answer is trusted. Pluggable strategies:

| Strategy | Needs | Notes |
|---|---|---|
| Token log-probabilities | backend that returns logprobs | cheap, not available everywhere |
| Self-verification (AutoMix-style) | one extra small-model call | works with black-box models |
| Task checks | schema, regex, unit tests, JSON validity | strongest for structured tasks |
| Judge model | extra call to the large model | accurate but costly; use sparingly |
| Agreement of repeated samples | extra calls | costs more tokens |

Failed checks escalate to the next tier. Escalations are logged so router training data improves over time.

### 6.5 Telemetry
Per request: decision path, tokens in/out, latency per stage, cost terms, cache outcome, verifier score. Exported as JSON lines and optionally Prometheus metrics.

## 7. Configuration

Example `config.yaml` (draft):

```yaml
models:
  small:
    backend: openai_compatible
    base_url: http://localhost:11434/v1
    model: your-small-model
    seconds_price: 0.0002        # your own cost per compute-second
  large:
    backend: openai_compatible
    base_url: https://api.example.com/v1
    model: your-large-model
    price_in: 3.0                # per 1M input tokens
    price_out: 15.0              # per 1M output tokens

embedding:
  backend: openai_compatible
  base_url: http://localhost:11434/v1
  model: your-embedding-model

cache:
  exact: { enabled: true }
  semantic:
    enabled: true
    threshold: 0.92              # baseline static threshold
    max_error_rate: 0.02         # used by the adaptive mode
    ttl_seconds: 86400
    skip_patterns: ["today", "now", "latest"]

router:
  strategy: learned              # rules | learned | preference
  small_traffic_target: 0.6

verifier:
  strategy: self_verify          # logprobs | self_verify | task_check | judge
  escalate_below: 0.7

cost:
  weights: { tokens: 1.0, time: 1.0, latency: 0.2, swap: 1.0 }
```

## 8. Project layout (planned)

```
llm-cost-latency-optimizer/
├── src/optimizer/
│   ├── gateway/        # HTTP server, OpenAI-compatible endpoints
│   ├── backends/       # ModelBackend interface + adapters
│   ├── cache/          # exact + semantic cache, vector store adapters
│   ├── router/         # rules, learned, preference routers
│   ├── verifier/       # confidence and verification strategies
│   ├── cost/           # cost model, model profiling
│   └── telemetry/      # logging, metrics export
├── bench/              # datasets, runners, quality rubric, reports
├── configs/            # example configs
├── docs/               # design notes, decision records
├── tests/
├── LICENSE
└── README.md
```

## 9. Evaluation plan

**Baselines**
1. Always large model.
2. Always small model.
3. Cache only (exact + semantic cache, then always large).
4. Router only (no fallback).
5. Fallback only (no router).
6. Router + fallback (no cache).
7. Full pipeline (cache + router + fallback).
8. Existing open-source routers as reference points (RouteLLM, vLLM Semantic Router).

**Metrics**

| Metric | Why |
|---|---|
| Cost per correct answer (primary) | cost reduction at equal quality |
| Quality vs. always-large baseline | the constraint on every saving |
| p50 / p95 end-to-end latency | user-facing effect, including escalation penalty |
| Cache hit rate and wrong-hit rate | savings versus risk |
| Router accuracy | did it pick correctly in hindsight |
| Escalation rate and added latency | cost of the fallback |

**Datasets (candidates).** Public routing benchmarks (such as RouterBench) for offline router and cascade evaluation, public QA and reasoning sets, and a repeated-query workload for the cache. Choose and freeze these in Phase 0.

**Quality definition.** Decide per dataset: exact match or gold labels where available; a fixed judge model plus rubric otherwise; and report judge agreement with human spot-checks. "Equal quality" is defined as a tolerance (for example, no more than X points below baseline) set before running experiments.

## 10. Roadmap

**Phase 0: Foundations**
- [ ] Pick benchmark datasets and freeze the quality rubric and tolerance
- [ ] Define the `ModelBackend` interface and config schema
- [ ] Build the evaluation harness and run the always-large baseline

**Phase 1: Gateway and backends**
- [ ] OpenAI-compatible gateway with one adapter
- [ ] Model profiling and cost model
- [ ] Telemetry (JSON lines)

**Phase 2: Caching**
- [ ] Exact cache
- [ ] Semantic cache with static threshold
- [ ] Measure hit rate and wrong-hit rate

**Phase 3: Routing**
- [ ] Rule-based router
- [ ] Learned router trained on collected outcomes
- [ ] Compare against RouteLLM-style baseline

**Phase 4: Fallback**
- [ ] Verifier strategies (self-verify, task checks, logprobs where available)
- [ ] Escalation path and logging
- [ ] Measure escalation rate and latency penalty

**Phase 5: Integration and results**
- [ ] Full pipeline ablations (each component on/off)
- [ ] Adaptive semantic-cache thresholds
- [ ] Publish reproducible benchmark report and scripts

**Later (optional)**
- [ ] Multi-tier cascades (small, mid, large)
- [ ] Model-swap-aware scheduling for local models
- [ ] Energy plugin
- [ ] Streaming-aware verification

## 11. Risks and open questions

- **Quality estimation is the weak link.** Both routers and fallbacks depend on judging answer quality cheaply and accurately.
- **Wrong cache hits can erase the savings** and harm users. Needs bounds, TTLs, and exclusion rules.
- **Escalation costs twice.** If the small model fails often, total latency and cost can exceed "always large."
- **Routing may add little locally** when the large model already fits comfortably. Measure before assuming savings.
- **Judge bias.** Using a model to grade models can favor its own style. Use fixed judges and human spot-checks.
- **Distribution shift.** A router trained on one workload may degrade on another; plan periodic recalibration.
- **Streaming.** Verification after generation conflicts with streaming responses; needs a design decision.

## 12. Related work

- **Routing:** RouteLLM (Ong et al.), Hybrid LLM (Ding et al.), RouterBench (Hu et al.), LLMRouterBench
- **Cascades and fallback:** FrugalGPT (Chen et al.), AutoMix (Madaan et al.), A Unified Approach to Routing and Cascading for LLMs (Dekoninck et al.)
- **Semantic caching:** GPTCache, vCache (verified semantic prompt caching)
- **Self-hosted and energy-aware serving:** Cluster, Route, Escalate; Pick and Spin; Measured Joules, Learned Routes
- **Serving engines:** vLLM (PagedAttention), SGLang (RadixAttention)
- **Existing systems:** vLLM Semantic Router, Microsoft Foundry Model Router, LiteLLM, Portkey

Verify titles, authors and results against the original papers before citing them in published work.

## 13. Contributing and license

Contributions will be welcome once the interfaces in Phase 0 are stable. Licensed under the MIT License. See [LICENSE](../LICENSE).
