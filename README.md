# LLM Cost & Latency Optimizer

An experiment to find out which techniques really make LLM apps cheaper and faster **without making the answers worse**: **semantic caching**, **model routing**, and **confidence-based fallback**.

> **Status:** Phase 0 is running: 15 questions are done and at least 150 are needed ([phase0/](phase0/README.md)). The Phase 2 cache is built and tested offline: it saved 11.6% on real search queries ([phase2/](phase2/README.md)).
>
> **The web proxy is built** ([gateway/](gateway/README.md)): it reuses answers, picks the model per task, and survives outages and attacks. Of the 14 known issues, 11 reached their pass mark, 2 did partly and 1 did not ([results](lab/README.md)). On the public [LLMRouterBench](https://github.com/ynulihao/LLMRouterBench) it saves 31.4% at GPT-5's accuracy, level with the best published router (28.3% if failed calls are given a price; our own scoring, [not yet verified](docs/12-check-and-results.md)). On unseen real-world tasks it cost about half as much as GPT-5 (20% to 61% less over ten splits) with slightly more right answers overall, but customer service tasks got worse ([details](docs/12-check-and-results.md#150-real-world-tasks)). Design: [HLD](docs/10-high-level-design.md) and [stories](docs/11-stories.md).

## Start Here

| Question | Short answer | Details |
|---|---|---|
| What are we trying to find out? | Which of the three techniques still save money, and how much each one adds | [Research question](#research-question) |
| How do we handle long chats? | Pick one model per conversation and switch at most once | [Long conversations](#long-conversations) |
| What do we do first? | Run four simple tests before building anything smart | [First step](#first-step-phase-0) |

All design notes are listed in [docs/README.md](docs/README.md).

## Research Question

> When do caching, routing and fallback still save money once prefix caching is on, and how much does each one add?

**Prefix caching** is a discount that model providers and servers already offer: when a prompt starts with the same text as an earlier one, that part is cheaper and faster to process. We keep it on in every test, so we don't take credit for savings that already exist.

Other projects already offer these techniques. Our aim is to test them together, fairly. Finding out that one does not help is also a useful result.

Details: [Evaluation plan](docs/06-evaluation.md)

## Long Conversations

In a long chat, the model re-reads the whole history on every turn. Prefix caching makes that cheap, but **only while you stay on the same model**. A new model has to read everything again at a higher price.

So the plan is:

1. Choose the small or large model on the first message.
2. Keep using it for the whole conversation.
3. If the small model gives a bad answer, move to the large model and stay there.
4. Never switch back.

Details: [Router, section 11](docs/04-router.md#11-multi-turn-conversations) and [the switching math](docs/02-cost-model.md#switching-models-inside-a-conversation)

## First Step (Phase 0)

Choose one type of traffic and two models, then run four simple tests:

| Test | What it tells us |
|---|---|
| Always use the large model | The cost and quality we have to beat |
| Large model with low reasoning effort | Whether one setting saves enough by itself |
| Always use the small model | How often the cheap model is good enough |
| Pick small or large at random | Whether a smart router is better than luck |

If these leave little room for improvement, we don't build a smart router.

How to run them: [phase0/README.md](phase0/README.md). Details: [Roadmap, Phase 0](docs/08-roadmap.md#phase-0-foundations)

## Problem

Sending every user request to a large, frontier LLM causes API costs and latency to grow quickly. Many requests are either semantically similar to ones already answered or simple enough to be handled reliably by a smaller, faster, cheaper model.

## Planned Architecture

The gateway sits between callers and LLM providers, choosing the cheapest path capable of answering each request accurately:

```mermaid
flowchart LR
    Q["Incoming Query"] --> C{"Semantic Cache Hit?"}
    C -- Yes --> R["Return Response"]
    C -- No --> RT["Model Router"]
    RT -- Easy --> S["Small Model"]
    RT -- Hard --> L["Large Model"]
    S --> CF{"High Confidence?"}
    CF -- Yes --> CS["Store in Cache"]
    CF -- No --> L
    L --> CS
    CS --> R
```

## Core Components

- **Semantic Cache:** Detects incoming queries that are semantically close to previously answered ones and serves cached responses to skip redundant LLM calls.
- **Model Router:** Estimates query difficulty and sends straightforward requests to a small, low-cost model while routing harder requests directly to a larger model.
- **Confidence-Based Fallback:** Evaluates the small model's response confidence and escalates low-confidence outputs to a larger model to protect answer quality.
- **Benchmark & Evaluation:** Compares each technique with the simple tests in [Phase 0](#first-step-phase-0).

## Evaluation Metric

- **Primary metric:** Cost per correct answer, at equal quality to always calling the large model.
- **Supporting metrics to track:** End-to-end latency, semantic cache hit rate, router accuracy, and fallback rate.

## Roadmap

- [ ] Define the benchmark dataset and quality rubric
- [ ] Run the four simple tests ([Phase 0](#first-step-phase-0)): 15 of 150 questions so far, about 8 more per day on the free tier
- [x] Implement the gateway and telemetry ([gateway/](gateway/README.md))
- [x] Build and test exact and semantic caching offline ([phase2/](phase2/README.md))
- [x] Connect the cache to the gateway
- [x] Check the gateway against the real Gemini API (`lab/live_proxy.py`)
- [x] Add model routing that counts the price of switching models inside a conversation
- [x] Add answer checks and fallback to the large model, only when it is likely to help
- [x] Prepare the LLMRouterBench submission (`lab/package.py`)
- [ ] Submit it, and wait for the maintainers to verify it
- [ ] Check the gateway against OpenRouter (needs a valid key)
- [ ] Compare against vLLM Semantic Router (needs a computer with about 12 GB of free memory)

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
