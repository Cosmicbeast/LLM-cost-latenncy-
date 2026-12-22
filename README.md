# LLM Cost & Latency Optimizer

A planned gateway that reduces LLM API cost and response latency by combining **semantic caching**, **model routing**, and **confidence-based fallback**—without sacrificing output quality.

> **Status:** Early planning / initial repository setup. No implementation or benchmark results exist in this repository yet.

## Research Question

> When do caching, routing and fallback still save money once prefix caching is on, and how much does each layer add?

Existing projects already offer these features. The aim here is to measure them together, fairly, rather than to claim a new kind of gateway. A result showing that a layer does not help is still a useful result.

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
- **Benchmark & Evaluation:** Measures gateway decisions against a baseline that sends every query directly to the large model.

## Evaluation Metric

- **Primary metric:** Cost reduction at equal quality on a benchmark (compared against always calling the large model).
- **Supporting metrics to track:** End-to-end latency, semantic cache hit rate, router accuracy, and fallback rate.

## Roadmap

- [ ] Define the benchmark dataset and quality rubric
- [ ] Measure the simple baselines first: always-large, always-large at low effort, always-small, and a random split
- [ ] Implement the gateway and telemetry
- [ ] Add exact and semantic caching for repeated and near-duplicate queries
- [ ] Add model routing, choosing a model per conversation rather than per message
- [ ] Add confidence scoring and fallback to the large model
- [ ] Compare against vLLM Semantic Router, then publish reproducible benchmark results

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
