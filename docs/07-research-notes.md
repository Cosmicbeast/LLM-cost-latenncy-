# 07. Research Notes

Annotated reading list. **Verification status** says how confident I am about the details: "read" means the abstract or page content was seen during research; "memory" means it is from background knowledge and must be checked before citing. Always check against the original paper.

## Routing

| Work | Idea | Use here | Status |
|---|---|---|---|
| RouteLLM (arXiv 2406.18665) | trains routers between a strong and a weak model from preference data; open-source code and data | main router baseline and training recipe | read |
| Hybrid LLM (arXiv 2404.14618) | quality-aware router between small and large models | earlier baseline | read |
| RouterBench (arXiv 2403.12031) | benchmark with many precomputed model outcomes for evaluating routers | offline evaluation without inference cost | read |
| LLMRouterBench (arXiv 2601.07206) | larger unified routing benchmark and baselines | finds several routers do not reliably beat a simple baseline; reason for the D-rand arm (06) | read |
| Zooter (arXiv 2311.08692) | reward-model-guided routing | optional baseline | read |

## Cascades and fallback

| Work | Idea | Use here | Status |
|---|---|---|---|
| FrugalGPT (arXiv 2305.05176) | LLM cascade with a scoring function and stopping rule | origin of cascade framing | read |
| AutoMix (arXiv 2310.12963) | small model self-verifies; a POMDP-style router handles noisy verification | black-box verifier strategy | read |
| A Unified Approach to Routing and Cascading for LLMs (arXiv 2410.10347) | cascade routing, with optimality results and the claim that quality estimators are critical | theory and baseline for the combined pipeline | read |

## Semantic caching

| Work | Idea | Use here | Status |
|---|---|---|---|
| GPTCache | widely used open-source semantic cache with a global threshold | baseline | read (secondhand) |
| vCache (arXiv 2502.03771) | per-embedding learned thresholds with a user-specified error bound | adaptive threshold design | read |
| Unspent cache error budgets (arXiv 2611.02498) | *Semantic Caches for LLM Web Services Leave Their Error Budget Unspent*: finds vCache uses only 12-55% of its allowed error, and proposes Surplus, which shares risk scores across paraphrase clusters | alternative v1 cache design; wrong-hit evaluation | read (abstract; read in full before relying) |
| Reasoning contraction & stale reuse (arXiv 2610.17544) | *Many Steps into One*: shows that agent memories and caches quietly answer wrong once their facts change, and that success/failure counters detect this slowly | staleness tests, TTL and invalidation design | read (abstract; read in full before relying) |

## Self-hosted and energy-aware serving

| Work | Idea | Use here | Status |
|---|---|---|---|
| Cluster, Route, Escalate (arXiv 2606.27457) | latency-aware routing and cascading on self-hosted hardware, fitted from measured costs | closest to this project's local setting | read (snippet) |
| Pick and Spin (arXiv 2512.22402) | Kubernetes orchestration with routing and scale-to-zero | model residency and idle cost | read |
| Measured Joules, Learned Routes (arXiv 2609.23085) | routing with measured GPU energy as the objective | optional energy plugin | read |
| Sustainable LLM Inference using Context-Aware Model Switching (arXiv 2602.22261) | caching plus rule-based switching, with energy telemetry | small-scale reference | read |
| Carbon- and latency-aware routing on edge clusters (arXiv 2512.04088) | routing with benchmarked energy and runtime | batch-size trade-offs | read |

## Serving engines (context for local deployment)

| Work | Idea | Use here | Status |
|---|---|---|---|
| vLLM / PagedAttention (arXiv 2309.06180) | paged KV-cache management | the gateway sits in front of engines like this | read |
| SGLang / RadixAttention | prefix reuse via a radix tree | prefix caching is separate from semantic caching | read (secondhand) |
| Orca (OSDI 2022) | iteration-level scheduling, now usually called continuous batching | why per-request cost depends on load (02) | read |
| Fast Inference from Transformers via Speculative Decoding (arXiv 2211.17192) | a draft model proposes tokens; the target model verifies them without changing its output distribution | contrast with cascades (04) | read |
| DistServe (arXiv 2401.09670) | separates prefill and decode, and optimizes goodput under latency targets | goodput metric (06) | read |
| Splitwise (arXiv 2311.18677) | splits prefill and decode across machines | background on disaggregated serving | read |
| Megatron-LM (arXiv 1909.08053) | tensor parallelism for large transformers | background for multi-GPU large tiers | read |

## Existing systems to compare against

| System | Relevance |
|---|---|
| vLLM Semantic Router (arXiv 2603.04444) | open-source semantic routing with signals, caching and safety features |
| Microsoft Foundry Model Router | managed trained router with quality and cost modes |
| LiteLLM, Portkey | gateways with caching, routing and fallbacks |

Treat vendor blog comparisons of gateways with caution; they are often written by competing vendors.

## Questions to resolve by reading

1. Exact router definitions and training details in RouteLLM.
2. How AutoMix's verification policy is learned and what it assumes about the models.
3. What cascade routing assumes about the quality estimator, and how it was estimated in experiments.
4. How vCache gets ground truth for threshold learning, and what its error guarantee covers.
5. Which datasets the self-hosted routing papers use, and whether they are reusable here.
6. How much of a semantic cache's reported saving remains when the baseline already uses prefix caching.
7. Whether published routing and cascade results were measured under concurrent load or one request at a time.
8. Which work makes the critique in 03 that agreement with the LLM is not the same as correctness; add it to the table above once found.
