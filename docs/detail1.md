## 1. Model routing

- RouteLLM (Berkeley/Anyscale, ICLR 2025) is the closest match to your "Model Router" bullet. It trains routers that choose between a stronger and a weaker LLM at inference, using human preference data plus data augmentation, and reports over 2x cost reduction at 95% of GPT-4 performance. The routers were trained on public Chatbot Arena data, with cost cuts of over 85% on MT Bench, 45% on MMLU and 35% on GSM8K at 95% of GPT-4 performance versus the baseline. The code and preference data are open-sourced at github.com/lm-sys/RouteLLM. It is the best starting point for your baseline router.
- Hybrid LLM (Ding et al., arXiv:2404.14618, ICLR 2024) is a precursor. It uses a BERT-style encoder router trained on synthetic preference labels.
- Zooter (Lu et al., arXiv:2311.08692) is also a precursor. Its routing labels come from reward models, which can inherit biases from their training data.

## 2. Confidence-based fallback and cascades

This is the part of your design with the least settled engineering.

- FrugalGPT (Chen, Zaharia, Zou, 2023) is the original cascade. It queries LLMs in sequence, using a judge to assess each response, until an answer meets a quality bar.
- AutoMix (Madaan et al., CMU/Google) is the closest match to your "high confidence?" diamond. The small model generates an answer, verifies it itself, and a POMDP-based router uses that noisy self-verification to decide whether to escalate. It works with black-box LLMs, with no access to weights or logits, and reports up to 89% better incremental benefit per cost. Code is at github.com/automix-llm/automix.
- Cascade Routing (Dekoninck et al., ETH Zurich, ICML 2025) is the most important theory paper for your architecture. It unifies single-shot routing and multi-step cascading using ex-ante and post-hoc quality estimators, deciding both the initial model and when to escalate until an answer has sufficient quality. It proves optimality and reports gains of up to 8% on RouterBench and 14% on SWE-Bench. Its main conclusion applies directly to you: good quality estimators are the critical factor for success. Code is at github.com/eth-sri/cascade-routing.

Your flowchart (route first, then escalate on low confidence) is effectively cascade routing, so you can cite and compare against that paper directly.

## 3. Semantic caching

- GPTCache is the long-standing baseline. It is the most widely adopted open-source implementation, and it and its industry variants use one global similarity threshold.
- vCache (Berkeley, ICLR 2026) is the key paper. It argues static thresholds give no formal correctness guarantees, produce unpredictable error rates and leave hit rate on the table. It learns a threshold per cached prompt online, and reports up to 12.5x higher cache hit rate and 26x lower error rate than static-threshold baselines. You specify a maximum error rate, and the system maximizes hits subject to that bound. Code is at github.com/vcache-project/vCache.
- Newer follow-ups and critiques (late 2026):
  - *Semantic Caches for LLM Web Services Leave Their Error Budget Unspent* (arXiv:2611.02498) argues existing semantic caches (including vCache) leave their error budget unspent (realizing only 12–55% of the permitted error) and still send reusable queries to the LLM.
  - *Many Steps into One: Reasoning Contraction and the Limits of Safe Memory Reuse for LLM Agents* (arXiv:2610.17544) analyzes stale memory reuse when underlying facts change and compares against vCache-style caches, highlighting the distinction between disagreement with the LLM and error against gold answers. That has direct consequences for your "equal quality" metric.
  - I only saw these through snippets, so read them in full before relying on them.

## 4. Existing working systems

### Routers and routing frameworks

- vLLM Semantic Router is open source. It is a signal-driven routing framework that composes signals through Boolean rules and routes across vLLM, OpenAI, Anthropic, Azure, Bedrock, Gemini and Vertex backends. It also includes PII detection, jailbreak guarding and similarity caching. It is the closest open-source relative of your whole project.
- Microsoft Foundry Model Router is a commercial managed router. It is a trained routing model, not rule-based dispatch, with Balanced, Cost and Quality modes. It estimates how well each model would answer a prompt, then picks one per your mode, and supports session affinity to stay on the previous model when its prompt cache is likely still warm. That last point is an interesting interaction between routing and caching.

### Gateways

- LiteLLM is a Python proxy. It supports semantic caching via Redis or Qdrant, plus latency-based and cost-optimized routing. It adds roughly 8ms of overhead per request, per one comparison (verify on your own setup and load).
- Portkey (MIT-licensed gateway, with caching, fallbacks and load balancing), Bifrost, Kong AI Gateway and Cloudflare AI Gateway also exist.
- Caveat: several of the gateway comparisons I found are written by a vendor's own team (Bifrost's), so treat their latency numbers as claims, not benchmarks.

### Benchmarks

- RouterBench is the standard routing benchmark. It has over 405k inference outcomes from representative LLMs, so you can test routers without running inference. Code and data are at github.com/withmartian/routerbench.
- LLMRouterBench (Shanghai AI Lab, 2026) is newer. It is a large benchmark and unified framework with 10 routing baselines and over 400K instances (across 21 datasets and 33 models). It also reports that many routing methods perform similarly.

## 5. Gaps your project could fill

This is my analysis, not something the papers say outright.

- The combination itself is not new. vLLM Semantic Router has shipped semantic caching, model selection and escalation, and cascadeflow does small-first escalation with quality checks. What I have not found is a published joint evaluation of cache, router and fallback that attributes cost, latency and quality to each layer with prefix caching on. That measurement is the gap to aim for (searched December 2026; absence from a search is not proof).
- Fallback latency is rarely measured. Escalating after the small model answers means paying the small model's latency, then the large model's. Most cascade papers focus on cost. Your plan to track latency and fallback rate could show where cascading loses to direct routing.
- "Equal quality" is the hard part. Both the cascade-routing paper and the vCache critique say the quality estimator is the weak link. Decide early how you judge quality (gold labels, LLM-as-judge, or tests) and what error tolerance you allow.
- Cache correctness is a real risk. A wrong cache hit can erase the savings. Consider vCache-style bounds, and consider excluding or flagging prompts where a cached answer is unsafe, such as time-sensitive or user-specific ones.
- Order of layers is an open design choice. You have cache then router. You could also try router signals feeding the cache threshold (stricter caching for hard queries).

## Suggested next steps

1. Read RouteLLM, Cascade Routing and vCache first, in that order.
2. Use RouterBench for the router and fallback evaluation, since it avoids paying for inference.
3. Use vCache's released benchmarks for the cache evaluation.
4. Use RouteLLM, AutoMix and vCache as your baselines.
