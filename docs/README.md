# Design Documentation

In-depth design notes for the **LLM Cost & Latency Optimizer**. The top-level README gives the overview; these files go deeper on each part.

> **Status:** planning. Everything here is a design or a hypothesis to test. Numbers in worked examples are illustrative, not measured.

| File | Topic |
|---|---|
| [01-architecture.md](01-architecture.md) | Request lifecycle, interfaces, data model, failure handling, streaming |
| [02-cost-model.md](02-cost-model.md) | Software-measured cost, break-even math for routing and fallback |
| [03-semantic-cache.md](03-semantic-cache.md) | Exact and semantic caching, thresholds, safety, invalidation |
| [04-router.md](04-router.md) | Router formulation, training data, calibration, drift |
| [05-verifier-fallback.md](05-verifier-fallback.md) | Confidence strategies, escalation policy, calibration |
| [06-evaluation.md](06-evaluation.md) | Protocol, metrics, statistics, ablations, reporting |
| [07-research-notes.md](07-research-notes.md) | Annotated reading list and how each paper informs the design |
| [08-roadmap.md](08-roadmap.md) | Phases, deliverables, exit criteria, risks |

The `detail*.md` files and `mnt_user-data_outputs_README.md` are earlier notes and drafts. Where they disagree with the numbered files, the numbered files are correct.

## Conventions

- **Tier**: a label (`small`, `mid`, `large`) assigned to a user-supplied model in config.
- **Decision record**: the structured log entry produced for every request.
- **Quality tolerance**: the maximum allowed quality drop versus the always-large baseline, fixed before experiments.
