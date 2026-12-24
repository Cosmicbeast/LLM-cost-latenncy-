"""Issues 2, 3 and 6 on TwinRouterBench: 970 agent steps, each labelled with the cheapest model tier that still
solves the task (Apache 2.0). Makes no model calls.

    uv run lab/prove_steps.py

Models are compared inside each workload. Otherwise a router would score well just by telling coding from chat.
"""

import json
from collections import Counter

import httpx2
import numpy as np
from sklearn.metrics import roc_auc_score

from policies import SHARES, resamples, spread
from runs import HERE
from train import unseen

SOURCE = "https://raw.githubusercontent.com/CommonstackAI/TwinRouterBench/8f27f0279c52edb648e5c54a2c2256e20922ad13/data/static/question_bank.jsonl"
DATA = HERE / "data" / "steps.jsonl"
RESULT = HERE / "results" / "steps.json"


def load() -> list[dict]:
    if not DATA.exists():
        DATA.parent.mkdir(exist_ok=True)
        answer = httpx2.get(SOURCE, timeout=120, follow_redirects=True)
        answer.raise_for_status()
        DATA.write_bytes(answer.content)
    return [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines() if line]


def first_request(messages: list[dict]) -> list[dict]:
    end = next((i for i, m in enumerate(messages) if m["role"] == "user"), len(messages) - 1)
    return messages[: end + 1]


def served(score: np.ndarray, hard: np.ndarray, work: np.ndarray, rows: np.ndarray) -> tuple[float, float]:
    """Points over a random split with the same share of big calls: steps served well enough, and easy steps sent
    to the big model. Average of all shares, with every workload weighted by its number of steps."""
    good = easy = 0.0
    for w in np.unique(work[rows]):
        mine = rows[work[rows] == w]
        need = hard[mine][np.argsort(-score[mine], kind="stable")]
        at = np.round(SHARES * len(mine)).astype(int)
        big = np.r_[0, np.cumsum(need)][at]  # hard steps that got the big model
        good += (big - SHARES * need.sum()).mean()
        easy += ((at - big) - SHARES * (~need).sum()).mean()
    return 100 * good / len(rows), 100 * easy / max((~hard[rows]).sum(), 1)


def main() -> dict:
    steps = load()
    hard = np.array([s["target_tier_id"] > 0 for s in steps])
    names = sorted({s["benchmark"] for s in steps})
    work = np.array([names.index(s["benchmark"]) for s in steps])
    ids = {t: i for i, t in enumerate(sorted({(s["benchmark"], s["instance_id"]) for s in steps}))}
    groups = np.array([ids[s["benchmark"], s["instance_id"]] for s in steps])
    rows, draws = np.arange(len(steps)), resamples(groups)

    needs = {"hard": hard.astype(float)}
    full = unseen([s["messages"] for s in steps], needs, groups)["hard"]
    prompt = unseen([first_request(s["messages"]) for s in steps], needs, groups)["hard"]
    ours, only = served(full, hard, work, rows), served(prompt, hard, work, rows)
    many = [(served(full, hard, work, d), served(prompt, hard, work, d)) for d in draws]
    result = {
        "steps": len(steps), "tasks": len(ids), "easy": float((~hard).mean()),
        "workloads": {names[w]: {"steps": int(n), "auc": float(roc_auc_score(hard[work == w], full[work == w])) if len(set(hard[work == w])) > 1 else None}
                      for w, n in Counter(work.tolist()).items()},
        "over_random": [ours[0], *spread([a[0] for a, _ in many])],
        "over_prompt_only": [ours[0] - only[0], *spread([a[0] - b[0] for a, b in many])],
        "easy_sent_vs_random": [ours[1], *spread([a[1] for a, _ in many])],
    }
    RESULT.parent.mkdir(exist_ok=True)
    RESULT.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


if __name__ == "__main__":
    for name, value in main().items():
        print(name, value)
