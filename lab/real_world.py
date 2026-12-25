"""150 real-world tasks: GPT-5 for everything (before) against our router (after). No model calls: answers and costs are recorded.

    uv run lab/real_world.py
    uv run lab/real_world.py --seeds 1 2 3 4 5   # other random splits; prints them and saves nothing

50 tasks each from SWE-bench (GitHub issues), tau2 (customer service) and Arena-Hard (prompts from real users), as recorded by
LLMRouterBench. The router never saw these tasks. How much a right answer is worth is chosen on its training tasks alone:
the cheapest setting that is at least as accurate as GPT-5 there. A model that is expected to cost more than GPT-5 is never picked.
"""

import argparse
import json
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from routerbench import BEST, HERE, MODELS, SEEDS, WORTH, Bench, features, guesses

KINDS = {"swe-bench": "GitHub issue", "tau2": "Customer service", "arenahard": "Real user prompt"}
EACH, SHOWN, FOLDS = 50, SEEDS[0], 4
RESULT = HERE / "results" / "real_world.json"


def pick(bench: Bench, X, train: np.ndarray, test: np.ndarray, worths: list[float]) -> list[np.ndarray]:
    right, dollars = guesses(X[train], X[test], bench.score[train], bench.cost[train])
    # GPT-5 itself always stays allowed, so there is always a choice.
    barred = np.isnan(bench.score[test]) | (dollars > dollars[:, [BEST]])
    return [np.where(barred, -np.inf, w * right - dollars).argmax(1) for w in worths]


def accuracy(bench: Bench, rows: np.ndarray, picked: np.ndarray) -> float:
    """Every kind of task counts equally."""
    score = bench.score[rows, picked]
    return float(np.mean([score[bench.dataset[rows] == k].mean() for k in KINDS]))


def one_seed(seed: int) -> dict:
    bench, rng = Bench(), np.random.default_rng(seed)
    train, test = bench.split(seed)
    # Every training task is predicted once by a router that has not seen it. The same prompt never lands on both sides.
    names: dict[str, int] = {}
    group = np.array([names.setdefault(bench.rows[i]["prompt"], len(names)) for i in train])
    fold, ours = rng.permutation(len(names))[group] % FOLDS, np.isin(bench.dataset[train], list(KINDS))
    parts = [(train[fold != f], train[(fold == f) & ours]) for f in range(FOLDS)]
    tune_on = np.concatenate([use_on for _, use_on in parts])
    goal = accuracy(bench, tune_on, np.full(len(tune_on), BEST))
    picks = [np.concatenate(p) for p in zip(*(pick(bench, features(bench, fit_on), fit_on, use_on, WORTH) for fit_on, use_on in parts))]
    worth = next((w for w, p in zip(WORTH, picks) if accuracy(bench, tune_on, p) >= goal), WORTH[-1])

    test = test[np.isin(bench.dataset[test], list(KINDS))]
    return {"seed": seed, "worth": worth, "test": test, "picked": pick(bench, features(bench, train), train, test, [worth])[0]}


def compare(bench: Bench, rows: np.ndarray, picked: np.ndarray) -> dict:
    gpt5 = np.full(len(rows), BEST)
    before, after = bench.cost[rows, gpt5], bench.cost[rows, picked]
    # A cost of 0 is a failed call. Its answer counts as recorded, but neither side's cost is added up.
    priced = (before > 0) & (after > 0)
    before, after = np.where(priced, before, 0), np.where(priced, after, 0)
    gap = bench.score[rows, picked] - bench.score[rows, gpt5]
    draws = np.random.default_rng(0).integers(0, len(rows), (4000, len(rows)))
    return {"tasks": len(rows), "priced": int(priced.sum()), "before_usd": float(before.sum() / priced.sum()), "after_usd": float(after.sum() / priced.sum()), "saved": float(1 - after.sum() / before.sum()),
            "saved_range": np.percentile(1 - after[draws].sum(1) / before[draws].sum(1), [2.5, 97.5]).tolist(),
            "before_right": float(bench.score[rows, gpt5].mean()), "after_right": float(bench.score[rows, picked].mean()),
            "points": 100 * float(gap.mean()), "points_range": np.percentile(100 * gap[draws].mean(1), [2.5, 97.5]).tolist()}


def title(prompt: str) -> str:
    text = prompt.split("<issue>", 1)[-1]
    return re.sub(r"\s+", " ", re.sub(r"<!--.*?-->", " ", text, flags=re.S)).strip()[:240]


def line(name: str, c: dict) -> None:
    print(f"{name:18} {c['tasks']:4} tasks  ${c['before_usd']:.4f} -> ${c['after_usd']:.4f}  saved {c['saved']:.0%} [{c['saved_range'][0]:.0%} to {c['saved_range'][1]:.0%}]"
          f"  right {c['before_right']:.1%} -> {c['after_right']:.1%}  {c['points']:+.1f} points [{c['points_range'][0]:+.1f} to {c['points_range'][1]:+.1f}]")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+")
    seeds = parser.parse_args().seeds
    with ProcessPoolExecutor(3) as pool:
        runs = list(pool.map(one_seed, seeds or SEEDS))
    if seeds:
        bench, found = Bench(), []
        for r in runs:
            found.append(compare(bench, r["test"], r["picked"]))
            line(f"split {r['seed']}, {r['worth']}", found[-1])
        for k, name in KINDS.items():
            parts = [compare(bench, r["test"][m], r["picked"][m]) for r in runs for m in [bench.dataset[r["test"]] == k]]
            print(f"{name:18} average saved {np.mean([p['saved'] for p in parts]):.0%}, {np.mean([p['points'] for p in parts]):+.1f} points")
        return print(f"Average            saved {np.mean([c['saved'] for c in found]):.0%}, {np.mean([c['points'] for c in found]):+.1f} points")
    bench, shown = Bench(), next(r for r in runs if r["seed"] == SHOWN)
    rng, rows, picked = np.random.default_rng(0), [], []
    for kind in KINDS:
        mine = rng.choice(np.flatnonzero(bench.dataset[shown["test"]] == kind), EACH, replace=False)
        rows += shown["test"][mine].tolist()
        picked += shown["picked"][mine].tolist()
    rows, picked = np.array(rows), np.array(picked)
    result = {
        "all": compare(bench, rows, picked),
        "kinds": {name: compare(bench, rows[bench.dataset[rows] == k], picked[bench.dataset[rows] == k]) for k, name in KINDS.items()},
        "all_unseen_tasks_by_seed": [{"seed": r["seed"], "worth": r["worth"], **compare(bench, r["test"], r["picked"])} for r in runs],
        "models": {MODELS[m]: int(n) for m, n in zip(*np.unique(picked, return_counts=True))},
        "questions": [{"kind": KINDS[bench.dataset[i]], "question": title(bench.rows[i]["prompt"]), "model": MODELS[m],
                       "before_usd": bench.cost[i, BEST] or None, "after_usd": bench.cost[i, m] or None, "before_right": bench.score[i, BEST], "after_right": bench.score[i, m]}
                      for i, m in (pair for one_of_each in zip(*np.split(np.c_[rows, picked], len(KINDS))) for pair in one_of_each)],
    }
    RESULT.write_text(json.dumps(result, indent=1), encoding="utf-8")
    line("150 tasks", result["all"])
    for name, c in result["kinds"].items():
        line(name, c)
    for c in result["all_unseen_tasks_by_seed"]:
        line(f"split {c['seed']}, {c['worth']}", c)
    print(result["models"])


if __name__ == "__main__":
    main()
