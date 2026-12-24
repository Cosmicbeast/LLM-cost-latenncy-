"""Issues 2, 3, 6 and 13 on recorded agent runs. Makes no model calls.

    uv run lab/prove_routing.py

All three pairs count equally, so a lucky pair cannot decide the result. Every prediction is for an unseen task.
"""

import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from policies import SHARES, Choice, resamples, spread
from runs import HERE, Table, load, spent, until_first_change, until_first_request
from train import unseen

PAIRS = [("gpt-4.1-mini", "claude-3.7-sonnet"), ("gpt-4.1-mini", "o4-mini"), ("o4-mini", "claude-3.7-sonnet")]
RESULT = HERE / "results" / "routing.json"


def one_pair(pair: tuple[str, str]) -> dict:
    cheap, big = pair
    table = Table(load())
    runs, groups = table.runs(cheap)
    passed = np.array([r["passed"] for r in runs], float)
    chances = {"cheap": passed, "big": table.rate(big)[groups]}
    rows, draws = np.arange(len(runs)), resamples(groups)

    first = [until_first_request(r["messages"]) for r in runs]
    later = [until_first_change(r["messages"]) for r in runs]
    seen_first, seen_later = unseen(first, chances, groups), unseen(later, chances, groups)
    start = Choice(passed, [r["cost"] for r in runs], table.rate(big), table.cost(big), np.zeros(len(runs)), groups)
    after = Choice(passed, [r["cost"] for r in runs], table.rate(big), table.cost(big), [spent(m) for m in later], groups)
    helps, wrong = seen_first["big"] - seen_first["cheap"], -seen_first["cheap"]
    helps_later = seen_later["big"] - seen_later["cheap"]

    # Easy: the cheap model passed all four tries. Sending these to the big model is wasted money.
    easy = table.rate(cheap)[groups] == 1

    def easy_sent(score, rows):
        order = rows[np.argsort(-score[rows], kind="stable")]
        at = np.round(SHARES * len(rows)).astype(int) - 1
        return 100 * ((np.cumsum(easy[order])[at] / max(easy[rows].sum(), 1)) - SHARES).mean()

    def later_gain(rows):
        budgets = np.linspace(*start.curve(helps, rows)[1][[0, -1]], 9)
        return 100 * (after.at_cost(helps_later, rows, budgets) - start.at_cost(helps, rows, budgets)).mean()

    # What our cost rule would pick, with V set on the *other* tasks so that at most 1 point is lost there.
    half = np.random.default_rng(1).permutation(groups.max() + 1)[groups] % 2 == 0
    chosen, worth = np.zeros(len(runs), bool), []
    for fit_on, use_on in ((half, ~half), (~half, half)):
        best = max(passed[fit_on].mean(), start.big_rate[fit_on].mean())
        for value in np.geomspace(0.01, 100, 60):
            pick = value * helps > start.big_cost.mean() - start.cheap_cost.mean()
            if start.outcome(pick, fit_on)[0] >= best - 0.01:
                break
        chosen[use_on] = pick[use_on]
        worth.append(value / start.big_cost.mean())
    ruled, always = start.outcome(chosen), start.outcome(np.ones(len(runs), bool))
    lookup = table.rate(big, (0, 1)) > table.rate(cheap, (0, 1))
    return {
        "pair": f"{cheap} -> {big}", "tasks": len(table.tasks),
        "cheap": start.outcome(np.zeros(len(runs), bool)), "big": always,
        "ours": ruled, "ours_share": float(chosen.mean()), "worth": worth,
        "ours_vs_big": [100 * float(ruled[0] - always[0]), *spread([100 * (start.outcome(chosen, d)[0] - start.outcome(np.ones(len(runs), bool), d)[0]) for d in draws])],
        "two_run_lookup": float(np.where(lookup, table.rate(big, (2, 3)), table.rate(cheap, (2, 3))).mean()),
        "curve": [x.tolist() for x in start.curve(helps, rows)],
        "point": {"helps": start.over_random(helps, rows), "wrong": start.over_random(wrong, rows),
                  "easy": easy_sent(helps, rows), "later": later_gain(rows)},
        "draws": {"helps": [start.over_random(helps, d) for d in draws], "wrong": [start.over_random(wrong, d) for d in draws],
                  "easy": [easy_sent(helps, d) for d in draws], "later": [later_gain(d) for d in draws]},
    }


def main() -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", "3")
    with ProcessPoolExecutor(3) as pool:
        pairs = list(pool.map(one_pair, PAIRS))
    # Draw number i holds the same tasks for every pair, so the pairs can be averaged draw by draw.
    draws = {k: np.mean([p["draws"][k] for p in pairs], axis=0) for k in pairs[0]["draws"]}
    point = {k: float(np.mean([p["point"][k] for p in pairs])) for k in draws}
    summary = {
        "helps_over_random": [point["helps"], *spread(draws["helps"])],
        "wrong_over_random": [point["wrong"], *spread(draws["wrong"])],
        "helps_over_wrong": [point["helps"] - point["wrong"], *spread(draws["helps"] - draws["wrong"])],
        "easy_sent_vs_random": [point["easy"], *spread(draws["easy"])],
        "later_over_first": [point["later"], *spread(draws["later"])],
    }
    for p in pairs:
        del p["draws"]
    result = {"summary": summary, "pairs": pairs}
    RESULT.parent.mkdir(exist_ok=True)
    RESULT.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


if __name__ == "__main__":
    result = main()
    print("Average of the three pairs, in points [95% range]")
    for name, (x, low, high) in result["summary"].items():
        print(f"  {name:22} {x:+.1f} [{low:+.1f}, {high:+.1f}]")
    for p in result["pairs"]:
        print(f"{p['pair']}: cheap {p['cheap'][0]:.1%} ${p['cheap'][1]:.3f} | big {p['big'][0]:.1%} ${p['big'][1]:.3f} | "
              f"ours {p['ours'][0]:.1%} ${p['ours'][1]:.3f} ({p['ours_share']:.0%} big; vs big {p['ours_vs_big'][0]:+.1f} "
              f"[{p['ours_vs_big'][1]:+.1f}, {p['ours_vs_big'][2]:+.1f}]) | worth {p['worth']}")
