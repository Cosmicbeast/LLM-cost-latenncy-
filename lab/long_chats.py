"""Issue 1 in more detail: how much does pricing a switch save when chats start with a long text? Simulation, 1 minute.

    uv run lab/long_chats.py
"""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from prove_proxy import play
from runs import HERE

STARTS, SHARE = (0, 10_000, 40_000), 0.8  # Gemini Flash-Lite discounted about 80% of a repeated prefix (lab/live_chat.py)
WORTH = (0.5, 1, 2, 3, 5, 8, 12, 20, 40)


def dollars_at(right: float, plays: list) -> float | None:
    """Cheapest way to reach this share of right answers, mixing two neighbouring settings if needed."""
    found = [c for r, c in plays if r >= right]
    for r1, c1 in plays:
        for r2, c2 in plays:
            if r1 < right <= r2:
                found.append(c1 + (c2 - c1) * (right - r1) / (r2 - r1))
    return min(found, default=None)


def main() -> None:
    jobs = [("big", 1, s) for s in STARTS] + [(way, w, s) for way in ("priced", "unpriced") for w in WORTH for s in STARTS]
    with ProcessPoolExecutor(6) as pool:
        done = dict(zip(jobs, pool.map(play, *zip(*[(way, w, s, SHARE, 16) for way, w, s in jobs]))))
    result = {}
    for s in STARTS:
        big = done["big", 1, s]
        ways = {way: [done[way, w, s] for w in WORTH] for way in ("priced", "unpriced")}
        result[s] = {"big": big, **ways, "at": {}}
        for lost in (0.01, 0.03, 0.05):
            a, b = (dollars_at(big[0] - lost, ways[way]) for way in ("priced", "unpriced"))
            result[s]["at"][lost] = [a, b]
            print(f"start {s:6}  big ${big[1]:.4f}  {lost:.0%} fewer right answers: ours ${a:.4f}, ignoring the discount ${b:.4f}  ({1 - a / b:+.1%}, {1 - a / big[1]:+.0%} compared with big)")
    (HERE / "results" / "long_chats.json").write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
