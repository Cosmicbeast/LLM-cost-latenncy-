"""Issues 8, 10 and 11: a made-up world of questions whose true answers we know, over 60 days. Makes no model calls.

    uv run lab/prove_reuse.py

Uses the real cache and the real embedding model. Some answers change over time, and many questions look alike
but mean something else. The world does not use the word lists of the cache.
"""

import json
import random
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from runs import HERE
from cache import Cache, Embedder
from engine.reuse import Reuse

RESULT = HERE / "results" / "reuse.json"
VECTORS = HERE / "data" / "world.npz"
DAYS, QUESTIONS = 60, 12_000
PLACES = "France Finland Japan Jordan Brazil Belgium India Indonesia Kenya Korea Mexico Morocco Norway Nepal Peru Poland Spain Sweden Turkey Tunisia".split()
THINGS = ["laptop", "phone", "printer", "router", "tablet", "camera", "monitor", "keyboard", "speaker", "washing machine"]
UNITS = [("miles", "kilometers"), ("pounds", "kilograms"), ("euros", "dollars"), ("celsius", "fahrenheit"), ("inches", "centimeters")]
NUMBERS = ["2", "3", "5", "10", "12", "20", "50", "100"]
# Each group holds questions that look alike. Each line is one meaning, with several ways to ask it.
GROUPS = [
    (PLACES, [["what is the capital of {}", "what's the capital of {}", "which city is the capital of {}", "capital of {}"],
              ["what is the largest city of {}", "what's the largest city in {}", "largest city of {}"]]),
    (PLACES, [["who is the president of {}", "who's the president of {}", "name the president of {}"],
              ["who is the prime minister of {}", "who's the prime minister of {}"]]),
    (PLACES, [["do I need a visa for {}", "do I need a visa to visit {}", "is a visa needed for {}"],
              ["do I need a vaccine for {}", "do I need a vaccine to visit {}"]]),
    (PLACES, [["how much does a visa for {} cost", "what does a visa for {} cost", "cost of a visa for {}"],
              ["how long does a visa for {} take", "how long does it take to get a visa for {}"]]),
    (THINGS, [["how do I turn on my {}", "how to turn on my {}", "how can I turn on my {}"],
              ["how do I turn off my {}", "how to turn off my {}", "how can I turn off my {}"],
              ["how do I reset my {}", "how to reset my {}", "how can I reset my {}"]]),
    (THINGS, [["what is the cheapest {} you sell", "what's the cheapest {} you sell", "which is the cheapest {} you sell"],
              ["what is the most expensive {} you sell", "what's the most expensive {} you sell"]]),
    (THINGS, [["can I return a {} without a receipt", "can I return my {} without a receipt", "is it possible to return a {} without a receipt"],
              ["can I return a {} with a receipt", "can I return my {} with a receipt"],
              ["can I exchange a {} without a receipt", "can I exchange my {} without a receipt"]]),
    (THINGS, [["is the {} in stock", "is the {} in stock right away", "do you have the {} in stock"],
              ["is the {} on sale", "do you have the {} on sale"]]),
    ([f"{n} {a} to {b}" for n in NUMBERS for a, b in UNITS] + [f"{n} {b} to {a}" for n in NUMBERS for a, b in UNITS],
     [["convert {}", "please convert {}", "can you convert {}", "how do I convert {}"]]),
]
# How often the answers of a meaning change. Drawn at random, so the words give nothing away.
SPEEDS = [(0.6, 1 / 2000), (0.25, 1 / 20), (0.15, 1 / 2)]


class World:
    def __init__(self, seed: int):
        rng = random.Random(seed)
        self.meanings = [(ways, x) for things, group in GROUPS for ways in group for x in things]
        speed = {id(ways): rng.choices([s for _, s in SPEEDS], [p for p, _ in SPEEDS])[0] for _, g in GROUPS for ways in g}
        self.changes = []
        for ways, _ in self.meanings:
            times, now = [], 0.0
            while (now := now + rng.expovariate(speed[id(ways)])) < DAYS:
                times.append(now)
            self.changes.append(times)
        order = list(range(len(self.meanings)))
        rng.shuffle(order)
        weights = [1 / (order[i] + 3) for i in range(len(order))]
        picks = rng.choices(range(len(order)), weights, k=QUESTIONS)
        self.stream = [(DAYS * i / QUESTIONS, m, rng.choice(self.meanings[m][0]).format(self.meanings[m][1])) for i, m in enumerate(picks)]

    def truth(self, meaning: int, day: float) -> str:
        return f"{meaning} v{np.searchsorted(self.changes[meaning], day)}"


def texts() -> list[str]:
    return sorted({way.format(x) for things, group in GROUPS for ways in group for x in things for way in ways})


def run(policy: str, seed: int, ttl_days: float = 1e9, planted: float = 0.0, checks: bool = True) -> dict:
    with np.load(VECTORS) as saved:
        vectors = dict(zip(saved["texts"].tolist(), saved["vectors"]))
    world, rng, now = World(seed), random.Random(seed + 1), [0.0]
    cache = Cache(embed=vectors.__getitem__, threshold=0.99, check_details=checks, ttl_s=1e12, clock=lambda: now[0] * 86400)
    reuse = Reuse(cache, lambda a, b, q: a["text"] == b["text"], audit=0.05, rng=random.Random(seed + 2))
    served = different = stale = planted_served = 0
    risky, found = set(), set()
    for day, meaning, text in world.stream:
        now[0] = day
        request, truth = {"model": "m", "messages": [{"role": "user", "content": text}]}, world.truth(meaning, day)
        look = None
        if policy == "ours":
            look = reuse.look(request)
            hit = look.hit if look.action == "serve" else None
        else:  # a fixed similarity threshold and a fixed time limit
            hit = cache.lookup(request, threshold=float(policy))
            hit = hit if hit and hit.age_s <= ttl_days * 86400 else None
        if hit:
            served += 1
            saved = hit.response["text"]
            if saved != truth:
                if saved.startswith("wrong"):
                    planted_served += 1
                elif saved.split()[0] != truth.split()[0]:
                    different += 1
                else:
                    stale += 1
            continue
        if look and look.hit:
            if look.hit.response["text"].startswith("wrong"):
                found.add(look.hit.response["text"])
            reuse.learn(look, look.hit.response, {"text": truth})
        answer = truth
        if rng.random() < planted:
            answer = f"wrong {len(risky)}"
            risky.add(answer)
        cache.store(request, {"text": answer}, "m")
    wrong = different + stale + planted_served
    return {"served": served, "share": served / QUESTIONS, "different": different, "stale": stale, "planted": len(risky),
            "planted_found": len(found), "planted_served": planted_served, "wrong_rate": wrong / max(served, 1),
            "different_rate": different / max(served, 1), "stale_rate": stale / max(served, 1), "report": reuse.report()}


def average(rows: list[dict], key: str) -> float:
    return float(np.mean([r[key] for r in rows]))


def main() -> dict:
    if not VECTORS.exists():
        VECTORS.parent.mkdir(exist_ok=True)
        every = texts()
        np.savez(VECTORS, texts=np.array(every), vectors=Embedder("BAAI/bge-small-en-v1.5").many(every))
    seeds, limits = range(4), [0.02, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3, 6, 12]
    with ProcessPoolExecutor(8) as pool:
        ours = [pool.submit(run, "ours", s) for s in seeds]
        loose = [pool.submit(run, "0.90", s) for s in seeds]
        plain = [pool.submit(run, "0.95", s, checks=False) for s in seeds]
        strict = {t: [pool.submit(run, "0.99", s, t) for s in seeds] for t in limits}
        dirty = [pool.submit(run, "ours", s, planted=0.03) for s in seeds]
        ours, loose, plain, dirty = ([j.result() for j in jobs] for jobs in (ours, loose, plain, dirty))
        strict = {t: [j.result() for j in jobs] for t, jobs in strict.items()}
    # A fixed time limit, set so that it saves exactly as much as ours. Interpolated between the limits tried.
    shares, stales = ([average(strict[t], k) for t in limits] for k in ("share", "stale_rate"))
    same_savings = float(np.interp(average(ours, "share"), shares, stales))
    budget = ours[0]["report"]["max_risk"]
    covered = [r["report"]["error_low"] <= r["wrong_rate"] <= r["report"]["error_high"] for r in dirty]
    result = {
        "8": {"budget": budget, "ours": average(ours, "different_rate"), "worst_run": max(r["different_rate"] for r in ours),
              "similarity_only_0.95": average(plain, "different_rate"), "word_checks_at_0.90": average(loose, "different_rate"), "served": average(ours, "share"),
              "passed": max(r["different_rate"] for r in ours) <= budget},
        "10": {"stale_ours": average(ours, "stale_rate"), "stale_fixed_limit": same_savings, "served": average(ours, "share"),
               "all_wrong_ours": average(ours, "wrong_rate"), "passed": average(ours, "stale_rate") < same_savings},
        "11": {"planted": sum(r["planted"] for r in dirty), "found": sum(r["planted_found"] for r in dirty),
               "true_error": average(dirty, "wrong_rate"), "estimated_error": float(np.mean([r["report"]["error_rate"] or 0 for r in dirty])),
               "runs": [[r["wrong_rate"], r["report"]["error_low"], r["report"]["error_high"]] for r in dirty],
               "passed": all(covered) and sum(r["planted_found"] for r in dirty) > 0},
        "limits": {str(t): [a, b] for t, a, b in zip(limits, shares, stales)},
    }
    RESULT.parent.mkdir(exist_ok=True)
    RESULT.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


if __name__ == "__main__":
    for name, value in main().items():
        print(name, json.dumps(value))
