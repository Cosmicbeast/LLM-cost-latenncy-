"""Phase 2: does an answer cache save money without serving wrong answers? Makes no API calls.

    uv run phase2/fetch_stream.py     # once, downloads the test queries
    uv run phase2/evaluate.py --open  # about a minute

Settings were chosen on the tune queries. The final queries were used once, to measure them.
The dataset's own labels call many identical questions different, so the wrong-hit rate
comes from hits judged one by one in reviews.jsonl.
"""

import argparse
import json
import math
import statistics
import sys
import time
import tomllib
import webbrowser
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gateway"))
from cache import Cache, Embedder, cacheable, same_details

BOOTSTRAP_ROUNDS = 2000
LIVE_QUERIES = 3000


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def as_request(text: str) -> dict:
    return {"model": "any", "messages": [{"role": "user", "content": text}]}


def embed_all(embedder: Embedder, texts: list[str], saved: Path) -> np.ndarray:
    """Vectors for `texts`, kept on disk so that later runs skip this step."""
    key = np.array(texts)
    if saved.exists():
        with np.load(saved) as old:
            if np.array_equal(old["texts"], key):
                return old["vectors"]
    vectors = embedder.many(texts)
    np.savez(saved, texts=key, vectors=vectors)
    return vectors


def neighbours(vectors: np.ndarray, texts: list[str], check_details: bool, floor: float) -> list[list[tuple[int, float]]]:
    """For each query, the earlier queries at least `floor` similar, closest first."""
    found = []
    for start in range(0, len(texts), 1000):
        block = vectors[start : start + 1000] @ vectors.T
        for i, row in enumerate(block, start):
            near = np.flatnonzero(row[:i] >= floor)
            near = near[np.argsort(-row[near], kind="stable")]
            found.append([(int(j), float(row[j])) for j in near if not check_details or same_details(texts[j], texts[i])])
    return found


def replay(near: list[list[tuple[int, float]]], threshold: float) -> list[tuple[int, int, float]]:
    """Send the queries through in order, starting empty. Misses are stored. Returns (query, matched entry, similarity)."""
    stored, hits = set(), []
    for i, options in enumerate(near):
        match = next(((j, score) for j, score in options if j in stored), None)
        if match and match[1] >= threshold:
            hits.append((i, *match))
        else:
            stored.add(i)
    return hits


def wrong_rate(rows: list[dict], hits: list[tuple[int, int, float]], seed: int) -> tuple[float, float, float]:
    """Wrong hits / hits, with a 95% bootstrap interval that resamples whole topics."""
    if not hits:
        return 0.0, 0.0, 1.0
    topics: dict[int, list[int]] = {}
    for query, entry, _ in hits:
        tally = topics.setdefault(rows[query]["topic"], [0, 0])
        tally[0] += rows[query]["answer"] != rows[entry]["answer"]
        tally[1] += 1
    table = np.array(list(topics.values()))
    picks = np.random.default_rng(seed).integers(len(table), size=(BOOTSTRAP_ROUNDS, len(table)))
    sums = table[picks].sum(axis=1)
    low, high = np.quantile(sums[:, 0] / sums[:, 1], [0.025, 0.975])
    return float(table[:, 0].sum() / table[:, 1].sum()), float(low), float(high)


def sweep(rows: list[dict], vectors: np.ndarray, config: dict) -> list[dict]:
    texts = [r["prompt"] for r in rows]
    points = []
    for check in (False, True):
        near = neighbours(vectors, texts, check, min(config["thresholds"]))
        for threshold in config["thresholds"]:
            hits = replay(near, threshold)
            wrong, low, high = wrong_rate(rows, hits, config["seed"])
            points.append({"check_details": check, "threshold": threshold, "hits": len(hits),
                           "hit_rate": len(hits) / len(rows), "wrong": wrong, "low": low, "high": high})
    return points


def likely_range(wrong: int, count: int) -> tuple[float, float]:
    """Exact 95% (Clopper-Pearson) interval for a rate of `wrong` out of `count`."""
    def at_most(k, p):
        return sum(math.comb(count, i) * p**i * (1 - p) ** (count - i) for i in range(k + 1))

    def solve(k, target):
        low, high = 0.0, 1.0
        for _ in range(50):
            middle = (low + high) / 2
            low, high = (middle, high) if at_most(k, middle) > target else (low, middle)
        return low

    return (solve(wrong - 1, 0.975) if wrong else 0.0), (solve(wrong, 0.025) if wrong < count else 1.0)


def judged(rows: list[dict], hits: list[tuple[int, int, float]], reviews: list[dict]) -> dict:
    """Wrong-hit rate among the hits that were judged. They were drawn at random from all final hits at
    threshold 0.99, so whichever of them are still hits are a random sample of the current ones."""
    pairs = {(rows[entry]["prompt"], rows[query]["prompt"]) for query, entry, _ in hits}
    done = [r for r in reviews if r["split"] == "final" and (r["saved"], r["asked"]) in pairs]
    wrong = [(r["saved"], r["asked"]) for r in done if not r["same"]]
    low, high = likely_range(len(wrong), len(done)) if done else (0.0, 1.0)
    return {"reviewed": len(done), "wrong": len(wrong), "rate": len(wrong) / len(done) if done else None,
            "low": low, "high": high, "wrong_pairs": wrong}


def review_bands(reviews: list[dict]) -> list[dict]:
    """The tune judgements by similarity. They were made before the swap check existed."""
    bands = []
    for low, high in ((0.94, 0.96), (0.96, 0.98), (0.98, 0.99), (0.99, 1.01)):
        rows = [r for r in reviews if r["split"] == "tune" and low <= r["similarity"] < high]
        bands.append({"from": low, "count": len(rows), "wrong": sum(not r["same"] for r in rows)})
    return bands


def pair_results(pairs: list[dict], first: np.ndarray, second: np.ndarray, threshold: float, check: bool) -> dict:
    """How many hand-written pairs of each kind would share one answer."""
    result: dict[str, list[int]] = {}
    for pair, a, b in zip(pairs, first, second):
        tally = result.setdefault(pair["kind"], [0, 0])
        tally[0] += bool(a @ b >= threshold and (not check or same_details(pair["a"], pair["b"])))
        tally[1] += 1
    return result


def live_replay(embedder: Embedder, rows: list[dict], threshold: float) -> dict:
    """The same queries through the real Cache, embedding one at a time as live traffic would."""
    cache = Cache(embed=embedder, threshold=threshold)
    hits = 0
    hit_ms, miss_ms = [], []
    for row in rows:
        request = as_request(row["prompt"])
        start = time.perf_counter()
        hit = cache.lookup(request)
        (hit_ms if hit else miss_ms).append((time.perf_counter() - start) * 1000)
        if hit:
            hits += 1
        else:
            cache.store(request, {"answer": row["answer"]}, model="any")
    cache.close()
    both = hit_ms + miss_ms
    return {"queries": len(rows), "hits": hits, "mean_ms": statistics.fmean(both),
            "p50_ms": statistics.median(both), "p95_ms": float(np.quantile(both, 0.95))}


def call_costs(path: Path) -> dict[str, dict]:
    """Average cost and time of one model call per Phase 0 arm."""
    arms: dict[str, list] = {}
    for record in read_jsonl(path) if path.exists() else []:
        if record["status"] == "ok":
            arms.setdefault(record["arm"], []).append(record)
    return {arm: {"cost": statistics.fmean(r["cost_usd"] for r in rs),
                  "seconds": statistics.median(r["latency_s"] for r in rs), "calls": len(rs)} for arm, rs in arms.items()}


def savings(calls: dict, hit_rate: float, lookup_ms: float, usd_per_hour: float) -> dict:
    """Cost per question with the cache: every question pays for a lookup, only misses pay for a call."""
    lookup = lookup_ms / 3.6e6 * usd_per_hour
    return {arm: {"before": c["cost"], "after": c["cost"] * (1 - hit_rate) + lookup, "lookup": lookup}
            for arm, c in calls.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--open", action="store_true", help="open the dashboard in the browser")
    args = parser.parse_args()
    config = tomllib.loads((HERE / "cache.toml").read_text(encoding="utf-8"))
    data = HERE / "data"
    if not (data / "final.jsonl").exists():
        sys.exit("No test queries yet. Run: uv run phase2/fetch_stream.py")
    splits, sizes = {}, {}
    for split in ("tune", "final"):
        rows = read_jsonl(data / f"{split}.jsonl")
        splits[split] = [r for r in rows if cacheable(as_request(r["prompt"]))]
        sizes[split] = len(rows)
    pairs, reviews = read_jsonl(HERE / "pairs.jsonl"), read_jsonl(HERE / "reviews.jsonl")
    name, threshold = config["embedder"], config["threshold"]

    tune = []
    for number, candidate in enumerate(config["embedders"]):
        vectors = embed_all(Embedder(candidate), [r["prompt"] for r in splits["tune"]], data / f"tune-{number}.npz")
        tune += [{"embedder": candidate, **p} for p in sweep(splits["tune"], vectors, config)]

    embedder, rows = Embedder(name), splits["final"]
    texts = [r["prompt"] for r in rows]
    near = neighbours(embed_all(embedder, texts, data / "final-0.npz"), texts, True, min(config["thresholds"]))
    hits = replay(near, threshold)
    review = judged(rows, hits, reviews)
    labels = wrong_rate(rows, hits, config["seed"])

    # The first part again through the real Cache, one query at a time, to time it and to check the replay.
    live = live_replay(embedder, rows[:LIVE_QUERIES], threshold)
    expected = sum(query < LIVE_QUERIES for query, _, _ in hits)
    if abs(live["hits"] - expected) > 0.01 * expected:
        sys.exit(f"The real cache gave {live['hits']} hits, the replay {expected}. Results not written.")

    first, second = (embedder.many([p[side] for p in pairs]) for side in "ab")
    hit_rate = len(hits) / sizes["final"]
    calls = call_costs(HERE / config["phase0_results"])
    results = {
        "embedder": name, "threshold": threshold, "budget": config["max_wrong_hit_rate"],
        "queries": sizes["final"], "never_cached": sizes["final"] - len(rows), "hits": len(hits), "hit_rate": hit_rate,
        "review": review, "within_budget": review["high"] <= config["max_wrong_hit_rate"],
        "dataset_label_wrong_rate": labels, "review_bands": review_bands(reviews),
        "pairs": {"without_checks": pair_results(pairs, first, second, threshold, False),
                  "with_checks": pair_results(pairs, first, second, threshold, True)},
        "live": live, "calls": calls, "cpu_usd_per_hour": config["cpu_usd_per_hour"],
        "savings": savings(calls, hit_rate, live["mean_ms"], config["cpu_usd_per_hour"]), "tune": tune,
    }
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8", newline="\n")
    page = out / "dashboard.html"
    text = json.dumps(results, ensure_ascii=False).replace("<", "\\u003c")
    template = (HERE / "dashboard_template.html").read_text(encoding="utf-8")
    page.write_text(template.replace("__DATA__", text), encoding="utf-8", newline="\n")
    print(render(results))
    print(f"\nDashboard: {page}")
    if args.open:
        webbrowser.open(page.as_uri())


def render(r: dict) -> str:
    review, live = r["review"], r["live"]
    verdict = "inside" if r["within_budget"] else "NOT shown to be inside"
    lines = [
        f"{r['embedder']}, threshold {r['threshold']}, with number, negation and swap checks",
        f"Hits: {r['hits']} of {r['queries']} queries ({r['hit_rate']:.1%}); {r['never_cached']} never cached (time words)",
        f"Wrong hits: {review['wrong']} of {review['reviewed']} judged (95% interval {review['low']:.1%} to"
        f" {review['high']:.1%}), {verdict} the {r['budget']:.0%} limit",
        f"  The dataset's own labels say {r['dataset_label_wrong_rate'][0]:.1%}",
        f"Lookup: {live['p50_ms']:.1f} ms typical, {live['p95_ms']:.1f} ms p95, on this computer",
    ]
    for arm, cost in r["savings"].items():
        lines.append(f"Phase 0 arm {arm}: ${cost['before']:.5f} -> ${cost['after']:.5f} per question"
                     f" ({cost['after'] / cost['before'] - 1:+.1%})")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
