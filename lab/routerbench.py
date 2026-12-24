"""Score our router on LLMRouterBench, a public benchmark (ACL 2026, MIT). No model calls: all answers are recorded.

    uv run lab/routerbench.py --prepare <folder with the unpacked bench-release>   # once
    uv run lab/routerbench.py            # train and score, writes lab/results/routerbench.json
    uv run lab/routerbench.py --export   # also writes lab/data/submission/decisions.csv for the public leaderboard

Data: https://huggingface.co/datasets/NPULH/LLMRouterBench (bench-release.tar.gz, 1.3 GB)
"""

import argparse
import csv
import gzip
import json
import random
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gateway"))
DATA, RESULT = HERE / "data" / "routerbench.json.gz", HERE / "results" / "routerbench.json"

# The benchmark's own rules: Performance-Cost track, five fixed splits, 70% for training.
SEEDS, TRAIN = (42, 999, 2024, 2025, 3407), 0.7
DATASETS = ("aime", "livemathbench", "gpqa", "hle", "livecodebench", "mmlupro", "swe-bench", "simpleqa", "tau2", "arenahard")
MODELS = ("claude-sonnet-4", "deepseek-v3-0324", "deepseek-v3.1-terminus", "deepseek-r1-0528", "gemini-2.5-flash", "gemini-2.5-pro",
          "gpt-5-chat", "gpt-5", "qwen3-235b-a22b-2507", "qwen3-235b-a22b-thinking-2507", "glm-4.6", "kimi-k2-0905", "intern-s1")
SPLITS = ("test", "hybrid", "v1", "test_3000", "verified")
BEST = MODELS.index("gpt-5")  # the best single model, as in the paper
WORTH = np.geomspace(0.0003, 20, 21).round(5).tolist()  # dollars per right answer; 21 settings, as many as the best published router


# --- data ---

def read(path: Path) -> tuple | None:
    d = json.loads(path.read_text(encoding="utf-8"))
    if d.get("demo") or d["dataset_name"] not in DATASETS or d["model_name"] not in MODELS or d["split"] not in SPLITS:
        return None
    text = lambda v: "" if v is None else json.dumps(v) if isinstance(v, (list, dict)) else str(v)
    rows = [(r["index"], text(r.get("prompt")), r["score"] if r.get("score") is not None else 0.0, r.get("cost") or 0.0) for r in d["records"]]
    stamp = re.search(r"(\d{8}_\d{6})\.json$", path.name)
    return d["dataset_name"], d["split"], d["model_name"], stamp[1] if stamp else "", rows


def prepare(folder: Path) -> None:
    newest: dict = {}
    with ProcessPoolExecutor(3) as pool:
        for found in pool.map(read, sorted(folder.rglob("*.json"))):
            if found and found[3] >= newest.get(found[:3], ("",))[0]:
                newest[found[:3]] = found[3:]
    questions: dict = {}
    for (dataset, split, model), (_, rows) in newest.items():
        for index, prompt, score, cost in rows:
            questions.setdefault((dataset, split, index), {"prompt": prompt, "answers": {}})["answers"][model] = (score, cost)
    out = [{"dataset": d, "split": s, "index": i, **q} for (d, s, i), q in questions.items()]
    DATA.parent.mkdir(exist_ok=True)
    with gzip.open(DATA, "wt", encoding="utf-8") as f:
        json.dump(out, f)
    print(f"{len(out):,} questions, {len(newest)} result files: {DATA}")


class Bench:
    def __init__(self):
        with gzip.open(DATA, "rt", encoding="utf-8") as f:
            rows = json.load(f)
        self.rows = sorted(rows, key=lambda r: r["dataset"])  # the order the benchmark reads its files in
        self.dataset = np.array([r["dataset"] for r in self.rows])
        self.score, self.cost = np.full((2, len(self.rows), len(MODELS)), np.nan)
        for i, r in enumerate(self.rows):
            for model, (score, cost) in r["answers"].items():
                self.score[i, MODELS.index(model)], self.cost[i, MODELS.index(model)] = score, cost

    def split(self, seed: int) -> tuple[np.ndarray, np.ndarray]:
        """Exactly the benchmark's split_by_dataset_then_prompt()."""
        rng, train, test = random.Random(seed), [], []
        for dataset in dict.fromkeys(self.dataset):
            by_prompt: dict = {}
            for i in np.flatnonzero(self.dataset == dataset):
                by_prompt.setdefault(self.rows[i]["prompt"], []).append(i)
            groups = sorted(by_prompt.values(), key=lambda g: min(self.rows[i]["index"] for i in g))
            order = list(range(len(groups)))
            rng.shuffle(order)
            cut = int(len(groups) * TRAIN)
            train += [i for g in order[:cut] for i in groups[g]]
            test += [i for g in order[cut:] for i in groups[g]]
        return np.array(train), np.array(test)

    def marks(self, test: np.ndarray, picked: np.ndarray) -> tuple[float, float]:
        """(average accuracy over the datasets, total dollars)"""
        score, cost = self.score[test, picked], self.cost[test, picked]
        names = self.dataset[test]
        each = [np.nanmean(score[names == d]) for d in DATASETS if not np.isnan(score[names == d]).all()]
        return float(np.mean(each)), float(np.nansum(cost))


# --- our router ---

def guesses(X_train, X_test, score, cost) -> tuple[np.ndarray, np.ndarray]:
    """For each test question and model: chance of a right answer, and expected dollars. Learned from the training part."""
    from sklearn.linear_model import LogisticRegression, Ridge

    right, dollars = np.full((2, X_test.shape[0], len(MODELS)), np.nan)
    for m in range(len(MODELS)):
        seen = ~np.isnan(score[:, m])
        X, s = X_train[seen], np.clip(score[seen, m], 0, 1)
        n = len(s)
        model = LogisticRegression(C=0.3, max_iter=300)
        model.fit(stack(X, X), np.r_[np.ones(n), np.zeros(n)], sample_weight=np.r_[s, 1 - s] + 1e-9)
        right[:, m] = model.predict_proba(X_test)[:, 1]
        price = Ridge(alpha=1.0).fit(X, np.log(cost[seen, m] + 1e-6))
        guess, fitted = np.exp(price.predict(X_test)), np.exp(price.predict(X))
        dollars[:, m] = guess * cost[seen, m].sum() / fitted.sum()  # averages of logs come out too low
    return right, dollars


def stack(a, b):
    from scipy.sparse import vstack

    return vstack([a, b]).tocsr()


def features(bench: Bench, train: np.ndarray):
    """The proxy's own features: the user's words (tf-idf) and the size of the request."""
    from scipy.sparse import csr_matrix, hstack

    from engine.signals import signals, words

    bags, extra = [], []
    for r in bench.rows:
        messages = [{"role": "user", "content": r["prompt"][:20_000]}]
        bags.append(words(messages)), extra.append(signals(messages)[:1])
    rows_with: dict = {}
    for i in train:
        for w in bags[i]:
            rows_with[w] = rows_with.get(w, 0) + 1
    vocabulary = sorted((w for w, n in rows_with.items() if n >= 3), key=lambda w: (-rows_with[w], w))[:3000]
    index = {w: k for k, w in enumerate(vocabulary)}
    idf = np.log((1 + len(train)) / (1 + np.array([rows_with[w] for w in vocabulary]))) + 1
    data, where = [], ([], [])
    for i, bag in enumerate(bags):
        found = {index[w]: (1 + np.log(n)) * idf[index[w]] for w, n in bag.items() if w in index}
        size = np.sqrt(sum(v * v for v in found.values())) or 1
        for k, v in found.items():
            data.append(v / size), where[0].append(i), where[1].append(k)
    extra = np.array(extra)
    extra = (extra - extra[train].mean(0)) / extra[train].std(0)
    return hstack([csr_matrix((data, where), shape=(len(bags), len(vocabulary))), csr_matrix(extra)]).tocsr()


def one_seed(seed: int) -> dict:
    bench = Bench()
    train, test = bench.split(seed)
    X = features(bench, train)
    right, dollars = guesses(X[train], X[test], bench.score[train], bench.cost[train])
    missing = np.isnan(bench.score[test])  # models without an answer for this question cannot be chosen
    picks = {}
    for worth in WORTH:
        value = np.where(missing, -np.inf, worth * right - dollars)
        picks[str(worth)] = value.argmax(1)
    singles = [bench.marks(test, np.full(len(test), m)) for m in range(len(MODELS))]
    return {"ours": {k: bench.marks(test, p) for k, p in picks.items()}, "singles": singles,
            "decisions": {k: [(seed, bench.rows[i]["dataset"], bench.rows[i]["index"], MODELS[m], bench.rows[i]["split"]) for i, m in zip(test, p)] for k, p in picks.items()}}


def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("--prepare", type=Path), args.add_argument("--export", action="store_true")
    args = args.parse_args()
    if args.prepare:
        return prepare(args.prepare)
    with ProcessPoolExecutor(3) as pool:
        runs = list(pool.map(one_seed, SEEDS))
    mean = lambda get: np.mean([get(r) for r in runs], axis=0).tolist()
    singles = {m: mean(lambda r: r["singles"][k]) for k, m in enumerate(MODELS)}
    ours = {k: mean(lambda r: r["ours"][k]) for k in runs[0]["ours"]}
    best = singles["gpt-5"]
    as_good = [c for a, c in ours.values() if a >= best[0]]
    result = {"singles": singles, "ours": ours, "gain_percent": 100 * (max(a for a, _ in ours.values()) / best[0] - 1),
              "saved_percent": 100 * (1 - min(as_good) / best[1]) if as_good else None}
    RESULT.write_text(json.dumps(result, indent=1), encoding="utf-8")
    for name, table in (("one model", singles), ("our router, by worth of a right answer", ours)):
        print(f"\n{name}")
        for k, (a, c) in table.items():
            print(f"  {k:32} {a:6.2%}  ${c:7.2f}")
    print(f"\nBest accuracy compared with GPT-5: {result['gain_percent']:+.1f}%. Saved at GPT-5's accuracy: {result['saved_percent'] and round(result['saved_percent'], 1)}%")
    if args.export:
        out = DATA.parent / "submission" / "decisions.csv"
        out.parent.mkdir(exist_ok=True)
        with out.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["config", "seed", "dataset", "index", "model", "split"])
            for r in runs:
                for config, rows in r["decisions"].items():
                    writer.writerows((config, *row) for row in rows)
        print(out)


if __name__ == "__main__":
    main()
