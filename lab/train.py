"""Train the per-task estimator on recorded runs, and predict on tasks it has not seen.

    uv run lab/train.py      # writes gateway/engine/estimator.json
"""

import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from runs import HERE, Table, load, until_first_change, until_first_request
from engine.estimate import Estimator
from engine.signals import NAMES, signals, words

OUT = HERE.parent / "gateway" / "engine" / "estimator.json"
MAX_WORDS, MIN_ROWS, STRENGTH = 3000, 3, 0.3


def fit(histories: list[list[dict]], chances: dict[str, np.ndarray], weight: np.ndarray | None = None) -> Estimator:
    """`chances`: for each model, how often it passed the task of each row (0 to 1)."""
    counts = [words(h) for h in histories]
    rows_with: dict[str, int] = {}
    for count in counts:
        for word in count:
            rows_with[word] = rows_with.get(word, 0) + 1
    vocabulary = sorted((w for w, n in rows_with.items() if n >= MIN_ROWS), key=lambda w: (-rows_with[w], w))[:MAX_WORDS]
    extra = np.array([signals(h) for h in histories])
    scale = extra.std(axis=0)
    data = {
        "words": vocabulary, "idf": [float(np.log((1 + len(counts)) / (1 + rows_with[w])) + 1) for w in vocabulary],
        "signals": NAMES, "mean": extra.mean(axis=0).tolist(), "scale": np.where(scale > 0, scale, 1).tolist(), "heads": {},
    }
    X = matrix(Estimator(data), histories)
    base = np.ones(len(X)) if weight is None else weight
    for name, chance in chances.items():
        # Each row counts once as a pass and once as a fail, weighted by how often each happened.
        model = LogisticRegression(C=STRENGTH, max_iter=500)
        model.fit(np.vstack([X, X]), np.r_[np.ones(len(X)), np.zeros(len(X))], sample_weight=np.r_[chance, 1 - chance] * np.r_[base, base] + 1e-9)
        w = model.coef_[0]
        data["heads"][name] = {"bias": float(model.intercept_[0]), "words": w[: len(vocabulary)].tolist(), "signals": w[len(vocabulary) :].tolist()}
    return Estimator(data)


def matrix(estimator: Estimator, histories: list[list[dict]]) -> np.ndarray:
    X = np.zeros((len(histories), len(estimator.index) + len(NAMES)))
    for row, history in zip(X, histories):
        bag, extra = estimator.features(history)
        row[list(bag)] = list(bag.values())
        row[len(estimator.index) :] = extra
    return X


def unseen(histories, chances, groups, repeats: int = 3, folds: int = 5) -> dict[str, np.ndarray]:
    """Predictions for each row from an estimator that never saw any run of the same task."""
    out = {name: np.zeros(len(histories)) for name in chances}
    for seed in range(repeats):
        shuffled = np.random.default_rng(seed).permutation(groups.max() + 1)[groups]
        for train, test in GroupKFold(folds).split(histories, groups=shuffled):
            estimator = fit([histories[i] for i in train], {n: c[train] for n, c in chances.items()})
            X = matrix(estimator, [histories[i] for i in test])
            for name, head in estimator.heads.items():
                score = head["bias"] + X @ np.r_[head["words"], head["signals"]]
                out[name][test] += 1 / (1 + np.exp(-score)) / repeats
    return out


def main() -> None:
    table = Table(load())
    histories, tasks = [], []
    for model in table.models:
        runs, groups = table.runs(model)
        for cut in (until_first_request, until_first_change):
            histories += [cut(r["messages"]) for r in runs]
            tasks.append(groups)
    tasks = np.concatenate(tasks)
    estimator = fit(histories, {m: table.rate(m)[tasks] for m in table.models})
    for head in estimator.heads.values():
        head["words"] = [round(w, 5) for w in head["words"]]
    OUT.write_text(json.dumps(estimator.data), encoding="utf-8")
    print(f"{len(histories):,} examples from {len(table.tasks)} tasks, {len(estimator.index):,} words, {OUT.stat().st_size / 1e6:.2f} MB: {OUT}")


if __name__ == "__main__":
    main()
