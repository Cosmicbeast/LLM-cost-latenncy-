"""Check our LLMRouterBench decisions and pack them for the public leaderboard. Uploads nothing.

    uv run lab/routerbench.py --export   # once, writes the decisions
    uv run lab/package.py                # writes lab/data/submission/submission.zip and issue.md

The maintainers' instructions: https://ynulihao.github.io/LLMRouterBench/?track=cost&guide=1
"""

import csv
import subprocess
import zipfile
from collections import defaultdict

from routerbench import DATA, HERE, MODELS, SEEDS, WORTH, Bench

ROOT, OUT = HERE.parent, DATA.parent / "submission"
CODE = ("lab/routerbench.py", "gateway/engine/__init__.py", "gateway/engine/signals.py", "pyproject.toml", "uv.lock", "LICENSE")
README = """# Router for LLMRouterBench, Performance-Cost track

| Item | Value |
|---|---|
| Decisions | `results/decisions.csv`: {rows:,} rows, {configs} settings, seeds {seeds} |
| Split | 70% training, 30% test, with the benchmark's split_by_dataset_then_prompt() |
| Models | all 13 of the track |
| Data | bench-release.tar.gz from https://huggingface.co/datasets/NPULH/LLMRouterBench |
| Code | `router/`, also at {commit} |

**How it works.** For every model, a logistic regression predicts the chance of a right answer and a ridge regression predicts the cost. Both read only the words of the question (tf-idf, up to 3,000 words) and its length. The router picks the model with the highest `worth * chance - cost`. `config` is `worth`, in dollars per right answer, and the same 21 values are used for every seed.

**Training.** Only the training part of the same seed. No embedding model, no other data.

**Reproduce** (Python 3.11 or newer, with uv; the versions are in `uv.lock`):

```
cd router
uv run lab/routerbench.py --prepare <folder with the unpacked bench-release>
uv run lab/routerbench.py --export      # writes lab/data/submission/decisions.csv
```

**Notes.**
- We use our own loader instead of the benchmark's adaptor. When a dataset, split and model has several result files, the newest one is used.
- Models without a recorded answer for a question cannot be picked for it.
- In our copy of the data, gpt-5 alone has 65.87% average accuracy, and the paper says 65.96%.
"""
ISSUE = """[Leaderboard] <router name> · Performance–Cost

Evaluation track — Performance–Cost
Results package URL — <direct public download link of submission.zip>
Router and adaptor — router/ inside the ZIP, also at {commit}
Method description — For every model, a logistic regression predicts the chance of a right answer and a ridge regression predicts the cost, from the words (tf-idf) and the length of the question only. The router picks the model with the highest worth * chance - cost, for 21 values of `worth`. It is trained only on the training part of each seed and uses no embedding model. There is no paper.
"""


def check() -> tuple[int, int]:
    """Every setting and seed must have exactly one decision per test question, for a model that answered it."""
    bench = Bench()
    answered = {(r["dataset"], r["split"], str(r["index"])): set(r["answers"]) for r in bench.rows}
    expected = {str(s): {(bench.rows[i]["dataset"], bench.rows[i]["split"], str(bench.rows[i]["index"])) for i in bench.split(s)[1]} for s in SEEDS}
    found, rows = defaultdict(set), 0
    with (OUT / "decisions.csv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            key = (r["dataset"], r["split"], r["index"])
            assert r["model"] in MODELS and r["model"] in answered[key], f"{r['model']} has no answer for {key}"
            assert key not in found[r["config"], r["seed"]], f"double decision: {key}"
            found[r["config"], r["seed"]].add(key)
            rows += 1
    assert set(found) == {(str(w), str(s)) for w in WORTH for s in SEEDS}, "settings or seeds are missing"
    for (config, seed), keys in found.items():
        assert keys == expected[seed], f"setting {config}, seed {seed}: {len(expected[seed] - keys)} missing, {len(keys - expected[seed])} extra"
    return rows, len(WORTH)


def main() -> None:
    rows, configs = check()
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    if git("status", "--porcelain", "--", *CODE):
        raise SystemExit("Commit the router's code first, so that the package can name the commit.")
    commit = f"{git('remote', 'get-url', 'origin').removesuffix('.git')}/commit/{git('log', '-1', '--format=%H', '--', *CODE)}"
    with zipfile.ZipFile(OUT / "submission.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("README.md", README.format(rows=rows, configs=configs, seeds=", ".join(map(str, SEEDS)), commit=commit))
        z.write(OUT / "decisions.csv", "results/decisions.csv")
        for name in CODE:
            z.write(ROOT / name, f"router/{name}")
    (OUT / "issue.md").write_text(ISSUE.format(commit=commit), encoding="utf-8")
    print(f"{rows:,} decisions are complete.\n{OUT / 'submission.zip'} ({(OUT / 'submission.zip').stat().st_size / 1e6:.1f} MB)\n{OUT / 'issue.md'}")


if __name__ == "__main__":
    main()
