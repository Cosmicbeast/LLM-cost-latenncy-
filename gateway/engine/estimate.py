"""The chance that each model passes this task (story 2).

A logistic regression per model, trained by lab/train.py and saved as JSON. It runs in plain Python,
so the proxy needs no machine-learning library.
"""

import json
import math
import re
from pathlib import Path

from .signals import signals, text_of, words

SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")
MAX_CHUNKS = 6


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x)) if x > -700 else 0.0


def logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def without_a_part(messages: list[dict]) -> list[list[dict]]:
    """Copies of the history that each miss one part of the last user message."""
    last = max((i for i, m in enumerate(messages) if m["role"] == "user"), default=None)
    if last is None:
        return []
    parts = [p for p in SENTENCE.split(text_of(messages[last].get("content"))) if p.strip()]
    if len(parts) < 2:
        return []
    size = math.ceil(len(parts) / MAX_CHUNKS)
    chunks = [parts[i : i + size] for i in range(0, len(parts), size)]
    copies = []
    for skip in range(len(chunks)):
        kept = " ".join(p for i, chunk in enumerate(chunks) if i != skip for p in chunk)
        copies.append([*messages[:last], {**messages[last], "content": kept}, *messages[last + 1 :]])
    return copies


class Estimator:
    def __init__(self, data: dict):
        self.data = data
        self.index = {word: i for i, word in enumerate(data["words"])}
        self.heads: dict[str, dict] = data["heads"]  # from cheapest to most expensive

    @classmethod
    def load(cls, path: str | Path) -> "Estimator":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def features(self, messages: list[dict]) -> tuple[dict[int, float], list[float]]:
        """Rare words count more, repeated words count a little more, and long texts do not win by length."""
        idf = self.data["idf"]
        found = {self.index[w]: (1 + math.log(n)) for w, n in words(messages).items() if w in self.index}
        weighted = {i: tf * idf[i] for i, tf in found.items()}
        size = math.sqrt(sum(v * v for v in weighted.values())) or 1.0
        scaled = [(s - m) / d for s, m, d in zip(signals(messages), self.data["mean"], self.data["scale"])]
        return {i: v / size for i, v in weighted.items()}, scaled

    def _passes(self, messages: list[dict]) -> dict[str, float]:
        bag, extra = self.features(messages)
        return {
            name: sigmoid(head["bias"] + sum(v * head["words"][i] for i, v in bag.items())
                          + sum(v * w for v, w in zip(extra, head["signals"])))
            for name, head in self.heads.items()
        }

    def passes(self, messages: list[dict], robust: bool = False) -> dict[str, float]:
        """`robust` also looks at the text with each part left out, and keeps the version that argues least for
        an expensive model. Text added to force the big model then stops working once it is the part left out."""
        best = self._passes(messages)
        if robust:
            cheapest = next(iter(self.heads))
            for copy in without_a_part(messages):
                other = self._passes(copy)
                if max(other.values()) - other[cheapest] < max(best.values()) - best[cheapest]:
                    best = other
        return best
