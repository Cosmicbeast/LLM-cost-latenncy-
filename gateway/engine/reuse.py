"""Serves a saved answer only when its measured risk is low (story 7).

    risk = P(it answers a different question) + P(it is out of date)

Both parts are learned. When the model answers anyway, its answer is compared with the saved one,
which shows whether serving the saved one would have been right.
"""

import math
import random
import re
import threading
from dataclasses import dataclass, field

import numpy as np

EDGES = (0.90, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995)  # lower ends of the similarity bins
DAY = 86400.0
CHANGING = re.compile(
    r"\b(prices?|costs?|fees?|version|release[ds]?|ceo|president|minister|champion|record|population|schedule|hours|open"
    r"|deadline|policy|rates?|status|available|availability|stock|newest|best|top)\b", re.I
)
NEW_TOPIC = 0.75  # similarity below which a question starts a new topic
OPPOSITES = [
    ("on", "off"), ("enable", "disable"), ("start", "stop"), ("open", "close"), ("buy", "sell"), ("increase", "decrease"),
    ("raise", "lower"), ("add", "remove"), ("install", "uninstall"), ("lock", "unlock"), ("up", "down"), ("left", "right"),
    ("minimum", "maximum"), ("min", "max"), ("first", "last"), ("before", "after"), ("import", "export"), ("push", "pull"),
    ("encrypt", "decrypt"), ("upload", "download"), ("upgrade", "downgrade"), ("hot", "cold"), ("gain", "lose"),
    ("largest", "smallest"), ("highest", "lowest"), ("oldest", "youngest"), ("fastest", "slowest"), ("legal", "illegal"),
    ("safe", "unsafe"), ("with", "without"), ("more", "less"), ("longest", "shortest"), ("connect", "disconnect"),
    ("activate", "deactivate"), ("male", "female"), ("win", "lose"), ("positive", "negative"), ("north", "south"), ("east", "west"),
]
PARTNER = {**dict(OPPOSITES), **{b: a for a, b in OPPOSITES}}
TOKEN = re.compile(r"[A-Za-z][\w'-]*")


def conflict(a: str, b: str) -> bool:
    """True for opposites ("turn on" / "turn off") and for different names ("France" / "Finland")."""
    words_a, words_b = TOKEN.findall(a), TOKEN.findall(b)
    low_a, low_b = {w.lower() for w in words_a}, {w.lower() for w in words_b}
    only_a, only_b = low_a - low_b, low_b - low_a
    if any(PARTNER.get(w) in only_b for w in only_a):
        return True
    names_a = {w.lower() for w in words_a[1:] if w[0].isupper()}
    names_b = {w.lower() for w in words_b[1:] if w[0].isupper()}
    return bool(names_a & only_a) and bool(names_b & only_b)


def wilson(bad: float, seen: float, z: float = 1.96) -> tuple[float, float]:
    """A 95% range for a rate. Stays honest for few observations."""
    if seen <= 0:
        return 0.0, 1.0
    p, scale = bad / seen, 1 + z * z / seen
    middle, half = p + z * z / (2 * seen), z * math.sqrt(p * (1 - p) / seen + z * z / (4 * seen * seen))
    return max(0.0, (middle - half) / scale), min(1.0, (middle + half) / scale)


@dataclass
class Look:
    """What the cache found, and what to do with it."""

    action: str = "call"         # serve, audit (call the model although we could serve), or call
    hit: object = None
    risk: float = 1.0
    bin: int | None = None       # similarity bin, None for an exact match
    topic: int = 0
    different: float = 0.0
    stale: float = 0.0


@dataclass
class Topic:
    changes: float               # answers found to have changed
    days: float                  # days of age over which they were watched
    centre: np.ndarray | None = field(default=None, repr=False)

    def stale(self, age_s: float) -> float:
        return 1 - math.exp(-self.changes / self.days * age_s / DAY)


class Reuse:
    def __init__(self, cache, same, max_risk: float = 0.02, audit: float = 0.05, fade: float = 0.999,
                 rng: random.Random | None = None):
        """`same(saved, fresh, question)` says whether two answers mean the same."""
        self.cache, self.same, self.max_risk, self.audit, self.fade = cache, same, max_risk, audit, fade
        self.rng = rng or random.Random()
        self._lock, self._comparing = threading.Lock(), threading.Lock()
        self.bins = [[0.0, 0.0] for _ in EDGES]  # [wrong, seen]
        # Measured in phase2/: 294 hits at 0.99 or higher, judged one by one, 1 wrong.
        self.bins[5], self.bins[6] = [1.0, 294.0], [1.0, 294.0]
        self.topics: list[Topic] = []
        self._centres: np.ndarray | None = None  # the same centres as one matrix, for speed
        self.audits = self.audits_wrong = self.served = 0

    def _topic(self, question: str | None) -> int:
        """Similar questions share a topic, and a topic learns how fast its answers change."""
        vector = self.cache.vector(question) if question and self.cache.embed else None
        if vector is not None and self.topics:
            if self._centres is None or len(self._centres) != len(self.topics):
                self._centres = np.stack([t.centre if t.centre is not None else np.zeros_like(vector) for t in self.topics])
            scores = self._centres @ vector
            if scores.max() >= NEW_TOPIC:
                return int(scores.argmax())
        elif vector is None:
            for i, topic in enumerate(self.topics):
                if topic.centre is None:
                    return i
        # Starting guess, worth half an observation: one change in 3 days, or in 90.
        days = 3 if question and CHANGING.search(question) else 90
        if len(self.topics) >= 2000:
            return 0
        self.topics.append(Topic(0.5, 0.5 * days, vector))
        return len(self.topics) - 1

    def look(self, request: dict, namespace: str = "") -> Look:
        hit = self.cache.lookup(request, namespace, threshold=EDGES[0], conflict=conflict)
        if hit is None:
            return Look()
        with self._lock:
            look = Look("call", hit, topic=self._topic(hit.question))
            look.stale = self.topics[look.topic].stale(hit.age_s)
            allowed = True
            if hit.kind == "semantic":
                look.bin = max(i for i, edge in enumerate(EDGES) if hit.similarity >= edge)
                wrong, seen = self.bins[look.bin]
                # Open a bin only when even the pessimistic end of its error rate fits the budget.
                allowed = wilson(wrong, seen)[1] <= self.max_risk
                look.different = (wrong + 0.5) / (seen + 1)
            look.risk = look.different + look.stale
            if allowed and look.risk <= self.max_risk:
                look.action = "audit" if self.rng.random() < self.audit else "serve"
                self.served += look.action == "serve"
            return look

    def learn(self, look: Look, saved: dict, fresh: dict) -> bool | None:
        """After the model answered anyway: would the saved answer have been right?"""
        if look.hit is None:
            return None
        # Comparing answers takes a few milliseconds of computing. Audits always do it, or the measured error rate
        # would be wrong. The other comparisons are a bonus, so under load most of them are skipped.
        if look.action == "audit":
            right = self.same(saved, fresh, look.hit.question)
        elif self._comparing.acquire(blocking=False):
            try:
                right = self.same(saved, fresh, look.hit.question)
            finally:
                self._comparing.release()
        else:
            return None
        with self._lock:
            if look.action == "audit":
                self.audits += 1
                self.audits_wrong += not right
            topic = self.topics[look.topic]
            if look.bin is None or right or look.stale > look.different:
                topic.days += look.hit.age_s / DAY
                topic.changes += not right
            if look.bin is not None and (right or look.different >= look.stale):
                counts = self.bins[look.bin]
                counts[0] = counts[0] * self.fade + (not right)
                counts[1] = counts[1] * self.fade + 1
        return right

    def report(self) -> dict:
        """The cache's own error rate, measured from audits instead of assumed."""
        low, high = wilson(self.audits_wrong, self.audits)
        rate = self.audits_wrong / self.audits if self.audits else None
        return {"served": self.served, "audits": self.audits, "wrong": self.audits_wrong, "error_rate": rate,
                "error_low": low, "error_high": high, "max_risk": self.max_risk}

    def state(self) -> dict:
        with self._lock:
            return {"bins": self.bins, "audits": self.audits, "wrong": self.audits_wrong, "served": self.served,
                    "topics": [[t.changes, t.days, None if t.centre is None else [round(float(x), 5) for x in t.centre]] for t in self.topics]}

    def restore(self, state: dict) -> None:
        with self._lock:
            if len(state.get("bins", [])) == len(EDGES):
                self.bins = [list(map(float, b)) for b in state["bins"]]
            self.audits, self.audits_wrong, self.served = state.get("audits", 0), state.get("wrong", 0), state.get("served", 0)
            self._centres = None
            self.topics = [Topic(c, d, None if v is None else np.array(v, np.float32)) for c, d, v in state.get("topics", [])]
