"""Answer cache for chat requests: exact match first, then similar meaning (docs/03-semantic-cache.md).

    cache = Cache("cache.sqlite", embed=Embedder(MODEL), threshold=0.95)
    hit = cache.lookup(request)           # request: an OpenAI-style chat request, as a dict
    if hit is None:
        response = call_the_model(request)
        cache.store(request, response, model="gemini-helium")
"""

import hashlib
import json
import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable

import numpy as np

# The embedding model cuts off long texts (512 tokens) and only knows English, so two long prompts with
# the same start, or two questions in another script, can look identical. Those need an exact match.
MAX_SIMILAR_CHARS = 500
MAX_CANDIDATES = 50  # closest saved questions to look at; busy topics can have thousands

# Fields that never change the answer. Anything else, known or not, is part of the key.
NOT_IN_KEY = {"stream", "stream_options", "user", "metadata"}
TIME_WORDS = re.compile(
    r"\b(today|tonight|yesterday|tomorrow|now|latest|current|currently|recent|recently|this (week|month|year)"
    r"|weather|forecast|news|scores?|exchange rates?|(stock|share) prices?)\b", re.I
)
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
NEGATION = re.compile(r"\b(not|no|never|without|except|cannot|\w+n['\u2019]t|dont|cant|wont|isnt|doesnt)\b", re.I)


@dataclass
class Hit:
    response: dict
    kind: str          # exact or semantic
    similarity: float
    model: str         # the model that wrote the saved answer
    prompt: str | None  # the earlier question it answered, for checking wrong hits
    age_s: float = 0.0
    question: str | None = None  # the new question, if it is one that can match by meaning


class Embedder:
    """Runs on this computer, so prompts are not sent anywhere. The model downloads once."""

    def __init__(self, model: str, threads: int | None = None):
        from fastembed import TextEmbedding

        self.name = model
        self._model = TextEmbedding(model, threads=threads)

    def many(self, texts: list[str]) -> np.ndarray:
        vectors = np.array(list(self._model.embed(texts, batch_size=64)), dtype=np.float32)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def __call__(self, text: str) -> np.ndarray:
        return self.many([text])[0]


@lru_cache(maxsize=65536)
def details(text: str) -> tuple:
    """The parts of a question that embeddings blur: its numbers, and whether it is negated."""
    return tuple(sorted(NUMBER.findall(text))), bool(NEGATION.search(text))


DIRECTION = re.compile(r"\b(?:to|from|into|than)\b", re.I)
WORD = re.compile(r"\w+")
FILLER = {"the", "a", "an", "of", "in", "my", "to", "from", "into", "than"}


@lru_cache(maxsize=65536)
def sides(text: str) -> list[tuple[set, set]]:
    """The words before and after each direction word: "euro to dollar" gives ({euro}, {dollar})."""
    def words(part):
        return set(WORD.findall(part.lower())) - FILLER

    return [(words(text[: m.start()]), words(text[m.end() :])) for m in DIRECTION.finditer(text)]


def swapped(a: str, b: str) -> bool:
    """True for "euro to dollar" against "dollar to euro". Embeddings score such pairs about 0.99."""
    return any(
        (left - right) & (other_right - other_left) and (right - left) & (other_left - other_right)
        for left, right in sides(a)
        for other_left, other_right in sides(b)
    )


def same_details(a: str, b: str) -> bool:
    return details(a) == details(b) and not swapped(a, b)


def normalize(value):
    """Ignore line-ending and trailing-space differences only. Indentation can carry meaning."""
    if isinstance(value, str):
        return "\n".join(line.rstrip() for line in value.splitlines()).strip("\n")
    if isinstance(value, list):
        return [normalize(v) for v in value]
    if isinstance(value, dict):
        return {k: normalize(v) for k, v in value.items()}
    return value


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def message_text(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    return " ".join(part.get("text") or "" for part in content or [] if isinstance(part, dict))


def cacheable(request: dict) -> bool:
    if request.get("temperature") or request.get("tools") or request.get("functions"):
        return False
    if (request.get("n") or 1) > 1:
        return False
    messages = request.get("messages") or []
    return bool(messages) and not any(m["role"] == "user" and TIME_WORDS.search(message_text(m)) for m in messages)


def single_question(request: dict) -> str | None:
    """The question, if this is a short first turn in Latin script. Later turns look alike, so they match exactly only."""
    users = [m for m in request["messages"] if m["role"] == "user"]
    others = {m["role"] for m in request["messages"]} - {"user", "system", "developer"}
    if len(users) != 1 or others or not isinstance(users[0].get("content"), str):
        return None
    question = normalize(users[0]["content"]).strip()
    if len(question) > MAX_SIMILAR_CHARS or any(c.isalpha() and ord(c) >= 0x250 for c in question):
        return None
    return question or None


class Cache:
    """Safe to share between threads. `embed=None` turns the semantic tier off."""

    def __init__(
        self,
        path: str | Path = ":memory:",
        embed: Callable[[str], np.ndarray] | None = None,
        threshold: float = 1.0,
        check_details: bool = True,
        ttl_s: float = 24 * 3600,
        clock: Callable[[], float] = time.time,
    ):
        self.embed, self.threshold, self.check_details = embed, threshold, check_details
        self.ttl_s, self.clock = ttl_s, clock
        # Remembered so that storing after a miss does not embed the same question again.
        self._embed = lru_cache(maxsize=1024)(embed) if embed else None
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False)
        # Saving must not hold up lookups. A power cut may lose the last few answers, which is fine for a cache.
        self._db.execute("PRAGMA journal_mode = WAL")
        self._db.execute("PRAGMA synchronous = NORMAL")
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS entries (key TEXT PRIMARY KEY, scope TEXT, namespace TEXT, prompt TEXT,"
            " vector BLOB, response TEXT, model TEXT, expires REAL, created REAL)"
        )
        if "created" not in {row[1] for row in self._db.execute("PRAGMA table_info(entries)")}:  # from an older version
            self._db.execute("ALTER TABLE entries ADD COLUMN created REAL")
            self._db.execute("UPDATE entries SET created = expires - ?", (ttl_s,))
        self._db.execute("DELETE FROM entries WHERE expires <= ?", (clock(),))
        self._db.commit()
        self._load()

    def _load(self) -> None:
        # scope -> [keys, prompts, matrix with spare rows]. Vectors are only compared inside one scope.
        self._index: dict[str, list] = {}
        for key, scope, prompt, vector in self._db.execute(
            "SELECT key, scope, prompt, vector FROM entries WHERE vector IS NOT NULL ORDER BY rowid"
        ).fetchall():
            self._add(scope, key, prompt, np.frombuffer(vector, dtype=np.float32))

    def _add(self, scope: str, key: str, prompt: str, vector: np.ndarray) -> None:
        keys, prompts, matrix = self._index.setdefault(scope, [[], [], np.empty((64, len(vector)), np.float32)])
        if len(keys) == len(matrix):
            matrix = np.concatenate([matrix, np.empty_like(matrix)])
            self._index[scope][2] = matrix
        matrix[len(keys)] = vector
        keys.append(key)
        prompts.append(prompt)

    @staticmethod
    def _key(request: dict, namespace: str) -> str:
        fields = {k: normalize(v) for k, v in request.items() if k not in NOT_IN_KEY}
        return digest([namespace, fields])

    def _scope(self, request: dict, namespace: str) -> str:
        """Everything except the question must be identical: settings, system prompt, namespace, embedder."""
        fields = {k: normalize(v) for k, v in request.items() if k not in NOT_IN_KEY | {"messages"}}
        system = [normalize(m) for m in request["messages"] if m["role"] != "user"]
        return digest([namespace, getattr(self.embed, "name", ""), fields, system])

    def _live(self, key: str) -> tuple | None:
        row = self._db.execute("SELECT response, model, expires, prompt, created FROM entries WHERE key = ?", (key,)).fetchone()
        return row if row and row[2] > self.clock() else None

    def vector(self, text: str) -> np.ndarray:
        return self._embed(text)

    def lookup(self, request: dict, namespace: str = "", threshold: float | None = None,
               conflict: Callable[[str, str], bool] | None = None) -> Hit | None:
        """The closest saved answer. A lower `threshold` and a `conflict` test are for callers that judge the risk
        themselves (engine/reuse.py)."""
        threshold = self.threshold if threshold is None else threshold
        if not cacheable(request):
            return None
        question = single_question(request) if self.embed else None
        with self._lock:
            row = self._live(self._key(request, namespace))
        if row:
            return Hit(json.loads(row[0]), "exact", 1.0, row[1], row[3], self.clock() - row[4], question)
        if question is None:
            return None
        scope = self._scope(request, namespace)
        with self._lock:
            if scope not in self._index:
                return None
        vector = self._embed(question)  # outside the lock: this is the slow part
        with self._lock:
            if scope not in self._index:  # purged meanwhile
                return None
            keys, prompts, matrix = self._index[scope]
            scores = matrix[: len(keys)] @ vector
            close = np.flatnonzero(scores >= threshold)
            if len(close) > MAX_CANDIDATES:
                close = np.sort(close[np.argpartition(-scores[close], MAX_CANDIDATES)[:MAX_CANDIDATES]])
            for i in close[np.argsort(-scores[close], kind="stable")]:
                if self.check_details and not same_details(prompts[i], question):
                    continue
                if conflict and conflict(prompts[i], question):
                    continue
                if row := self._live(keys[i]):
                    return Hit(json.loads(row[0]), "semantic", float(scores[i]), row[1], row[3], self.clock() - row[4], question)
        return None

    def store(self, request: dict, response: dict, model: str, namespace: str = "") -> bool:
        """Save a finished, accepted answer. Do not call this for cut-off, refused or rejected ones."""
        if not cacheable(request):
            return False
        key = self._key(request, namespace)
        question = single_question(request) if self.embed else None
        scope = self._scope(request, namespace) if question else None
        vector = np.asarray(self._embed(question), dtype=np.float32) if question else None
        with self._lock:
            known = self._db.execute("SELECT 1 FROM entries WHERE key = ? AND scope IS ?", (key, scope)).fetchone()
            self._db.execute(
                "INSERT OR REPLACE INTO entries VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (key, scope, namespace, question, None if vector is None else vector.tobytes(),
                 json.dumps(response, ensure_ascii=False), model, self.clock() + self.ttl_s, self.clock()),
            )
            self._db.commit()
            if question and not known:
                self._add(scope, key, question, vector)
        return True

    def purge(self, namespace: str | None = None, model: str | None = None) -> int:
        """Delete expired entries, plus everything from a namespace or an outdated model."""
        with self._lock:
            count = self._db.execute(
                "DELETE FROM entries WHERE expires <= ? OR namespace = ? OR model = ?", (self.clock(), namespace, model)
            ).rowcount
            self._db.commit()
            self._load()
        return count

    def close(self) -> None:
        self._db.close()
