"""Hosted model providers: limits, cooldowns, and when to start a backup call (story 4)."""

import re
import time
from collections import defaultdict, deque

import anyio

from .guard import Refused

RETRY_ELSEWHERE = {408, 425, 429, 500, 502, 503, 504, 529}


class Slots:
    """Bounds the calls in flight, and how many may wait for a turn."""

    def __init__(self, running: int, waiting: int):
        self._limit, self._waiting, self._max_waiting = anyio.Semaphore(running), 0, waiting

    async def take(self) -> None:
        if self._waiting >= self._max_waiting:
            raise Refused(429, "Too many requests are waiting. Try again shortly.", "overloaded")
        self._waiting += 1
        try:
            await self._limit.acquire()
        finally:
            self._waiting -= 1

    def give_back(self) -> None:
        self._limit.release()


class Provider:
    """One OpenAI-compatible address, with one key: your own account."""

    def __init__(self, name: str, settings: dict, key: str | None):
        self.name = name
        self.url = settings["base_url"].rstrip("/") + "/chat/completions"
        self.headers = {"authorization": f"Bearer {key}"} if key else {}
        self.timeout_s = settings.get("timeout_s", 600)
        self.slots = Slots(settings.get("max_concurrent", 8), settings.get("max_waiting", 100))
        self.is_gemini = "googleapis.com" in self.url

    def fit(self, body: dict) -> dict:
        """Gemini adds private notes to tool calls that other providers may reject."""
        if self.is_gemini or not any(c.get("extra_content") for m in body["messages"] for c in m.get("tool_calls") or []):
            return body
        messages = [
            {**m, "tool_calls": [{k: v for k, v in c.items() if k != "extra_content"} for c in m["tool_calls"]]} if m.get("tool_calls") else m
            for m in body["messages"]
        ]
        return {**body, "messages": messages}


def told_to_wait(body, headers) -> tuple[float | None, bool]:
    """What a rate limit error says: seconds to wait, and whether the limit is per day.

    Gemini puts both in the error text, OpenRouter in the error's own headers, others in `retry-after`.
    """
    error = body.get("error") if isinstance(body, dict) else None
    error = error if isinstance(error, dict) else {}
    details = [d for d in error.get("details") or [] if isinstance(d, dict)]
    limits = [str(v.get("quotaId")) for d in details for v in d.get("violations") or [] if isinstance(v, dict)]
    per_day = any("PerDay" in name for name in limits) or "per-day" in str(error.get("message"))
    seconds = headers.get("retry-after", "")
    if re.fullmatch(r"\d+(\.\d+)?", seconds):
        return float(seconds), per_day
    for d in details:
        if found := re.fullmatch(r"(\d+(?:\.\d+)?)s", str(d.get("retryDelay"))):
            return float(found[1]), per_day
    meta = error.get("metadata")
    inner = meta.get("headers") if isinstance(meta, dict) else None
    reset = str(inner.get("X-RateLimit-Reset")) if isinstance(inner, dict) else ""
    return (max(int(reset) / 1000 - time.time(), 0.0) if reset.isdigit() else None), per_day


class Quota:
    """Free tiers allow a number of calls per day. A task only starts on a model that can also finish it."""

    def __init__(self, limits: dict[str, int], resets_at: dict[str, int], expected_calls: int, hold_s: float = 600, clock=time.time):
        self.limits, self.resets_at, self.expected, self.hold_s, self.clock = limits, resets_at, expected_calls, hold_s, clock
        self._used: dict[tuple[str, int], int] = defaultdict(int)
        self._open: dict[str, tuple[str, int, float]] = {}  # session -> (model, calls it still needs, when)

    def _day(self, model: str, at: float | None = None) -> int:
        return int(((self.clock() if at is None else at) - 3600 * self.resets_at.get(model, 0)) // 86400)

    def used(self, model: str, at: float | None = None) -> None:
        if model in self.limits:
            self._used[model, self._day(model, at)] += 1

    def empty(self, model: str) -> None:
        """The provider says today's calls are gone, whatever we counted."""
        if model in self.limits:
            self._used[model, self._day(model)] = self.limits[model]

    def left(self, model: str) -> float:
        return self.limits[model] - self._used[model, self._day(model)] if model in self.limits else float("inf")

    def calls_needed(self, turns: int) -> int:
        return max(self.expected - turns, 1)

    def has_room(self, model: str, session: str, calls: int) -> bool:
        """Enough calls left, after those that other open tasks on this model still need?"""
        if model not in self.limits:
            return True
        now = self.clock()
        held = sum(n for s, (m, n, at) in self._open.items() if m == model and s != session and now - at <= self.hold_s)
        return self.left(model) - held >= calls

    def hold(self, model: str, session: str, turns: int) -> None:
        now = self.clock()
        self._open[session] = (model, self.calls_needed(turns), now)
        if len(self._open) > 1000:
            self._open = {s: v for s, v in self._open.items() if now - v[2] <= self.hold_s}


class Cooldowns:
    """Pauses a model after failures. One caller's rate limit never pauses it for someone else."""

    def __init__(self, pause_s: float = 30, faults: int = 2, clock=time.time):
        self.pause_s, self.faults, self.clock = pause_s, faults, clock
        self._own: dict[tuple[str, str], float] = {}
        self._shared: dict[str, float] = {}
        self._in_a_row: dict[str, int] = defaultdict(int)

    def ready(self, namespace: str, model: str) -> bool:
        now = self.clock()
        return now >= self._own.get((namespace, model), 0) and now >= self._shared.get(model, 0)

    def failed(self, namespace: str, model: str, status: int, retry_after: float | None = None, per_day: bool = False) -> None:
        until = self.clock() + min(retry_after or self.pause_s, 86400)
        if per_day:  # the whole account is out of calls, so this holds for every caller
            self._shared[model] = until
        elif status == 429:
            self._own[namespace, model] = until
            if len(self._own) > 10_000:
                now = self.clock()
                self._own = {k: v for k, v in self._own.items() if v > now}
        elif status >= 500 or status == 408:
            self._in_a_row[model] += 1
            if self._in_a_row[model] >= self.faults:
                self._shared[model] = until

    def worked(self, model: str) -> None:
        self._in_a_row[model] = 0


class Backups:
    """When to start a second call because the first is unusually slow, and how often that is allowed."""

    def __init__(self, share: float = 0.05, least_wait_s: float = 1.0, least: int = 20):
        self.share, self.least_wait_s, self.least = share, least_wait_s, least
        self._times: dict[str, deque] = defaultdict(lambda: deque(maxlen=200))
        self.calls = self.started = 0

    def saw(self, model: str, seconds: float) -> None:
        self._times[model].append(seconds)

    def typical(self, model: str) -> float:
        times = sorted(self._times[model])
        return times[len(times) // 2] if times else 0.0

    def wait_s(self, model: str) -> float | None:
        """Seconds before a backup makes sense. None: not enough experience yet."""
        times = sorted(self._times[model])
        return max(times[int(0.95 * (len(times) - 1))] * 1.1, self.least_wait_s) if len(times) >= self.least else None

    def allowed(self) -> bool:
        return self.started + 1 <= self.share * self.calls
