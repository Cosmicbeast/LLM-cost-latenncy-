"""Stops loops, runaway growth and overspending before any money is spent (story 6)."""

import json
import time
from collections import defaultdict
from dataclasses import dataclass

from .accounts import Caller
from .signals import text_of

SMALLEST_ANSWER = 64  # tokens; with less than this left, refuse instead of cutting the answer off
ROOMY_ANSWER = 8000   # tokens; only shorten an answer below this when the budget is nearly gone


class Refused(Exception):
    """The proxy itself turns the request down."""

    def __init__(self, status: int, message: str, code: str):
        super().__init__(message)
        self.status, self.code = status, code


def most_tokens(body: dict) -> int:
    """A safe upper guess of the input tokens: 2 bytes each. English averages about 4."""
    size = media = 0
    for message in body.get("messages") or []:
        content = message.get("content")
        if isinstance(content, list):
            media += sum(isinstance(p, dict) and p.get("type") != "text" for p in content)
        size += len(text_of(content).encode()) + len(json.dumps(message.get("tool_calls") or ""))
    size += len(json.dumps(body.get("tools") or ""))
    return size // 2 + 3000 * media + 8 * len(body.get("messages") or [])


def repeats(messages: list[dict]) -> int:
    """How many times in a row the latest tool call was made with the same arguments and the same result."""
    results = {m.get("tool_call_id"): text_of(m.get("content")) for m in messages if m["role"] == "tool"}
    steps = [
        (f.get("name"), str(f.get("arguments")), results[c.get("id")])
        for m in messages for c in m.get("tool_calls") or [] if (f := c.get("function") or {}) is not None and c.get("id") in results
    ]
    count = 0
    for step in reversed(steps):
        if step != steps[-1]:
            break
        count += 1
    return count


@dataclass
class Reservation:
    caller: str
    amount: float
    max_tokens: int | None  # set when the answer must be shorter than asked, to stay within budget
    open: bool = True


class Guard:
    def __init__(self, clock=time.time):
        self.clock = clock
        self._day = None
        self.spent: dict[str, float] = defaultdict(float)
        self.reserved: dict[str, float] = defaultdict(float)

    def _today(self) -> int:
        day = int(self.clock() // 86400)  # UTC
        if day != self._day:
            self._day = day
            self.spent.clear()
        return day

    def restore(self, caller: str, usd: float) -> None:
        """Count spending from before a restart."""
        self._today()
        self.spent[caller] += usd

    def left(self, caller: Caller) -> float:
        self._today()
        return caller.limits.daily_usd - self.spent[caller.id] - self.reserved[caller.id]

    def check(self, caller: Caller, body: dict, session_spent: float, known_tokens: int) -> None:
        limits = caller.limits
        if (count := repeats(body["messages"])) >= limits.same_call:
            raise Refused(429, f"The same tool call gave the same result {count} times in a row. Stopped to save money.", "loop")
        if session_spent >= limits.session_usd:
            raise Refused(429, f"This conversation has used its budget of ${limits.session_usd:.2f}.", "session_budget")
        if known_tokens and most_tokens(body) - 2 * known_tokens > 2 * limits.growth_tokens:
            raise Refused(413, "The conversation grew too much in one step. Shorten the last tool result.", "growth")

    def reserve(self, caller: Caller, body: dict, prices: dict, max_output: int) -> Reservation:
        """Set the worst case aside before calling, so that many calls at once cannot pass the cap together.
        One call gets at most a quarter of what is left, unless that is too little for a normal answer."""
        reading = most_tokens(body) * max(prices["input"], prices["cache_read"]) / 1e6
        asked = body.get("max_completion_tokens") or body.get("max_tokens") or max_output
        left, shorter = self.left(caller), None
        per_token = prices["output"] / 1e6
        if per_token and asked * per_token > left / 4 or reading > left:
            affordable = int((left - reading) / per_token) if per_token and reading <= left else 0
            if affordable < SMALLEST_ANSWER:
                raise Refused(429, f"The daily budget of ${caller.limits.daily_usd:.2f} is used up.", "budget")
            allowed = min(asked, affordable, max(ROOMY_ANSWER, int(left / 4 / per_token)))
            if allowed < asked:
                asked = shorter = allowed
        amount = reading + asked * prices["output"] / 1e6
        self.reserved[caller.id] += amount
        return Reservation(caller.id, amount, shorter)

    def settle(self, held: Reservation, actual: float | None) -> None:
        """`actual` is None when the price is unknown. Then the worst case counts."""
        if held.open:
            held.open = False
            self._today()
            self.reserved[held.caller] -= held.amount
            self.spent[held.caller] += held.amount if actual is None else actual
