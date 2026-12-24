"""Recognises a chat and remembers which model holds its prefix discount (story 5)."""

import hashlib
import json
import time
from collections import OrderedDict
from dataclasses import dataclass, field

from .signals import text_of


LONG_PREFIX = 4096


@dataclass(frozen=True)
class Session:
    id: str
    option: str | None = None      # who answered last
    turns: int = 0
    spent: float = 0.0
    tokens: int = 0                # size of the last prompt
    warm: dict = field(default_factory=dict)  # model -> (discounted prefix tokens, when)


def chain(namespace: str, messages: list[dict]) -> list[str]:
    """One running hash per message. Equal hashes mean that everything up to there is equal."""
    running, hashes = hashlib.sha256(namespace.encode()), []
    for m in messages:
        calls = [(c.get("id"), c.get("function")) for c in m.get("tool_calls") or []]
        part = [m.get("role"), text_of(m.get("content")), calls, m.get("tool_call_id")]
        running.update(json.dumps(part, sort_keys=True, ensure_ascii=False).encode())
        hashes.append(running.hexdigest())
    return hashes


def in_tool_call(messages: list[dict]) -> bool:
    """The model asked for a tool and is waiting to go on with the result."""
    return bool(messages) and messages[-1].get("role") == "tool"


class Sessions:
    """Agents resend the whole history, so the longest known beginning is the session. Forked chats just work."""

    def __init__(self, idle_s: float = 3600, prefix_ttl_s: float = 300, limit: int = 20_000, clock=time.time):
        self.idle_s, self.prefix_ttl_s, self.limit, self.clock = idle_s, prefix_ttl_s, limit, clock
        self._known: OrderedDict[str, tuple[float, Session]] = OrderedDict()
        self.discounted: dict[str, float] = {}  # model -> measured share of a repeated prefix that is really discounted

    def find(self, namespace: str, messages: list[dict], header: str | None = None) -> Session:
        keys = [f"{namespace}:{header}"] if header else chain(namespace, messages)
        for key in reversed(keys):
            at, session = self._known.get(key, (0.0, None))
            if session and self.clock() - at <= self.idle_s:
                return session
        return Session(id=hashlib.sha256(keys[0].encode()).hexdigest()[:16])

    def save(self, session: Session, namespace: str, messages: list[dict], option: str, model: str,
             tokens: dict | None, cost: float, header: str | None = None) -> Session:
        now, prompt = self.clock(), session.tokens
        warm = {m: v for m, v in session.warm.items() if now - v[1] <= self.prefix_ttl_s}
        if tokens:
            prompt = tokens["input"] + tokens["cache_read"]
            expected = warm.get(model, (0, 0))[0]
            if expected >= LONG_PREFIX:  # providers give no discount on short ones, which says nothing about long ones
                seen = min(tokens["cache_read"] / expected, 1.0)
                before = self.discounted.get(model, seen)
                self.discounted[model] = before + 0.2 * (seen - before)
            # If a discount was due but did not come, do not count on the next one either.
            warm[model] = (prompt if not expected or tokens["cache_read"] else 0, now)
        session = Session(session.id, option, session.turns + 1, session.spent + cost, prompt, warm)
        key = f"{namespace}:{header}" if header else chain(namespace, messages)[-1]
        self._known[key] = (now, session)
        self._known.move_to_end(key)
        while len(self._known) > self.limit:
            self._known.popitem(last=False)
        return session

    def warm(self, session: Session, model: str) -> int:
        tokens, at = session.warm.get(model, (0, 0.0))
        return tokens if self.clock() - at <= self.prefix_ttl_s else 0
