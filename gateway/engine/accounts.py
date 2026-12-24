"""Who is calling, and what they may spend (story 6).

This is the only file that knows where callers come from. A full gateway would replace `Accounts`
with a version that reads a database, and check `caller.role` on its admin pages. Nothing else changes.
"""

import hmac
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Limits:
    daily_usd: float = 5.0          # at list prices, also on a free tier
    session_usd: float = 1.0
    growth_tokens: int = 200_000    # largest step a chat may grow by
    same_call: int = 5              # same tool call with the same result, in a row


@dataclass(frozen=True)
class Caller:
    id: str
    role: str = "user"
    limits: Limits = field(default_factory=Limits)


class Accounts:
    """Callers from the settings file. With no keys at all, everyone on this computer is one caller."""

    def __init__(self, limits: Limits | None = None, gateway_key: str | None = None, callers: dict[str, tuple[str, Caller]] | None = None):
        self._keys = dict(callers or {})  # name -> (key, caller)
        limits = limits or Limits()
        if gateway_key:
            self._keys["gateway"] = (gateway_key, Caller("gateway", "admin", limits))
        self._local = None if self._keys else Caller("local", "admin", limits)

    @property
    def needs_key(self) -> bool:
        return self._local is None

    @classmethod
    def from_config(cls, config: dict, env: dict, gateway_key: str | None) -> "Accounts":
        base = config.get("limits", {})
        callers = {}
        for name, entry in config.get("callers", {}).items():
            key = env.get(entry["key_env"])
            if not key:
                raise ValueError(f"{entry['key_env']} is not set, but caller {name!r} needs it.")
            own = {k: v for k, v in entry.items() if k in Limits.__dataclass_fields__}
            callers[name] = (key, Caller(name, entry.get("role", "user"), Limits(**{**base, **own})))
        return cls(Limits(**base), gateway_key, callers)

    def find(self, key: str) -> Caller | None:
        if self._local:
            return self._local
        found = None
        for known, caller in self._keys.values():  # always checks all, so the time taken tells nothing
            if hmac.compare_digest(key.encode(), known.encode()):
                found = caller
        return found
