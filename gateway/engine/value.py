"""The one cost rule behind every decision (docs/10-high-level-design.md, section 3)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Option:
    """One way to answer: a model at one effort level. Prices are USD per 1M tokens."""

    name: str
    prices: dict
    effort: str | None = None
    seconds: float = 0.0          # typical time per call
    output_ratio: float = 1.0     # tokens written compared with the cheapest option


@dataclass(frozen=True)
class Work:
    """The work still ahead in this task."""

    history: int = 0      # tokens every call reads again
    new: int = 0          # tokens this call adds
    answer: int = 500     # tokens written per call
    calls: float = 1.0    # expected calls left, this one included


def really_paid(prices: dict, discounted: float) -> dict:
    """Providers discount only part of a repeated prefix. `discounted` is the measured share."""
    return {**prices, "cache_read": discounted * prices["cache_read"] + (1 - discounted) * prices["input"]}


def switch_cost(option: Option, history: int, warm: int) -> float:
    """Extra dollars for reading the part of the history that this model has no discount for yet."""
    cold = max(history - warm, 0)
    return cold * (option.prices["input"] - option.prices["cache_read"]) / 1e6


def money(option: Option, work: Work, warm: int = 0) -> float:
    """Expected dollars for the rest of the task. The switch cost is paid once, moving up or down."""
    p = option.prices
    per_call = work.history * p["cache_read"] + work.new * p["input"] + work.answer * option.output_ratio * p["output"]
    return work.calls * per_call / 1e6 + switch_cost(option, work.history, warm)


def loss(option: Option, passes: float, work: Work, warm: int, value: float, per_second: float = 0.0, factor: float = 1.0) -> float:
    return factor * money(option, work, warm) + per_second * option.seconds * work.calls + value * (1 - passes)


def rank(options: list[Option], passes: dict[str, float], work: Work, warm: dict[str, int], value: float,
         per_second: float = 0.0, factor: float = 1.0) -> list[Option]:
    """Best first. The rest of the list is the order to fail over in."""
    return sorted(options, key=lambda o: loss(o, passes[o.name], work, warm.get(o.name, 0), value, per_second, factor))


def worth_improving(now: float, after: float, extra_money: float, wait_s: float, value: float, per_second: float = 0.0) -> bool:
    """Pay again only if the gain in correctness is worth it. A bad answer alone is no reason."""
    return value * (after - now) > extra_money + per_second * wait_s
