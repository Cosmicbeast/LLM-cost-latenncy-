"""Keeps estimates honest over time, and spending on target (story 8)."""

import math

from .estimate import logit, sigmoid


class Corrections:
    """Moves each option's estimate by a fixed step after every known result. Old results fade by themselves,
    because each new step outweighs them. A plain average would get slower and slower to react.

    A model that is no longer chosen gets no news. Its correction fades, so it is tried again later."""

    def __init__(self, step: float = 0.05, limit: float = 4.0, fade: float = 0.995):
        self.step, self.limit, self.fade = step, limit, fade
        self.shift: dict[str, float] = {}

    def apply(self, option: str, passes: float) -> float:
        return sigmoid(logit(passes) + self.shift.get(option, 0.0))

    def learn(self, option: str, estimate: float, passed: bool) -> None:
        """`estimate` is the uncorrected one."""
        moved = self.shift.get(option, 0.0) + self.step * (passed - self.apply(option, estimate))
        self.shift = {name: s * self.fade for name, s in self.shift.items()}
        self.shift[option] = max(-self.limit, min(self.limit, moved))


class Pacer:
    """Makes money count more when average spending runs above target, and relaxes when it is below."""

    def __init__(self, target_usd: float | None = None, speed: float = 0.05, most: float = 20.0):
        self.target, self.speed, self.most = target_usd, speed, most
        self.factor = 1.0

    def spent(self, usd: float) -> None:
        if self.target:
            step = self.speed * max(-1.0, min(usd / self.target - 1, 3.0))
            self.factor = max(1.0, min(self.factor * math.exp(step), self.most))
