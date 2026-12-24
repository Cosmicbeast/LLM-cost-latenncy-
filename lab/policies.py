"""Scores a routing policy on recorded runs: tasks passed, cost, and how sure we can be."""

import numpy as np

SHARES = np.arange(0.1, 0.95, 0.1)
ROUNDS = 400


class Choice:
    """Cheap or big, for every cheap run. `sunk` is what the cheap run had cost by the time of the decision."""

    def __init__(self, passed, cheap_cost, big_rate, big_cost, sunk, groups):
        self.passed, self.cheap_cost, self.groups = np.asarray(passed, float), np.asarray(cheap_cost), groups
        self.big_rate, self.big_cost, self.sunk = big_rate[groups], big_cost[groups], np.asarray(sunk)

    def outcome(self, big: np.ndarray, rows=slice(None)) -> tuple[float, float]:
        passed = np.where(big, self.big_rate, self.passed)[rows].mean()
        return passed, np.where(big, self.sunk + self.big_cost, self.cheap_cost)[rows].mean()

    def curve(self, score: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pass rate and cost when the 10%, 20%, ... 90% highest scores go to the big model."""
        order = rows[np.argsort(-score[rows], kind="stable")]
        gain = np.cumsum(self.big_rate[order] - self.passed[order]) / len(rows)
        extra = np.cumsum(self.sunk[order] + self.big_cost[order] - self.cheap_cost[order]) / len(rows)
        at = np.round(SHARES * len(rows)).astype(int) - 1
        return self.passed[rows].mean() + gain[at], self.cheap_cost[rows].mean() + extra[at]

    def over_random(self, score: np.ndarray, rows: np.ndarray) -> float:
        """Points gained over sending the same share of tasks to the big model at random."""
        random = self.passed[rows].mean() + SHARES * (self.big_rate[rows] - self.passed[rows]).mean()
        return 100 * (self.curve(score, rows)[0] - random).mean()

    def at_cost(self, score: np.ndarray, rows: np.ndarray, budgets: np.ndarray) -> np.ndarray:
        """Pass rate when spending exactly `budgets` per task."""
        passed, cost = self.curve(score, rows)
        cost, passed = np.r_[self.cheap_cost[rows].mean(), cost], np.r_[self.passed[rows].mean(), passed]
        return np.interp(budgets, cost, passed)


def resamples(groups: np.ndarray, rounds: int = ROUNDS, seed: int = 0) -> list[np.ndarray]:
    """Draw whole tasks again and again. Runs of one task are alike, so drawing runs would look too certain."""
    members = [np.flatnonzero(groups == g) for g in range(groups.max() + 1)]
    rng = np.random.default_rng(seed)
    return [np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))]) for _ in range(rounds)]


def spread(values) -> tuple[float, float]:
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)
