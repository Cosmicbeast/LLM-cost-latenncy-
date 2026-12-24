"""Token counts, costs, and the running totals behind the dashboard."""

import json
from collections import Counter, deque
from pathlib import Path


def count_tokens(usage: dict | None) -> dict | None:
    """Split OpenAI-style usage into counts that never overlap. None if the backend sent no usage."""
    if not usage or usage.get("prompt_tokens") is None:
        return None
    prompt, written = usage["prompt_tokens"], usage.get("completion_tokens") or 0
    # Some backends leave thinking tokens out of completion_tokens but still bill them inside the total.
    written = max(written, (usage.get("total_tokens") or 0) - prompt)
    cached = min((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0, prompt)
    return {"input": prompt - cached, "cache_read": cached, "output": written}


def cost(tokens: dict, prices: dict, output_ratio: float = 1.0) -> float:
    """USD (docs/02-cost-model.md, tokens term). `output_ratio` scales the written tokens."""
    read = tokens["input"] * prices["input"] + tokens["cache_read"] * prices["cache_read"]
    return (read + tokens["output"] * output_ratio * prices["output"]) / 1e6


class Totals:
    """Adds up decision records. Starts from the log, so a restart keeps the history."""

    def __init__(self, log: Path | None = None, each=None):
        self.paths: Counter = Counter()
        self.before = self.after = 0.0
        self.saved = Counter()
        self.unknown_cost = 0
        self.recent: deque = deque(maxlen=25)
        self.times: dict[str, deque] = {}
        if log and log.exists():
            with log.open(encoding="utf-8") as lines:
                for line in lines:
                    try:
                        record = json.loads(line)
                        self.add(record)
                        if each:
                            each(record)
                    except (ValueError, KeyError):  # a line cut off by a crash
                        continue

    def add(self, record: dict) -> None:
        self.paths[record["path"]] += 1
        self.recent.appendleft(record)
        if record["path"] == "failed":
            self.unknown_cost += record["cost_usd"] is None
            return
        self.times.setdefault(record["path"], deque(maxlen=1000)).append(record["total_s"])
        if record["cost_usd"] is None or record["before_usd"] is None:
            self.unknown_cost += 1
            return
        self.before += record["before_usd"]
        self.after += record["cost_usd"]
        source = "cache" if record["path"] != "model" else "routing" if record.get("asked") == "auto" else "effort"
        self.saved[source] += record["before_usd"] - record["cost_usd"]

    def summary(self) -> dict:
        def typical(values):
            return sorted(values)[len(values) // 2]

        return {
            "requests": dict(self.paths), "before_usd": self.before, "after_usd": self.after, "saved": dict(self.saved),
            "unknown_cost": self.unknown_cost, "median_s": {k: typical(v) for k, v in self.times.items()},
            "recent": list(self.recent),
        }
