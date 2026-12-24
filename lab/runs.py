"""The recorded runs, and the points in them where a router could decide."""

import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gateway"))
from fetch import DATA, MODELS

# Tools that change something. A router must decide before the first of these: it cannot undo a booking.
CHANGES = {
    "update_reservation_flights", "cancel_reservation", "transfer_to_human_agents", "book_reservation",
    "update_reservation_baggages", "send_certificate", "update_reservation_passengers",
    "return_delivered_order_items", "modify_pending_order_items", "exchange_delivered_order_items",
    "cancel_pending_order", "modify_pending_order_address", "modify_user_address", "modify_pending_order_payment",
    "send_payment_request", "refuel_data", "enable_roaming", "disable_roaming", "resume_line", "suspend_line",
}


def load() -> list[dict]:
    if not DATA.exists():
        sys.exit("No data yet. Run: uv run lab/fetch.py")
    with gzip.open(DATA, "rt", encoding="utf-8") as saved:
        return json.load(saved)


def until_first_request(messages: list[dict]) -> list[dict]:
    end = next((i for i, m in enumerate(messages) if m["role"] == "user"), len(messages) - 1)
    return messages[: end + 1]


def until_first_change(messages: list[dict]) -> list[dict]:
    """Up to and including the call that would change something. It is held back, not carried out."""
    for i, message in enumerate(messages):
        if any(c["function"]["name"] in CHANGES for c in message.get("tool_calls") or []):
            return messages[: i + 1]
    return messages


def spent(messages: list[dict]) -> float:
    return sum(m.get("cost", 0.0) for m in messages)


class Table:
    """Pass rate and cost per task and model, in a fixed task order."""

    def __init__(self, runs: list[dict]):
        self.by_task = defaultdict(lambda: defaultdict(list))
        for run in runs:
            self.by_task[run["domain"], run["task"]][run["model"]].append(run)
        self.tasks = sorted(self.by_task)
        self.models = list(MODELS)

    def rate(self, model: str, trials=range(4)) -> np.ndarray:
        return np.array([np.mean([r["passed"] for r in self.by_task[t][model] if r["trial"] in trials]) for t in self.tasks])

    def cost(self, model: str) -> np.ndarray:
        return np.array([np.mean([r["cost"] for r in self.by_task[t][model]]) for t in self.tasks])

    def runs(self, model: str) -> tuple[list[dict], np.ndarray]:
        """All runs of a model, and which task each belongs to."""
        rows = [(r, i) for i, t in enumerate(self.tasks) for r in self.by_task[t][model]]
        return [r for r, _ in rows], np.array([i for _, i in rows])
