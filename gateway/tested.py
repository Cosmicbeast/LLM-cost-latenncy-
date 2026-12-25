"""Test questions with measured costs, for the page at /questions. Each list is empty if that test has not run here."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PHASE0, LAB = Path("phase0"), Path("lab") / "results"


def lines(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:  # still being written
            continue
    return rows


def both_ways(questions: dict[str, str], before: dict[str, dict], after: dict[str, dict], right: str) -> list[dict]:
    """Only questions answered both ways."""
    return [{"question": text, "before_usd": before[q]["cost_usd"], "after_usd": after[q]["cost_usd"],
             "before_right": before[q][right], "after_right": after[q][right]}
            for q, text in questions.items() if q in before and q in after]


def measured_questions(root: Path = ROOT) -> dict[str, list[dict]]:
    found = {"real_world": [], "small": [], "big": []}
    try:
        found["real_world"] = json.loads((root / LAB / "real_world.json").read_text(encoding="utf-8"))["questions"]
    except (FileNotFoundError, ValueError):
        pass
    try:
        questions = {q["id"]: q["question"] for q in lines(root / PHASE0 / "questions.jsonl")}
    except FileNotFoundError:
        return found
    try:  # the small model at high and at minimal effort (lab/live.py)
        rows = lines(root / LAB / "live_effort.jsonl")
        found["small"] = both_ways(questions, *({r["id"]: r for r in rows if r["effort"] == e} for e in ("high", "minimal")), "right")
    except FileNotFoundError:
        pass
    try:  # the big model at high and at low effort (phase0/run.py)
        rows = [r for r in lines(root / PHASE0 / "results" / "gemini" / "records.jsonl") if r["status"] == "ok"]
        found["big"] = both_ways(questions, *({r["question_id"]: r for r in rows if r["arm"] == a} for a in ("A", "A-low")), "correct")
    except FileNotFoundError:
        pass
    return found
