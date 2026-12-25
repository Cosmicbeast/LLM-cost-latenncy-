"""The Phase 0 test questions with their measured costs, for the page at /questions."""

import json
from pathlib import Path

PHASE0 = Path(__file__).resolve().parent.parent / "phase0"
BEFORE, AFTER = "A", "A-low"  # the big model at high effort, and at low effort


def measured_questions(folder: Path = PHASE0, run: str = "gemini") -> list[dict]:
    """Only questions answered both ways. Empty if Phase 0 has not run here."""
    try:
        questions = (folder / "questions.jsonl").read_text(encoding="utf-8").splitlines()
        records = (folder / "results" / run / "records.jsonl").read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return []
    answers: dict[tuple[str, str], dict] = {}
    for line in records:
        try:
            r = json.loads(line)
        except ValueError:  # still being written
            continue
        if r["status"] == "ok":
            answers[r["question_id"], r["arm"]] = r
    rows = []
    for q in map(json.loads, questions):
        before, after = answers.get((q["id"], BEFORE)), answers.get((q["id"], AFTER))
        if before and after:
            rows.append({"question": q["question"], "before_usd": before["cost_usd"], "after_usd": after["cost_usd"],
                         "before_right": before["correct"], "after_right": after["correct"]})
    return rows
