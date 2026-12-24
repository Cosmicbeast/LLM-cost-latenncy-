"""Turn saved records into the Phase 0 comparison. Makes no API calls."""

import json
import math
import random
import statistics
from pathlib import Path

BOOTSTRAP_ROUNDS = 2000


def load_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def paired(records: list[dict], arms: list[str]) -> tuple[list[str], dict[str, dict[str, dict]]]:
    """Successful records per arm, limited to questions that every arm answered."""
    by_arm = {arm: {} for arm in arms}
    for record in records:
        if record["status"] == "ok" and record["arm"] in by_arm:
            by_arm[record["arm"]][record["question_id"]] = record
    shared = sorted(set.intersection(*(set(answers) for answers in by_arm.values())))
    return shared, by_arm


def cost_per_correct(cost: float, correct: float) -> float:
    return cost / correct if correct else math.inf


def percentile(values: list[float], share: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(share * len(ordered)) - 1)]


def accuracy_gap(large: list[dict], other: list[dict], seed: int) -> tuple[float, float, float]:
    """Accuracy of `other` minus `large`, with a 95% paired bootstrap interval."""
    gaps = [o["correct"] - l["correct"] for l, o in zip(large, other)]
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(gaps, k=len(gaps))) for _ in range(BOOTSTRAP_ROUNDS))
    return statistics.fmean(gaps), percentile(means, 0.025), percentile(means, 0.975)


def questions_needed(tolerance: float) -> int:
    """With n questions and no differences seen, the true gap can still be about 3/n."""
    return math.ceil(3 / tolerance)


def quality_state(count: int, low: float, high: float, tolerance: float) -> str:
    """Judge an accuracy-gap interval: ok, worse, unclear or too_few."""
    if count < questions_needed(tolerance):
        return "too_few"
    if low >= -tolerance:
        return "ok"
    return "worse" if high < -tolerance else "unclear"


def random_split(large: list[dict], small: list[dict], small_share: float) -> tuple[float, float]:
    """Expected (accuracy, cost per question) when `small_share` of questions go small at random."""
    def mix(key):
        return (1 - small_share) * statistics.fmean(r[key] for r in large) + small_share * statistics.fmean(
            r[key] for r in small
        )
    return mix("correct"), mix("cost_usd")


def perfect_router(large: list[dict], small: list[dict]) -> tuple[float, float]:
    """(accuracy, cost per question) if we knew in advance when the small model is right."""
    picks = [s if s["correct"] else l for l, s in zip(large, small)]
    return statistics.fmean(r["correct"] for r in picks), statistics.fmean(r["cost_usd"] for r in picks)


def render(records: list[dict], config: dict) -> str:
    arms = config["arms"]
    shared, by_arm = paired(records, list(arms))
    errors = sum(r["status"] == "error" for r in records)
    spent = sum(r["cost_usd"] for r in records)
    lines = [
        "",
        f"{len(shared)} questions answered by every arm | {errors} failed calls | ${spent:.4f} at list price"
        f" | concurrency {config['concurrency']}",
    ]
    if not shared:
        return "\n".join(lines + ["Nothing to compare yet."])
    rows = {arm: [by_arm[arm][q] for q in shared] for arm in arms}

    lines += ["", f"{'arm':<22}{'accuracy':>9}{'$/question':>12}{'$/correct':>12}{'p50 s':>8}{'p95 s':>8}{'ttft s':>8}"]

    def row(name, accuracy, cost, timing=("-", "-", "-")):
        per_correct = cost_per_correct(cost, accuracy)
        shown = "none" if math.isinf(per_correct) else f"{per_correct:.6f}"
        return f"{name:<22}{accuracy:>9.1%}{cost:>12.6f}{shown:>12}" + "".join(f"{t:>8}" for t in timing)

    for arm, answers in rows.items():
        clean = [r for r in answers if not r["retries"]]  # a retried call also timed the wait
        first = [r["ttft_s"] for r in clean if r["ttft_s"] is not None]
        latencies = [r["latency_s"] for r in clean]
        timing = (
            f"{statistics.median(latencies):.1f}" if latencies else "-",
            f"{percentile(latencies, 0.95):.1f}" if latencies else "-",
            f"{statistics.median(first):.1f}" if first else "-",
        )
        accuracy = statistics.fmean(r["correct"] for r in answers)
        cost = statistics.fmean(r["cost_usd"] for r in answers)
        lines.append(row(f"{arm} {arms[arm]['label']}", accuracy, cost, timing))

    large, small = rows["A"], rows["B"]
    for share in (0.25, 0.50, 0.75):
        lines.append(row(f"D-rand {share:.0%} small", *random_split(large, small, share)))
    lines.append(row("perfect router*", *perfect_router(large, small)))
    lines.append("* A limit no real router reaches: it already knows when the small model is right.")

    tolerance = config["quality_tolerance"]
    verdicts = {
        "too_few": f"too few questions to judge, need at least {questions_needed(tolerance)}",
        "ok": "within tolerance",
        "worse": "worse than allowed",
        "unclear": "cannot tell yet, needs more questions",
    }
    lines += ["", f"Accuracy compared with A (allowed drop: {tolerance:.1%})"]
    for arm in arms:
        if arm == "A":
            continue
        gap, low, high = accuracy_gap(large, rows[arm], config["seed"])
        verdict = verdicts[quality_state(len(shared), low, high, tolerance)]
        lines.append(f"  {arm:<6}{gap:+.1%}  (95% interval {low:+.1%} to {high:+.1%})  {verdict}")

    ratio = statistics.fmean(r["cost_usd"] for r in small) / statistics.fmean(r["cost_usd"] for r in large)
    lines += ["", f"Small/large cost ratio (c_s / c_l): {ratio:.3f}"]

    unusable = {
        arm: sum(r["predicted"] is None for r in answers) for arm, answers in rows.items()
    }
    if any(unusable.values()):
        counts = ", ".join(f"{arm}: {count}" for arm, count in unusable.items())
        lines.append(f"No usable answer (cut off, refused or wrong format), counted as wrong: {counts}")
    return "\n".join(lines)
