"""Write dashboard.html: does any option cut the cost per question? Makes no API calls."""

import json
import math
import random
import statistics
from pathlib import Path

import report

TEMPLATE = Path(__file__).with_name("dashboard_template.html")


def cost_change(large: list[float], other: list[float], seed: int) -> tuple[float, float, float]:
    """Relative cost change against `large` (-0.5 = half the cost), with a 95% paired bootstrap interval."""
    pairs = list(zip(large, other))
    rng = random.Random(seed)

    def change(sample):
        return sum(o for _, o in sample) / sum(l for l, _ in sample) - 1

    changes = sorted(change(rng.choices(pairs, k=len(pairs))) for _ in range(report.BOOTSTRAP_ROUNDS))
    return change(pairs), report.percentile(changes, 0.025), report.percentile(changes, 0.975)


def judge(change: tuple, quality: str) -> tuple[str, str]:
    """(state, sentence) for an option tested with real calls. States: good, bad, open."""
    _, low, high = change
    if low > 0:
        return "bad", "Costs more"
    if high >= 0:
        return "open", "No clear saving yet"
    if quality == "ok":
        return "good", "Saves money at equal quality"
    if quality == "worse":
        return "bad", "Cheaper, but too many wrong answers"
    return "open", "Cheaper so far, quality not proven"


def headline(tested: list[dict]) -> tuple[str, str]:
    """The page title, and the name of the option to show in the before-and-after section."""
    proven = [o for o in tested if o["state"] == "good"]
    if proven:
        best = min(proven, key=lambda o: o["cost"])
        return f"Yes: \u201c{best['name']}\u201d cuts the cost per question by {-best['change'][0]:.0%}", best["name"]
    hopeful = [o for o in tested if o["state"] == "open" and o["change"][2] < 0]
    if hopeful:
        best = min(hopeful, key=lambda o: (-o["accuracy"], o["cost"]))
        return f"Maybe: \u201c{best['name']}\u201d costs {-best['change'][0]:.0%} less so far", best["name"]
    most_accurate = max(tested, key=lambda o: (o["accuracy"], -o["cost"]))["name"]
    if any(o["state"] == "open" for o in tested):
        return "Not clear yet: no option shows a definite saving", most_accurate
    return "No: nothing tested so far saves money at equal quality", most_accurate


def cost_parts(answers: list[dict], price: dict) -> dict:
    """Average tokens and cost per question, split into reading the question and writing the answer."""
    output = statistics.fmean(r["tokens"]["output"] for r in answers)
    output_cost = output * price["output"] / 1e6
    return {
        "input_tokens": statistics.fmean(sum(r["tokens"].values()) for r in answers) - output,
        "output_tokens": output,
        "input_cost": statistics.fmean(r["cost_usd"] for r in answers) - output_cost,
        "output_cost": output_cost,
    }


def summarize(records: list[dict], config: dict, questions: list[dict]) -> dict:
    arms = config["arms"]
    shared, by_arm = report.paired(records, list(arms))
    needed = report.questions_needed(config["quality_tolerance"])
    data = {
        "provider": config["provider"],
        "answered": len(shared),
        "planned": len(questions),
        "needed": needed,
        "tolerance": config["quality_tolerance"],
        "spent": sum(r["cost_usd"] for r in records),
        "updated": max((r["asked_at"] for r in records if "asked_at" in r), default=None),
        "headline": "No results yet: run the test first",
        "options": [],
        "questions": [],
    }
    if not shared:
        return data

    rows = {arm: [by_arm[arm][q] for q in shared] for arm in arms}
    large, small = rows["A"], rows["B"]
    large_costs = [r["cost_usd"] for r in large]

    def option(name, detail, costs, correct, real):
        accuracy, cost = statistics.fmean(correct), statistics.fmean(costs)
        per_correct = report.cost_per_correct(cost, accuracy)
        return {
            "name": name,
            "detail": detail,
            "real": real,
            "cost": cost,
            "accuracy": accuracy,
            "correct": sum(correct),
            "per_correct": None if math.isinf(per_correct) else per_correct,
            "change": cost_change(large_costs, costs, config["seed"]),
            "cheaper_on": sum(c < l for c, l in zip(costs, large_costs)),
        }

    for arm, answers in rows.items():
        settings = arms[arm]
        entry = option(
            settings["label"].capitalize(),
            f"{settings['model']}, {settings['effort']} effort",
            [r["cost_usd"] for r in answers],
            [r["correct"] for r in answers],
            real=True,
        )
        entry["parts"] = cost_parts(answers, config["prices"][settings["model"]])
        entry["total"] = sum(r["cost_usd"] for r in answers)
        if arm == "A":
            entry.update(baseline=True, state="base", verdict="Everything is compared with this")
        else:
            _, low, high = report.accuracy_gap(large, answers, config["seed"])
            quality = report.quality_state(len(shared), low, high, config["quality_tolerance"])
            entry["state"], entry["verdict"] = judge(entry["change"], quality)
        data["options"].append(entry)
    data["headline"], data["after"] = headline([o for o in data["options"] if not o.get("baseline")])

    pairs = list(zip(large, small))
    calculated = [
        (
            "Random 50/50 split",
            "half the questions go to the small model by luck",
            [(l["cost_usd"] + s["cost_usd"]) / 2 for l, s in pairs],
            [(l["correct"] + s["correct"]) / 2 for l, s in pairs],
            "A real router must beat this",
        ),
        (
            "Perfect router",
            "knows in advance when the small model is right",
            [s["cost_usd"] if s["correct"] else l["cost_usd"] for l, s in pairs],
            [l["correct"] or s["correct"] for l, s in pairs],
            "Best case, a real one will do worse",
        ),
        (
            "Perfect fallback",
            "small first, then large only when the answer is wrong",
            [s["cost_usd"] + (0 if s["correct"] else l["cost_usd"]) for l, s in pairs],
            [l["correct"] or s["correct"] for l, s in pairs],
            "Best case, checking answers costs extra",
        ),
    ]
    for name, detail, costs, correct, verdict in calculated:
        data["options"].append({**option(name, detail, costs, correct, real=False), "state": "calc", "verdict": verdict})

    texts = {q["id"]: q["question"] for q in questions}
    data["questions"] = [
        {
            "text": texts.get(q, q),
            "answers": [{"cost": rows[arm][i]["cost_usd"], "correct": rows[arm][i]["correct"]} for arm in arms],
        }
        for i, q in enumerate(shared)
    ]
    return data


def write(path: Path, records: list[dict], config: dict, questions: list[dict]) -> None:
    # "<" is escaped so that no question text can close the script tag.
    data = json.dumps(summarize(records, config, questions), ensure_ascii=False).replace("<", "\\u003c")
    path.write_text(TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", data), encoding="utf-8", newline="\n")
