"""Phase 0: ask every question in every arm, save each answer, write the report and dashboard.

    uv run phase0/run.py gemini --limit 2      # small first check
    uv run phase0/run.py gemini                # full run; run again to resume
    uv run phase0/run.py gemini --report-only  # no API calls

Use "claude" in place of "gemini" for the Claude API.
"""

import argparse
import asyncio
import hashlib
import json
import random
import re
import string
import sys
import tomllib
import webbrowser
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import dashboard
import report
from providers import PROVIDERS, CallFailed, OutOfQuota, Rejected

HERE = Path(__file__).resolve().parent
PROMPT = (
    "Answer this multiple-choice question. Keep any explanation brief. "
    "End with one line in exactly this form: ANSWER: <letter>\n\n{question}\n\n{options}"
)
ANSWER = re.compile(r"ANSWER\s*:\s*\(?([A-Z])\b", re.IGNORECASE)


class Budget:
    """Spending cap. Each call reserves its worst-case cost before it starts."""

    def __init__(self, cap: float, spent: float = 0.0):
        self.cap, self.spent, self.reserved = cap, spent, 0.0
        self._changed = asyncio.Condition()

    async def reserve(self, amount: float) -> bool:
        """Wait until `amount` fits. False if it cannot fit even with nothing running."""
        async with self._changed:
            while self.spent + self.reserved + amount > self.cap:
                if self.reserved < 1e-9:
                    return False
                await self._changed.wait()
            self.reserved += amount
            return True

    async def settle(self, reserved: float, actual: float) -> None:
        async with self._changed:
            self.reserved -= reserved
            self.spent += actual
            self._changed.notify_all()


def build_prompt(question: dict) -> str:
    options = "\n".join(
        f"{letter}. {text}" for letter, text in zip(string.ascii_uppercase, question["options"])
    )
    return PROMPT.format(question=question["question"], options=options)


def parse_answer(text: str, option_count: int) -> str | None:
    """Letter from the last ANSWER line, or None if there is no valid one."""
    found = ANSWER.findall(text.replace("*", ""))
    if not found:
        return None
    letter = found[-1].upper()
    return letter if letter in string.ascii_uppercase[:option_count] else None


def token_cost(tokens: dict, price: dict) -> float:
    """USD. The three input counts never overlap (docs/02-cost-model.md, section 1)."""
    return sum(tokens[kind] * price[kind] for kind in ("input", "cache_write", "cache_read", "output")) / 1e6


def worst_case_cost(prompt: str, max_tokens: int, price: dict) -> float:
    # A token is at least one byte, so bytes are a safe upper bound on prompt tokens.
    tokens = {"input": len(prompt.encode()) + 200, "cache_write": 0, "cache_read": 0, "output": max_tokens}
    return token_cost(tokens, price)


async def ask(provider, arm: dict, question: dict, max_tokens: int, price: dict) -> dict:
    reply = await provider.ask(arm["model"], arm["effort"], build_prompt(question), max_tokens)
    predicted = parse_answer(reply.text, len(question["options"])) if reply.finished else None
    return {
        "status": "ok",
        "asked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **asdict(reply),
        "predicted": predicted,
        "correct": predicted == question["answer"],
        "cost_usd": token_cost(reply.tokens, price),
    }


async def run_all(provider, config: dict, questions: list[dict], path: Path) -> str | None:
    """Run every missing (arm, question) pair. Returns why it stopped early, or None if it finished."""
    records = report.load_records(path)
    done = {(r["arm"], r["question_id"]) for r in records if r["status"] == "ok"}
    budget = Budget(config["max_usd"], sum(r["cost_usd"] for r in records))
    slots = asyncio.Semaphore(config["concurrency"])
    # Finish one question before the next, so stopping early still leaves complete sets to compare.
    # Shuffle the arms within it, so none always goes first.
    rng = random.Random(config["seed"])
    jobs = [
        (arm, question)
        for question in questions
        for arm in rng.sample(list(config["arms"]), len(config["arms"]))
        if (arm, question["id"]) not in done
    ]
    finished = 0
    stopped = None

    async def job(arm_name: str, question: dict, out) -> None:
        nonlocal finished, stopped
        arm = config["arms"][arm_name]
        price = config["prices"][arm["model"]]
        worst = worst_case_cost(build_prompt(question), config["max_tokens"], price)
        async with slots:
            if stopped:
                return
            if not await budget.reserve(worst):
                stopped = f"reached the ${config['max_usd']:.2f} cap"
                return
            actual = worst
            try:
                try:
                    result = await ask(provider, arm, question, config["max_tokens"], price)
                except OutOfQuota as error:
                    actual = 0.0
                    stopped = f"no requests left for now ({error})"
                    return
                except CallFailed as error:
                    cost = worst if error.maybe_billed else 0.0
                    result = {"status": "error", "error": str(error), "cost_usd": cost}
                actual = result["cost_usd"]
            finally:
                await budget.settle(worst, actual)
            out.write(json.dumps({"arm": arm_name, "question_id": question["id"], **result}, ensure_ascii=False) + "\n")
            out.flush()
            finished += 1
            if finished % 10 == 0 or finished == len(jobs):
                print(f"  {finished}/{len(jobs)} calls, ${budget.spent:.3f} at list price", file=sys.stderr)

    with path.open("a", encoding="utf-8", newline="\n") as out:
        async with asyncio.TaskGroup() as group:
            for arm_name, question in jobs:
                group.create_task(job(arm_name, question, out))
    return stopped


def questions_hash(questions: list[dict]) -> str:
    return hashlib.sha256(json.dumps(questions).encode()).hexdigest()


def check_same_setup(run_dir: Path, config: dict, questions: list[dict]) -> None:
    """Refuse to mix answers from different settings in one run folder."""
    setup = {key: config[key] for key in ("arms", "prices", "max_tokens", "concurrency")}
    setup["prompt"] = PROMPT
    setup["questions_sha256"] = questions_hash(questions)
    saved = run_dir / "setup.json"
    if saved.exists():
        before = json.loads(saved.read_text(encoding="utf-8"))
        if before == setup:
            return
        # Questions may be added at the end: the earlier ones are the same, so their answers still count.
        added = any(questions_hash(questions[:n]) == before["questions_sha256"] for n in range(1, len(questions)))
        if not added or {**before, "questions_sha256": setup["questions_sha256"]} != setup:
            sys.exit(f"Settings changed since {run_dir} was started. Use a new --name.")
        saved.write_text(json.dumps(setup, indent=2) + "\n", encoding="utf-8")
    else:
        run_dir.mkdir(parents=True, exist_ok=True)
        saved.write_text(json.dumps(setup, indent=2) + "\n", encoding="utf-8")


async def call_api(config: dict, questions: list[dict], path: Path) -> str | None:
    provider = PROVIDERS[config["provider"]](config)
    try:
        return await run_all(provider, config, questions, path)
    finally:
        await provider.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("provider", nargs="?", choices=sorted(PROVIDERS), default="claude")
    parser.add_argument("--name", help="run folder name (default: the provider)")
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--limit", type=int, help="only the first N questions")
    parser.add_argument("--report-only", action="store_true", help="no API calls")
    parser.add_argument("--open", action="store_true", help="open the dashboard in the browser")
    args = parser.parse_args()

    config = tomllib.loads((HERE / f"{args.provider}.toml").read_text(encoding="utf-8"))
    questions_file = HERE / config["questions"]
    questions = [json.loads(line) for line in questions_file.read_text(encoding="utf-8").splitlines()]
    run_dir = args.results / (args.name or args.provider)
    path = run_dir / "records.jsonl"

    stopped = None
    if not args.report_only:
        check_same_setup(run_dir, config, questions)
        rejected = None
        try:
            stopped = asyncio.run(call_api(config, questions[: args.limit], path))
        except* Rejected as group:
            rejected = group.exceptions[0]
        if rejected:
            sys.exit(f"The API rejected the request: {rejected}")
    records = report.load_records(path)
    print(report.render(records, config))
    run_dir.mkdir(parents=True, exist_ok=True)
    page = run_dir / "dashboard.html"
    dashboard.write(page, records, config, questions)
    print(f"\nDashboard: {page}")
    if args.open:
        webbrowser.open(page.resolve().as_uri())
    if stopped:
        sys.exit(f"\nStopped early: {stopped}. Saved answers are kept; run the same command to continue.")


if __name__ == "__main__":
    main()
