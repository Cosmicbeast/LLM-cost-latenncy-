"""Issue 6, second attempt: can a small model that reads the chat tell which tasks need the big model?

    uv run --env-file .env lab/judge.py            # 278 free Gemini calls, about 25 minutes; can be stopped and continued
    uv run lab/judge.py --only-score               # no calls

The rules were written down before the first result: docs/11-stories.md, "Second attempt at issue 6".
Sends only public benchmark data (tau2-bench).
"""

import argparse
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx2
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from fetch import SOURCE
from policies import Choice, resamples, spread
from runs import HERE, Table, load, spent, until_first_change, until_first_request
from train import unseen

MODEL, PRICES = "gemini-3.5-flash-lite", {"input": 0.30, "output": 2.50}
URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
CHEAP, BIGS = "gpt-4.1-mini", ("claude-3.7-sonnet", "o4-mini")
RAW, RESULT = HERE / "results" / "judge.jsonl", HERE / "results" / "judge.json"
RULES = {"airline": ["airline/policy.md"], "retail": ["retail/policy.md"], "telecom": ["telecom/main_policy.md", "telecom/tech_support_manual.md"]}
SHAPE = {"type": "json_schema", "json_schema": {"name": "verdict", "schema": {
    "type": "object", "properties": {"concerns": {"type": "string"}, "percent": {"type": "integer"}}, "required": ["concerns", "percent"]}}}
PROMPT = """You check the work of a customer service agent. Below are the agent's rules, the conversation so far, and the agent's last step. If that step is a tool call, it has not been carried out yet.

Is the agent on the way to solving the whole request correctly, exactly by the rules? Look for: a rule that is broken, a wrong or missing detail in the planned call, a check that was skipped, a part of the request that was forgotten, or a transfer to a human that was not needed.

Write your concerns in at most 40 words. Then give `percent`: the chance from 0 to 100 that the agent solves the whole request correctly.

<rules>
{rules}
</rules>

<conversation>
{chat}
</conversation>"""


def rules(domain: str) -> str:
    texts = []
    for name in RULES[domain]:
        path = HERE / "data" / name.replace("/", "_")
        if not path.exists():
            answer = httpx2.get(SOURCE.replace("results/final/", "domains/") + name, timeout=60)
            answer.raise_for_status()
            path.write_bytes(answer.content)
        texts.append(path.read_text(encoding="utf-8"))
    return "\n\n".join(texts)


def as_text(messages: list[dict]) -> str:
    lines = []
    for m in messages:
        if m.get("content"):
            lines.append(f"{'customer' if m['role'] == 'user' else 'agent' if m['role'] == 'assistant' else 'tool result'}: {m['content']}")
        lines += [f"agent calls {c['function']['name']}({c['function']['arguments']})" for c in m.get("tool_calls") or []]
    return "\n".join(lines)


def ask_all(runs: list[dict], per_minute: float) -> None:
    done = {(r["domain"], r["task"]) for r in map(json.loads, RAW.read_text(encoding="utf-8").splitlines())} if RAW.exists() else set()
    todo = [r for r in runs if (r["domain"], r["task"]) not in done]
    texts = {d: rules(d) for d in RULES}
    lock, stop, next_at = threading.Lock(), threading.Event(), [time.monotonic()]
    client = httpx2.Client(timeout=120, headers={"authorization": f"Bearer {os.environ['GEMINI_API_KEY']}"})

    def one(run: dict) -> None:
        prompt = PROMPT.format(rules=texts[run["domain"]], chat=as_text(until_first_change(run["messages"])))
        body = {"model": MODEL, "reasoning_effort": "low", "response_format": SHAPE, "messages": [{"role": "user", "content": prompt}]}
        for attempt in range(6):
            with lock:
                wait = next_at[0] - time.monotonic()
                next_at[0] = max(next_at[0], time.monotonic()) + 60 / per_minute
            time.sleep(max(wait, 0))
            if stop.is_set():
                return
            try:
                answer = client.post(URL, json=body)
            except httpx2.HTTPError as error:
                print(type(error).__name__, flush=True)
                continue
            if answer.status_code == 200:
                break
            print(answer.status_code, answer.text[:300].replace("\n", " "), flush=True)
            if "PerDay" in answer.text or answer.status_code in (400, 401, 403):
                return stop.set()
            time.sleep(20)
        else:
            return
        got, usage = answer.json(), answer.json()["usage"]
        try:
            verdict = json.loads(got["choices"][0]["message"]["content"])
            percent = min(max(int(verdict["percent"]), 0), 100)
        except (ValueError, KeyError, TypeError):
            return print("unreadable answer, asked again next time", flush=True)
        usd = (usage["prompt_tokens"] * PRICES["input"] + (usage["total_tokens"] - usage["prompt_tokens"]) * PRICES["output"]) / 1e6
        with lock, RAW.open("a", encoding="utf-8", newline="\n") as out:
            out.write(json.dumps({"domain": run["domain"], "task": run["task"], "percent": percent, "concerns": verdict["concerns"], "usd": usd}) + "\n")

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(one, todo))


def score(table: Table) -> dict:
    verdicts = {(r["domain"], r["task"]): r for r in map(json.loads, RAW.read_text(encoding="utf-8").splitlines())}
    runs, groups = table.runs(CHEAP)
    if missing := sum(t not in verdicts for t in table.tasks):
        raise SystemExit(f"{missing} of {len(table.tasks)} tasks have no verdict yet. Run this again to continue.")
    passed_all = np.array([r["passed"] for r in runs], float)
    chances = {"cheap": passed_all, **{b: table.rate(b)[groups] for b in BIGS}}
    first = unseen([until_first_request(r["messages"]) for r in runs], chances, groups)
    later = unseen([until_first_change(r["messages"]) for r in runs], chances, groups)
    mine = np.array([i for i, r in enumerate(runs) if r["trial"] == 0])
    tasks, passed = groups[mine], passed_all[mine]
    seen = [verdicts[table.tasks[t]] for t in tasks]
    percent, usd = np.array([v["percent"] / 100 for v in seen]), np.array([v["usd"] for v in seen])
    cost = np.array([runs[i]["cost"] for i in mine])
    sunk = np.array([spent(until_first_change(runs[i]["messages"])) for i in mine])
    order = np.empty(len(table.tasks), int)
    order[tasks] = np.arange(len(tasks))
    draws, rows = [order[d] for d in resamples(np.arange(len(tasks)))], np.arange(len(tasks))
    result = {"tasks": len(tasks), "judge_usd_per_task": float(usd.mean()), "judge_finds_failures_auc": float(roc_auc_score(passed, percent)),
              "first_message_auc": float(roc_auc_score(passed, first["cheap"][mine])), "later_chat_auc": float(roc_auc_score(passed, later["cheap"][mine])), "pairs": {}}
    gains, points = [], []
    for big in BIGS:
        helps, helps_later = (first[big] - first["cheap"])[mine], (later[big] - later["cheap"])[mine]
        X = np.c_[helps, helps_later, percent]
        X = (X - X.mean(0)) / X.std(0)
        target, guess = table.rate(big)[tasks] - passed, np.zeros(len(tasks))
        for seed in range(5):
            shuffled = np.random.default_rng(seed).permutation(len(table.tasks))[tasks]
            for fit_on, use_on in GroupKFold(10).split(X, groups=shuffled):
                guess[use_on] += Ridge(alpha=1.0).fit(X[fit_on], target[fit_on]).predict(X[use_on]) / 5
        start = Choice(passed, cost, table.rate(big), table.cost(big), np.zeros(len(tasks)), tasks)
        after = Choice(passed, cost + usd, table.rate(big), table.cost(big), sunk + usd, tasks)

        def gain(rows):
            budgets = np.linspace(*start.curve(helps, rows)[1][[0, -1]], 9)
            return 100 * (after.at_cost(guess, rows, budgets) - start.at_cost(helps, rows, budgets)).mean()

        points.append(gain(rows)), gains.append([gain(d) for d in draws])
        result["pairs"][big] = [points[-1], *spread(gains[-1])]
    result["judge_over_first"] = [float(np.mean(points)), *spread(np.mean(gains, axis=0))]
    result["passed"] = result["judge_over_first"][1] > 0
    RESULT.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only-score", action="store_true")
    parser.add_argument("--per-minute", type=float, default=12)
    parser.add_argument("--first", type=int, help="ask about only this many tasks, and do not score")
    args = parser.parse_args()
    table = Table(load())
    if not args.only_score:
        ask_all([r for r in table.runs(CHEAP)[0] if r["trial"] == 0][: args.first], args.per_minute)
    if not args.first:
        print(json.dumps(score(table), indent=1))


if __name__ == "__main__":
    main()
