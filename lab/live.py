"""Issue 7 with real, free API calls: does less thinking cost less without more wrong answers?

    uv run --env-file .env lab/live.py            # about 100 calls, 7 minutes; can be stopped and continued

Goes through the real proxy, so it also checks the proxy against the real Gemini API. Questions come from phase0/.
Uses one free key, within its limits. Never sends anything but these public questions.
"""

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import httpx2
import numpy as np

from runs import HERE

sys.path.insert(0, str(HERE.parent / "phase0"))
from cache import Cache
from fake_backend import Running
from run import build_prompt, parse_answer
from server import HERE as GATEWAY, Gateway, build_app, load_config

MODEL, EFFORTS = "gemini-3.5-flash-lite", ("high", "minimal")
RAW, RESULT = HERE / "results" / "live_effort.jsonl", HERE / "results" / "live.json"


def ask_all(count: int, per_minute: float) -> None:
    done = {(r["id"], r["effort"]) for r in map(json.loads, RAW.read_text(encoding="utf-8").splitlines())} if RAW.exists() else set()
    questions = [json.loads(line) for line in (HERE.parent / "phase0" / "questions.jsonl").read_text(encoding="utf-8").splitlines()][:count]
    todo = [(q, e) for q in questions for e in EFFORTS if (q["id"], e) not in done]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        config = load_config(GATEWAY / "gateway.toml")
        config["server"]["log"] = str(Path(folder) / "log.jsonl")
        gateway = Gateway(config, Cache(), {"GEMINI_API_KEY": os.environ["GEMINI_API_KEY"]})
        front = Running(build_app(gateway))
        client = httpx2.Client(timeout=300)
        RAW.parent.mkdir(exist_ok=True)
        refused = 0
        for number, (question, effort) in enumerate(todo, 1):
            begin = time.perf_counter()
            answer = client.post(f"http://127.0.0.1:{front.port}/v1/chat/completions", json={
                "model": MODEL, "reasoning_effort": effort, "messages": [{"role": "user", "content": build_prompt(question)}]})
            if answer.status_code != 200:
                refused += 1
                print(f"{answer.status_code}: {answer.text[:200]}")
                if refused >= (3 if answer.status_code == 429 else 8):
                    print("Stopping: the free limit is used up, or the model is too busy. Run this again later to continue.")
                    break
                time.sleep(20)
                continue
            refused, record = 0, json.loads(Path(config["server"]["log"]).read_text(encoding="utf-8").splitlines()[-1])
            text = answer.json()["choices"][0]["message"].get("content") or ""
            row = {"id": question["id"], "effort": effort, "right": parse_answer(text, len(question["options"])) == question["answer"],
                   "tokens": record["tokens"], "cost_usd": record["cost_usd"], "seconds": record["total_s"]}
            with RAW.open("a", encoding="utf-8", newline="\n") as out:
                out.write(json.dumps(row) + "\n")
            if number % 10 == 0:
                print(f"{number}/{len(todo)}", flush=True)
            time.sleep(max(0.0, 60 / per_minute - (time.perf_counter() - begin)))
        front.stop()


def summary() -> dict:
    rows = [json.loads(line) for line in RAW.read_text(encoding="utf-8").splitlines()]
    by = {e: {r["id"]: r for r in rows if r["effort"] == e} for e in EFFORTS}
    both = sorted(set(by["high"]) & set(by["minimal"]))
    if not both:
        sys.exit("No question has been answered at both effort levels yet.")
    get = lambda e, f: np.array([f(by[e][i]) for i in both], float)
    right = {e: get(e, lambda r: r["right"]) for e in EFFORTS}
    out = {e: get(e, lambda r: r["tokens"]["output"]) for e in EFFORTS}
    rng, gap = np.random.default_rng(0), right["minimal"] - right["high"]
    draws = [100 * gap[rng.integers(0, len(both), len(both))].mean() for _ in range(2000)]
    low, high = np.percentile(draws, [2.5, 97.5])
    result = {"questions": len(both), **{e: {"right": float(right[e].mean()), "output_tokens": float(out[e].mean()),
              "cost_usd": float(get(e, lambda r: r["cost_usd"]).mean()), "seconds": float(np.median(get(e, lambda r: r["seconds"])))} for e in EFFORTS},
              "points_lost": [100 * float(gap.mean()), float(low), float(high)],
              "passed": bool(out["minimal"].mean() < out["high"].mean() and gap.mean() >= -0.01)}
    RESULT.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--questions", type=int, default=50)
    parser.add_argument("--per-minute", type=float, default=14)
    args = parser.parse_args()
    ask_all(args.questions, args.per_minute)
    print(json.dumps(summary(), indent=1))
