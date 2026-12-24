"""Download finished agent runs from tau2-bench (MIT licence). Free, no API key. About 300 MB, kept as about 10 MB.

    uv run lab/fetch.py
"""

import gzip
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx2

DATA = Path(__file__).resolve().parent / "data" / "runs.json.gz"
# Pinned, so that everyone tests on the same runs.
SOURCE = "https://raw.githubusercontent.com/amazon-agi/tau2-bench-verified/864350a8971a8f8ee9e7b8472e2edc380a806b0c/data/tau2/results/final/"
MODELS = {  # cheapest first
    "gpt-4.1-mini": "gpt-4.1-mini-2025-04-14_{}_base",
    "o4-mini": "o4-mini-2025-04-16_{}_default",
    "gpt-4.1": "gpt-4.1-2025-04-14_{}_default",
    "claude-3.7-sonnet": "claude-3-7-sonnet-20250219_{}_default",
}
DOMAINS = ("airline", "retail", "telecom")
KEPT_CHARS = 2000  # per message; the features never look further


def as_openai(message: dict) -> dict | None:
    """The agent's view: the simulated user's own phone taps are left out, as a proxy would not see them."""
    role = message["role"]
    if (role == "tool" and message.get("requestor") == "user") or (role == "user" and not message.get("content")):
        return None
    kept = {"role": role, "content": (message.get("content") or "")[:KEPT_CHARS]}
    if role == "assistant":
        calls = message.get("tool_calls") or []
        if calls:
            kept["tool_calls"] = [{"function": {"name": c["name"], "arguments": json.dumps(c["arguments"], sort_keys=True)}} for c in calls]
        usage = message.get("usage") or {}
        kept["cost"], kept["tokens"] = message.get("cost") or 0.0, [usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)]
    return kept


def one_file(model: str, domain: str) -> list[dict]:
    url = f"{SOURCE}{MODELS[model].format(domain)}_gpt-4.1-2025-04-14_4trials.json"
    answer = httpx2.get(url, timeout=120, follow_redirects=True)
    answer.raise_for_status()
    return [
        {"domain": domain, "task": str(s["task_id"]), "model": model, "trial": s["trial"],
         "passed": s["reward_info"]["reward"] >= 0.999, "cost": s["agent_cost"], "seconds": s["duration"],
         "messages": [m for m in map(as_openai, s["messages"]) if m]}
        for s in answer.json()["simulations"]
    ]


def main() -> None:
    if DATA.exists():
        print(f"Already here: {DATA}")
        return
    begin = time.perf_counter()
    with ThreadPoolExecutor(6) as pool:
        jobs = [pool.submit(one_file, model, domain) for domain in DOMAINS for model in MODELS]
        runs = [run for job in jobs for run in job.result()]
    DATA.parent.mkdir(exist_ok=True)
    with gzip.open(DATA, "wt", encoding="utf-8", compresslevel=5) as out:
        json.dump(runs, out)
    print(f"{len(runs):,} runs, {DATA.stat().st_size / 1e6:.0f} MB kept, {time.perf_counter() - begin:.0f} s")


if __name__ == "__main__":
    main()
