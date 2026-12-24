"""Issue 1 on the real Gemini API: does counting the lost prefix discount save money in long chats? About 100 free calls.

    uv run --env-file .env lab/live_chat.py

Real: the calls, the token counts and which tokens Gemini discounted. Not real: how hard each question is (written in the
script, the same for all three ways) and the big model. Free tiers give the big models only 20 calls a day, so a second
small model plays the big one, at the big one's price.
"""

import json
import logging
import os
import random
import sys
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx2

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "gateway"), str(HERE)]

from fake_backend import Running  # noqa: E402
from prove_proxy import SaysSo  # noqa: E402
from server import HERE as GATEWAY, Gateway, build_app, load_config  # noqa: E402

CHEAP, BIG = "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"
CHATS, TURNS, PAUSE_S = 4, 8, 14
WAYS = ("always big", "ignores the discount", "ours")
RESULT = HERE / "results" / "live_chat.json"
QUESTIONS = ["Name the first failure mode in the text.", "Which issue is about prefix caching?", "Name one paper from the text.", "What is drift, in one sentence?",
             "Which failure mode is about attacks?", "Name another paper.", "What does the text say about caches?", "Summarise the text in one sentence."]


def play(way: str, chat: int) -> dict:
    """One chat through its own proxy. `clean`: no outage forced a switch, so the cost shows the routing alone."""
    text = (HERE.parent / "llm_routing_layer_report.md").read_text(encoding="utf-8")[:36_000]
    rng, rows, clean = random.Random(chat), [], True
    config = load_config(GATEWAY / "gateway.toml")
    config["providers"]["gemini"]["timeout_s"] = 40
    config["models"][BIG] = {**config["models"]["gemini-helium"], "output_ratio_before": 1.0}
    config["models"][BIG].pop("calls_per_day", None)
    for option in config["auto"]["options"]:
        option["model"] = BIG if option["model"] == "gemini-helium" else option["model"]
        if option["model"] == BIG:
            option["effort"] = "minimal"
    config["auto"].update(expected_calls=TURNS, baseline=BIG)
    config["backups"] = {"share": 0.0}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        config["server"]["log"] = str(Path(folder) / "log.jsonl")
        gateway = Gateway(config, None, {"GEMINI_API_KEY": os.environ["GEMINI_API_KEY"]})
        gateway.estimator = SaysSo()
        if way == "ignores the discount":
            gateway.sessions.warm = lambda session, model: 10**9
        front = Running(build_app(gateway))
        client = httpx2.Client(base_url=f"http://127.0.0.1:{front.port}", timeout=180)
        messages = [{"role": "system", "content": f"{uuid.uuid4().hex}\nAnswer briefly from this text.\n{text}"}]
        for question in QUESTIONS[:TURNS]:
            chance = rng.choice([0.55, 0.9, 0.9])  # one question in three is hard for the small model
            messages.append({"role": "user", "content": f"{question} <{chance} 0.95>"})
            body = {"model": BIG if way == "always big" else "auto", "messages": messages, "max_tokens": 300}
            if way == "always big":
                body["reasoning_effort"] = "minimal"
            for _ in range(3):
                answer = client.post("/v1/chat/completions", json=body)
                if answer.status_code == 200:
                    break
                time.sleep(15)
            if answer.status_code != 200:
                clean = False
                break
            messages.append({"role": "assistant", "content": answer.json()["choices"][0]["message"].get("content") or "ok"})
            big = way == "always big" or answer.headers["x-gateway-model"].startswith(BIG)
            rows.append({"big": big, "right": 0.95 if big else chance})
            time.sleep(PAUSE_S)
        time.sleep(0.5)
        log = [json.loads(line) for line in Path(config["server"]["log"]).read_text(encoding="utf-8").splitlines()]
        client.close(), front.stop(), gateway.log_file.close()
    if way != "always big":  # with a named model an outage is only a repeat, with `auto` it is a forced switch
        clean = clean and all(len(r["attempts"]) == 1 for r in log)
    done = [r for r in log if r["status"] == 200]
    rows = [{**row, "usd": r["cost_usd"], "seconds": r["total_s"], **(r["tokens"] or {})} for row, r in zip(rows, done)]
    return {"way": way, "chat": chat, "clean": clean and len(rows) == TURNS, "rows": rows}


def main() -> None:
    logging.disable(logging.WARNING)
    chats = json.loads(RESULT.read_text(encoding="utf-8"))["chats"] if RESULT.exists() and "--more" in sys.argv else []
    first = max((c["chat"] for c in chats), default=-1) + 1
    with ThreadPoolExecutor(6) as pool:
        for job in as_completed([pool.submit(play, way, first + c) for c in range(CHATS) for way in WAYS]):
            chats.append(job.result())
            save(chats)
    print(json.dumps(save(chats), indent=1))


def save(chats: list[dict]) -> dict:
    """Compares only chats that went through cleanly in all three ways, so each way got the same questions."""
    clean = [{c["chat"] for c in chats if c["way"] == way and c["clean"]} for way in WAYS]
    same, result = set.intersection(*clean), {}
    for way in WAYS:
        mine = [c["rows"] for c in chats if c["way"] == way and c["chat"] in same]
        rows, later = [r for m in mine for r in m], [r for m in mine for r in m[1:]]
        if rows:
            result[way] = {
                "chats": len(mine), "usd_per_chat": sum(r["usd"] for r in rows) / len(mine), "right": sum(r["right"] for r in rows) / len(rows),
                "big_calls": sum(r["big"] for r in rows), "switches": sum(a["big"] != b["big"] for m in mine for a, b in zip(m, m[1:])),
                "discounted": sum(r["cache_read"] for r in later) / sum(r["cache_read"] + r["input"] for r in later),
                "usd_each": [round(sum(r["usd"] for r in m), 5) for m in mine],
            }
    RESULT.write_text(json.dumps({"summary": result, "chats": chats}, indent=1), encoding="utf-8")
    return result


if __name__ == "__main__":
    main()
