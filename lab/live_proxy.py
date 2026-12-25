"""Does the proxy work with the real Gemini API? Checks each main feature once. About 15 free calls, 1 minute.

    uv run --env-file .env lab/live_proxy.py

Uses only the small model, except for the last check: it needs `gemini-helium` to be out of free calls for today
(Phase 0 uses them up) and then checks that `auto` still answers. If there are calls left, it is skipped.
"""

import json
import logging
import os
import sys
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gateway"))

from cache import Cache  # noqa: E402
from fake_backend import Running  # noqa: E402
from server import HERE as GATEWAY, Gateway, build_app, load_config  # noqa: E402

SMALL, BIG = "gemini-3.5-flash-lite", "gemini-helium"
RESULT = HERE / "results" / "live_proxy.json"
TOOL = {"type": "function", "function": {"name": "get_stock", "description": "Units in stock for a product",
        "parameters": {"type": "object", "properties": {"product": {"type": "string"}}, "required": ["product"]}}}
SHAPE = {"type": "json_schema", "json_schema": {"name": "city", "schema": {
    "type": "object", "properties": {"city": {"type": "string"}, "country": {"type": "string"}}, "required": ["city", "country"]}}}


class Proxy:
    def __init__(self, folder: str, key: str):
        config = load_config(GATEWAY / "gateway.toml")
        config["server"]["log"] = str(Path(folder) / "log.jsonl")
        config["reuse"]["audit"] = 0.0  # an audit would turn a cache hit into a call at random
        config["providers"]["gemini"]["timeout_s"] = 60
        self.gateway = Gateway(config, Cache(), {"GEMINI_API_KEY": key})
        self.front = Running(build_app(self.gateway))
        self.client = httpx2.Client(base_url=f"http://127.0.0.1:{self.front.port}", timeout=150)
        self.log = Path(config["server"]["log"])

    def ask(self, content, model=SMALL, history=(), **fields):
        """Waits out short rate limits and overloads, because they say nothing about the proxy."""
        body = {"model": model, "messages": [*history, {"role": "user", "content": content}] if content else list(history), **fields}
        for wait in (15, 30, 0):
            answer = self.client.post("/v1/chat/completions", json=body)
            if answer.status_code not in (429, 502, 503) or not wait:
                return answer
            time.sleep(wait)

    def records(self):
        return [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines()]

    def stop(self):
        self.client.close(), self.front.stop(), self.gateway.log_file.close()


def message(answer) -> dict:
    assert answer.status_code == 200, f"{answer.status_code}: {answer.text[:300]}"
    return answer.json()["choices"][0]["message"]


def reuse(p: Proxy) -> str:
    question = f"What is the capital of Peru? One word. (note {uuid.uuid4().hex[:6]})"
    first = p.ask(question, user="ann")
    text = message(first)["content"]
    assert "Lima" in text, text
    begin = time.perf_counter()
    again = p.ask(question, user="ann")
    ms = 1000 * (time.perf_counter() - begin)
    assert again.headers["x-gateway-path"] == "cache_exact", again.headers["x-gateway-path"]
    assert message(again)["content"] == text
    other = p.ask(question, user="bob")
    assert other.headers["x-gateway-path"] == "model", "another user got the saved answer"
    return f"second time from the cache in {ms:.0f} ms, another user did not get it"


def streaming(p: Proxy) -> str:
    body = {"model": SMALL, "stream": True, "messages": [{"role": "user", "content": f"Count from 1 to 40 in words. {uuid.uuid4().hex[:6]}"}]}
    for wait in (15, 30, 0):
        with p.client.stream("POST", "/v1/chat/completions", json=body) as answer:
            lines = [line for line in answer.iter_lines() if line.startswith("data:")]
        if answer.status_code == 200 or not wait:
            break
        time.sleep(wait)
    assert answer.status_code == 200, answer.status_code
    assert lines[-1] == "data: [DONE]", lines[-1]
    chunks = [json.loads(line[5:]) for line in lines[:-1]]
    text = "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks if c.get("choices"))
    assert "forty" in text.lower(), text[-100:]
    return f"{len(chunks)} parts, ended properly"


def tools(p: Proxy) -> str:
    history = [{"role": "user", "content": "How many blue mugs are in stock? Use the tool."}]
    asked = message(p.ask(None, history=history, tools=[TOOL]))
    call = asked["tool_calls"][0]
    assert call["function"]["name"] == "get_stock"
    history += [asked, {"role": "tool", "tool_call_id": call["id"], "content": '{"units": 37}'}]
    text = message(p.ask(None, history=history, tools=[TOOL]))["content"]
    assert "37" in text, text
    return "the tool was called and its result was used"


def structured(p: Proxy) -> str:
    found = json.loads(message(p.ask("Where is the Eiffel Tower?", response_format=SHAPE))["content"])
    assert found["city"] == "Paris" and "country" in found, found
    return "answered in the asked JSON shape"


def cut_off(p: Proxy) -> str:
    question = f"Write 300 words about rivers. {uuid.uuid4().hex[:6]}"
    answers = [p.ask(question, max_tokens=20) for _ in range(2)]
    for a in answers:
        message(a)
        assert a.json()["choices"][0]["finish_reason"] == "length", a.json()["choices"][0]["finish_reason"]
    assert answers[1].headers["x-gateway-path"] == "model", "a cut-off answer was saved"
    return "a cut-off answer is not saved"


def wrong_key(_: Proxy) -> str:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        p = Proxy(folder, "not-a-real-key")
        try:
            answer = p.ask("hi")
        finally:
            p.stop()
    assert answer.status_code in (400, 401, 403) and isinstance(answer.json(), dict) and "error" in answer.json(), answer.text[:200]
    return f"clear error {answer.status_code}"


def big_model_used_up(p: Proxy) -> str | None:
    history = []
    direct = p.client.post("/v1/chat/completions", json={"model": BIG, "messages": [{"role": "user", "content": "Say hi."}]})
    if direct.status_code != 429:
        return None
    assert "error" in direct.json()
    for question in ("My name is Asha and I sell 14 mugs at 3 euros each. What is the total?", "And with 10% off?", "What is my name?"):
        history.append({"role": "user", "content": question})
        answer = p.ask(None, model="auto", history=history)
        history.append(message(answer))
        assert answer.headers["x-gateway-model"].startswith(SMALL), answer.headers["x-gateway-model"]
    text = history[-1]["content"]
    assert "Asha" in text and "42" in history[1]["content"] and "37.8" in history[3]["content"].replace(",", "."), text
    return "3-turn chat on `auto` was answered by the small model, nothing was lost"


def run(check, p: Proxy) -> dict:
    begin = time.perf_counter()
    try:
        note = check(p)
        status = "passed" if note else "skipped"
    except Exception as error:
        status, note = "FAILED", f"{type(error).__name__}: {str(error)[:300]}"
    return {"check": check.__name__, "status": status, "note": note or "gemini-helium still has free calls", "seconds": round(time.perf_counter() - begin, 1)}


def main() -> None:
    logging.disable(logging.WARNING)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        p = Proxy(folder, os.environ["GEMINI_API_KEY"])
        with ThreadPoolExecutor(3) as pool:
            rows = list(pool.map(lambda c: run(c, p), (reuse, streaming, tools, structured, cut_off, wrong_key)))
        rows.append(run(big_model_used_up, p))
        time.sleep(0.5)
        done = [r for r in p.records() if r["status"] == 200 and r["path"] == "model"]
        unpriced = sum(not r["cost_usd"] for r in done)
        rows.append({"check": "costs", "status": "FAILED" if unpriced or not done else "passed", "seconds": 0,
                     "note": f"{len(done) - unpriced} of {len(done)} real answers have a cost, ${sum(r['cost_usd'] or 0 for r in done):.5f} at list prices"})
        p.stop()
    RESULT.write_text(json.dumps({"date": time.strftime("%Y-%m-%d"), "checks": rows}, indent=1), encoding="utf-8")
    for r in rows:
        print(f"{r['status']:8} {r['check']:18} {r['seconds']:5.1f} s  {r['note']}")
    sys.exit(any(r["status"] == "FAILED" for r in rows))


if __name__ == "__main__":
    main()
