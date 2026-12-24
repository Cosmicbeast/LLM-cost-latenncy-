"""Smart routing through the real proxy over real sockets, with two pretend providers (docs/11-stories.md, story 9)."""

import json
import time
from concurrent.futures import ThreadPoolExecutor

import httpx2
import pytest

from cache import Cache
from fake_backend import FakeBackend, Running
from server import HERE, Gateway, build_app, load_config
from test_gateway import URL, events

EASY, HARD = 0.95, 0.10  # chance that the cheap model passes


class FixedEstimate:
    """Stands in for the trained estimator: the word HARD in the request makes the task hard."""

    def passes(self, messages, robust=False):
        text = str(messages)
        cheap = EASY if "HARD" not in text and "HOPELESS" not in text else HARD
        return {"gpt-4.1-mini": cheap, "claude-3.7-sonnet": 0.12 if "HOPELESS" in text else 0.96}


class Two:
    def __init__(self, folder, **changes):
        self.gemini, self.router = FakeBackend(), FakeBackend()
        self.fakes = [Running(self.gemini.app), Running(self.router.app)]
        self.config = load_config(HERE / "gateway.toml")
        self.config["server"]["log"] = str(folder / "log.jsonl")
        for name, fake in zip(("gemini", "openrouter"), self.fakes):
            self.config["providers"][name]["base_url"] = f"http://127.0.0.1:{fake.port}/v1"
        self.config["reuse"]["audit"] = 0.0
        self.config["models"]["gemini-helium"].pop("calls_per_day")  # only the tests about it need a limit
        for section, values in changes.items():
            self.config.setdefault(section, {}).update(values)
        self.env = {"GEMINI_API_KEY": "g", "OPENROUTER_API_KEY": "o", "A": "key-a", "B": "key-b"}
        self.cache = Cache()
        self.gateway = Gateway(self.config, self.cache, self.env)
        self.gateway.estimator = FixedEstimate()
        self.front = Running(build_app(self.gateway))
        self.client = httpx2.Client(base_url=f"http://127.0.0.1:{self.front.port}", timeout=10)
        self.log = folder / "log.jsonl"

    def ask(self, text="hi", key="x", history=(), **fields):
        body = {"model": "auto", "messages": [*history, {"role": "user", "content": text}], **fields}
        return self.client.post(URL, json=body, headers={"authorization": f"Bearer {key}"})

    def last(self, count):
        for _ in range(400):
            rows = [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines()]
            if len(rows) >= count:
                return rows[-1]
            time.sleep(0.005)
        raise AssertionError(f"{len(rows)} records, expected {count}")

    def stop(self):
        self.client.close()
        for server in (self.front, *self.fakes):
            server.stop()


@pytest.fixture
def two(tmp_path):
    running = []

    def begin(**changes):
        running.append(Two(tmp_path, **changes))
        return running[-1]

    yield begin
    for s in running:
        s.stop()


CHEAP, BIG, BACKUP = "gemini-3.5-flash-lite", "gemini-helium", "z-ai/glm-5.3:free"


def models(fake):
    return [r["model"] for r in fake.requests]


def test_auto_pays_only_where_it_helps(two):
    s = two()
    s.ask("easy one"), s.ask("HARD one"), s.ask("HOPELESS one")
    assert models(s.gemini) == [CHEAP, BIG, CHEAP]
    assert [r["reasoning_effort"] for r in s.gemini.requests] == ["minimal", "low", "minimal"]
    record = s.last(3)
    assert record["asked"] == "auto" and record["why"] == "best value for this task" and record["caller"] == "local"
    assert record["before_usd"] > record["cost_usd"] > 0
    assert "HOPELESS" not in s.log.read_text()


def test_failover_keeps_the_whole_history(two):
    s = two()
    history = [{"role": "user", "content": "first"}, {"role": "assistant", "content": "answer"}]
    s.gemini.failures = [(503, {}), (503, {})]
    answer = s.ask("next", history=history)
    assert answer.status_code == 200 and answer.headers["x-gateway-model"] == "glm-free"
    assert models(s.gemini) == [CHEAP, BIG] and models(s.router) == [BACKUP]
    assert s.router.requests[0]["messages"] == [*history, {"role": "user", "content": "next"}]
    assert s.router.headers[0]["authorization"] == "Bearer o"
    assert [a["status"] for a in s.last(1)["attempts"]] == [503, 503, 200]


def test_failover_also_works_for_streams(two):
    s = two()
    s.gemini.failures = [(429, {"retry-after": "9"})]
    answer = s.ask("one two", stream=True)
    assert events(answer)[-1] == "[DONE]" and models(s.gemini) == [CHEAP, BIG]
    s.last(1)
    s.ask("three", stream=True)
    assert models(s.gemini)[-1] == BIG  # the cheap model is still paused for this caller
    s.ask("four", key="someone else", stream=True)
    assert models(s.gemini)[-1] == CHEAP


def test_wrong_requests_are_not_sent_around(two):
    s = two()
    s.gemini.failures = [(400, {})]
    assert s.ask().status_code == 400
    assert len(s.gemini.requests) == 1 and not s.router.requests


def test_stays_on_the_model_during_a_tool_call(two):
    s = two()
    start = [{"role": "user", "content": "easy task"}]
    s.client.post(URL, json={"model": "auto", "messages": start})
    s.last(1)
    call = {"role": "assistant", "content": None, "tool_calls": [{"id": "1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]}
    messages = [*start, call, {"role": "tool", "tool_call_id": "1", "content": "HARD result"}]
    s.client.post(URL, json={"model": "auto", "messages": messages})
    assert models(s.gemini) == [CHEAP, CHEAP] and s.last(2)["why"] == "kept: a tool call is open"
    s.client.post(URL, json={"model": "auto", "messages": [*messages, {"role": "assistant", "content": "ok"}, {"role": "user", "content": "go"}]})
    assert models(s.gemini)[-1] == BIG


def test_a_broken_answer_is_improved_once_if_it_helps(two):
    s = two()
    s.gemini.text = lambda body: "" if body["model"] == CHEAP else "good"
    answer = s.ask("easy")
    assert answer.json()["choices"][0]["message"]["content"] == "good"
    record = s.last(1)
    assert record["why"] == "improved: empty" and len(record["attempts"]) == 2
    assert record["cost_usd"] == pytest.approx(sum(a["cost_usd"] for a in record["attempts"]))
    s.gemini.text = lambda body: ""
    s.ask("easy again")
    assert len(s.last(2)["attempts"]) == 2  # still bad, but never a third call


def test_a_crashing_check_does_not_lose_the_answer(two):
    s = two()
    assert s.ask("easy", tools=[{"function": {}}]).status_code == 200


def test_hopeless_tasks_are_not_retried(two):
    s = two()
    s.gateway.corrections.shift = {f"{BIG}:low": -4.0}
    s.gemini.text = lambda body: ""
    s.ask("HOPELESS")
    assert models(s.gemini) == [CHEAP]


def test_repeats_use_the_callers_own_request(two):
    s = two()
    s.ask("same"), s.last(1)
    assert s.ask("same").headers["x-gateway-path"] == "cache_exact"
    assert s.ask("same", key="other").headers["x-gateway-path"] == "model"
    assert s.ask("same", reasoning_effort="high").headers["x-gateway-path"] == "model"


def test_feedback_changes_the_choice(two):
    s = two()
    for i in range(40):
        answer = s.ask(f"easy {i}")
        if answer.headers["x-gateway-model"] != f"{CHEAP}:minimal":
            break
        assert s.client.post("/v1/feedback", json={"id": answer.headers["x-gateway-id"], "ok": False},
                             headers={"authorization": "Bearer x"}).status_code == 200
    assert 0 < i < 39 and models(s.gemini)[-1] == BIG
    for body, status in (({"id": "nope", "ok": True}, 404), ({"id": "x"}, 400), ({"id": answer.headers["x-gateway-id"], "ok": True}, 404)):
        assert s.client.post("/v1/feedback", json=body).status_code == status  # the last one is another user


def test_spending_cannot_pass_the_cap(two):
    cap = 0.02
    s = two(limits={"daily_usd": cap, "session_usd": 9})
    s.gemini.usage = {"prompt_tokens": 10, "completion_tokens": 400, "total_tokens": 410}  # 0.003 dollars on the big model
    s.gemini.delay_s = 0.02
    with ThreadPoolExecutor(50) as pool:
        answers = list(pool.map(lambda i: s.ask(f"HARD {i}", model=(BIG, "auto")[i % 2], max_tokens=400), range(50)))
    codes = [a.status_code for a in answers]
    s.last(50)
    assert 0 < s.gateway.guard.spent["local"] <= cap and s.gateway.guard.reserved["local"] == pytest.approx(0)
    assert codes.count(200) >= 4 and codes[::2].count(429) > 0
    assert set(codes[1::2]) == {200} and s.router.requests  # with the budget gone, `auto` falls back to the free model
    assert Gateway(s.config, Cache(), s.env).guard.spent["local"] == pytest.approx(s.gateway.guard.spent["local"])


def test_one_callers_budget_is_not_anothers(two):
    s = two(callers={"a": {"key_env": "A", "daily_usd": 0.0}, "b": {"key_env": "B"}})
    refused = s.ask(key="key-a", model=BIG)
    assert (refused.status_code, refused.json()["error"]["code"]) == (429, "budget")
    assert s.ask(key="key-b").status_code == 200 and s.ask(key="wrong").status_code == 401


def test_a_slow_provider_gets_a_backup_call(two):
    s = two()
    s.gateway.backups.share, s.gateway.backups.least_wait_s = 1.0, 0.1
    for _ in range(30):
        s.gateway.backups.saw(CHEAP, 0.05)
    slow = s.gemini.chat

    async def only_cheap_is_slow(request):
        s.gemini.delay_s = 1.5 if (await request.json())["model"] == CHEAP else 0.0
        return await slow(request)

    s.gemini.app.router.routes[0].app = __import__("starlette.routing", fromlist=["request_response"]).request_response(only_cheap_is_slow)
    begin = time.perf_counter()
    answer = s.ask("easy")
    assert time.perf_counter() - begin < 1.0 and answer.headers["x-gateway-model"] == f"{BIG}:low"
    record = s.last(1)
    assert "backup" in record["why"] and record["cost_usd"] > record["attempts"][-1]["cost_usd"]
    assert s.gateway.providers["gemini"].slots._limit.value == 8  # nothing leaked


def test_works_without_the_estimator_and_the_state_file(two, tmp_path):
    (tmp_path / "state.json").write_text("{broken")
    s = two()
    s.gateway.estimator = None
    assert s.ask("HARD").status_code == 200 and models(s.gemini) == [CHEAP]
    s.gateway.corrections.shift = {"x": 1.5}
    s.gateway.save_state()
    assert Gateway(s.config, Cache(), s.env).corrections.shift == {"x": 1.5}


def test_auto_is_listed(two):
    s = two()
    assert "auto" in {m["id"] for m in s.client.get("/v1/models").json()["data"]}
    stats = s.client.get("/stats").json()
    assert stats["cache_check"]["audits"] == 0


# --- free calls per day, and the prefix discount ---

LONG = "HARD " + "long words " * 4000


def talk(s, name, turns):
    """A chat of several turns. Returns the model behind each answer."""
    history, used = [], []
    for t in range(turns):
        answer = s.ask(f"{name} {t} HARD", history=history)
        used.append(answer.headers["x-gateway-model"].split(":")[0])
        history += [{"role": "user", "content": f"{name} {t} HARD"}, answer.json()["choices"][0]["message"]]
    return used


def test_a_task_does_not_start_on_a_model_that_cannot_finish_it(two):
    s = two(models={"gemini-helium": {**load_config(HERE / "gateway.toml")["models"]["gemini-helium"], "calls_per_day": 7}})
    s.gemini.per_day["gemini-helium"] = 7
    assert talk(s, "first", 6) == ["gemini-helium"] * 6
    assert talk(s, "second", 6) == ["gemini-3.5-flash-lite"] * 6  # 1 call is left, so it never starts there
    assert "too few free calls" in s.last(12)["why"]


def test_open_tasks_keep_their_free_calls(two):
    s = two(models={"gemini-helium": {**load_config(HERE / "gateway.toml")["models"]["gemini-helium"], "calls_per_day": 8}})
    assert talk(s, "first", 1) == ["gemini-helium"]  # still needs 5 of the 7 that are left
    assert talk(s, "second", 1) == ["gemini-3.5-flash-lite"]


def test_a_used_up_day_is_not_tried_again(two):
    s = two()
    s.gemini.per_day["gemini-helium"] = 0
    for i in range(4):
        assert s.ask(f"HARD {i}", key=f"caller {i}").status_code == 200
    assert models(s.gemini).count("gemini-helium") == 1
    assert not s.gateway.cooldowns.ready("anyone", "gemini-helium")


def test_waits_shortly_instead_of_losing_a_long_prefix(two):
    s = two(sessions={"wait_s": 1})
    s.gemini.usage = {"prompt_tokens": 8000, "completion_tokens": 50, "total_tokens": 8050, "prompt_tokens_details": {"cached_tokens": 0}}
    first = s.ask(LONG)
    s.gemini.pauses = ["0.2s"]
    second = s.ask("go on HARD", history=[{"role": "user", "content": LONG}, first.json()["choices"][0]["message"]])
    assert second.headers["x-gateway-model"] == "gemini-helium:low"
    assert "keep the prefix" in s.last(2)["why"]
    s.gemini.pauses = ["0.2s"]
    assert s.ask("something new HARD").headers["x-gateway-model"] != "gemini-helium:low"  # nothing to lose, so no waiting


def test_a_long_wait_is_passed_on_to_the_caller(two):
    s = two()
    s.gemini.per_day["gemini-helium"] = 0
    answer = s.client.post(URL, json={"model": "gemini-helium", "messages": [{"role": "user", "content": "hi"}]})
    assert answer.status_code == 429 and answer.headers["retry-after"] == "51947"
