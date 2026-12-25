"""The real gateway over real sockets, in front of a pretend model. Nothing is downloaded or billed."""

import json
import time
from concurrent.futures import ThreadPoolExecutor

import httpx2
import numpy as np
import pytest

from cache import Cache
from costs import Totals, cost, count_tokens
from fake_backend import USAGE, FakeBackend, Running
from server import HERE, Gateway, build_app, load_config
from tested import measured_questions

URL = "/v1/chat/completions"


class Setup:
    def __init__(self, folder, gateway_key=None, embed=None, **backend):
        self.model = FakeBackend()
        self.fake = Running(self.model.app)
        config = load_config(HERE / "gateway.toml")
        config["server"]["log"] = str(folder / "log.jsonl")
        config["providers"]["gemini"].update(base_url=f"http://127.0.0.1:{self.fake.port}/v1/", **backend)
        config["reuse"]["audit"] = 0.0  # audits are random; they have their own tests
        self.cache = Cache(embed=embed, threshold=0.99)
        self.gateway = Gateway(config, self.cache, {"GEMINI_API_KEY": "backend-key"}, gateway_key=gateway_key)
        self.front = Running(build_app(self.gateway))
        self.client = httpx2.Client(base_url=f"http://127.0.0.1:{self.front.port}", timeout=10)
        self.log = folder / "log.jsonl"

    def ask(self, text="hi", headers=None, **fields):
        body = {"model": "gemini-helium", "messages": [{"role": "user", "content": text}], **fields}
        return self.client.post(URL, json=body, headers=headers)

    def records(self, count):
        """The log is written just after the caller has the last byte, so wait for it."""
        for _ in range(400):
            rows = [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines()]
            if len(rows) >= count:
                break
            time.sleep(0.005)
        assert len(rows) == count
        return rows

    def stop(self):
        self.client.close()
        self.front.stop()
        self.fake.stop()


@pytest.fixture
def start(tmp_path):
    running = []

    def begin(**options):
        running.append(Setup(tmp_path, **options))
        return running[-1]

    yield begin
    for setup in running:
        setup.stop()


def events(answer):
    return [line[6:] for line in answer.text.splitlines() if line.startswith("data: ")]


def test_passes_the_request_on_and_logs_both_costs(start):
    s = start()
    messages = [{"role": "system", "content": " keep  spaces \r\n"}, {"role": "user", "content": "x\n\n "}]
    answer = s.client.post(URL, json={"model": "gemini-helium", "messages": messages, "seed": 3})
    assert answer.status_code == 200 and answer.headers["x-gateway-path"] == "model"
    assert s.model.requests == [{"model": "gemini-helium", "messages": messages, "seed": 3, "reasoning_effort": "low"}]
    assert s.model.headers[0]["authorization"] == "Bearer backend-key"
    [record] = s.records(1)
    # By hand: 60 new and 40 cached input tokens, 110 written tokens including 60 hidden thinking tokens.
    assert record["tokens"] == {"input": 60, "cache_read": 40, "output": 110}
    assert record["cost_usd"] == pytest.approx((60 * 1.5 + 40 * 0.075 + 110 * 7.5) / 1e6)
    assert record["before_usd"] == pytest.approx((60 * 1.5 + 40 * 0.075 + 275 * 7.5) / 1e6)
    assert "spaces" not in s.log.read_text()


def test_callers_own_effort_wins(start):
    s = start()
    s.ask(reasoning_effort="high")
    [record] = s.records(1)
    assert s.model.requests[0]["reasoning_effort"] == "high"
    assert record["before_usd"] == record["cost_usd"]


def test_repeat_is_free_and_marked(start):
    s = start()
    first, second = s.ask(), s.ask()
    assert len(s.model.requests) == 1
    assert second.headers["x-gateway-path"] == "cache_exact"
    assert second.json()["choices"] == first.json()["choices"]
    assert second.json()["usage"]["total_tokens"] == 0 and second.json()["id"] != first.json()["id"]
    a, b = s.records(2)
    assert b["cost_usd"] == 0 and b["before_usd"] == a["before_usd"] > 0


def test_similar_question_hits(start):
    s = start(embed=lambda text: np.array([1, 0], dtype=np.float32))
    s.ask("best place to visit")
    assert s.ask("best places to visit").headers["x-gateway-path"] == "cache_semantic"


def test_long_or_non_latin_questions_need_an_exact_match(start):
    s = start(embed=lambda text: np.array([1, 0], dtype=np.float32))
    for first, second in (("word " * 200 + "a", "word " * 200 + "b"), ("\u092d\u093e\u0930\u0924", "\u0915\u094d\u092f\u093e")):
        s.ask(first)
        assert s.ask(second).headers["x-gateway-path"] == "model"
        assert s.ask(first).headers["x-gateway-path"] == "cache_exact"


@pytest.mark.parametrize("other", [
    {"headers": {"authorization": "Bearer someone-else"}}, {"headers": {"x-cache-namespace": "b"}},
    {"user": "b"}, {"headers": {"cache-control": "no-cache"}},
])
def test_not_shared(start, other):
    s = start()
    s.ask()
    assert s.ask(**other).headers["x-gateway-path"] == "model"


@pytest.mark.parametrize("finish,extra", [
    ("length", {}), ("content_filter", {}), ("stop", {"tool_calls": [{"id": "1"}]}), ("stop", {"refusal": "no"}),
])
@pytest.mark.parametrize("stream", [False, True])
def test_unfinished_answers_are_not_saved(start, finish, extra, stream):
    s = start()
    s.model.finish, s.model.extra = finish, extra
    s.ask(stream=stream), s.records(1)
    assert s.ask(stream=stream).headers["x-gateway-path"] == "model"


@pytest.mark.parametrize("wants_usage", [False, True])
def test_stream_then_replay(start, wants_usage):
    s = start()
    options = {"stream_options": {"include_usage": True}} if wants_usage else {}
    first = s.ask("one two", stream=True, **options)
    [record] = s.records(1)
    assert record["cost_usd"] > 0 and record["ttft_s"] > 0 and record["chunk_gap_s"] is not None
    second = s.ask("one two", stream=True, **options)
    assert second.headers["x-gateway-path"] == "cache_exact" and len(s.model.requests) == 1
    texts = []
    for answer in (first, second):
        *chunks, last = events(answer)
        chunks = [json.loads(c) for c in chunks]
        assert last == "[DONE]" and answer.headers["content-type"].startswith("text/event-stream")
        assert any(c.get("usage") for c in chunks) == wants_usage
        texts.append("".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"]))
    assert texts[0] == texts[1] == "Answer to: one two "
    assert s.ask("one two").json()["choices"][0]["message"]["content"] == texts[0]


def test_stream_arrives_as_it_is_written(start):
    s = start()
    s.model.chunk_gap_s = 0.1
    begin = time.perf_counter()
    body = {"model": "gemini-helium", "stream": True, "messages": [{"role": "user", "content": "a b c"}]}
    with s.client.stream("POST", URL, json=body) as answer:
        lines = answer.iter_lines()
        next(lines)
        first = time.perf_counter() - begin
        list(lines)
    assert first < 0.25 < time.perf_counter() - begin


def test_broken_stream_is_reported_and_not_saved(start):
    s = start()
    s.model.break_off = True
    answer = s.ask(stream=True)
    assert "backend_broke_off" in answer.text and "[DONE]" not in answer.text
    [record] = s.records(1)
    assert record["path"] == "failed" and record["cost_usd"] is None
    s.model.break_off = False
    assert s.ask(stream=True).headers["x-gateway-path"] == "model"


def test_leaving_early_frees_the_slot(start):
    s = start(max_concurrent=1)
    s.model.chunk_gap_s = 0.05
    body = {"model": "gemini-helium", "stream": True, "messages": [{"role": "user", "content": "a b c d e f g h"}]}
    for _ in range(3):
        with s.client.stream("POST", URL, json=body) as answer:
            next(answer.iter_lines())
    assert s.ask("next").status_code == 200
    assert [r["path"] for r in s.records(4)] == ["failed"] * 3 + ["model"]


def test_backend_error_passes_through_once(start):
    s = start()
    s.model.failures = [(429, {"retry-after": "17"})]
    answer = s.ask()
    assert (answer.status_code, answer.headers["retry-after"]) == (429, "17")
    assert "fake failure" in answer.text and len(s.model.requests) == 1
    assert s.records(1)[0]["cost_usd"] == 0
    s.model.failures = [(500, {})]
    assert s.ask(stream=True).status_code == 500
    assert s.ask().status_code == 200


def test_errors_wrapped_in_a_list_are_unwrapped(start):
    s = start()
    s.model.wrap_errors, s.model.failures = True, [(503, {})]
    assert s.ask().json()["error"]["message"] == "fake failure"


def test_unreachable_backend(start):
    s = start()
    s.gateway.providers["gemini"].url = "http://127.0.0.1:1/v1/chat/completions"
    assert s.ask().status_code == 502


def test_broken_cache_does_not_stop_answers(start):
    s = start()
    s.cache.close()
    assert s.ask().status_code == s.ask().status_code == 200
    assert len(s.model.requests) == 2


def test_missing_usage_is_unknown_not_free(start):
    s = start()
    s.model.usage = None
    s.ask()
    assert s.records(1)[0]["cost_usd"] is None
    assert s.client.get("/stats").json()["unknown_cost"] == 1


def test_limits_calls_in_flight(start):
    s = start(max_concurrent=2, max_waiting=2)
    s.model.delay_s = 0.2
    with ThreadPoolExecutor(8) as pool:
        codes = sorted(a.status_code for a in pool.map(lambda i: s.ask(f"q{i}"), range(8)))
    assert s.model.peak == 2 and codes == [200] * 4 + [429] * 4


@pytest.mark.parametrize("content,headers,status", [
    (b"{", {}, 400), (b"[]", {}, 400), (b'{"model":"gemini-helium","messages":["x"]}', {}, 400),
    (b'{"model":"nope","messages":[{"role":"user","content":"x"}]}', {}, 404),
    (b'{"model":["x"],"messages":[{"role":"user","content":"x"}]}', {}, 404),
    (b'{"model":"gemini-helium","messages":[{"role":"user","content":5}]}', {}, 400),
    (b'{"model":"gemini-helium","messages":[{"role":"assistant","tool_calls":[{"function":"x"}]}]}', {}, 400),
    (b"{}", {"content-type": "text/plain"}, 415), (b"{}", {"host": "evil.example"}, 400),
])
def test_bad_requests_never_reach_the_model(start, content, headers, status):
    s = start()
    answer = s.client.post(URL, content=content, headers={"content-type": "application/json", **headers})
    assert answer.status_code == status and not s.model.requests


def test_too_long_for_the_model(start):
    s = start()
    s.gateway.config["models"]["gemini-helium"]["context_window"] = 100
    answer = s.ask("x" * 700)
    assert answer.status_code == 400 and answer.json()["error"]["code"] == "context_length_exceeded"


def test_gateway_key(start):
    s = start(gateway_key="secret")
    assert s.ask().status_code == 401
    assert s.ask(headers={"authorization": "Bearer secret"}).status_code == 200
    assert s.model.headers[0]["authorization"] == "Bearer backend-key"


def test_pages_and_history_after_restart(start):
    s = start()
    s.ask(), s.ask()
    assert "Before and after" in s.client.get("/").text
    assert {m["id"] for m in s.client.get("/v1/models").json()["data"]} >= {"gemini-helium"}
    stats = s.client.get("/stats").json()
    assert stats["requests"] == {"model": 1, "cache_exact": 1}
    assert stats["before_usd"] - stats["after_usd"] == pytest.approx(sum(stats["saved"].values()))
    with s.log.open("a") as f:
        f.write('{"cut off')
    assert Totals(s.log).summary()["requests"] == stats["requests"]


def test_token_counts():
    assert count_tokens(None) is None
    assert count_tokens({"prompt_tokens": 5, "completion_tokens": 7}) == {"input": 5, "cache_read": 0, "output": 7}
    assert count_tokens(USAGE)["output"] == 110
    assert cost({"input": 1e6, "cache_read": 0, "output": 1e6}, {"input": 1, "cache_read": 1, "output": 2}, 2) == 5


def test_questions_page_can_find_the_cost_of_each_answer(start):
    s = start()
    assert "What does each question cost?" in s.client.get("/questions").text
    for path in ("model", "cache_exact"):
        answer = s.ask()
        record = next(r for r in s.client.get("/stats").json()["recent"] if r["id"] == answer.headers["x-gateway-id"])
        assert record["path"] == path and record["before_usd"] > record["cost_usd"]


def test_measured_questions_need_both_answers(tmp_path):
    assert measured_questions(tmp_path) == {"real_world": [], "small": [], "big": []}
    (tmp_path / "phase0" / "results" / "gemini").mkdir(parents=True)
    (tmp_path / "lab" / "results").mkdir(parents=True)
    (tmp_path / "phase0" / "questions.jsonl").write_text('{"id": "1", "question": "one"}\n{"id": "2", "question": "two"}\n', encoding="utf-8")
    row = {"status": "ok", "correct": True}
    rows = [{**row, "question_id": "1", "arm": "A", "cost_usd": 0.02}, {**row, "question_id": "1", "arm": "A-low", "cost_usd": 0.01, "correct": False},
            {**row, "question_id": "2", "arm": "A", "cost_usd": 0.02}, {**row, "question_id": "2", "arm": "A-low", "status": "error"}]
    (tmp_path / "phase0" / "results" / "gemini" / "records.jsonl").write_text("\n".join(map(json.dumps, rows)) + '\n{"cut', encoding="utf-8")
    rows = [{"id": "2", "effort": "high", "right": True, "cost_usd": 0.004}, {"id": "2", "effort": "minimal", "right": True, "cost_usd": 0.001},
            {"id": "1", "effort": "high", "right": True, "cost_usd": 0.004}]
    (tmp_path / "lab" / "results" / "live_effort.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    found = measured_questions(tmp_path)
    assert found["big"] == [{"question": "one", "before_usd": 0.02, "after_usd": 0.01, "before_right": True, "after_right": False}]
    assert found["small"] == [{"question": "two", "before_usd": 0.004, "after_usd": 0.001, "before_right": True, "after_right": True}]
