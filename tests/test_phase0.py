"""Runs the real SDK against a local fake server, so nothing here is billed."""

import asyncio
import json
import threading
import time
import tomllib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import anthropic
import pytest
from google import genai
from google.genai import types

import dashboard
import providers
import report
import run

CONFIG = tomllib.loads((run.HERE / "claude.toml").read_text(encoding="utf-8"))
GEMINI = {**tomllib.loads((run.HERE / "gemini.toml").read_text(encoding="utf-8")), "requests_per_minute": 60_000}
QUESTIONS = [
    {"id": f"q{i}", "category": "x", "question": f"Question {i}?", "options": ["yes", "no"], "answer": "A"}
    for i in range(6)
]


class FakeAPI(BaseHTTPRequestHandler):
    """Answers A, except where a test sets `reply` or `failures` on the server."""

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        server = self.server
        with server.lock:
            server.requests.append(body)
            server.paths.append(self.path)
            server.active += 1
            server.peak = max(server.peak, server.active)
            failure = server.failures.pop(0) if server.failures else None
        try:
            time.sleep(0.01)
            if isinstance(failure, tuple):
                self.respond_error(*failure)
            elif failure:
                self.respond_error(failure)
            elif "streamGenerateContent" in self.path:
                self.respond_gemini(*server.reply(body))
            else:
                self.respond_stream(body, *server.reply(body))
        finally:
            with server.lock:
                server.active -= 1

    def respond_error(self, status, details=()):
        error = {"type": "api_error", "code": status, "status": "FAKE", "message": "Quota.\n* limit: 20", "details": list(details)}
        payload = json.dumps({"type": "error", "error": error}).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def respond_stream(self, body, text, stop_reason):
        usage = {"input_tokens": 100, "output_tokens": 1}
        events = [
            {"type": "message_start", "message": {
                "id": "msg_1", "type": "message", "role": "assistant", "model": body["model"],
                "content": [], "stop_reason": None, "stop_sequence": None, "usage": usage}},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": stop_reason, "stop_sequence": None},
             "usage": {"output_tokens": 50}},
            {"type": "message_stop"},
        ]
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.end_headers()
        for event in events:
            self.wfile.write(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode())

    def respond_gemini(self, text, stop_reason):
        usage = {"promptTokenCount": 100, "cachedContentTokenCount": 40, "candidatesTokenCount": 10,
                 "thoughtsTokenCount": 30}
        chunks = [
            {"candidates": [{"content": {"role": "model", "parts": [{"text": "ANSWER: B", "thought": True}]}}]},
            {"candidates": [{"content": {"role": "model", "parts": [{"text": text}]}}]},
            {"candidates": [{"finishReason": {"end_turn": "STOP"}.get(stop_reason, stop_reason)}],
             "usageMetadata": usage, "modelVersion": "gemini-fake"},
        ]
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.end_headers()
        for chunk in chunks:
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())

    def log_message(self, *args):
        pass


@pytest.fixture
def api():
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeAPI)
    server.lock, server.requests, server.paths, server.failures = threading.Lock(), [], [], []
    server.active = server.peak = 0
    server.reply = lambda body: ("Because.\nANSWER: A", "end_turn")
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def go(api, path, questions=QUESTIONS, **overrides):
    async def main():
        client = anthropic.AsyncAnthropic(api_key="fake", base_url=f"http://127.0.0.1:{api.server_port}")
        config = {**CONFIG, **overrides}
        provider = providers.Claude(config, client)
        try:
            return await run.run_all(provider, config, questions, path)
        finally:
            await provider.close()
    return asyncio.run(main())


def go_gemini(api, path, questions=QUESTIONS, **overrides):
    async def main():
        options = types.HttpOptions(
            base_url=f"http://127.0.0.1:{api.server_port}", retry_options=types.HttpRetryOptions(attempts=1)
        )
        config = {**GEMINI, **overrides}
        provider = providers.Gemini(config, genai.Client(api_key="fake", http_options=options), first_wait=0.01)
        try:
            return await run.run_all(provider, config, questions, path)
        finally:
            await provider.close()
    return asyncio.run(main())


def test_full_run_sends_the_right_arms_and_records_cost(api, tmp_path):
    path = tmp_path / "records.jsonl"
    assert go(api, path) is None
    sent = sorted((r["model"], r["output_config"]["effort"]) for r in api.requests)
    assert sent == [("claude-haiku-5-5", "medium")] * 6 + [("claude-opus-5-6", "low")] * 6 + [
        ("claude-opus-5-6", "medium")
    ] * 6
    records = report.load_records(path)
    assert len(records) == 18 and all(r["correct"] and r["retries"] == 0 for r in records)
    assert all(0 < r["ttft_s"] <= r["latency_s"] for r in records)
    cost = {r["arm"]: r["cost_usd"] for r in records}
    assert cost["A"] == pytest.approx((100 * 4 + 50 * 20) / 1e6)
    assert cost["B"] == pytest.approx((100 * 0.10 + 50 * 0.50) / 1e6)


def test_second_run_only_asks_what_is_missing(api, tmp_path):
    path = tmp_path / "records.jsonl"
    go(api, path, QUESTIONS[:2])
    go(api, path)
    assert len(api.requests) == 18


def test_concurrency_limit(api, tmp_path):
    go(api, tmp_path / "r.jsonl", concurrency=3)
    assert 1 < api.peak <= 3


def test_cap_stops_before_it_can_be_passed(api, tmp_path):
    path = tmp_path / "r.jsonl"
    assert "cap" in go(api, path, max_usd=0.33)  # one large call can cost about 0.32
    assert sum(r["cost_usd"] for r in report.load_records(path)) <= 0.33
    before = len(api.requests)
    assert "cap" in go(api, path, max_usd=0.001)  # earlier spending counts towards the cap
    assert len(api.requests) == before


def test_retry_is_recorded(api, tmp_path):
    api.failures = [500]
    path = tmp_path / "r.jsonl"
    go(api, path)
    assert sorted(r["retries"] for r in report.load_records(path))[-2:] == [0, 1]


def test_failed_call_is_logged_then_retried_on_resume(api, tmp_path):
    api.failures = [500] * 3  # first try plus the SDK's two retries
    path = tmp_path / "r.jsonl"
    go(api, path, QUESTIONS[:1], concurrency=1)
    errors = [r for r in report.load_records(path) if r["status"] == "error"]
    assert len(errors) == 1 and errors[0]["cost_usd"] == 0
    go(api, path, QUESTIONS[:1])
    assert "1 questions answered by every arm | 1 failed" in report.render(report.load_records(path), CONFIG)


def test_bad_key_stops_the_run(api, tmp_path):
    api.failures = [401] * 100
    with pytest.raises(ExceptionGroup) as caught:
        go(api, tmp_path / "r.jsonl", concurrency=1)
    assert isinstance(caught.value.exceptions[0], providers.Rejected)
    assert len(api.requests) == 1


@pytest.mark.parametrize("stop_reason", ["max_tokens", "refusal"])
def test_unfinished_answer_is_wrong(api, tmp_path, stop_reason):
    api.reply = lambda body: ("ANSWER: A", stop_reason)
    path = tmp_path / "r.jsonl"
    go(api, path, QUESTIONS[:1])
    assert not any(r["correct"] for r in report.load_records(path))
    assert "none" in report.render(report.load_records(path), CONFIG)


def test_gemini_full_run(api, tmp_path):
    path = tmp_path / "r.jsonl"
    assert go_gemini(api, path) is None
    sent = sorted(
        (p.split("/models/")[1].split(":")[0], r["generationConfig"]["thinkingConfig"]["thinking_level"])
        for p, r in zip(api.paths, api.requests)
    )
    assert sent == [("gemini-3.5-flash-lite", "MINIMAL")] * 6 + [("gemini-helium", "HIGH")] * 6 + [
        ("gemini-helium", "LOW")
    ] * 6
    records = report.load_records(path)
    assert len(records) == 18 and all(r["correct"] for r in records)  # hidden thinking said B
    assert records[0]["tokens"] == {"input": 60, "cache_write": 0, "cache_read": 40, "output": 40}
    cost = {r["arm"]: r["cost_usd"] for r in records}
    assert cost["A"] == pytest.approx((60 * 1.50 + 40 * 0.075 + 40 * 7.50) / 1e6)
    assert "6 questions answered by every arm" in report.render(records, GEMINI)


def test_gemini_waits_out_a_rate_limit(api, tmp_path):
    api.failures = [429, 503, (429, [{"retryDelay": "0s"}])]
    path = tmp_path / "r.jsonl"
    assert go_gemini(api, path, QUESTIONS[:1], concurrency=1) is None
    assert [r["status"] for r in report.load_records(path)] == ["ok"] * 3
    assert len(api.requests) == 6


def test_gemini_daily_limit_stops_then_resumes(api, tmp_path):
    per_day = (429, [{"violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}])
    path = tmp_path / "r.jsonl"
    go_gemini(api, path, QUESTIONS[:2])
    api.failures = [per_day]
    assert "limit: 20" in go_gemini(api, path, concurrency=1)
    assert len(api.requests) == 7  # stopped at once, no retry
    assert "2 questions answered by every arm | 0 failed" in report.render(report.load_records(path), GEMINI)
    assert go_gemini(api, path) is None
    assert len(report.load_records(path)) == 18


def test_gemini_endless_rate_limit_stops_the_run(api, tmp_path):
    api.failures = [429] * 100
    assert "no requests left" in go_gemini(api, tmp_path / "r.jsonl", concurrency=1)
    assert len(api.requests) == providers.Gemini.ATTEMPTS


def test_gemini_bad_key_stops_the_run(api, tmp_path):
    api.failures = [400] * 100
    with pytest.raises(ExceptionGroup) as caught:
        go_gemini(api, tmp_path / "r.jsonl", concurrency=1)
    assert isinstance(caught.value.exceptions[0], providers.Rejected)
    assert len(api.requests) == 1


@pytest.mark.parametrize("stop_reason", ["MAX_TOKENS", "SAFETY"])
def test_gemini_unfinished_answer_is_wrong(api, tmp_path, stop_reason):
    api.reply = lambda body: ("ANSWER: A", stop_reason)
    path = tmp_path / "r.jsonl"
    go_gemini(api, path, QUESTIONS[:1])
    records = report.load_records(path)
    assert len(records) == 3 and not any(r["correct"] for r in records)


def test_gemini_requests_are_spaced_per_model(api, tmp_path):
    start = time.monotonic()
    go_gemini(api, tmp_path / "r.jsonl", QUESTIONS[:2], requests_per_minute=300)  # 0.2 s apart
    assert time.monotonic() - start >= 0.6  # four calls to the large model


@pytest.mark.parametrize("text, expected", [
    ("ANSWER: B", "B"),
    ("**ANSWER: (c)**", "C"),
    ("ANSWER: A\nWait.\nANSWER: D", "D"),
    ("ANSWER: Because", None),
    ("ANSWER: E", None),  # only four options
    ("I think it is B", None),
])
def test_parse_answer(text, expected):
    assert run.parse_answer(text, 4) == expected


def rec(arm, question, correct, cost):
    return {"status": "ok", "arm": arm, "question_id": question, "correct": correct, "cost_usd": cost,
            "tokens": {"input": 100, "cache_write": 0, "cache_read": 20, "output": 50}, "predicted": "A", "retries": 0, "latency_s": 1.0, "ttft_s": 0.5}


def test_random_split_and_perfect_router():
    large = [rec("A", i, c, 1.0) for i, c in enumerate([True, True, True, False])]
    small = [rec("B", i, c, 0.1) for i, c in enumerate([True, False, False, True])]
    assert report.random_split(large, small, 0.5) == pytest.approx((0.625, 0.55))
    assert report.perfect_router(large, small) == pytest.approx((1.0, 0.55))


def test_verdicts():
    def verdict(count, small_right):
        records = [rec(arm, i, True, 1.0) for arm in ("A", "A-low") for i in range(count)]
        records += [rec("B", i, i < small_right, 0.1) for i in range(count)]
        line = [l for l in report.render(records, CONFIG).splitlines() if l.startswith("  B")]
        return line[0]
    assert "too few questions" in verdict(50, 50)
    assert "within tolerance" in verdict(150, 150)
    assert "worse than allowed" in verdict(200, 100)
    assert "cannot tell yet" in verdict(200, 196)


def test_changed_settings_need_a_new_folder(tmp_path):
    run.check_same_setup(tmp_path, CONFIG, QUESTIONS)
    run.check_same_setup(tmp_path, CONFIG, QUESTIONS)
    with pytest.raises(SystemExit):
        run.check_same_setup(tmp_path, {**CONFIG, "max_tokens": 1}, QUESTIONS)


def dashboard_data(count, low_right, small_right):
    records = [rec("A", i, True, 1.0) for i in range(count)]
    records += [rec("A-low", i, i < low_right, 0.4) for i in range(count)]
    records += [rec("B", i, i < small_right, 0.1) for i in range(count)]
    data = dashboard.summarize(records, CONFIG, QUESTIONS)
    return data, {o["name"]: o for o in data["options"]}


def test_dashboard_costs():
    data, options = dashboard_data(10, 10, 5)
    assert options["Large, low effort"]["change"] == pytest.approx((-0.6, -0.6, -0.6))
    assert options["Large, low effort"]["cheaper_on"] == 10
    assert data["after"] == "Large, low effort"
    parts = options["Always large"]["parts"]
    assert (parts["input_tokens"], parts["output_tokens"]) == (120, 50)
    assert parts["input_cost"] + parts["output_cost"] == pytest.approx(1.0)
    assert options["Random 50/50 split"]["cost"] == pytest.approx(0.55)
    assert options["Perfect router"]["cost"] == pytest.approx((5 * 0.1 + 5 * 1.0) / 10)
    assert options["Perfect fallback"]["cost"] == pytest.approx((10 * 0.1 + 5 * 1.0) / 10)


@pytest.mark.parametrize("count, low_right, small_right, start, low_state, small_state", [
    (10, 10, 5, "Maybe: \u201cLarge, low effort\u201d costs 60% less", "open", "open"),
    (200, 200, 100, "Yes: \u201cLarge, low effort\u201d cuts", "good", "bad"),
    (200, 100, 100, "No:", "bad", "bad"),
])
def test_dashboard_headline(count, low_right, small_right, start, low_state, small_state):
    data, options = dashboard_data(count, low_right, small_right)
    assert data["headline"].startswith(start)
    assert options["Large, low effort"]["state"] == low_state
    assert options["Always small"]["state"] == small_state


def test_dashboard_page_is_safe_and_works_without_results(tmp_path):
    page = tmp_path / "d.html"
    dashboard.write(page, [], CONFIG, QUESTIONS)
    assert "No results yet" in page.read_text(encoding="utf-8")
    records = [rec(arm, "q0", True, 1.0) for arm in CONFIG["arms"]]
    dashboard.write(page, records, CONFIG, [{**QUESTIONS[0], "question": "</script><b>hi"}])
    assert "</script><b>hi" not in page.read_text(encoding="utf-8")


def test_questions_can_be_added_but_not_changed(tmp_path):
    more = [*QUESTIONS, {**QUESTIONS[0], "id": "new"}]
    run.check_same_setup(tmp_path, CONFIG, QUESTIONS)
    with pytest.raises(SystemExit):
        run.check_same_setup(tmp_path, {**CONFIG, "max_tokens": 1}, more)
    with pytest.raises(SystemExit):
        run.check_same_setup(tmp_path, CONFIG, [{**QUESTIONS[0], "question": "other"}, *more[1:]])
    run.check_same_setup(tmp_path, CONFIG, more)
    run.check_same_setup(tmp_path, CONFIG, more)
    with pytest.raises(SystemExit):
        run.check_same_setup(tmp_path, CONFIG, QUESTIONS)
