"""The web proxy: OpenAI-compatible. Reuses answers, picks the model, fails over, and logs old and new cost.

    uv run --env-file .env gateway/server.py

Point any OpenAI client at http://127.0.0.1:8080/v1. The dashboard is at http://127.0.0.1:8080.
Design: docs/10-high-level-design.md. All decisions live in engine/; this file only moves requests.
"""

import argparse
import asyncio
import json
import logging
import math
import os
import sys
import time
import tomllib
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import anyio
import httpx2
import uvicorn
from anyio.to_thread import run_sync
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, StreamingResponse
from starlette.routing import Route

from cache import Cache, Embedder, digest, message_text, normalize, same_details
from costs import Totals, cost, count_tokens
from engine.accounts import Accounts, Caller
from engine.estimate import Estimator
from engine.guard import Guard, Refused, Reservation, most_tokens
from engine.improve import chance_right, problems
from engine.learn import Corrections, Pacer
from engine.providers import RETRY_ELSEWHERE, Backups, Cooldowns, Provider, Quota, told_to_wait
from engine.reuse import Look, Reuse
from engine.sessions import LONG_PREFIX, Session, Sessions, in_tool_call
from engine.value import Option, Work, money, rank, really_paid, worth_improving
from tested import measured_questions

HERE = Path(__file__).resolve().parent
LOCAL = {"127.0.0.1", "localhost", "::1"}
AUTO = "auto"  # the model name that asks for smart routing
log = logging.getLogger("gateway")


def error_body(message: str, code: str) -> dict:
    return {"error": {"message": message, "type": "gateway_error", "code": code}}


@dataclass
class Choice:
    """One model at one effort level, as the settings describe it."""

    option: Option
    model: str              # name in the settings
    provider: Provider
    settings: dict
    head: str | None = None  # which trained estimate stands for it
    backup: bool = False     # only used when the others fail

    def body(self, asked: dict) -> dict:
        body = {**asked, "model": self.settings.get("id", self.model)}
        if self.option.effort and not {"reasoning_effort", "extra_body", "google"} & asked.keys():
            body["reasoning_effort"] = self.option.effort
        return self.provider.fit(body)


@dataclass
class Attempt:
    """One call to one provider."""

    choice: Choice
    held: Reservation
    status: int = 0
    body: object = None          # the whole answer, or the error
    stream: object = None        # an open stream instead of a body
    headers: dict = field(default_factory=dict)
    sent: float | None = None
    answered: float | None = None
    queue_s: float = 0.0
    wait_s: float | None = None  # how long the provider told us to wait
    effort: str | None = None
    tokens: dict | None = None
    cost: float | None = None    # None: it may have been billed, but we cannot tell how much
    guess: float | None = None   # what an interrupted answer probably cost
    has_slot: bool = False
    dropped: bool = False        # a slower twin of a backup call; it may still be billed

    @property
    def ok(self) -> bool:
        return self.status == 200

    def price(self, usage: dict | None) -> None:
        self.tokens = count_tokens(usage)
        self.cost = cost(self.tokens, self.choice.settings["prices"]) if self.tokens else None


class Call:
    """One request on its way through the proxy. Turns into one ledger record."""

    def __init__(self, body: dict, caller: Caller, namespace: str, use_cache: bool, session: Session, header: str | None):
        self.start = time.perf_counter()
        self.id = uuid.uuid4().hex
        self.asked, self.caller, self.namespace, self.use_cache = body, caller, namespace, use_cache
        self.session, self.header = session, header
        self.choices: list[Choice] = []
        self.passes: dict[str, float] = {}    # option -> chance that it passes this task
        self.raw_passes: dict[str, float] = {}
        self.why = "asked for by name"
        self.attempts: list[Attempt] = []
        self.look = Look()
        self.path, self.status, self.similarity = "model", 200, None
        self.finish = self.first_text = self.last_text = None
        self.text_chunks = 0
        self.saved_before = None              # what a reused answer had cost
        self.found: list[str] = []

    @property
    def streaming(self) -> bool:
        return bool(self.asked.get("stream"))

    def saw_text(self) -> None:
        self.last_text = time.perf_counter()
        self.first_text = self.first_text or self.last_text
        self.text_chunks += 1

    def costs(self, baseline: Choice | None) -> tuple[float | None, float | None]:
        """(after, before). Before is an estimate: the same tokens on the baseline model at its usual effort."""
        if self.path.startswith("cache"):
            return 0.0, self.saved_before
        if any(a.cost is None and not a.dropped for a in self.attempts):
            return None, None
        after = self.spent()
        done = next((a for a in reversed(self.attempts) if a.ok and a.tokens), None)
        if self.path == "failed" or done is None:
            return after, None
        if baseline:
            settings, ratio = baseline.settings, baseline.settings.get("output_ratio_before", 1.0)
        else:
            settings = done.choice.settings
            lowered = done.effort and "reasoning_effort" not in self.asked
            ratio = settings.get("output_ratio_before", 1.0) if lowered else 1.0
        return after, cost(done.tokens, settings["prices"], ratio)

    def spent(self) -> float:
        """Dropped calls are counted as if they had finished with the same tokens."""
        tokens = next((a.tokens for a in reversed(self.attempts) if a.ok and a.tokens), None)
        return sum(
            cost(tokens, a.choice.settings["prices"]) if a.dropped and tokens else a.cost or 0.0 for a in self.attempts)

    def record(self, baseline: Choice | None = None) -> dict:
        end = time.perf_counter()
        last = self.attempts[-1] if self.attempts else None
        backend_s = sum((a.answered or end) - a.sent for a in self.attempts if a.sent)
        queue_s = sum(a.queue_s for a in self.attempts)
        gap = (self.last_text - self.first_text) / (self.text_chunks - 1) if self.text_chunks > 1 else None
        after, before = self.costs(baseline)
        return {
            "id": self.id, "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "caller": self.caller.id, "session": self.session.id, "asked": self.asked["model"],
            "model": last.choice.model if last else self.asked["model"], "effort": last.effort if last else None, "why": self.why,
            "attempts": [{"option": a.choice.option.name, "provider": a.choice.provider.name, "status": a.status, "cost_usd": a.cost}
                         for a in self.attempts],
            "problems": self.found, "stream": self.streaming, "path": self.path, "status": self.status,
            "similarity": self.similarity, "finish_reason": self.finish, "tokens": last.tokens if last else None,
            "cost_usd": after, "before_usd": before,
            "ttft_s": self.first_text - self.start if self.first_text else None, "chunk_gap_s": gap,
            "backend_s": backend_s, "queue_s": queue_s, "total_s": end - self.start,
            "overhead_s": max(end - self.start - backend_s - queue_s, 0.0),
        }


class CleanStream(StreamingResponse):
    """Always runs `cleanup`, even if the caller leaves before the first byte."""

    def __init__(self, content, cleanup, **kwargs):
        super().__init__(content, media_type="text/event-stream", **kwargs)
        self.cleanup = cleanup

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                await self.cleanup()


class StreamReader:
    """Collects a streamed answer while it passes through, so that it can be cached and priced."""

    def __init__(self, call: Call):
        self.call, self.usage, self.text, self.base = call, None, "", {}
        self.simple, self.done = True, False  # simple: one plain-text answer, safe to replay

    def read(self, data: str) -> dict | None:
        if data == "[DONE]":
            self.done = True
            return None
        try:
            chunk = json.loads(data)
        except ValueError:
            self.simple = False
            return None
        if not isinstance(chunk, dict) or "error" in chunk:
            self.simple = False
            return chunk if isinstance(chunk, dict) else None
        self.base = self.base or {k: chunk.get(k) for k in ("id", "created", "model")}
        self.usage = chunk.get("usage") or self.usage
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            if choice.get("index", 0) or set(k for k, v in delta.items() if v) - {"role", "content"}:
                self.simple = False
            if delta.get("content"):
                self.call.saw_text()
                self.text += delta["content"]
            self.call.finish = choice.get("finish_reason") or self.call.finish
        return chunk

    def response(self) -> dict | None:
        if not (self.simple and self.done):
            return None
        message = {"role": "assistant", "content": self.text}
        choice = {"index": 0, "message": message, "finish_reason": self.call.finish}
        return {**self.base, "object": "chat.completion", "choices": [choice]}


def reusable(response: dict | None) -> bool:
    """Only a finished plain answer is saved: not one that was cut off, refused, or calls a tool."""
    if not response or len(response.get("choices") or []) != 1:
        return False
    choice = response["choices"][0]
    message = choice.get("message") or {}
    return choice.get("finish_reason") == "stop" and bool(message.get("content")) and not (
        message.get("tool_calls") or message.get("refusal")
    )


def replayed(saved: dict, call: Call) -> dict:
    """A saved answer as a new response. No tokens were used, so usage is zero."""
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    return {**saved, "id": f"chatcmpl-{call.id}", "created": int(time.time()), "usage": usage}


def as_stream(response: dict, with_usage: bool):
    base = {**{k: response.get(k) for k in ("id", "created", "model")}, "object": "chat.completion.chunk"}
    text = response["choices"][0]["message"]["content"]
    for delta, finish in (({"role": "assistant", "content": text}, None), ({}, "stop")):
        yield f"data: {json.dumps({**base, 'choices': [{'index': 0, 'delta': delta, 'finish_reason': finish}]})}\n\n"
    if with_usage:
        yield f"data: {json.dumps({**base, 'choices': [], 'usage': response['usage']})}\n\n"
    yield "data: [DONE]\n\n"


class Gateway:
    def __init__(self, config: dict, cache: Cache | None, env: dict | None = None, gateway_key: str | None = None):
        env = env or {}
        self.config, self.cache = config, cache
        self.accounts = Accounts.from_config(config, env, gateway_key)
        self.guard, self.sessions = Guard(), Sessions(prefix_ttl_s=config.get("sessions", {}).get("prefix_ttl_s", 300))
        self.cooldowns, self.backups = Cooldowns(), Backups(**config.get("backups", {}))
        self.corrections = Corrections()
        models = config["models"]
        self.quota = Quota(
            {name: m["calls_per_day"] for name, m in models.items() if "calls_per_day" in m},
            {name: config["providers"][m["provider"]].get("day_starts_utc", 0) for name, m in models.items()},
            config.get("auto", {}).get("expected_calls", 1),
        )
        self.providers = {
            name: Provider(name, settings, env.get(settings.get("api_key_env", "")))
            for name, settings in config["providers"].items()
            if not settings.get("api_key_env") or env.get(settings["api_key_env"])
        }
        self.direct = {name: self._choice(name, m.get("effort")) for name, m in config["models"].items() if m["provider"] in self.providers}
        self._load_auto(config.get("auto"))
        rules = config.get("reuse", {})
        self.reuse = Reuse(cache, self.same_answer, rules.get("max_risk", 0.02), rules.get("audit", 0.05)) if cache else None
        most = sum(p.get("max_concurrent", 8) for p in config["providers"].values())
        self.client = httpx2.AsyncClient(limits=httpx2.Limits(max_connections=2 * most + 4))
        self.answered: OrderedDict[str, tuple[str, str, float]] = OrderedDict()  # answer id -> (namespace, option, estimate)
        path = Path(config["server"]["log"])
        path.parent.mkdir(parents=True, exist_ok=True)
        self.totals = Totals(path, each=self._remember)
        self.state_path = path.with_name("state.json")
        self._load_state()
        self.log_file = path.open("a", encoding="utf-8", newline="\n")

    def _choice(self, model: str, effort: str | None, name: str | None = None, **more) -> Choice:
        settings = self.config["models"][model]
        option = Option(name or model, settings["prices"], effort)
        return Choice(option, model, self.providers[settings["provider"]], settings, **more)

    def _load_auto(self, auto: dict | None) -> None:
        self.auto, self.auto_choices, self.estimator, self.baseline = auto, [], None, None
        for entry in (auto or {}).get("options", []):
            if self.config["models"][entry["model"]]["provider"] not in self.providers:
                log.warning("Option %s is off: its provider has no key.", entry["model"])
                continue
            name = entry["model"] + (f":{entry['effort']}" if entry.get("effort") else "")
            self.auto_choices.append(self._choice(entry["model"], entry.get("effort"), name, head=entry.get("head"), backup=entry.get("backup", False)))
        if not any(not c.backup for c in self.auto_choices):
            self.auto_choices = []
            return
        self.pacer = Pacer(auto.get("target_usd"))
        if auto.get("baseline") in self.direct:
            self.baseline = self.direct[auto["baseline"]]
        try:
            self.estimator = Estimator.load(HERE / "engine" / "estimator.json")
        except (OSError, ValueError, KeyError) as error:
            log.warning("No estimator (%s). `auto` uses the first option.", error)

    def _remember(self, record: dict) -> None:
        """Today's spending and calls survive a restart."""
        at = datetime.fromisoformat(record["at"]).timestamp()
        for attempt in record.get("attempts") or []:
            model = next((m for m in self.quota.limits if attempt["option"] == m or attempt["option"].startswith(m + ":")), None)
            if model:
                self.quota.used(model, at)
        if record.get("caller") and record.get("cost_usd") and record["at"][:10] == datetime.now(timezone.utc).date().isoformat():
            self.guard.restore(record["caller"], record["cost_usd"])

    def _load_state(self) -> None:
        try:
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
            self.corrections.shift = {k: float(v) for k, v in state.get("corrections", {}).items()}
            self.sessions.discounted = {k: float(v) for k, v in state.get("discounted", {}).items()}
            if self.reuse:
                self.reuse.restore(state.get("reuse", {}))
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError, KeyError) as error:
            log.warning("Could not read what was learned earlier (%s). Starting fresh.", error)

    def save_state(self) -> None:
        state = {"corrections": self.corrections.shift, "discounted": self.sessions.discounted, "reuse": self.reuse.state() if self.reuse else {}}
        fresh = self.state_path.with_suffix(".tmp")
        fresh.write_text(json.dumps(state), encoding="utf-8")
        fresh.replace(self.state_path)

    async def close(self) -> None:
        await self.client.aclose()
        self.save_state()
        self.log_file.close()

    def finish(self, call: Call) -> None:
        record = call.record(self.baseline if call.asked["model"] == AUTO else None)
        self.log_file.write(json.dumps(record) + "\n")
        self.log_file.flush()
        self.totals.add(record)

    # --- checks before any work ---

    async def open_call(self, request: Request) -> Call:
        sent_key = request.headers.get("authorization", "").removeprefix("Bearer ")
        caller = self.accounts.find(sent_key)
        if caller is None:
            raise Refused(401, "Wrong or missing gateway key.", "invalid_api_key")
        # Browsers cannot send this type to another site without permission, so web pages cannot spend your quota.
        if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
            raise Refused(415, "Send content-type: application/json.", "unsupported_media_type")
        try:
            body = await request.json()
        except (ValueError, UnicodeDecodeError):
            raise Refused(400, "The request is not valid JSON.", "invalid_json") from None
        messages = body.get("messages") if isinstance(body, dict) else None
        if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) and "role" in m for m in messages):
            raise Refused(400, "`messages` must be a list with at least one message.", "invalid_messages")
        for message in messages:
            calls, content = message.get("tool_calls") or [], message.get("content")
            if not isinstance(calls, list) or not all(isinstance(c, dict) and isinstance(c.get("function") or {}, dict) for c in calls):
                raise Refused(400, "`tool_calls` must be a list of tool calls.", "invalid_messages")
            if content is not None and not isinstance(content, (str, list)):
                raise Refused(400, "`content` must be text or a list of parts.", "invalid_messages")
        name = body.get("model")
        choices = self.auto_choices if name == AUTO else [self.direct[name]] if isinstance(name, str) and name in self.direct else []
        if not choices:
            raise Refused(404, f"Unknown model {name!r}. Add it to gateway.toml.", "model_not_found")
        # English averages 4 characters per token. 6 refuses only clear overflows; the backend catches the rest.
        needed = sum(len(message_text(m)) for m in messages) // 6
        choices = [c for c in choices if needed <= c.settings["context_window"]]
        if not choices:
            raise Refused(400, f"The prompt is too long for {name} (about {needed:,} tokens).", "context_length_exceeded")
        # Callers with different keys or `user` values never see each other's answers, sessions or cooldowns.
        namespace = digest([sent_key, body.get("user"), body.get("safety_identifier"), request.headers.get("x-cache-namespace")])
        header = request.headers.get("x-session-id")
        session = self.sessions.find(namespace, messages, header)
        self.guard.check(caller, body, session.spent, session.tokens)
        directives = request.headers.get("cache-control", "").lower()
        call = Call(body, caller, namespace, not ("no-cache" in directives or "no-store" in directives), session, header)
        call.choices = choices
        return call

    # --- reuse: any failure here means "carry on without it" ---

    def same_answer(self, saved: dict, fresh: dict, question: str | None) -> bool:
        a, b = (normalize(r["choices"][0]["message"]["content"]).strip() for r in (saved["answer"], fresh))
        if a.lower() == b.lower():
            return True
        if not self.cache.embed or not same_details(a, b):
            return False
        return float(self.cache.vector(a[:2000]) @ self.cache.vector(b[:2000])) >= 0.9

    async def look_up(self, call: Call) -> dict | None:
        if not (self.reuse and call.use_cache):
            return None
        try:
            call.look = await run_sync(self.reuse.look, call.asked, call.namespace)
        except Exception:
            log.exception("cache lookup failed, continuing without it")
            return None
        if call.look.action != "serve":
            return None
        hit = call.look.hit
        call.path, call.similarity, call.why = f"cache_{hit.kind}", hit.similarity, f"risk {call.look.risk:.3f}"
        call.saved_before, call.finish = hit.response["before_usd"], "stop"
        return replayed(hit.response["answer"], call)

    async def save(self, call: Call, response: dict | None) -> None:
        if not (self.reuse and call.use_cache and reusable(response)):
            return
        before = call.costs(self.baseline if call.asked["model"] == AUTO else None)[1]
        if before is None:
            return
        try:
            if call.look.hit is not None:
                await run_sync(self.reuse.learn, call.look, call.look.hit.response, response)
            entry = {"answer": response, "before_usd": before}
            await run_sync(self.cache.store, call.asked, entry, call.attempts[-1].choice.model, call.namespace)
        except Exception:
            log.exception("cache write failed")

    # --- plan: which model, at what effort ---

    def plan(self, call: Call) -> None:
        """Orders call.choices, best first."""
        if call.asked["model"] != AUTO:
            return
        main = [c for c in call.choices if not c.backup]
        others = [c for c in call.choices if c.backup]
        messages = call.asked["messages"]
        current = next((c for c in main if c.option.name == call.session.option), None)
        if self.estimator is None or not main:
            call.why = "no estimate, using the order in the settings"
        else:
            try:
                heads = self.estimator.passes(messages, robust=True)
                call.raw_passes = {c.option.name: heads[c.head] for c in main}
            except Exception:
                log.exception("estimate failed, using the order in the settings")
                call.why = "no estimate, using the order in the settings"
        if call.raw_passes:
            call.passes = {n: self.corrections.apply(n, p) for n, p in call.raw_passes.items()}
            work = self._work(call)
            ranked = rank([self._timed(c) for c in main], call.passes, work, self._warm(call, main), self._value(call, work), self.auto.get("per_second_usd", 0.0), self.pacer.factor)
            order = [o.name for o in ranked]
            main.sort(key=lambda c: order.index(c.option.name))
            call.why = "best value for this task"
        if current and in_tool_call(messages) and main[0] is not current:
            main.remove(current)
            main.insert(0, current)
            call.why = "kept: a tool call is open"
        wanted = main[:1]
        main.sort(key=lambda c: not self._can_finish(call, c, current))
        if main[:1] != wanted:
            best = wanted[0]
            call.why = f"{best.option.name} has too few free calls left today for this task"
        call.choices = main + others

    def _can_finish(self, call: Call, choice: Choice, current: Choice | None) -> bool:
        """Free calls that run out halfway force a switch, and that loses the prefix discount."""
        if choice is current:  # its calls were set aside when it started
            return self.quota.left(choice.model) >= 1
        return self.quota.has_room(choice.model, call.session.id, self.quota.calls_needed(call.session.turns))

    def _timed(self, choice: Choice) -> Option:
        o = choice.option
        prices = really_paid(o.prices, self.sessions.discounted.get(choice.model, 1.0))
        return Option(o.name, prices, o.effort, self.backups.typical(choice.model), choice.settings.get("output_ratio", 1.0))

    def _work(self, call: Call) -> Work:
        now = most_tokens(call.asked) // 2
        history = min(call.session.tokens, now)
        left = max(self.auto.get("expected_calls", 1) - call.session.turns, 1)
        return Work(history, now - history, self.auto.get("answer_tokens", 500), left)

    def _value(self, call: Call, work: Work) -> float:
        """What a correct answer is worth: a multiple of the dearest model's price for this work (lab/README.md)."""
        return self.auto.get("worth", 10.0) * max(money(self._timed(c), work) for c in call.choices if not c.backup)

    def _warm(self, call: Call, choices: list[Choice]) -> dict[str, int]:
        return {c.option.name: self.sessions.warm(call.session, c.model) for c in choices}

    # --- calling providers ---

    async def send(self, call: Call, choice: Choice) -> Attempt:
        """One call. Afterwards the attempt is closed, unless it holds an open stream."""
        body = choice.body(call.asked)
        held = self.guard.reserve(call.caller, body, choice.settings["prices"], choice.settings.get("max_output", 65_536))
        if held.max_tokens is not None:
            limit = "max_completion_tokens" if "max_completion_tokens" in body else "max_tokens"
            body = {**body, limit: held.max_tokens}
        if call.streaming:
            body = {**body, "stream_options": {**(body.get("stream_options") or {}), "include_usage": True}}
        attempt = Attempt(choice, held, effort=body.get("reasoning_effort"))
        provider, keep_open = choice.provider, False
        try:
            waiting = time.perf_counter()
            try:
                await provider.slots.take()
            except Refused as refusal:
                attempt.status, attempt.body, attempt.cost = refusal.status, error_body(str(refusal), refusal.code), 0.0
                return attempt
            attempt.has_slot, attempt.sent = True, time.perf_counter()
            attempt.queue_s = attempt.sent - waiting
            self.quota.used(choice.model)
            timeout = httpx2.Timeout(provider.timeout_s, connect=10)
            try:
                answer = await self.client.send(
                    self.client.build_request("POST", provider.url, json=body, headers=provider.headers, timeout=timeout), stream=True)
            except httpx2.HTTPError as error:
                never_sent = isinstance(error, (httpx2.ConnectError, httpx2.ConnectTimeout))
                attempt.status, attempt.cost = 502, 0.0 if never_sent else None
                attempt.body = error_body(f"The model could not be reached ({type(error).__name__}).", "backend_unreachable")
                self.cooldowns.failed(call.namespace, choice.model, 502)
                return attempt
            attempt.status = answer.status_code
            if call.streaming and attempt.ok:
                self.backups.saw(self._kind(call, choice), time.perf_counter() - attempt.sent)
                self.cooldowns.worked(choice.model)
                attempt.stream, keep_open = answer, True
                return attempt
            try:
                raw = await answer.aread()
            except httpx2.HTTPError as error:
                attempt.status = 502
                attempt.body = error_body(f"The model's answer broke off ({type(error).__name__}).", "backend_broke_off")
                self.cooldowns.failed(call.namespace, choice.model, 502)
                return attempt
            finally:
                await answer.aclose()
            self._read(call, attempt, raw, answer.headers)
            return attempt
        finally:
            attempt.answered = time.perf_counter()
            if not keep_open:
                attempt.guess = self.probable_cost(call, attempt)
                self.release(attempt)

    def _read(self, call: Call, attempt: Attempt, raw: bytes, headers) -> None:
        model = attempt.choice.model
        try:
            body = json.loads(raw)
        except ValueError:
            body = None
        if isinstance(body, list) and len(body) == 1:  # Gemini wraps its errors in a list, which OpenAI clients cannot read
            body = body[0]
        if attempt.ok and isinstance(body, dict):
            attempt.body = body
            attempt.price(body.get("usage"))
            self.cooldowns.worked(model)
            self.backups.saw(self._kind(call, attempt.choice), time.perf_counter() - attempt.sent)
            return
        attempt.cost = None if attempt.ok else 0.0
        attempt.status = attempt.status if attempt.status >= 400 else 502
        attempt.body = body if body is not None else error_body("The model sent an unreadable answer.", "backend_error")
        attempt.headers = {k: v for k, v in headers.items() if k == "retry-after"}
        if attempt.status != 429:
            self.cooldowns.failed(call.namespace, model, attempt.status)
            return
        attempt.wait_s, per_day = told_to_wait(attempt.body, headers)
        if attempt.wait_s is not None:
            attempt.headers = {"retry-after": str(math.ceil(attempt.wait_s))}
        if per_day:
            self.quota.empty(model)
        self.cooldowns.failed(call.namespace, model, 429, attempt.wait_s, per_day)

    @staticmethod
    def probable_cost(call: Call, attempt: Attempt, written: str = "") -> float:
        """For a call that broke off: what was read, what was written so far, and some hidden thinking."""
        tokens = {"input": most_tokens(call.asked) // 2, "cache_read": 0, "output": len(written) // 3 + 1000}
        return min(cost(tokens, attempt.choice.settings["prices"]), attempt.held.amount)

    def release(self, attempt: Attempt) -> None:
        if attempt.has_slot:
            attempt.has_slot = False
            attempt.choice.provider.slots.give_back()
        self.guard.settle(attempt.held, attempt.guess if attempt.cost is None else attempt.cost)

    @staticmethod
    def _kind(call: Call, choice: Choice) -> str:
        """Streams answer sooner, so their times are kept apart."""
        return f"{choice.model}{' stream' if call.streaming else ''}"

    async def first_good(self, call: Call, first: Choice, second: Choice | None) -> Attempt:
        """Calls `first`. If it is far slower than usual, also calls `second` and takes the first good answer."""
        self.backups.calls += 1
        wait = self.backups.wait_s(self._kind(call, first)) if second else None
        if wait is None:
            attempt = await self.send(call, first)
            call.attempts.append(attempt)
            return attempt
        running = {asyncio.create_task(self.send(call, first))}
        kept: list[Attempt] = []
        refused = good = None
        started = [first]
        try:
            done, running = await asyncio.wait(running, timeout=wait)
            if not done and self.backups.allowed():
                self.backups.started += 1
                call.why += ", with a backup call"
                running.add(asyncio.create_task(self.send(call, second)))
                started.append(second)
            while True:
                for task in done:
                    try:
                        kept.append(task.result())
                    except Refused as refusal:  # over budget; the other call may still work out
                        refused = refusal
                good = next((a for a in kept if a.ok), None)
                if good or not running:
                    break
                done, running = await asyncio.wait(running, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in running:
                task.cancel()
            for result in await asyncio.gather(*running, return_exceptions=True):
                if isinstance(result, Attempt):
                    kept.append(result)
        if not kept:
            raise refused
        winner = good or kept[-1]
        for choice in started:
            if refused is None and choice not in [a.choice for a in kept]:
                call.attempts.append(Attempt(choice, winner.held, status=499, dropped=True))
        for other in kept:
            if other is not winner:
                if other.stream:
                    await other.stream.aclose()
                    self.release(other)
                    other.stream, other.dropped = None, True
                call.attempts.append(other)
        call.attempts.append(winner)
        return winner

    async def answer(self, call: Call) -> Attempt:
        """Tries call.choices in order, always with the full history. Returns the first good answer, or the first error."""
        ready = [c for c in call.choices if self.cooldowns.ready(call.namespace, c.model)] or call.choices[:1]
        failed: Attempt | None = None
        no_money: Refused | None = None
        for i, choice in enumerate(ready):
            try:
                attempt = await self.first_good(call, choice, ready[i + 1] if i + 1 < len(ready) else None)
            except Refused as refusal:  # a cheaper option may still fit the budget
                no_money = refusal
                continue
            if self._worth_waiting(call, attempt):
                await asyncio.sleep(attempt.wait_s)
                call.why += f", after waiting {attempt.wait_s:.0f} s to keep the prefix discount"
                try:
                    attempt = await self.first_good(call, choice, None)
                except Refused as refusal:
                    no_money = refusal
                    continue
            if attempt.ok:
                if failed:
                    call.why += f", after {failed.choice.option.name} failed"
                return attempt
            failed = failed or attempt
            if attempt is failed and attempt.status not in RETRY_ELSEWHERE:
                break  # the request itself is wrong, so another model would refuse it too
        if failed:
            return failed
        raise no_money

    def _worth_waiting(self, call: Call, attempt: Attempt) -> bool:
        """A short pause is better than reading a long history again at full price on another model."""
        return (attempt.wait_s is not None and attempt.wait_s <= self.config.get("sessions", {}).get("wait_s", 0)
                and self.sessions.warm(call.session, attempt.choice.model) >= LONG_PREFIX)

    async def improve(self, call: Call, attempt: Attempt) -> Attempt:
        """At most one more call, and only if it is likely to be worth its price."""
        try:
            call.found = problems(call.asked, attempt.body)
        except Exception:
            log.exception("answer check failed, returning the answer as it is")
            return attempt
        used = attempt.choice.option.name
        if not call.found or used not in call.passes:
            return attempt
        now, work = chance_right(call.passes[used], call.found), self._work(call)
        warm = self._warm(call, call.choices)
        others = [
            c for c in call.choices if c.option.name in call.passes and c.option.name != used
            and self.cooldowns.ready(call.namespace, c.model) and self.quota.has_room(c.model, call.session.id, 1)
            and worth_improving(now, call.passes[c.option.name], self.pacer.factor * money(self._timed(c), work, warm[c.option.name]),
                                self._timed(c).seconds, self._value(call, work), self.auto.get("per_second_usd", 0.0))
        ]
        if not others:
            return attempt
        best = max(others, key=lambda c: call.passes[c.option.name])
        try:
            better = await self.send(call, best)
        except Refused:
            return attempt
        if not better.ok:
            call.attempts.insert(-1, better)
            return attempt
        call.attempts.append(better)
        call.why = f"improved: {', '.join(call.found)}"
        return better

    # --- the request itself ---

    async def chat(self, request: Request):
        try:
            call = await self.open_call(request)
        except Refused as refusal:
            return JSONResponse(error_body(str(refusal), refusal.code), refusal.status)
        wants_usage = bool((call.asked.get("stream_options") or {}).get("include_usage"))

        if saved := await self.look_up(call):
            headers = {"x-gateway-path": call.path, "x-gateway-id": call.id}
            self.finish(call)
            if call.streaming:
                return StreamingResponse(as_stream(saved, wants_usage), media_type="text/event-stream", headers=headers)
            return JSONResponse(saved, headers=headers)

        await run_sync(self.plan, call)  # long histories take a moment, and others should not wait
        try:
            attempt = await self.answer(call)
        except Refused as refusal:
            return self.fail(call, refusal.status, error_body(str(refusal), refusal.code))
        if not attempt.ok:
            return self.fail(call, attempt.status, attempt.body, attempt.headers)
        if attempt.stream:
            return self.pass_through(call, attempt, wants_usage)
        if call.asked["model"] == AUTO:
            attempt = await self.improve(call, attempt)
        choices = attempt.body.get("choices") or [{}]
        call.finish = choices[0].get("finish_reason")
        await self.save(call, attempt.body)
        self.settle(call, attempt, attempt.body.get("id"))
        return JSONResponse(attempt.body, headers=self.labels(call, attempt))

    def labels(self, call: Call, attempt: Attempt) -> dict:
        return {"x-gateway-path": "model", "x-gateway-model": attempt.choice.option.name, "x-gateway-id": call.id}

    def settle(self, call: Call, attempt: Attempt, answer_id: str | None = None) -> None:
        """Everything to remember after a good answer."""
        name = attempt.choice.option.name
        spent = call.spent()
        self.sessions.save(call.session, call.namespace, call.asked["messages"], name, attempt.choice.model, attempt.tokens, spent, call.header)
        self.quota.hold(attempt.choice.model, call.session.id, call.session.turns + 1)
        if name in call.raw_passes:
            self.pacer.spent(spent)
            for key in {call.id, answer_id} - {None}:
                self.answered[key] = (call.namespace, name, call.raw_passes[name])
            while len(self.answered) > 20_000:
                self.answered.popitem(last=False)
        self.finish(call)

    def fail(self, call: Call, status: int, body, headers: dict | None = None) -> JSONResponse:
        call.path, call.status = "failed", status
        self.finish(call)
        return JSONResponse(body, status, headers={**(headers or {}), "x-gateway-path": "failed"})

    def pass_through(self, call: Call, attempt: Attempt, wants_usage: bool) -> CleanStream:
        reader = StreamReader(call)

        async def lines():
            try:
                async for line in attempt.stream.aiter_lines():
                    if not line.startswith("data:"):
                        if line:
                            yield line + "\n"
                        continue
                    chunk = reader.read(line[5:].strip())
                    # We asked for this extra last chunk; a caller that did not may not expect it.
                    if chunk and "usage" in chunk and not chunk.get("choices") and not wants_usage:
                        continue
                    yield line + "\n\n"
            except httpx2.HTTPError as error:
                message = f"The model's answer broke off ({type(error).__name__})."
                yield f"data: {json.dumps(error_body(message, 'backend_broke_off'))}\n\n"

        async def cleanup():
            attempt.answered = time.perf_counter()
            if reader.done:
                attempt.price(reader.usage)
            else:
                attempt.guess = self.probable_cost(call, attempt, reader.text)
            try:
                await attempt.stream.aclose()
            finally:
                self.release(attempt)
            if not reader.done:  # broken off, or the caller left; any usage seen so far is incomplete
                call.path, call.status = "failed", 499
                self.finish(call)
                return
            await self.save(call, reader.response())
            self.settle(call, attempt, reader.base.get("id"))

        return CleanStream(lines(), cleanup, headers=self.labels(call, attempt))

    # --- small pages ---

    async def feedback(self, request: Request):
        """The app reports whether an answer worked: {"id": "...", "ok": true}."""
        try:
            call_key = request.headers.get("authorization", "").removeprefix("Bearer ")
            if self.accounts.find(call_key) is None:
                raise Refused(401, "Wrong or missing gateway key.", "invalid_api_key")
            try:
                body = await request.json()
            except (ValueError, UnicodeDecodeError):
                body = None
            if not isinstance(body, dict) or not isinstance(body.get("ok"), bool) or not isinstance(body.get("id"), str):
                raise Refused(400, 'Send {"id": "...", "ok": true or false}.', "invalid_feedback")
            namespace, option, estimate = self.answered.get(body["id"], (None, None, None))
            user = [call_key, body.get("user"), body.get("safety_identifier"), request.headers.get("x-cache-namespace")]
            if namespace != digest(user):
                raise Refused(404, "Unknown answer. Only recent `auto` answers can be rated, by the same user.", "unknown_id")
        except Refused as refusal:
            return JSONResponse(error_body(str(refusal), refusal.code), refusal.status)
        del self.answered[body["id"]]  # each answer counts once
        self.corrections.learn(option, estimate, body["ok"])
        return JSONResponse({"ok": True})

    async def models(self, request: Request):
        names = [*self.direct, *([AUTO] if self.auto_choices else [])]
        return JSONResponse({"object": "list", "data": [{"id": name, "object": "model", "owned_by": "gateway"} for name in names]})

    async def stats(self, request: Request):
        learned = {"cache_check": self.reuse.report() if self.reuse else None, "corrections": self.corrections.shift}
        return JSONResponse({**self.totals.summary(), **learned})

    async def dashboard(self, request: Request):
        return FileResponse(HERE / "dashboard.html")

    async def questions(self, request: Request):
        return FileResponse(HERE / "questions.html")

    async def tested_questions(self, request: Request):
        return JSONResponse(await run_sync(measured_questions))


def build_app(gateway: Gateway) -> Starlette:
    routes = [
        Route("/v1/chat/completions", gateway.chat, methods=["POST"]),
        Route("/v1/feedback", gateway.feedback, methods=["POST"]),
        Route("/v1/models", gateway.models),
        Route("/stats", gateway.stats),
        Route("/", gateway.dashboard),
        Route("/questions", gateway.questions),
        Route("/questions/tested", gateway.tested_questions),
    ]
    # Without a key only this computer may call, so refuse other host names (DNS rebinding).
    hosts = ["*"] if gateway.accounts.needs_key else ["127.0.0.1", "localhost", "[::1]"]
    return Starlette(routes=routes, middleware=[Middleware(TrustedHostMiddleware, allowed_hosts=hosts)])


def load_config(path: Path) -> dict:
    config = tomllib.loads(path.read_text(encoding="utf-8"))
    for section, key in (("server", "log"), ("cache", "path")):
        config[section][key] = str(path.parent / config[section][key])
    return config


def open_cache(settings: dict) -> Cache:
    embed = None
    if settings["embedder"]:
        try:
            embed = Embedder(settings["embedder"], threads=2)
            embed("warm up")
        except Exception as error:
            log.warning("Embedding model unavailable (%s). Using exact matches only.", error)
            embed = None
    Path(settings["path"]).parent.mkdir(parents=True, exist_ok=True)
    return Cache(settings["path"], embed=embed, threshold=settings["threshold"], ttl_s=settings["ttl_hours"] * 3600)


async def serve(config: dict) -> None:
    server, env = config["server"], dict(os.environ)
    try:
        cache = open_cache(config["cache"])
        gateway = Gateway(config, cache, env, env.get("GATEWAY_KEY"))
    except ValueError as error:
        sys.exit(str(error))
    if server["host"] not in LOCAL and not gateway.accounts.needs_key:
        sys.exit("Set GATEWAY_KEY before listening on the network. Otherwise anyone who reaches it can spend your quota.")
    if not gateway.direct:
        sys.exit("No provider has a key. Start with: uv run --env-file .env gateway/server.py")
    print(f"Proxy: http://{server['host']}:{server['port']}/v1   Dashboard: http://{server['host']}:{server['port']}   Cost per question: http://{server['host']}:{server['port']}/questions")
    print(f"Models: {', '.join([*gateway.direct, *([AUTO] if gateway.auto_choices else [])])}")
    try:
        settings = uvicorn.Config(build_app(gateway), host=server["host"], port=server["port"], log_level="warning")
        await uvicorn.Server(settings).serve()
    finally:
        await gateway.close()
        cache.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=HERE / "gateway.toml")
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    config = load_config(args.config.resolve())
    if args.port:
        config["server"]["port"] = args.port
    try:
        anyio.run(serve, config)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
