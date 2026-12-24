"""Phase 1 gateway: OpenAI-compatible, answers repeats from the cache, logs old and new cost per call.

    uv run --env-file .env gateway/server.py

Point any OpenAI client at http://127.0.0.1:8080/v1. The dashboard is at http://127.0.0.1:8080.
"""

import argparse
import hmac
import json
import logging
import os
import sys
import time
import tomllib
import uuid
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

from cache import Cache, Embedder, digest, message_text
from costs import Totals, cost, count_tokens

HERE = Path(__file__).resolve().parent
LOCAL = {"127.0.0.1", "localhost", "::1"}
log = logging.getLogger("gateway")


class Refused(Exception):
    """The gateway itself turns the request down."""

    def __init__(self, status: int, message: str, code: str):
        super().__init__(message)
        self.status, self.code = status, code


def error_body(message: str, code: str) -> dict:
    return {"error": {"message": message, "type": "gateway_error", "code": code}}


class Call:
    """One request on its way through the gateway. Turns into one decision record."""

    def __init__(self, body: dict, model: dict, namespace: str, use_cache: bool):
        self.start = time.perf_counter()
        self.id = uuid.uuid4().hex
        self.namespace, self.use_cache = namespace, use_cache
        self.model = model
        self.request = dict(body)  # what the backend gets: the caller's own, plus the effort setting
        self.lowered = False
        if model.get("effort") and not {"reasoning_effort", "extra_body", "google"} & body.keys():
            self.request["reasoning_effort"] = model["effort"]
            self.lowered = True
        self.path, self.status, self.similarity = "model", 200, None
        self.tokens = self.finish = self.first_text = self.last_text = None
        self.sent = self.answered = None
        self.queue_s = 0.0
        self.text_chunks = 0
        self.cost = self.before = None

    def price(self, usage: dict | None) -> None:
        self.tokens = count_tokens(usage)
        if self.tokens:
            ratio = self.model.get("output_ratio_before", 1.0) if self.lowered else 1.0
            self.cost = cost(self.tokens, self.model["prices"])
            self.before = cost(self.tokens, self.model["prices"], ratio)

    def saw_text(self) -> None:
        self.last_text = time.perf_counter()
        self.first_text = self.first_text or self.last_text
        self.text_chunks += 1

    def record(self) -> dict:
        end = time.perf_counter()
        backend_s = (self.answered or end) - self.sent if self.sent else 0.0
        gap = (self.last_text - self.first_text) / (self.text_chunks - 1) if self.text_chunks > 1 else None
        return {
            "id": self.id, "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "model": self.request["model"], "effort": self.request.get("reasoning_effort"),
            "stream": bool(self.request.get("stream")), "path": self.path, "status": self.status,
            "similarity": self.similarity, "finish_reason": self.finish, "tokens": self.tokens,
            "cost_usd": self.cost, "before_usd": self.before,
            "ttft_s": self.first_text - self.start if self.first_text else None, "chunk_gap_s": gap,
            "backend_s": backend_s, "queue_s": self.queue_s, "total_s": end - self.start,
            "overhead_s": end - self.start - backend_s - self.queue_s,
        }


class Slots:
    """Bounds the calls in flight, and how many may wait for a turn."""

    def __init__(self, running: int, waiting: int):
        self._limit, self._waiting, self._max_waiting = anyio.Semaphore(running), 0, waiting

    async def take(self) -> None:
        if self._waiting >= self._max_waiting:
            raise Refused(429, "Too many requests are waiting. Try again shortly.", "overloaded")
        self._waiting += 1
        try:
            await self._limit.acquire()
        finally:
            self._waiting -= 1

    def give_back(self) -> None:
        self._limit.release()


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
    def __init__(self, config: dict, cache: Cache | None, api_key: str | None = None, gateway_key: str | None = None):
        self.config, self.cache, self.gateway_key = config, cache, gateway_key
        backend = config["backend"]
        self.url = backend["base_url"].rstrip("/") + "/chat/completions"
        self.headers = {"authorization": f"Bearer {api_key}"} if api_key else {}
        limits = httpx2.Limits(max_connections=backend["max_concurrent"] + 4)
        self.client = httpx2.AsyncClient(timeout=httpx2.Timeout(backend["timeout_s"], connect=10), limits=limits)
        self.slots = Slots(backend["max_concurrent"], backend["max_waiting"])
        path = Path(config["server"]["log"])
        path.parent.mkdir(parents=True, exist_ok=True)
        self.totals = Totals(path)
        self.log_file = path.open("a", encoding="utf-8", newline="\n")

    async def close(self) -> None:
        await self.client.aclose()
        self.log_file.close()

    def finish(self, call: Call) -> None:
        record = call.record()
        self.log_file.write(json.dumps(record) + "\n")
        self.log_file.flush()
        self.totals.add(record)

    # --- checks before any work ---

    async def open_call(self, request: Request) -> Call:
        sent_key = request.headers.get("authorization", "").removeprefix("Bearer ")
        if self.gateway_key and not hmac.compare_digest(sent_key.encode(), self.gateway_key.encode()):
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
        name = body.get("model")
        model = self.config["models"].get(name) if isinstance(name, str) else None
        if model is None:
            raise Refused(404, f"Unknown model {name!r}. Add it to gateway.toml.", "model_not_found")
        # English averages 4 characters per token. 6 refuses only clear overflows; the backend catches the rest.
        needed = sum(len(message_text(m)) for m in messages) // 6
        if needed > model["context_window"]:
            raise Refused(400, f"The prompt is too long for {name} (about {needed:,} tokens).", "context_length_exceeded")
        # Callers with different keys or `user` values never see each other's answers.
        who = [sent_key, body.get("user"), body.get("safety_identifier"), request.headers.get("x-cache-namespace")]
        directives = request.headers.get("cache-control", "").lower()
        return Call(body, model, digest(who), use_cache=not ("no-cache" in directives or "no-store" in directives))

    # --- cache: any failure here means "carry on without it" ---

    async def look_up(self, call: Call) -> dict | None:
        if not (self.cache and call.use_cache):
            return None
        try:
            hit = await run_sync(self.cache.lookup, call.request, call.namespace)
        except Exception:
            log.exception("cache lookup failed, continuing without it")
            return None
        if hit is None:
            return None
        call.path, call.similarity = f"cache_{hit.kind}", hit.similarity
        call.cost, call.before, call.finish = 0.0, hit.response["before_usd"], "stop"
        return replayed(hit.response["answer"], call)

    async def save(self, call: Call, response: dict | None) -> None:
        if not (self.cache and call.use_cache and call.before is not None and reusable(response)):
            return
        entry = {"answer": response, "before_usd": call.before}
        try:
            await run_sync(self.cache.store, call.request, entry, call.request["model"], call.namespace)
        except Exception:
            log.exception("cache write failed")

    # --- the request itself ---

    async def chat(self, request: Request):
        try:
            call = await self.open_call(request)
        except Refused as refusal:
            return JSONResponse(error_body(str(refusal), refusal.code), refusal.status)
        streaming = bool(call.request.get("stream"))
        wants_usage = bool((call.request.get("stream_options") or {}).get("include_usage"))

        if saved := await self.look_up(call):
            headers = {"x-gateway-path": call.path}
            self.finish(call)
            if streaming:
                return StreamingResponse(as_stream(saved, wants_usage), media_type="text/event-stream", headers=headers)
            return JSONResponse(saved, headers=headers)

        waiting = time.perf_counter()
        try:
            await self.slots.take()
        except Refused as refusal:
            return self.fail(call, refusal.status, error_body(str(refusal), refusal.code), billed=False)
        call.queue_s = time.perf_counter() - waiting
        handed_over = False
        try:
            outgoing = call.request
            if streaming:
                options = {**(outgoing.get("stream_options") or {}), "include_usage": True}
                outgoing = {**outgoing, "stream_options": options}
            call.sent = time.perf_counter()
            try:
                answer = await self.client.send(
                    self.client.build_request("POST", self.url, json=outgoing, headers=self.headers), stream=True
                )
            except httpx2.HTTPError as error:
                never_sent = isinstance(error, (httpx2.ConnectError, httpx2.ConnectTimeout))
                return self.fail(call, 502, error_body(f"The model could not be reached ({type(error).__name__}).",
                                                       "backend_unreachable"), billed=not never_sent)
            if streaming and answer.status_code == 200:
                response = self.pass_through(call, answer, wants_usage)
                handed_over = True
                return response
            try:
                raw = await answer.aread()
            except httpx2.HTTPError as error:
                return self.fail(call, 502, error_body(f"The model's answer broke off ({type(error).__name__}).",
                                                       "backend_broke_off"), billed=True)
            finally:
                await answer.aclose()
        finally:
            if not handed_over:
                self.slots.give_back()

        call.answered = time.perf_counter()
        try:
            body = json.loads(raw)
        except ValueError:
            body = None
        if answer.status_code != 200 or not isinstance(body, dict):
            # Not retried here: OpenAI clients already retry, and two layers would multiply the calls.
            status = answer.status_code if answer.status_code >= 400 else 502
            body = body if body is not None else error_body("The model sent an unreadable answer.", "backend_error")
            keep = {k: v for k, v in answer.headers.items() if k == "retry-after"}
            return self.fail(call, status, body, billed=answer.status_code == 200, headers=keep)
        call.price(body.get("usage"))
        choices = body.get("choices") or [{}]
        call.finish = choices[0].get("finish_reason")
        await self.save(call, body)
        self.finish(call)
        return JSONResponse(body, headers={"x-gateway-path": "model"})

    def fail(self, call: Call, status: int, body, billed: bool, headers: dict | None = None) -> JSONResponse:
        call.path, call.status = "failed", status
        call.cost = None if billed else 0.0  # None: it may have been billed, but we cannot tell how much
        self.finish(call)
        return JSONResponse(body, status, headers={**(headers or {}), "x-gateway-path": "failed"})

    def pass_through(self, call: Call, answer, wants_usage: bool) -> CleanStream:
        reader = StreamReader(call)

        async def lines():
            try:
                async for line in answer.aiter_lines():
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
            call.answered = time.perf_counter()
            try:
                await answer.aclose()
            finally:
                self.slots.give_back()
            call.price(reader.usage)
            if not reader.done:  # broken off, or the caller left; any usage seen so far is incomplete
                call.path, call.status, call.cost, call.before = "failed", 499, None, None
            else:
                await self.save(call, reader.response())
            self.finish(call)

        return CleanStream(lines(), cleanup, headers={"x-gateway-path": "model"})

    # --- small pages ---

    async def models(self, request: Request):
        data = [{"id": name, "object": "model", "owned_by": "gateway"} for name in self.config["models"]]
        return JSONResponse({"object": "list", "data": data})

    async def stats(self, request: Request):
        return JSONResponse(self.totals.summary())

    async def dashboard(self, request: Request):
        return FileResponse(HERE / "dashboard.html")


def build_app(gateway: Gateway) -> Starlette:
    routes = [
        Route("/v1/chat/completions", gateway.chat, methods=["POST"]),
        Route("/v1/models", gateway.models),
        Route("/stats", gateway.stats),
        Route("/", gateway.dashboard),
    ]
    # Without a key only this computer may call, so refuse other host names (DNS rebinding).
    hosts = ["*"] if gateway.gateway_key else ["127.0.0.1", "localhost", "[::1]"]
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
    server, backend = config["server"], config["backend"]
    gateway_key = os.environ.get("GATEWAY_KEY")
    if server["host"] not in LOCAL and not gateway_key:
        sys.exit("Set GATEWAY_KEY before listening on the network. Otherwise anyone who reaches it can spend your quota.")
    api_key = os.environ.get(backend["api_key_env"]) if backend.get("api_key_env") else None
    if backend.get("api_key_env") and not api_key:
        sys.exit(f"{backend['api_key_env']} is not set. Start with: uv run --env-file .env gateway/server.py")
    cache = open_cache(config["cache"])
    gateway = Gateway(config, cache, api_key, gateway_key)
    print(f"Gateway: http://{server['host']}:{server['port']}/v1   Dashboard: http://{server['host']}:{server['port']}")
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
