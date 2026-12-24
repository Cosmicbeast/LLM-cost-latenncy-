"""A pretend model for tests and load tests. Behaves like an OpenAI-compatible API, costs nothing."""

import json
import threading
import time

import anyio
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route

# 40 + 10 written tokens and 60 hidden thinking tokens that only show up in the total.
USAGE = {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 210,
         "prompt_tokens_details": {"cached_tokens": 40}}


class Running:
    """Serves an app on a free port of this computer, in the background."""

    def __init__(self, app):
        self.server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="critical"))
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.thread.start()
        while not self.server.started:
            time.sleep(0.005)
        self.port = self.server.servers[0].sockets[0].getsockname()[1]

    def stop(self):
        self.server.should_exit = True
        self.thread.join(5)


def over_limit(limit: str, wait: str) -> dict:
    """Gemini's own error (seen 2026-12-24): the wait is only in the text, not in a header."""
    details = [{"violations": [{"quotaId": limit}]}, {"retryDelay": wait}]
    return {"error": {"code": 429, "message": "You exceeded your current quota.", "details": details}}


class FakeBackend:
    def __init__(self, delay_s: float = 0.0, chunk_gap_s: float = 0.0):
        self.delay_s, self.chunk_gap_s = delay_s, chunk_gap_s
        self.requests: list[dict] = []
        self.headers: list[dict] = []
        self.failures: list[tuple[int, dict]] = []  # (status, headers), used up one per request
        self.finish, self.extra, self.usage = "stop", {}, USAGE
        self.break_off = self.wrap_errors = False
        self.per_day: dict[str, int] = {}  # model -> free calls left today, as on Gemini's free tier
        self.pauses: list[str] = []  # short rate limits such as "0.2s", used up one per request
        self.active = self.peak = 0
        self.app = Starlette(routes=[Route("/v1/chat/completions", self.chat, methods=["POST"])])

    def billed(self, body: dict) -> dict | None:
        """Like real providers, never writes more than `max_tokens`."""
        most = body.get("max_tokens")
        if not self.usage or most is None or self.usage["total_tokens"] - self.usage["prompt_tokens"] <= most:
            return self.usage
        return {**self.usage, "completion_tokens": most, "total_tokens": self.usage["prompt_tokens"] + most}

    def text(self, body: dict) -> str:
        return f"Answer to: {str(body['messages'][-1]['content'])[:40]}"

    async def chat(self, request: Request):
        body = await request.json()
        self.requests.append(body)
        self.headers.append(dict(request.headers))
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            await anyio.sleep(self.delay_s)
        finally:
            self.active -= 1
        if self.per_day.get(body["model"], 1) <= 0:
            return JSONResponse([over_limit("GenerateRequestsPerDayPerProjectPerModel-FreeTier", "51947s")], 429)
        if self.pauses:
            return JSONResponse([over_limit("GenerateRequestsPerMinutePerProjectPerModel-FreeTier", self.pauses.pop(0))], 429)
        if body["model"] in self.per_day:
            self.per_day[body["model"]] -= 1
        if self.failures:
            status, headers = self.failures.pop(0)
            error = {"error": {"message": "fake failure"}}
            return JSONResponse([error] if self.wrap_errors else error, status, headers=headers)
        base = {"id": "fake", "created": 1, "model": body["model"]}
        if body.get("stream"):
            return StreamingResponse(self.chunks(body, base), media_type="text/event-stream")
        message = {"role": "assistant", "content": self.text(body), **self.extra}
        choice = {"index": 0, "message": message, "finish_reason": self.finish}
        return JSONResponse({**base, "object": "chat.completion", "choices": [choice], "usage": self.billed(body)})

    async def chunks(self, body: dict, base: dict):
        def line(choices, **more):
            return f"data: {json.dumps({**base, 'object': 'chat.completion.chunk', 'choices': choices, **more})}\n\n"

        for word in self.text(body).split(" "):
            yield line([{"index": 0, "delta": {"content": word + " "}, "finish_reason": None}])
            await anyio.sleep(self.chunk_gap_s)
            if self.break_off:
                raise RuntimeError("fake crash in the middle of an answer")
        yield line([{"index": 0, "delta": dict(self.extra), "finish_reason": self.finish}])
        if (body.get("stream_options") or {}).get("include_usage"):
            yield line([], usage=self.billed(body))
        yield "data: [DONE]\n\n"
