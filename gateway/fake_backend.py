"""A pretend model for tests and load tests. Behaves like an OpenAI-compatible API, costs nothing."""

import json

import anyio
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route

# 40 + 10 written tokens and 60 hidden thinking tokens that only show up in the total.
USAGE = {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 210,
         "prompt_tokens_details": {"cached_tokens": 40}}


class FakeBackend:
    def __init__(self, delay_s: float = 0.0, chunk_gap_s: float = 0.0):
        self.delay_s, self.chunk_gap_s = delay_s, chunk_gap_s
        self.requests: list[dict] = []
        self.headers: list[dict] = []
        self.failures: list[tuple[int, dict]] = []  # (status, headers), used up one per request
        self.finish, self.extra, self.usage = "stop", {}, USAGE
        self.break_off = False
        self.active = self.peak = 0
        self.app = Starlette(routes=[Route("/v1/chat/completions", self.chat, methods=["POST"])])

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
        if self.failures:
            status, headers = self.failures.pop(0)
            return JSONResponse({"error": {"message": "fake failure"}}, status, headers=headers)
        base = {"id": "fake", "created": 1, "model": body["model"]}
        if body.get("stream"):
            return StreamingResponse(self.chunks(body, base), media_type="text/event-stream")
        message = {"role": "assistant", "content": self.text(body), **self.extra}
        choice = {"index": 0, "message": message, "finish_reason": self.finish}
        return JSONResponse({**base, "object": "chat.completion", "choices": [choice], "usage": self.usage})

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
            yield line([], usage=self.usage)
        yield "data: [DONE]\n\n"
