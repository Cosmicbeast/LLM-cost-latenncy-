"""One class per API. Each turns a prompt into the same Reply, or raises one of the errors below."""

import asyncio
import time
from dataclasses import dataclass

import anthropic
import httpx2
from google import genai
from google.genai import errors, types


@dataclass
class Reply:
    text: str
    stop_reason: str
    finished: bool        # False if the answer was cut off, refused or blocked
    served_model: str
    tokens: dict          # input, cache_write, cache_read, output; the input counts never overlap
    ttft_s: float | None  # first visible text, so it includes thinking time
    latency_s: float
    retries: int          # retries whose waiting time is inside latency_s


class Rejected(Exception):
    """Bad key, model or request. Every later call would fail the same way."""


class OutOfQuota(Exception):
    """The daily limit is used up, or the rate limit did not clear after waiting."""


class CallFailed(Exception):
    """This call failed; others may still work."""

    def __init__(self, message: str, maybe_billed: bool):
        super().__init__(message[:300])
        self.maybe_billed = maybe_billed


class Claude:
    REJECTED = (
        anthropic.AuthenticationError,
        anthropic.PermissionDeniedError,
        anthropic.NotFoundError,
        anthropic.BadRequestError,
        anthropic.PaymentRequiredError,
    )

    def __init__(self, config: dict, client: anthropic.AsyncAnthropic | None = None):
        self.client = client or anthropic.AsyncAnthropic()

    async def ask(self, model: str, effort: str, prompt: str, max_tokens: int) -> Reply:
        # No refusal fallback on purpose: another model's answer would be scored as this arm's.
        start = time.perf_counter()
        first_text = None
        try:
            async with self.client.messages.stream(
                model=model,
                max_tokens=max_tokens,
                output_config={"effort": effort},
                messages=[{"role": "user", "content": prompt}],
            ) as stream:
                async for _ in stream.text_stream:
                    if first_text is None:
                        first_text = time.perf_counter() - start
                message = await stream.get_final_message()
                latency = time.perf_counter() - start
                retries = int(stream.response.request.headers.get("x-stainless-retry-count", 0))
        except self.REJECTED as error:
            raise Rejected(str(error)) from error
        except anthropic.APIError as error:
            # An HTTP error is not billed. A broken stream may be.
            status = getattr(error, "status_code", None) or 0
            raise CallFailed(f"{type(error).__name__}: {error}", maybe_billed=status < 400) from error
        except TypeError as error:  # how the SDK reports missing credentials
            if "Could not resolve authentication" not in str(error):
                raise
            raise Rejected("no API credentials found, see 'Set up' in phase0/README.md") from error

        usage = message.usage
        return Reply(
            text="".join(block.text for block in message.content if block.type == "text"),
            stop_reason=message.stop_reason,
            finished=message.stop_reason == "end_turn",
            served_model=message.model,
            tokens={
                "input": usage.input_tokens,
                "cache_write": usage.cache_creation_input_tokens or 0,
                "cache_read": usage.cache_read_input_tokens or 0,
                "output": usage.output_tokens,
            },
            ttft_s=first_text,
            latency_s=latency,
            retries=retries,
        )

    async def close(self) -> None:
        await self.client.close()


class Gemini:
    ATTEMPTS = 6

    def __init__(self, config: dict, client: genai.Client | None = None, first_wait: float = 5.0):
        if client is None:
            # The SDK's own retries would hide their waiting time inside our latency numbers.
            options = types.HttpOptions(timeout=600_000, retry_options=types.HttpRetryOptions(attempts=1))
            try:
                client = genai.Client(http_options=options)
            except ValueError as error:
                raise Rejected(f"{error} See 'Set up' in phase0/README.md.") from error
        self.client = client
        self.first_wait = first_wait
        self.gap = 60 / config["requests_per_minute"]
        self.next_start: dict[str, float] = {}  # per model, because the limits are per model

    async def ask(self, model: str, effort: str, prompt: str, max_tokens: int) -> Reply:
        for attempt in range(1, self.ATTEMPTS + 1):
            await self._wait_for_turn(model)
            try:
                return await self._ask_once(model, effort, prompt, max_tokens)
            except errors.APIError as error:
                message = f"{error.code} {error.status}: {error.message}"
                if error.code == 429 and ("PerDay" in str(error.details) or attempt == self.ATTEMPTS):
                    # Google puts the limit and the wait after a general introduction.
                    reason = " ".join((error.message or "").split("\n* ")[-1].split())
                    raise OutOfQuota(f"{model}: {reason[:400]}") from error
                if 400 <= error.code < 500 and error.code not in (408, 429):
                    raise Rejected(message) from error
                if attempt == self.ATTEMPTS:
                    raise CallFailed(message, maybe_billed=False) from error
                wait = asked_to_wait(error) or min(60.0, self.first_wait * 2 ** (attempt - 1))
                resume = time.monotonic() + wait
                self.next_start[model] = max(self.next_start.get(model, 0.0), resume)
            except httpx2.HTTPError as error:
                raise CallFailed(f"{type(error).__name__}: {error}", maybe_billed=True) from error
        raise AssertionError("unreachable")

    async def _wait_for_turn(self, model: str) -> None:
        """Space out requests to one model. Loops because another call may push the time back."""
        while (wait := self.next_start.get(model, 0.0) - time.monotonic()) > 0:
            await asyncio.sleep(wait)
        self.next_start[model] = time.monotonic() + self.gap

    async def _ask_once(self, model: str, effort: str, prompt: str, max_tokens: int) -> Reply:
        config = types.GenerateContentConfig(
            max_output_tokens=max_tokens,
            thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel[effort.upper()]),
        )
        start = time.perf_counter()
        first_text = None
        text, stop_reason, served_model = "", "no_answer", model
        usage = types.GenerateContentResponseUsageMetadata()
        async for chunk in await self.client.aio.models.generate_content_stream(
            model=model, contents=prompt, config=config
        ):
            usage = chunk.usage_metadata or usage
            served_model = chunk.model_version or served_model
            for candidate in chunk.candidates or []:
                if candidate.finish_reason:
                    stop_reason = candidate.finish_reason.name
                for part in (candidate.content and candidate.content.parts) or []:
                    if part.text and not part.thought:
                        if first_text is None:
                            first_text = time.perf_counter() - start
                        text += part.text
        latency = time.perf_counter() - start

        cached = usage.cached_content_token_count or 0
        return Reply(
            text=text,
            stop_reason=stop_reason,
            finished=stop_reason == "STOP",
            served_model=served_model,
            tokens={
                "input": (usage.prompt_token_count or 0) - cached,
                "cache_write": 0,
                "cache_read": cached,
                "output": (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0),
            },
            ttft_s=first_text,
            latency_s=latency,
            retries=0,  # each attempt is timed on its own
        )

    async def close(self) -> None:
        await self.client.aio.aclose()


def asked_to_wait(error: errors.APIError) -> float | None:
    """Seconds from the server's RetryInfo, for example "17s"."""
    body = error.details if isinstance(error.details, dict) else {}
    for detail in body.get("error", {}).get("details", []):
        if str(detail.get("retryDelay", "")).endswith("s"):
            return float(detail["retryDelay"][:-1]) + 1
    return None


PROVIDERS = {"claude": Claude, "gemini": Gemini}
