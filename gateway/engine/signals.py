"""What a chat history says about how hard the task is. Used by the proxy and by the lab, so both see the same."""

import json
import math
import re
from collections import Counter

WORD = re.compile(r"[a-z][a-z']+")
FAILED = re.compile(r"\b(error|failed|failure|exception|not found|invalid|denied|traceback)\b", re.I)
NAMES = ("chars", "user_turns", "tool_calls", "repeated_calls", "tool_errors", "tool_chars")


def text_of(content) -> str:
    if isinstance(content, str):
        return content
    return " ".join(part.get("text") or "" for part in content or [] if isinstance(part, dict))


def calls_in(messages: list[dict]) -> list[tuple[str, str]]:
    """Every tool call so far, as (tool, arguments)."""
    found = []
    for message in messages:
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            arguments = function.get("arguments")
            found.append((function.get("name") or "", arguments if isinstance(arguments, str) else json.dumps(arguments, sort_keys=True)))
    return found


def user_texts(messages: list[dict]) -> list[str]:
    return [text_of(m.get("content")) for m in messages if m["role"] == "user"]


def words(messages: list[dict]) -> Counter:
    """The user's words, plus the names of the tools used."""
    counts = Counter(WORD.findall(" ".join(user_texts(messages)).lower()))
    counts.update(f"tool:{name}" for name, _ in calls_in(messages))
    return counts


def signals(messages: list[dict]) -> list[float]:
    """In the order of NAMES. On a log scale, because these counts have long tails."""
    asked, calls = user_texts(messages), calls_in(messages)
    results = [text_of(m.get("content")) for m in messages if m["role"] == "tool"]
    counts = (
        sum(map(len, asked)), len(asked), len(calls), len(calls) - len(set(calls)),
        sum(bool(FAILED.search(r[:200])) for r in results), sum(map(len, results)),
    )
    return [math.log1p(c) for c in counts]
