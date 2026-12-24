"""Checks an answer without another model call (story 8). Whether a better one is worth paying for is up to value.py."""

import json

BROKEN = 0.02  # chance that an answer is still useful after a failed check


def problems(request: dict, response: dict) -> list[str]:
    choices = response.get("choices") or []
    if not choices:
        return ["no answer"]
    message, found = choices[0].get("message") or {}, []
    calls, text = message.get("tool_calls") or [], message.get("content") or ""
    if choices[0].get("finish_reason") == "length":
        found.append("cut off")
    elif not calls and not text.strip() and not message.get("refusal"):
        found.append("empty")
    wanted = (request.get("response_format") or {}).get("type")
    if wanted in ("json_object", "json_schema") and not calls and "cut off" not in found:
        try:
            json.loads(text)
        except ValueError:
            found.append("not valid JSON")
    tools = {t["function"]["name"]: t["function"].get("parameters") or {} for t in request.get("tools") or [] if t.get("function")}
    for call in calls:
        function = call.get("function") or {}
        if function.get("name") not in tools:
            found.append(f"unknown tool {function.get('name')!r}")
            continue
        try:
            arguments = json.loads(function.get("arguments") or "{}")
        except ValueError:
            found.append("tool arguments are not valid JSON")
            continue
        missing = set(tools[function["name"]].get("required") or []) - set(arguments if isinstance(arguments, dict) else ())
        if missing:
            found.append(f"tool call without {', '.join(sorted(missing))}")
    return found


def chance_right(before: float, found: list[str]) -> float:
    return min(before, BROKEN) if found else before
