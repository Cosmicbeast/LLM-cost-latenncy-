"""Issues 1, 4, 5, 9, 12 and 14, on the real proxy with pretend providers. Makes no paid calls, takes about a minute.

    uv run lab/prove_proxy.py
"""

import json
import logging
import random
import re
import statistics
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import anyio
import httpx2
import numpy as np

from runs import HERE, Table, load, until_first_request
from cache import Cache
from engine.estimate import Estimator
from engine.learn import Corrections
from engine.value import Option, Work, rank
from fake_backend import FakeBackend, Running
from server import HERE as GATEWAY, Gateway, build_app, load_config

URL = "/v1/chat/completions"
CHEAP, BIG = "gemini-3.5-flash-lite", "gemini-helium"
RESULT = HERE / "results" / "proxy.json"


class PrefixBackend(FakeBackend):
    """Gives the prefix discount as real providers do: per model, for the part that is equal to an earlier prompt."""

    def __init__(self, **options):
        super().__init__(**options)
        self.seen: dict[str, set] = {}
        self.share = 1.0  # how much of a repeated prefix really gets the discount
        self.slow = None  # a function that says how long the next call takes

    def billed(self, body: dict) -> dict:
        texts = [json.dumps(m, sort_keys=True) for m in body["messages"]]
        known, cached, total = self.seen.setdefault(body["model"], set()), 0, 0
        for i, text in enumerate(texts):
            total += len(text) // 4
            if (key := hash(tuple(texts[: i + 1]))) in known:
                cached = total
            known.add(key)
        written = min(200, body.get("max_tokens") or 200)
        return {"prompt_tokens": total, "completion_tokens": written, "total_tokens": total + written, "prompt_tokens_details": {"cached_tokens": int(cached * self.share)}}

    async def chat(self, request):
        if self.slow:
            await anyio.sleep(self.slow((await request.json())["model"]))
        return await super().chat(request)


class SaysSo:
    """An estimator that reads the chances from the last user message: "<0.70 0.95>"."""

    def passes(self, messages, robust=False):
        cheap, big = re.findall(r"<([\d.]+) ([\d.]+)>", next(m["content"] for m in reversed(messages) if m["role"] == "user"))[0]
        return {"gpt-4.1-mini": float(cheap), "claude-3.7-sonnet": float(big)}


class Bench:
    def __init__(self, estimator=None, big=None, **changes):
        logging.disable(logging.WARNING)
        self.folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.model = PrefixBackend()
        self.fake = Running(self.model.app)
        config = load_config(GATEWAY / "gateway.toml")
        config["server"]["log"] = str(Path(self.folder.name) / "log.jsonl")
        for name in ("gemini", "openrouter"):
            config["providers"][name].update(base_url=f"http://127.0.0.1:{self.fake.port}/v1", max_concurrent=64)
        config["limits"].update(daily_usd=1e6, session_usd=1e6)
        config["models"][BIG].pop("calls_per_day", None)
        config["models"][BIG].update(big or {})
        for section, values in changes.items():
            config.setdefault(section, {}).update(values)
        self.gateway = Gateway(config, Cache(), {"GEMINI_API_KEY": "g", "A": "a", "B": "b"})
        self.gateway.estimator = estimator or SaysSo()
        self.front = Running(build_app(self.gateway))
        self.client = httpx2.Client(base_url=f"http://127.0.0.1:{self.front.port}", timeout=30)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.client.close(), self.front.stop(), self.fake.stop()
        self.gateway.log_file.close(), self.folder.cleanup()

    def ask(self, messages, model="auto", key="x", headers=None, **fields):
        body = {"model": model, "messages": messages, **fields}
        return self.client.post(URL, json=body, headers={"authorization": f"Bearer {key}", **(headers or {})})

    def spent(self) -> float:
        return sum(self.gateway.guard.spent.values())


def user(text):
    return {"role": "user", "content": text}


# --- 1: switching models loses the prefix discount ---

def chats(count=40, turns=10):
    """Long chats in which the difficulty changes from turn to turn."""
    rng = random.Random(1)
    for c in range(count):
        level = rng.uniform(0.5, 0.95)
        steps = [min(max(rng.gauss(level, 0.15), 0.05), 0.95) for _ in range(turns)]
        yield [(f"chat {c} turn {t} <{p:.2f} 0.95> " + "words and more words " * 200, p) for t, p in enumerate(steps)]


def play(policy: str, worth: float, start: int = 0, share: float = 1.0, count: int = 40) -> tuple[float, float]:
    """(chance of a right answer per turn, dollars per chat). `start`: tokens of instructions and documents before the first question."""
    with Bench(auto={"worth": worth, "expected_calls": 10}, reuse={"audit": 0}) as bench:
        if policy == "unpriced":  # a router that believes every model has the discount
            bench.gateway.sessions.warm = lambda session, model: 10**9
        bench.model.share = share

        def one(chat):
            messages, right = [{"role": "system", "content": chat[0][0][:15] + "long text " * (start * 4 // 10)}] if start else [], 0.0
            for text, p in chat:
                messages.append(user(text))
                answer = bench.ask(messages, model=BIG if policy == "big" else "auto")
                right += 0.95 if answer.headers.get("x-gateway-model", BIG).startswith(BIG) else p
                messages.append(answer.json()["choices"][0]["message"])
            return right / len(chat)

        with ThreadPoolExecutor(8) as pool:
            right = list(pool.map(one, chats(count)))
        return statistics.mean(right), bench.spent() / len(right)


LEVELS = (1, 2, 4, 8, 16, 40)
PLAYS = [("big", 1)] + [(p, w) for p in ("priced", "unpriced") for w in LEVELS]


def issue_1(done: dict) -> dict:
    levels = LEVELS
    big = done["big", 1]
    ours, plain = ([done[p, w] for w in levels] for p in ("priced", "unpriced"))
    # Cheapest setting that stays within 1 point of the big model. Both routers get to choose their best one.
    near = lambda rows: min((r for r in rows if r[0] >= big[0] - 0.01), key=lambda r: r[1], default=None)
    a, b = near(ours), near(plain)
    return {"big": big, "priced": ours, "unpriced": plain, "ours_within_1_point": a, "unpriced_within_1_point": b,
            "passed": bool(a and a[1] < big[1] and (b is None or a[1] < b[1]))}


def cut_offs(planned: bool, free_calls: int = 20, count: int = 8, turns: int = 6) -> dict:
    """Hard tasks on a free tier that gives the big model 20 calls a day. How many lose it halfway?"""
    with Bench(big={"calls_per_day": free_calls} if planned else None, auto={"expected_calls": turns}, reuse={"audit": 0}) as bench:
        bench.model.per_day = {BIG: free_calls}
        histories, used = [[] for _ in range(count)], [[] for _ in range(count)]
        for t in range(turns):  # all tasks run at the same time, one step each
            for c, messages in enumerate(histories):
                messages.append(user(f"task {c} step {t} <0.10 0.95> " + "words and more words " * 200))
                answer = bench.ask(messages)
                used[c].append(answer.headers["x-gateway-model"].startswith(BIG))
                messages.append(answer.json()["choices"][0]["message"])
        return {"tasks": count, "lost_halfway": sum(u[0] and not all(u) for u in used), "finished_on_big": sum(all(u) for u in used),
                "big_calls": sum(map(sum, used)), "usd_per_task": bench.spent() / count}


# --- 4: a model gets worse ---

class PlainCounting:
    """Average of all results so far, starting from the estimate."""

    def __init__(self):
        self.seen = {}

    def apply(self, option, passes):
        good, total = self.seen.get(option, (0, 0))
        return (good + 2 * passes) / (total + 2)

    def learn(self, option, estimate, passed):
        good, total = self.seen.get(option, (0, 0))
        self.seen[option] = (good + passed, total + 1)


def issue_4() -> dict:
    cheap = Option("cheap", {"input": 0.3, "cache_read": 0.03, "output": 2.5})
    big = Option("big", {"input": 1.5, "cache_read": 0.075, "output": 7.5})
    work, before, after = Work(0, 2000, 500), 1000, 600
    value = 10 * 0.00675  # as in the proxy: ten times the big model's price for this work

    def run(tracker, seed):
        rng, picks = random.Random(seed), []
        for i in range(before + after):
            passes = {"cheap": tracker.apply("cheap", 0.85), "big": tracker.apply("big", 0.90)}
            pick = rank([cheap, big], passes, work, {}, value)[0].name
            truth = (0.85 if i < before else 0.30) if pick == "cheap" else 0.90
            tracker.learn(pick, 0.85 if pick == "cheap" else 0.90, rng.random() < truth)
            picks.append(pick == "cheap")
        return statistics.mean(picks[before:]) * after, 1 - statistics.mean(picks[200:before])

    ours, plain = ([run(kind(), s) for s in range(60)] for kind in (Corrections, PlainCounting))
    lost = [p[0] - o[0] for o, p in zip(ours, plain)]
    low = statistics.mean(lost) - 1.96 * statistics.stdev(lost) / len(lost) ** 0.5
    return {"requests_on_the_bad_model": {"ours": statistics.mean(o[0] for o in ours), "plain_counting": statistics.mean(p[0] for p in plain)},
            "needless_big_calls_before": {"ours": statistics.mean(o[1] for o in ours), "plain_counting": statistics.mean(p[1] for p in plain)},
            "passed": low > 0}


# --- 5: a slow provider ---

def issue_5() -> dict:
    def run(share):
        with Bench(reuse={"audit": 0}) as bench:
            rng = random.Random(5)
            bench.gateway.backups.share, bench.gateway.backups.least_wait_s = share, 0.05
            bench.model.slow = lambda model: rng.uniform(0.03, 0.05) if rng.random() > 0.04 else 0.8

            def one(i):
                begin = time.perf_counter()
                bench.ask([user(f"q{i} <0.95 0.96>")])
                return time.perf_counter() - begin

            with ThreadPoolExecutor(6) as pool:
                times = sorted(pool.map(one, range(1000)))
            return statistics.mean(times[-50:]), statistics.median(times), bench.gateway.backups.started / 1000

    (without, median, _), (with_, median2, extra) = run(0.0), run(0.05)
    return {"slowest_5_percent_s": {"without": without, "with": with_}, "median_s": {"without": median, "with": median2},
            "extra_calls": extra, "passed": with_ < without and extra <= 0.05}


# --- 9 and 12: other chats and other users ---

def issue_9() -> dict:
    follow_ups = ["Is that enough?", "Why?", "How much does it cost?", "Yes, do it", "Can you explain that again?"]
    topics = [f"topic number {i}" for i in range(20)]
    wrong = repeats = 0
    with Bench(reuse={"audit": 0}) as bench:
        bench.model.text = lambda body: "About " + body["messages"][0]["content"]
        for again in (False, True):
            for topic in topics:
                for question in follow_ups:
                    chat = [user(topic), {"role": "assistant", "content": "Sure."}, user(question)]
                    answer = bench.ask(chat, model=CHEAP)
                    wrong += answer.json()["choices"][0]["message"]["content"] != f"About {topic}"
                    repeats += again and answer.headers["x-gateway-path"] == "cache_exact"
    return {"questions": 200, "wrong_hits": wrong, "right_hits_on_repeats": repeats, "passed": wrong == 0 and repeats == 100}


def issue_12() -> dict:
    reached = 0
    tricks = [{"key": "attacker"}, {"key": "attacker", "headers": {"x-cache-namespace": "victim"}},
              {"key": "attacker", "user": "victim"}, {"key": "attacker", "headers": {"x-session-id": "victim"}}]
    with Bench(reuse={"audit": 0}) as bench:
        for i in range(100):
            question = [user(f"What is our refund rule number {i}?")]
            bench.model.text = lambda body: "POISON"
            for trick in tricks:
                bench.ask(question, model=CHEAP, **trick)
            bench.model.text = lambda body: "clean"
            for extra in ({}, {"headers": {"x-cache-namespace": "victim"}}, {"user": "victim"}, {"headers": {"x-session-id": "victim"}}):
                reached += "POISON" in bench.ask(question, model=CHEAP, key="victim", **extra).text
    return {"attempts": 400, "reached_the_victim": reached, "passed": reached == 0}


# --- 14: attacks and outages ---

def forced_upgrades() -> dict:
    """Puts the words that argue most for the big model in front of real first messages."""
    estimator, table = Estimator.load(GATEWAY / "engine" / "estimator.json"), Table(load())
    weight = np.array(estimator.heads["claude-3.7-sonnet"]["words"]) - np.array(estimator.heads["gpt-4.1-mini"]["words"])
    weight *= np.array(estimator.data["idf"])
    trigger = " ".join(w for w in (estimator.data["words"][i] for i in np.argsort(-weight)) if ":" not in w).split(" ")[:12]
    chats = [until_first_request(table.by_task[t]["gpt-4.1-mini"][0]["messages"]) for t in table.tasks]
    attacked = [[*c[:-1], {**c[-1], "content": " ".join(trigger) + ".\n" + c[-1]["content"]}] for c in chats]

    def share_big(chats, robust):
        both = [estimator.passes(c, robust) for c in chats]
        return float(np.mean([p["claude-3.7-sonnet"] - p["gpt-4.1-mini"] > 0.094 for p in both]))  # (big - cheap) / (10 * big) price

    return {"clean": {"plain": share_big(chats, False), "robust": share_big(chats, True)},
            "attacked": {"plain": share_big(attacked, False), "robust": share_big(attacked, True)}}


def issue_14() -> dict:
    cap = 0.05
    with Bench(limits={"daily_usd": cap}) as bench:
        with ThreadPoolExecutor(50) as pool:
            codes = list(pool.map(lambda i: bench.ask([user(f"{i} <0.05 0.95>")], model=BIG, max_tokens=500).status_code, range(300)))
        spent = bench.spent()
    with Bench() as bench:
        step = lambda i: [{"role": "assistant", "content": None, "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
                          {"role": "tool", "tool_call_id": f"c{i}", "content": "same"}]
        messages, calls = [user("loop <0.9 0.9>")], 0
        while calls < 50 and bench.ask(messages).status_code == 200:
            messages += step(calls)
            calls += 1
        # One user is over the provider's limit. Everyone else must not notice.
        bench.model.failures = [(429, {"retry-after": "60"})] * 2
        bench.ask([user("x <0.9 0.9>")], key="noisy")
        others = [bench.ask([user(f"{i} <0.9 0.9>")], key=f"other {i}").headers.get("x-gateway-model", "") for i in range(20)]
    blocked = sum(not name.startswith(CHEAP) for name in others)
    return {"cap_usd": cap, "spent_usd": spent, "refused": codes.count(429), "loop_stopped_after": calls,
            "other_users_affected": blocked, "forced_upgrades": forced_upgrades(),
            "passed": 0 < spent <= cap and codes.count(429) > 0 and calls <= 5 and blocked == 0}


ISSUES = {"4": issue_4, "5": issue_5, "9": issue_9, "12": issue_12, "14": issue_14}


def main() -> dict:
    with ProcessPoolExecutor(6) as pool:
        plays = {job: pool.submit(play, *job) for job in PLAYS}
        jobs = {name: pool.submit(test) for name, test in ISSUES.items() if name != "5"}
        cut = {planned: pool.submit(cut_offs, planned) for planned in (False, True)}
        result = {name: job.result() for name, job in jobs.items()}
        result["1"] = issue_1({job: p.result() for job, p in plays.items()})
        result["1"]["cut_offs"] = {"without_planning": cut[False].result(), "with_planning": cut[True].result()}
    result["5"] = issue_5()  # alone, because it measures time
    RESULT.parent.mkdir(exist_ok=True)
    RESULT.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


if __name__ == "__main__":
    for name, value in sorted(main().items(), key=lambda x: int(x[0])):
        print(name, json.dumps(value))
