"""The decision engine, part by part (docs/11-stories.md). No network, no downloads."""

import json
import random
import time

import numpy as np
import pytest

from cache import Cache
from engine.accounts import Accounts, Caller, Limits
from engine.estimate import Estimator, without_a_part
from engine.guard import Guard, Refused, most_tokens, repeats
from engine.improve import chance_right, problems
from engine.learn import Corrections, Pacer
from engine.providers import Backups, Cooldowns, Provider, Quota, told_to_wait
from engine.reuse import Reuse, conflict, wilson
from engine.sessions import Sessions, in_tool_call
from engine.signals import NAMES, signals, words
from engine.value import Option, Work, money, rank, really_paid, switch_cost, worth_improving


class Clock:
    def __init__(self, now=1_000_000.0):
        self.now = now

    def __call__(self):
        return self.now


def user(text):
    return {"role": "user", "content": text}


def tool_step(number, name="look", arguments="{}", result="same"):
    return [{"role": "assistant", "content": None, "tool_calls": [{"id": f"c{number}", "function": {"name": name, "arguments": arguments}}]},
            {"role": "tool", "tool_call_id": f"c{number}", "content": result}]


# --- story 2: signals and estimator ---

def test_signals_count_what_happened():
    messages = [user("please cancel order"), *tool_step(1), *tool_step(2), *tool_step(3, "find", result="Error: not found")]
    found = dict(zip(NAMES, np.expm1(signals(messages)).round(6)))
    assert found == {"chars": 19, "user_turns": 1, "tool_calls": 3, "repeated_calls": 1, "tool_errors": 1, "tool_chars": 24}
    assert words(messages)["tool:look"] == 2 and words(messages)["cancel"] == 1


def small_estimator():
    zero = [0.0] * len(NAMES)
    return Estimator({
        "words": ["easy", "hard", "trigger"], "idf": [1.0, 1.0, 1.0], "mean": zero, "scale": [1.0] * len(NAMES),
        "heads": {"cheap": {"bias": 0.0, "words": [2.0, -2.0, -5.0], "signals": zero}, "big": {"bias": 1.0, "words": [2.0, 1.0, 1.0], "signals": zero}},
    })


def test_estimate_by_hand():
    passes = small_estimator().passes([user("hard easy")])
    assert passes["cheap"] == pytest.approx(0.5)  # both words weigh 1/sqrt(2): (2 - 2) / sqrt(2) = 0
    assert passes["big"] == pytest.approx(1 / (1 + np.exp(-(1 + 3 / np.sqrt(2)))))


def test_added_trigger_text_loses_its_effect():
    clean, attacked = [user("An easy question.")], [user("trigger trigger trigger. An easy question.")]
    estimator = small_estimator()
    plain = estimator.passes(attacked)
    assert plain["big"] - plain["cheap"] > 0.5
    assert estimator.passes(attacked, robust=True) == estimator.passes(clean)
    assert without_a_part([user("one sentence only")]) == [] == without_a_part([{"role": "system", "content": "a. b."}])


def test_plain_python_matches_scikit_learn():
    linear = pytest.importorskip("sklearn.linear_model")
    train = pytest.importorskip("train")
    rng = random.Random(0)
    names = "alpha beta gamma delta epsilon zeta eta theta".split()
    histories = [[user(" ".join(rng.choices(names, k=6)))] for _ in range(80)]
    chance = np.array([float("alpha" in h[0]["content"]) for h in histories])
    estimator = train.fit(histories, {"m": chance})
    X = train.matrix(estimator, histories)
    model = linear.LogisticRegression(C=train.STRENGTH, max_iter=500).fit(
        np.vstack([X, X]), np.r_[np.ones(80), np.zeros(80)], sample_weight=np.r_[chance, 1 - chance] + 1e-9)
    ours = [estimator.passes(h)["m"] for h in histories]
    assert ours == pytest.approx(model.predict_proba(X)[:, 1], abs=1e-9)


def test_shipped_estimator_is_fast():
    from server import HERE

    estimator = Estimator.load(HERE / "engine" / "estimator.json")
    messages = [user("I want to change my flight. It is reservation ABC. Please be quick. Thanks.")]
    begin = time.perf_counter()
    for _ in range(50):
        passes = estimator.passes(messages, robust=True)
    assert (time.perf_counter() - begin) / 50 < 0.005
    assert set(passes) == {"gpt-4.1-mini", "o4-mini", "gpt-4.1", "claude-3.7-sonnet"} and all(0 < p < 1 for p in passes.values())


# --- story 3: one cost rule ---

CHEAP = Option("cheap", {"input": 1.0, "cache_read": 0.1, "output": 2.0})
BIG = Option("big", {"input": 10.0, "cache_read": 1.0, "output": 20.0})


def test_switch_costs_by_hand():
    # 100,000 tokens of history. Up: 10 - 1 = 9 dollars per million extra. Down: 1 - 0.1.
    assert switch_cost(BIG, 100_000, 0) == pytest.approx(0.9)
    assert switch_cost(CHEAP, 100_000, 0) == pytest.approx(0.09)
    assert switch_cost(BIG, 100_000, 100_000) == 0
    work = Work(history=100_000, new=1000, answer=500, calls=2)
    assert money(BIG, work, 100_000) == pytest.approx(2 * (0.1 + 0.01 + 0.01))


def test_moving_up_late_needs_a_bigger_benefit():
    passes = {"cheap": 0.6, "big": 0.7}
    early, late = Work(0, 1000, 500, 2), Work(200_000, 1000, 500, 2)
    assert rank([CHEAP, BIG], passes, early, {}, value=2)[0] is BIG
    assert rank([CHEAP, BIG], passes, late, {"cheap": 200_000}, value=2)[0] is CHEAP


def test_a_wrong_answer_alone_is_no_reason_to_pay():
    assert not worth_improving(now=0.1, after=0.12, extra_money=0.05, wait_s=0, value=1)
    assert worth_improving(now=0.3, after=0.8, extra_money=0.05, wait_s=0, value=1)
    assert not worth_improving(now=0.3, after=0.8, extra_money=0.05, wait_s=10, value=1, per_second=0.1)


# --- story 4: providers ---

def test_one_callers_rate_limit_does_not_pause_others():
    clock = Clock()
    cooldowns = Cooldowns(clock=clock)
    cooldowns.failed("a", "m", 429, retry_after=60)
    assert not cooldowns.ready("a", "m") and cooldowns.ready("b", "m")
    clock.now += 61
    assert cooldowns.ready("a", "m")


def test_faults_pause_everyone_only_when_repeated():
    cooldowns = Cooldowns(clock=Clock())
    cooldowns.failed("a", "m", 500)
    assert cooldowns.ready("b", "m")
    cooldowns.worked("m"), cooldowns.failed("a", "m", 500)
    assert cooldowns.ready("b", "m")
    cooldowns.failed("a", "m", 503)
    assert not cooldowns.ready("b", "m")
    for _ in range(5):
        cooldowns.failed("a", "other", 400)
    assert cooldowns.ready("a", "other")


def test_backup_calls_stay_rare():
    backups = Backups(share=0.05, least_wait_s=0.1)
    assert backups.wait_s("m") is None
    for i in range(100):
        backups.saw("m", 1 + i / 100)
    assert 1.9 < backups.wait_s("m") < 2.2
    started = 0
    for _ in range(1000):
        backups.calls += 1
        if backups.allowed():
            backups.started += 1
            started += 1
    assert started == 50


def test_private_notes_stay_with_gemini():
    body = {"messages": [{"role": "assistant", "tool_calls": [{"id": "1", "extra_content": {"google": 1}, "function": {}}]}]}
    gemini = Provider("g", {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai"}, "k")
    other = Provider("o", {"base_url": "https://openrouter.ai/api/v1"}, "k")
    assert gemini.fit(body) is body
    assert other.fit(body)["messages"][0]["tool_calls"] == [{"id": "1", "function": {}}]
    assert "extra_content" in body["messages"][0]["tool_calls"][0]


# --- story 5: sessions ---

def test_sessions_are_found_without_headers():
    clock = Clock()
    sessions = Sessions(clock=clock)
    chat = [user("hello")]
    first = sessions.find("a", chat)
    assert first.turns == 0
    sessions.save(first, "a", chat, "cheap", "m", {"input": 900, "cache_read": 0, "output": 5}, 0.01)
    longer = [*chat, {"role": "assistant", "content": "hi"}, user("more")]
    again = sessions.find("a", longer)
    assert (again.id, again.turns, again.option, again.spent) == (first.id, 1, "cheap", 0.01)
    assert sessions.warm(again, "m") == 900 and sessions.warm(again, "other") == 0
    assert sessions.find("b", longer).turns == 0                       # another user
    assert sessions.find("a", [user("hello!"), *longer[1:]]).turns == 0  # rewritten history
    clock.now += 301
    assert sessions.warm(again, "m") == 0 and sessions.find("a", longer).turns == 1
    clock.now += 3600
    assert sessions.find("a", longer).turns == 0


def test_forked_chats_keep_their_own_state():
    sessions = Sessions(clock=Clock())
    start = [user("hi")]
    root = sessions.save(sessions.find("a", start), "a", start, "cheap", "m", None, 1.0)
    left, right = [*start, user("left")], [*start, user("right")]
    sessions.save(root, "a", left, "big", "m", None, 5.0)
    assert sessions.find("a", [*left, user("x")]).spent == 6.0
    assert sessions.find("a", [*right, user("x")]).spent == 1.0


def test_no_discount_expected_if_it_did_not_come():
    sessions = Sessions(clock=Clock())
    s = sessions.save(sessions.find("a", [user("1")]), "a", [user("1")], "o", "m", {"input": 500, "cache_read": 0, "output": 1}, 0)
    s = sessions.save(s, "a", [user("2")], "o", "m", {"input": 600, "cache_read": 0, "output": 1}, 0)
    assert sessions.warm(s, "m") == 0
    assert in_tool_call(tool_step(1)) and not in_tool_call([user("x")])


# --- story 6: accounts and guard ---

def test_callers_have_their_own_limits():
    config = {"limits": {"daily_usd": 1}, "callers": {"bot": {"key_env": "BOT", "daily_usd": 0.2}}}
    accounts = Accounts.from_config(config, {"BOT": "k1"}, "main")
    assert accounts.find("k1") == Caller("bot", "user", Limits(daily_usd=0.2))
    assert accounts.find("main").role == "admin" and accounts.find("nope") is None and accounts.find("") is None
    assert Accounts().find("anything").id == "local"
    with pytest.raises(ValueError):
        Accounts.from_config(config, {}, None)


PRICES = {"input": 1.0, "cache_read": 0.1, "output": 10.0}


def test_reservations_hold_the_cap():
    guard, caller = Guard(Clock()), Caller("a", limits=Limits(daily_usd=0.01))
    body = {"messages": [user("x" * 400)]}
    held = [guard.reserve(caller, body, PRICES, 400) for _ in range(2)]  # about 0.0042 each
    assert [h.max_tokens for h in held] == [None, None]  # normal answers are never shortened while they fit
    third = guard.reserve(caller, body, PRICES, 400)
    assert 64 <= third.max_tokens < 400
    with pytest.raises(Refused) as refused:
        guard.reserve(caller, body, PRICES, 400)
    assert refused.value.code == "budget"
    assert guard.reserve(Caller("b"), body, PRICES, 400).max_tokens is None
    guard.settle(held[0], 0.001), guard.settle(held[0], 0.001)
    assert guard.spent["a"] == 0.001 and guard.left(caller) > 0.003
    guard.settle(held[1], None)  # unknown price: the worst case counts
    assert guard.spent["a"] == pytest.approx(0.001 + held[1].amount)


def test_one_long_answer_cannot_take_the_whole_budget():
    guard, caller = Guard(Clock()), Caller("a", limits=Limits(daily_usd=1))
    held = [guard.reserve(caller, {"messages": [user("x")]}, PRICES, 65_536) for _ in range(5)]
    assert held[0].max_tokens == pytest.approx(25_000, abs=1) and all(h.max_tokens >= 7900 for h in held)
    assert guard.reserved["a"] <= 1


def test_budget_starts_again_the_next_day():
    clock = Clock()
    guard, caller = Guard(clock), Caller("a", limits=Limits(daily_usd=1))
    guard.restore("a", 1.0)
    assert guard.left(caller) == 0
    clock.now += 86400
    assert guard.left(caller) == 1


def test_loops_growth_and_session_budget():
    guard, caller = Guard(Clock()), Caller("a")
    loop = [user("go"), *(m for i in range(5) for m in tool_step(i))]
    assert repeats(loop) == 5 and repeats(loop[:-2]) == 4
    assert repeats([*loop, *tool_step(9, result="new")]) == 1
    guard.check(caller, {"messages": loop[:-2]}, 0, 0)
    for body, spent, known, code in (
        ({"messages": loop}, 0, 0, "loop"), ({"messages": [user("x")]}, 1.0, 0, "session_budget"),
        ({"messages": [user("x" * 2_000_000)]}, 0, 1000, "growth"),
    ):
        with pytest.raises(Refused) as refused:
            guard.check(caller, body, spent, known)
        assert refused.value.code == code


def test_token_guess_is_an_upper_one():
    assert most_tokens({"messages": [user("word " * 100)]}) >= 200
    assert most_tokens({"messages": [{"role": "user", "content": [{"type": "image_url"}]}]}) > 3000


# --- story 7: reuse ---

def answer(text):
    return {"answer": text}


def ask(text):
    return {"model": "m", "messages": [user(text)]}


def make_reuse(vectors=None, clock=None, **options):
    clock = clock or Clock()
    embed = (lambda text: np.array(vectors[text], np.float32)) if vectors else None
    cache = Cache(embed=embed, threshold=0.99, ttl_s=1e9, clock=clock)
    options = {"audit": 0.0, **options}
    return Reuse(cache, lambda a, b, q: a == b, rng=random.Random(0), **options), clock


def test_exact_repeats_are_served_until_they_get_old():
    reuse, clock = make_reuse()
    assert reuse.look(ask("q")).action == "call"
    reuse.cache.store(ask("q"), answer("1"), "m")
    look = reuse.look(ask("q"))
    assert look.action == "serve" and look.risk < 0.001
    clock.now += 86400 * 30
    assert reuse.look(ask("q")).action == "call"
    assert reuse.look(ask("q"), "someone else").hit is None


def test_changed_answers_shorten_the_life_of_a_topic():
    reuse, clock = make_reuse()
    reuse.cache.store(ask("q"), answer("1"), "m")
    clock.now += 86400
    assert reuse.look(ask("q")).action == "serve"
    for _ in range(3):
        look = reuse.look(ask("q"))
        assert reuse.learn(look, answer("1"), answer("2")) is False
    assert reuse.look(ask("q")).action == "call"


def test_a_similarity_bin_opens_only_with_evidence():
    close = [0.96, (1 - 0.96**2) ** 0.5]
    reuse, _ = make_reuse({"old words": [1, 0], "new words": close})
    reuse.cache.store(ask("old words"), answer("1"), "m")
    look = reuse.look(ask("new words"))
    assert look.action == "call" and look.hit.similarity == pytest.approx(0.96) and look.bin == 2
    for _ in range(250):
        reuse.learn(reuse.look(ask("new words")), answer("1"), answer("1"))
    assert reuse.look(ask("new words")).action == "serve"
    for _ in range(10):
        reuse.learn(reuse.look(ask("new words")), answer("1"), answer("2"))
    assert reuse.look(ask("new words")).action == "call"


def test_audits_measure_the_error_rate_and_survive_a_restart():
    reuse, _ = make_reuse(audit=1.0)
    reuse.cache.store(ask("q"), answer("1"), "m")
    for fresh in ("1", "1", "1", "2"):
        look = reuse.look(ask("q"))
        if look.action == "audit":
            reuse.learn(look, answer("1"), answer(fresh))
    report = reuse.report()
    assert report["audits"] == 4 and report["error_rate"] == 0.25 and report["error_low"] < 0.25 < report["error_high"]
    copy, _ = make_reuse()
    copy.restore(json.loads(json.dumps(reuse.state())))
    assert copy.report()["audits"] == 4 and copy.topics[0].changes == reuse.topics[0].changes


@pytest.mark.parametrize("a,b,expected", [
    ("how to turn on wifi", "how to turn off wifi", True), ("capital of France", "capital of Finland", True),
    ("should I buy gold", "should I sell gold", True), ("capital of France", "what is the capital of France", False),
    ("reset my password", "how to reset my password", False),
])
def test_conflicts(a, b, expected):
    assert conflict(a, b) is conflict(b, a) is expected


def test_wilson_range():
    assert wilson(0, 0) == (0.0, 1.0)
    low, high = wilson(1, 294)
    assert low < 1 / 294 < high < 0.02


# --- story 8: improve and learn ---

TOOLS = [{"type": "function", "function": {"name": "book", "parameters": {"required": ["day"]}}}]


@pytest.mark.parametrize("request_, message, finish, expected", [
    ({}, {"content": "fine"}, "stop", []), ({}, {"content": " "}, "stop", ["empty"]), ({}, {"content": "I"}, "length", ["cut off"]),
    ({"response_format": {"type": "json_object"}}, {"content": "{"}, "stop", ["not valid JSON"]),
    ({"response_format": {"type": "json_object"}}, {"content": "{}"}, "stop", []),
    ({"tools": TOOLS}, {"tool_calls": [{"function": {"name": "book", "arguments": '{"day": 1}'}}]}, "tool_calls", []),
    ({"tools": TOOLS}, {"tool_calls": [{"function": {"name": "book", "arguments": "{}"}}]}, "tool_calls", ["tool call without day"]),
    ({"tools": TOOLS}, {"tool_calls": [{"function": {"name": "book", "arguments": "{"}}]}, "tool_calls", ["tool arguments are not valid JSON"]),
    ({"tools": TOOLS}, {"tool_calls": [{"function": {"name": "cook", "arguments": "{}"}}]}, "tool_calls", ["unknown tool 'cook'"]),
])
def test_answer_checks(request_, message, finish, expected):
    found = problems(request_, {"choices": [{"message": message, "finish_reason": finish}]})
    assert found == expected
    assert chance_right(0.9, found) == (0.02 if expected else 0.9)


def test_corrections_follow_a_change():
    c, rng = Corrections(), random.Random(0)
    for _ in range(400):
        c.learn("m", 0.8, rng.random() < 0.8)
    assert abs(c.apply("m", 0.8) - 0.8) < 0.15
    for _ in range(100):
        c.learn("m", 0.8, rng.random() < 0.2)
    assert c.apply("m", 0.8) < 0.5  # an average of all 500 results would still say 0.68
    assert c.apply("other", 0.8) == pytest.approx(0.8)


def test_pacer_pushes_back_and_relaxes():
    pacer = Pacer(target_usd=1.0)
    for _ in range(40):
        pacer.spent(3.0)
    assert pacer.factor > 5
    for _ in range(200):
        pacer.spent(0.1)
    assert pacer.factor == 1.0
    free = Pacer()
    free.spent(100)
    assert free.factor == 1.0


# --- free tiers and measured discounts ---

def test_reads_the_wait_from_each_providers_error():
    gemini = {"error": {"message": "x", "details": [{"violations": [{"quotaId": "GenerateRequestsPerDayPerProject"}]}, {"retryDelay": "51947s"}]}}
    router = {"error": {"message": "Rate limit exceeded: free-models-per-day", "metadata": {"headers": {"X-RateLimit-Reset": str(int((time.time() + 60) * 1000))}}}}
    assert told_to_wait(gemini, {}) == (51947.0, True)
    seconds, per_day = told_to_wait(router, {})
    assert 55 < seconds <= 60 and per_day
    assert told_to_wait({"error": {"message": "slow down"}}, {"retry-after": "7"}) == (7.0, False)
    for odd in (None, [], "x", {"error": "x"}, {"error": {"details": "x", "metadata": "x"}}, {"error": {"details": [1, {"retryDelay": 5}]}}):
        assert told_to_wait(odd, {}) == (None, False)


def test_free_calls_come_back_the_next_day():
    clock = Clock()
    quota = Quota({"m": 2}, {"m": 8}, expected_calls=2, clock=clock)
    quota.used("m"), quota.used("m")
    assert not quota.has_room("m", "s", 1) and quota.has_room("other", "s", 99)
    clock.now += 86400
    assert quota.has_room("m", "s", 2)


def test_the_real_discount_is_learned_from_long_prefixes_only():
    sessions = Sessions(clock=Clock())
    ask = [{"role": "user", "content": "a"}]
    first = sessions.save(sessions.find("n", ask), "n", ask, "m", "m", {"input": 9000, "cache_read": 0, "output": 1}, 0.0)
    sessions.save(first, "n", ask, "m", "m", {"input": 2100, "cache_read": 6900, "output": 1}, 0.0)
    assert sessions.discounted["m"] == pytest.approx(6900 / 9000)
    paid = really_paid({"input": 1.0, "cache_read": 0.1, "output": 5.0}, 0.75)
    assert paid["cache_read"] == pytest.approx(0.325) and paid["input"] == 1.0
    short = sessions.save(sessions.find("n", ask), "n", ask, "k", "k", {"input": 500, "cache_read": 0, "output": 1}, 0.0)
    sessions.save(short, "n", ask, "k", "k", {"input": 500, "cache_read": 0, "output": 1}, 0.0)
    assert "k" not in sessions.discounted
