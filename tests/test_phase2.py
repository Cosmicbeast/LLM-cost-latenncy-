"""Uses a made-up embedder, so nothing is downloaded or billed."""

import numpy as np
import pytest

import evaluate
from cache import Cache, cacheable, details, same_details, swapped

VECTORS = {"a": [1, 0], "aa": [0.999, 0.0447], "b": [0, 1]}


def embed(text):
    vector = np.array(VECTORS.get(text, [1, 0]), dtype=np.float32)
    return vector / np.linalg.norm(vector)


def ask(text, **fields):
    return {"model": "m", "messages": [{"role": "user", "content": text}], **fields}


@pytest.fixture
def cache():
    cache = Cache(embed=embed, threshold=0.99)
    cache.store(ask("a"), {"text": "saved"}, model="large")
    yield cache
    cache.close()


def test_exact_then_semantic_then_miss(cache):
    assert cache.lookup(ask("a")).kind == "exact"
    hit = cache.lookup(ask("aa"))
    assert (hit.kind, hit.prompt, hit.model, hit.response) == ("semantic", "a", "large", {"text": "saved"})
    assert cache.lookup(ask("b")) is None


@pytest.mark.parametrize("other", [
    {"model": "other"}, {"max_tokens": 5}, {"reasoning_effort": "low"}, {"response_format": {"type": "json_object"}},
])
def test_different_settings_never_share(cache, other):
    assert cache.lookup({**ask("a"), **other}) is None


def test_system_prompt_and_namespace_never_share(cache):
    with_system = {"model": "m", "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "a"}]}
    assert cache.lookup(with_system) is None
    assert cache.lookup(ask("a"), namespace="someone else") is None


def test_streaming_flag_shares(cache):
    assert cache.lookup(ask("a", stream=True)).kind == "exact"


def test_indentation_matters_but_trailing_space_does_not():
    cache = Cache()
    cache.store(ask("if x:\n  y"), {}, model="m")
    assert cache.lookup(ask("if x:  \r\n  y\n"))
    assert cache.lookup(ask("if x:\ny")) is None


@pytest.mark.parametrize("request_", [
    ask("a", temperature=0.7), ask("a", tools=[{}]), ask("a", n=2), ask("news today"), ask("rome weather"), ask("eur to usd exchange rate"), {"model": "m", "messages": []},
])
def test_not_cacheable(cache, request_):
    assert not cacheable(request_)
    assert not cache.store(request_, {}, model="m")
    assert cache.lookup(request_) is None


def test_later_turns_match_exactly_only(cache):
    def chat(last):
        return {"model": "m", "messages": [
            {"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}, {"role": "user", "content": last}]}

    cache.store(chat("a"), {}, model="m")
    assert cache.lookup(chat("a")).kind == "exact"
    assert cache.lookup(chat("aa")) is None


def test_entries_expire():
    now = [0.0]
    cache = Cache(embed=embed, threshold=0.99, ttl_s=10, clock=lambda: now[0])
    cache.store(ask("a"), {"v": 1}, model="m")
    now[0] = 11
    assert cache.lookup(ask("a")) is None and cache.lookup(ask("aa")) is None
    cache.store(ask("a"), {"v": 2}, model="m")
    assert cache.lookup(ask("aa")).response == {"v": 2}


def test_survives_restart_and_purge(tmp_path):
    path = tmp_path / "c.sqlite"
    first = Cache(path, embed=embed, threshold=0.99)
    first.store(ask("a"), {}, model="old")
    first.store(ask("b"), {}, model="new")
    first.close()
    second = Cache(path, embed=embed, threshold=0.99)
    assert second.lookup(ask("aa")).kind == "semantic"
    assert second.purge(model="old") == 1
    assert second.lookup(ask("aa")) is None and second.lookup(ask("b"))
    second.close()


def test_index_grows_and_embeds_each_question_once():
    calls = []

    def counting(text):
        calls.append(text)
        angle = int(text[1:]) / 100
        return np.array([np.cos(angle), np.sin(angle)], dtype=np.float32)

    cache = Cache(embed=counting, threshold=0.999999, check_details=False)
    for i in range(150):
        assert cache.lookup(ask(f"q{i}")) is None
        cache.store(ask(f"q{i}"), {"i": i}, model="m")
    assert len(calls) == 150
    assert cache.lookup(ask("q149")).response == {"i": 149}


@pytest.mark.parametrize("a,b,same", [
    ("tax on 50,000", "tax on 500,000", False),
    ("recipes with nuts", "recipes without nuts", False),
    ("why should I", "why shouldn't I", False),
    ("convert euro to dollar", "convert dollar to euro", False),
    ("convert lb to kg", "conversion from lb to kg", True),
    ("best time to visit rome", "best time to visit rome italy", True),
])
def test_details(a, b, same):
    assert same_details(a, b) is same_details(b, a) is same


def test_near_miss_is_not_served():
    cache = Cache(embed=embed, threshold=0.5)
    cache.store(ask("euro to dollar"), {}, model="m")
    assert cache.lookup(ask("dollar to euro")) is None
    assert swapped("euro to dollar", "dollar to euro") and details("in 2018") != details("in 2019")


def test_replay_agrees_with_the_real_cache():
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(300, 4)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    texts = [f"question {'x' * (i % 3)} {i % 2} id{chr(97 + i % 26)}{'z' * (i // 26)}" for i in range(300)]
    lookup = dict(zip(texts, vectors))
    for threshold in (0.9, 0.97):
        cache = Cache(embed=lookup.__getitem__, threshold=threshold)
        real = []
        for i, text in enumerate(texts):
            hit = cache.lookup(ask(text))
            if hit:
                real.append((i, hit.response["i"]))
            else:
                cache.store(ask(text), {"i": i}, model="m")
        near = evaluate.neighbours(vectors, texts, True, 0.8)
        assert real and real == [(i, j) for i, j, _ in evaluate.replay(near, threshold)]


def test_likely_range():
    assert evaluate.likely_range(0, 100) == pytest.approx((0, 0.0362), abs=1e-4)
    assert evaluate.likely_range(5, 100) == pytest.approx((0.0164, 0.1128), abs=1e-4)


def test_savings_count_the_lookup():
    result = evaluate.savings({"A": {"cost": 0.01}}, hit_rate=0.2, lookup_ms=3.6, usd_per_hour=1.0)["A"]
    assert result["after"] == pytest.approx(0.008 + 1e-6)
