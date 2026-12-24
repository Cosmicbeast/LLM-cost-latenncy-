# Phase 2: answer cache

Saves answers and reuses them when the same question comes back, even if it is worded slightly differently. The design is in [03-semantic-cache.md](../docs/03-semantic-cache.md).

## Run

```
uv run phase2/fetch_stream.py     # once: downloads the test queries, about 3 MB kept
uv run phase2/evaluate.py --open  # about 40 seconds, longer the first time
uv run pytest tests/test_phase2.py
```

Nothing here calls a paid or limited API. The embedding model runs on your computer.

## Result (2026-12-24)

| | |
|---|---|
| Questions answered from the cache | 11.6% of 10,013 real search queries |
| Wrong hits | 1 of 294 judged; likely below 1.9% (limit: 2%) |
| Cost per question, always large | $0.0077 before, $0.0068 after (12% less) |
| Lookup time | about 7 ms |

- **Similarity alone was not safe.** On the test queries, 5 of 150 hits at 0.99 were wrong, all of them reversed questions such as "euro to dollar" and "dollar to euro". The cache now also compares numbers, negation and direction.
- **It only catches light rewording.** At 0.99 it reused none of the 20 hand-written rewordings in `pairs.jsonl`. A lower threshold catches them but serves too many wrong answers.

## Use it

```python
from cache import Cache, Embedder

cache = Cache("cache.sqlite", embed=Embedder("BAAI/bge-small-en-v1.5"), threshold=0.99)
hit = cache.lookup(request, namespace="customer-1")   # request: an OpenAI-style chat request
if hit is None:
    response = call_the_model(request)
    cache.store(request, response, model="gemini-helium", namespace="customer-1")
```

- Give each customer or user a separate `namespace`, or they can see each other's answers.
- Only store answers that finished properly.
- Never cached: requests with tools, `temperature` above 0 or several answers, and questions with time words such as "today", "weather" or "exchange rate". If `temperature` is missing, the request is cached.
- Later turns of a chat, questions over 500 characters and non-Latin scripts only match exactly. The embedding model cuts off long text and only knows English.
- Entries expire after 24 hours by default.

## Limits

- **The saving depends on your traffic.** These queries come from busy topics, and exact repeats were already removed. Your rate can be higher or lower.
- **The dataset's labels are unreliable.** They call 14% of the hits wrong, but many of those are plainly the same question ("fl" and "florida"). So hits were judged one by one, by Claude, in `reviews.jsonl`. A person should spot-check some.
- **The final queries are used up.** After changing the matching rules, take a fresh sample and judge it again.
- **The checks are for English**, and they miss some cases. The one wrong hit was "degrees to degrees minutes seconds", reversed.
- The call costs come from the first 7 questions of Phase 0, so the dollar amounts will move. The percentage will not.
- The cache code now lives in `gateway/cache.py`, and the [gateway](../gateway/README.md) uses it.
