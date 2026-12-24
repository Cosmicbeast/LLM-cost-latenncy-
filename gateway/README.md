# Gateway

A small service between your app and the model. It speaks the OpenAI API, so most apps only need a new address.

For each request it:

1. returns a saved answer if the same or nearly the same question came before (tested in [phase2/](../phase2/README.md)),
2. otherwise calls the model at **low effort**, unless the caller chose an effort level,
3. logs what the call cost and what it would have cost before.

## Run

```
uv run --env-file .env gateway/server.py
```

The dashboard is at <http://127.0.0.1:8080>. To use it from Python:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="anything")
answer = client.chat.completions.create(model="gemini-helium", messages=[{"role": "user", "content": "Hi"}])
```

Models, prices and limits are in `gateway.toml`. For a local model, change `base_url` and remove `api_key_env`.

## Good to know

- **"Before" is an estimate.** It assumes high effort writes 2.5 times as many tokens, from only 7 Phase 0 questions. Update `output_ratio_before` as Phase 0 grows. "After" uses the tokens the model reported.
- **Separate users:** callers with a different API key, `user` value or `x-cache-namespace` header never share answers. If your app serves several people through one key, send one of the other two.
- **Skip the cache** for one request with the header `cache-control: no-cache`.
- **What is stored:** `logs/decisions.jsonl` never holds prompts or answers. `logs/cache.sqlite` holds both, unencrypted. Delete it while the gateway is stopped to clear the cache.
- **Network access:** it only listens on this computer. To open it up, change `host` and set `GATEWAY_KEY`; callers then send that as their API key. The dashboard and `/stats` stay visible without the key.
- **Errors** from the model are passed on, not retried, because OpenAI clients already retry.
- The response header `x-gateway-path` says who answered: `model`, `cache_exact`, `cache_semantic` or `failed`.

## Speed

`uv run gateway/loadtest.py` compares calls with and without the gateway, using a pretend model that takes 500 ms. On this computer (2026-12-24):

| Requests per second | Added, typical | Added, p95 |
|---|---|---|
| 10 | 22 ms | 33 ms |
| 50 | 36 ms | 45 ms |
| 100 | 87 ms | 171 ms |

Most of it is probably the embedding step. Set `embedder = ""` to use exact matches only.

## Not done yet

- **Not tried against the real Gemini API**, only a pretend one, to save the free daily calls.
- Speed profiles of the real models, and confirming that provider prefix caching works the same through the gateway.
- The time and swap cost terms, which only matter for local models.
