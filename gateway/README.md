# Web proxy

A small service between your app and hosted models. It speaks the OpenAI API, so most apps only need a new address. The design is in [10-high-level-design.md](../docs/10-high-level-design.md).

For each request it:

1. checks limits, so loops and attacks cannot run up a bill,
2. returns a saved answer if its measured risk of being wrong is low,
3. otherwise picks the model and effort that give the best value for this task,
4. moves to another model if a provider fails or is far too slow,
5. checks the answer, and pays for a better one only if that is likely to help,
6. logs what the call cost and what it would have cost before.

## Run

```
uv run --env-file .env gateway/server.py
```

The dashboard is at <http://127.0.0.1:8080>. At <http://127.0.0.1:8080/questions> you can ask a question and see its cost before and after, next to the measured test questions. To use it from Python:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="anything")
answer = client.chat.completions.create(model="auto", messages=[{"role": "user", "content": "Hi"}])
```

| Model name | What happens |
|---|---|
| `auto` | The proxy chooses (steps 3 and 5) |
| any other name in `gateway.toml` | That model is used, as asked. Limits and reuse still apply |

## Keys

Put your own keys in `.env`. A provider without a key is switched off.

```
GEMINI_API_KEY=...
OPENROUTER_API_KEY=...
```

**Use one account per provider.** Google and OpenRouter do not allow several accounts to get around their limits ([details](../docs/10-high-level-design.md#7-why-there-is-no-pool-of-family-and-friends-keys)). To get more free calls, add more *different* providers. OmniRoute can do that too: see the block in `gateway.toml`.

## Tell it what worked

`auto` starts from estimates trained on other models. It gets better if your app reports results:

```
POST /v1/feedback   {"id": "<x-gateway-id header, or the answer's id>", "ok": true}
```

## Good to know

- **"Before" is an estimate:** the same tokens on `gemini-helium` at high effort, which wrote 2.5 times as many tokens in only 7 Phase 0 questions.
- **Costs are list prices,** also on a free tier. The default limit is $5 per caller per day.
- **Separate users:** callers with a different API key, `user` value or `x-cache-namespace` header never share answers, sessions or cooldowns. If your app serves several people through one key, send one of the other two.
- **Conversations** are recognised by their history. An `x-session-id` header works too.
- **Skip the cache** for one request with the header `cache-control: no-cache`.
- **What is stored:** `logs/decisions.jsonl` never holds prompts or answers. `logs/cache.sqlite` holds both, unencrypted. `logs/state.json` holds what the proxy learned.
- **Network access:** it only listens on this computer. To open it up, change `host` and set `GATEWAY_KEY`. The dashboard and `/stats` stay visible without the key.
- **Response headers:** `x-gateway-id` names the request, `x-gateway-path` says who answered (`model`, `cache_exact`, `cache_semantic` or `failed`), and `x-gateway-model` which model.

## Speed

`uv run gateway/loadtest.py` compares calls with and without the proxy, using a pretend model that takes 500 ms.

On this computer (2026-12-24, with another test running):

| Requests per second | Added, typical | Added, slowest 5% |
|---|---|---|
| 10 | 14 ms | 20 ms |
| 50 | 36 ms | 63 ms |
| 100 | 180 ms | 340 ms |

Most of it is the embedding step, and 100 per second is about the limit of this computer. This test is a hard case, because every question looks alike. Set `embedder = ""` to use exact matches only.

## Checked on the real Gemini API

`uv run --env-file .env lab/live_proxy.py` makes about 15 free calls. On 2026-12-25 all of these passed: answers from the cache, separate users, streaming, tool calls, JSON output, cut-off answers, a wrong key, and costs. When `gemini-helium` had no free calls left, a 3-turn chat on `auto` went on with the small model.

## Not done yet

- **`auto` borrows its estimates** from GPT-4.1 mini and Claude 3.7 Sonnet, because no free labelled data exists for the Gemini models. Feedback corrects this over time.
- OpenRouter and OmniRoute are only tested with a pretend provider, because there is no key for them yet.
- Answers that stream are not checked or improved, because text that is already on the screen cannot be taken back.
