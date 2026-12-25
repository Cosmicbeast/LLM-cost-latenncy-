# Phase 0 test script

Asks the same questions in three ways and compares accuracy, cost and speed. It decides whether a smart router is worth building ([roadmap](../docs/08-roadmap.md#phase-0-foundations)).

| Arm | Gemini (`gemini.toml`) | Claude (`claude.toml`) |
|---|---|---|
| A, always large | `gemini-helium`, high | `claude-opus-5-6`, medium |
| A-low, large at low effort | `gemini-helium`, low | `claude-opus-5-6`, low |
| B, always small | `gemini-3.5-flash-lite`, minimal | `claude-haiku-5-5`, medium |
| D-rand, random split | calculated from A and B, no extra calls | same |

`questions.jsonl` holds 150 random multiple-choice questions from [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) (MIT license). Each has a known answer, so no judge model is needed.

## Set up

You need [uv](https://docs.astral.sh/uv/) and access to one of the two APIs.

**Gemini (has a free tier).** Create a key at [aistudio.google.com/apikey](https://aistudio.google.com/apikey). Then make a file called `.env` in the project's main folder, containing this line with your key. Git ignores that file.

```
GEMINI_API_KEY=your-key
```

On the free tier, Google uses what you send to improve its products and people may read it. **Never send private or customer data on the free tier.** The questions here are public, so they are fine.

**Claude (paid).** You need a Claude Console account with API credit. Then sign in:

```
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

## Run

```
uv run --env-file .env phase0/run.py gemini --limit 2   # 6 calls, to check that it works
uv run --env-file .env phase0/run.py gemini             # all 150 questions, 450 calls; about 10 questions a day on the free tier
uv run phase0/run.py gemini --report-only --open        # rebuild and open the dashboard, no calls
uv run pytest                                           # tests, no API calls
```

For Claude, use `uv run phase0/run.py claude` with the same options.

- **Free-tier limits:** Google shows your limits only in [AI Studio](https://aistudio.google.com/rate-limit). Set `requests_per_minute` in `gemini.toml` to match. On 2026-12-24 a free project got 20 `gemini-helium` calls a day. Each question needs two, so that is 10 questions a day. When the daily limit runs out, the script stops and keeps its answers. The limit resets at midnight Pacific time.
- **Cost:** always calculated from the paid prices in the settings file, so you can see what the traffic would cost. On the Gemini free tier you are not charged. The run stops at `max_usd` (default $5 per run folder), and each call reserves its highest possible cost first.
- **Resuming:** run the same command again. Only missing or failed answers are asked again.
- **Changing settings:** use a new `--name`, so answers from different settings never mix.
- **Results:** every answer is saved in `results/<name>/records.jsonl`. After each run, `results/<name>/dashboard.html` shows whether any option cuts the cost per question.

## Reading the report

- **$/correct** is the main number: total cost divided by correct answers.
- **D-rand** is what a router must beat. **perfect router** is the most any router could reach. If the two are close, a router is not worth building.
- **Accuracy compared with A** gives no verdict below 150 questions at the default tolerance. Fewer only show a direction.
- **Times** depend on the `concurrency` setting. Waiting for a rate limit is not counted. Free-tier times may differ from paid ones.
- **Compare within one provider.** The Gemini and Claude runs use different effort levels and limits, so they are not a fair contest between the two.

For more questions, run `uv run phase0/fetch_questions.py --count 500`. The earlier questions stay the same, so a run that has started continues with the new ones.

## Limits

- These are public exam questions, so the models may have seen some of them, and a few of the official answers are wrong. Repeat the test on your own traffic before trusting the result, but not on the Gemini free tier.
- The prompts are too short for prefix caching, so this does not measure it.
- If a model refuses a question, that counts as a wrong answer. The script does not fall back to another model, because that would mix up the arms.
