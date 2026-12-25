# /// script
# requires-python = ">=3.11"
# dependencies = ["pyarrow"]
# ///
"""Rebuild questions.jsonl from a pinned version of MMLU-Pro (MIT license).

    uv run phase0/fetch_questions.py --count 150

The whole test set is shuffled once with a fixed seed and the first N are kept,
so a larger N always contains the smaller set.
"""

import argparse
import io
import json
import random
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq

REVISION = "b189ec765aa7ed75c8acfea42df31fdae71f97be"
URL = (
    "https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/resolve/"
    f"{REVISION}/data/test-00000-of-00001.parquet"
)
SEED = 7


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=150)
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("questions.jsonl"))
    args = parser.parse_args()

    with urllib.request.urlopen(URL, timeout=60) as response:
        rows = pq.read_table(io.BytesIO(response.read())).to_pylist()
    rows.sort(key=lambda row: row["question_id"])
    random.Random(SEED).shuffle(rows)

    with args.out.open("w", encoding="utf-8", newline="\n") as out:
        for row in rows[: args.count]:
            question = {
                "id": f"mmlu-pro-{row['question_id']}",
                "category": row["category"],
                "question": row["question"],
                "options": row["options"],
                "answer": row["answer"],
            }
            out.write(json.dumps(question, ensure_ascii=False) + "\n")
    print(f"wrote {min(args.count, len(rows))} of {len(rows)} questions to {args.out}")


if __name__ == "__main__":
    main()
