# /// script
# requires-python = ">=3.11"
# dependencies = ["duckdb"]
# ///
"""Download the labelled search queries used to test the cache (about 3 MB, not kept in Git).

    uv run phase2/fetch_stream.py

Source: vCache/SemBenchmarkSearchQueries (Apache-2.0), real queries from Microsoft's ORCAS set.
Two queries with the same `id_set` were judged by GPT-4.1-nano to need the same answer.
Whole topic clusters go to one part only (tune, test or final), so the parts never share a topic.
"""

import json
import random
from pathlib import Path

import duckdb

REVISION = "5159bff8ccf5d7c57dd82cbb24a76e2e5d24f1c0"
URL = f"https://huggingface.co/datasets/vCache/SemBenchmarkSearchQueries/resolve/{REVISION}/train.parquet"
PER_SPLIT = 10_000
SEED = 7


def main() -> None:
    # Reads only these columns; the full file is 2.4 GB of embeddings we do not need.
    rows = duckdb.sql(f"SELECT id, id_set, cluster_id, prompt FROM '{URL}' ORDER BY id").fetchall()
    clusters: dict[int, list] = {}
    for row in rows:
        clusters.setdefault(row[2], []).append(row)
    rng = random.Random(SEED)
    order = rng.sample(sorted(clusters), len(clusters))
    out_dir = Path(__file__).with_name("data")
    out_dir.mkdir(exist_ok=True)
    for split in ("tune", "test", "final"):
        picked = []
        while len(picked) < PER_SPLIT:
            picked += clusters[order.pop()]
        rng.shuffle(picked)
        with (out_dir / f"{split}.jsonl").open("w", encoding="utf-8", newline="\n") as out:
            for id_, answer, topic, prompt in picked:
                out.write(json.dumps({"id": id_, "answer": answer, "topic": topic, "prompt": prompt}, ensure_ascii=False) + "\n")
        print(f"{split}: {len(picked)} queries, {len({r[1] for r in picked})} different answers, {len({r[2] for r in picked})} topics")


if __name__ == "__main__":
    main()
