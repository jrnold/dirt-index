"""Score every index model's run on every scorable benchmark.

    uv run python scripts/score.py

Reads the suite (data/suite/), the run list (data/raw/runs.csv), the public runs (data/runs/) and
our own runs (data/local_runs/<name>/results.jsonl.gz). Writes data/scores/items.parquet (one row
per scorable question, with its label) and data/scores/item_scores.parquet (one row per model and
question). Both hold answer keys, so data/scores/ is never distributed.

Every run is held in memory before scoring (several GB for 184 runs), because each benchmark is
scored over all models at once.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from fetch_runs import run_dir

from skill_index.paths import LOCAL_RUNS, RUNS, SCORES, persistent
from skill_index.scoring.score import exclusions, items_from_suite, responses, score_benchmark
from skill_index.scoring.suite import SUITE, suite_rows


def results_file(row: dict[str, str]) -> Path:
    """A model's results file: a public run's download, or one of our own runs."""
    if row["source"] == "local":
        return LOCAL_RUNS / row["local_name"] / "results.jsonl.gz"
    return run_dir(row) / Path(row["results_file"]).name


def main() -> None:
    """Score and save."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=SCORES)
    a = ap.parse_args()
    out = persistent(a.out)
    out.mkdir(parents=True, exist_ok=True)
    items = items_from_suite(suite_rows(SUITE), exclusions(SUITE))
    print(f"{items.height:,} scorable questions in {items['benchmark_id'].n_unique()} benchmarks")
    resp = []
    for r in pl.read_csv(RUNS).iter_rows(named=True):
        path = results_file(r)
        if not path.exists():
            raise SystemExit(f"{r['model_id']}: missing {path}")
        df = responses(path, r["model_id"], items)
        resp.append(df)
        print(f"{r['model_id']}: {df.height:,} answers", flush=True)
    resp_all = pl.concat(resp).join(items.select("item_id", "benchmark_id"), on="item_id")
    del resp
    scored = []
    for bid in sorted(items["benchmark_id"].unique().to_list()):
        rb = resp_all.filter(benchmark_id=bid).drop("benchmark_id")
        if rb.height == 0:
            continue
        scored.append(score_benchmark(items.filter(benchmark_id=bid), rb))
        print(f"{bid}: {rb.height:,} responses", flush=True)
    items.write_parquet(out / "items.parquet", compression="zstd")
    pl.concat(scored).write_parquet(out / "item_scores.parquet", compression="zstd")


if __name__ == "__main__":
    main()
