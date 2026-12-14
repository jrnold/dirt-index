"""Score every index model on BRIGHT, ToolRet, ChessBench and Habermas (src/dirt/scoring/custom.py).

    uv run python scripts/score_custom.py

Reads the suite, the run list and the run files, as score.py does. Writes data/scores_custom/:
items.parquet (one row per scoring unit, with its labels), responses.parquet (each model's
probabilities per unit), item_scores.parquet (every loss family per model and unit, with the
uniform guess's and, for the proper losses, the value after out-of-fold recalibration as
<loss>_r) and recal_maps.parquet (each model's fitted map per benchmark and fold). The first three
hold answer keys or derive from them: never distributed.
"""

from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from score import results_file

from dirt.paths import RUNS, SCORES_CUSTOM, persistent
from dirt.scoring import custom
from dirt.scoring.score import exclusions
from dirt.scoring.suite import SUITE, suite_rows

_ITEMS: pl.DataFrame | None = None


def _init(items_path: str) -> None:
    global _ITEMS  # noqa: PLW0603
    _ITEMS = pl.read_parquet(items_path)


def _read(args: tuple[str, str]) -> pl.DataFrame:
    path, model_id = args
    if _ITEMS is None:
        raise RuntimeError("worker not initialized")
    return custom.responses(Path(path), model_id, _ITEMS)


def _score(items: pl.DataFrame, responses: pl.DataFrame, out: Path) -> pl.DataFrame:
    """Losses as stated and after out-of-fold recalibration; writes the scores and the maps."""
    recal, maps = custom.recalibrate(items, responses)
    maps.write_parquet(out / "recal_maps.parquet", compression="zstd")
    print(maps.group_by("benchmark_id").agg(b_median=pl.col("b").median()).sort("benchmark_id"))
    scores = custom.with_recalibrated(custom.score(items, responses), custom.score(items, recal))
    scores.write_parquet(out / "item_scores.parquet", compression="zstd")
    return scores


def main() -> None:
    """Score and save."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=SCORES_CUSTOM)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument(
        "--rescore", action="store_true", help="recompute the losses from the saved responses"
    )
    a = ap.parse_args()
    out = persistent(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.rescore:
        items = pl.read_parquet(out / "items.parquet")
        _score(items, pl.read_parquet(out / "responses.parquet"), out)
        return
    items = custom.items_from_suite(suite_rows(SUITE), exclusions(SUITE))
    items.write_parquet(out / "items.parquet", compression="zstd")
    print(items.group_by("benchmark_id").len().sort("benchmark_id"))
    jobs = []
    for r in pl.read_csv(RUNS).iter_rows(named=True):
        path = results_file(r)
        if not path.exists():
            raise SystemExit(f"{r['model_id']}: missing {path}")
        jobs.append((str(path), r["model_id"]))
    resp = []
    with ProcessPoolExecutor(
        a.workers, initializer=_init, initargs=(str(out / "items.parquet"),)
    ) as ex:
        for (_, m), df in zip(jobs, ex.map(_read, jobs), strict=True):
            print(f"{m}: {df.height:,} items answered", flush=True)
            resp.append(df)
    responses = pl.concat(resp)
    responses.write_parquet(out / "responses.parquet", compression="zstd")
    scores = _score(items, responses, out)
    print(
        scores.group_by("benchmark_id")
        .agg(models=pl.col("model_id").n_unique(), rows=pl.len())
        .sort("benchmark_id")
    )


if __name__ == "__main__":
    main()
