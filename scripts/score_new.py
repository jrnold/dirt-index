"""Score models that joined the board after the fit, on the questions the fit's cells use.

    uv run python scripts/score_new.py              # writes data/cells_new/cells.parquet
    uv run python scripts/score_new.py --check 6    # rebuild fitted models' cells and compare

The index's benchmark curves are frozen at the fit, so its questions are too: a question counts
here exactly when it is in the fit's cells (at least 95% of the *fitted* models answered it),
whatever the new models answered. Everything else follows score.py, score_custom.py and
build_cells.py: the same scores, out-of-fold recalibration, coverage rule and standard errors.
Each model is scored on its own, so memory doesn't grow with the number of models. --check runs
fitted models through this path and fails unless their cells match data/cells/.
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import duckdb
import polars as pl
from build_cells import COLS
from fetch_new_runs import RUNS_NEW, new_results_file
from score import results_file

from dirt.board import EXCLUDED_BENCHMARKS
from dirt.paths import CELLS, RUNS, SCORES, SCORES_CUSTOM, persistent
from dirt.scoring import custom, methods
from dirt.scoring.score import cells, kept_questions, responses, score_benchmark, thin_cells

OUT = Path("data/cells_new")
_W: dict[str, pl.DataFrame] = {}


def frozen_questions() -> tuple[pl.DataFrame, pl.DataFrame]:
    """The questions the fit's cells use: score.py's benchmarks, and the four custom ones."""
    n_models = pl.read_csv(RUNS).height
    con = duckdb.connect()
    con.sql("set memory_limit='4GB'")
    out = []
    for d in (SCORES, SCORES_CUSTOM):
        n = con.sql(
            f"select benchmark_id, item_id, count(*) m from '{d}/item_scores.parquet' "  # noqa: S608
            "group by all"
        ).pl()
        n = n.filter(~pl.col("benchmark_id").is_in(list(EXCLUDED_BENCHMARKS)))
        out.append(kept_questions(n, n_models).select("benchmark_id", "item_id"))
    return out[0], out[1]


def _init(kept: pl.DataFrame, kept_custom: pl.DataFrame) -> None:
    items = pl.read_parquet(SCORES / "items.parquet")
    _W["items"] = items.filter(~pl.col("benchmark_id").is_in(list(EXCLUDED_BENCHMARKS)))
    _W["items_custom"] = pl.read_parquet(SCORES_CUSTOM / "items.parquet")
    _W["kept"], _W["kept_custom"] = kept, kept_custom


def answered_sizes(items: pl.DataFrame, resp: pl.DataFrame) -> pl.DataFrame:
    """A benchmark's questions, less the option counts the model answered no question of.

    score_benchmark scores each option count on its own and can't take one without answers.
    """
    got = items.join(resp.select("item_id"), on="item_id", how="semi")["n_options"].unique()
    return items.filter(pl.col("n_options").is_in(got.to_list()))


def score_model(job: tuple[str, str]) -> pl.DataFrame:
    """One model's cells, in build_cells.py's columns."""
    path, model_id = Path(job[0]), job[1]
    by = methods.load(methods.SCORING).check(
        [
            *_W["items"]["benchmark_id"].unique().to_list(),
            *_W["items_custom"]["benchmark_id"].unique().to_list(),
        ]
    )
    items, kept = _W["items"], _W["kept"]
    resp = responses(path, model_id, items).unique("item_id", keep="last", maintain_order=True)
    resp = resp.join(items.select("item_id", "benchmark_id"), on="item_id")
    # Recalibration maps are fitted on every answer, as in score.py; the questions are cut after.
    scored = [
        score_benchmark(answered_sizes(items.filter(benchmark_id=b), r), r.drop("benchmark_id"))
        for (b,), r in resp.sort("benchmark_id").group_by("benchmark_id", maintain_order=True)
    ]
    parts = []
    if scored:
        s = pl.concat(scored).join(kept.select("item_id"), on="item_id", how="semi")
        con = duckdb.connect()
        con.sql("set threads=1")
        con.register("item_scores", s.to_arrow())
        con.register("items", items.select("benchmark_id", "item_id", "case_id").to_arrow())
        for b in s["benchmark_id"].unique().sort().to_list():
            lit = b.replace("'", "''")
            parts.append(cells(con, f"benchmark_id = '{lit}'", by[b]).select(COLS))
        n = s.group_by("model_id", "benchmark_id").agg(n=pl.len())
        thin = [thin_cells(n, kept)]
    else:
        thin = []
    ci, ck = _W["items_custom"], _W["kept_custom"]
    rc = custom.responses(path, model_id, ci)
    if rc.height:
        recal, _ = custom.recalibrate(ci, rc)
        sc = custom.with_recalibrated(custom.score(ci, rc), custom.score(ci, recal))
        sc = sc.join(ck.select("item_id"), on="item_id", how="semi")
        ref = pl.read_parquet(CELLS.with_name("uniform_brier.parquet"))
        for m in sorted({by[b] for b in sc["benchmark_id"].unique()}):
            sm = sc.filter(pl.col("benchmark_id").is_in([b for b in by if by[b] == m]))
            parts.append(custom.cells(sm, m, ref).select(COLS))
        n = sc.group_by("model_id", "benchmark_id").agg(n=pl.len())
        thin.append(thin_cells(n, ck))
    if not parts:
        raise ValueError(f"{model_id}: no scorable answers in {path}")
    drop = pl.concat(thin).select("model_id", "benchmark_id")
    return pl.concat(parts, how="vertical_relaxed").join(
        drop, on=["model_id", "benchmark_id"], how="anti"
    )


def check(got: pl.DataFrame) -> None:
    """Fail unless rebuilt cells of fitted models equal the fit's."""
    ref = pl.read_parquet(CELLS).filter(
        pl.col("model_id").is_in(got["model_id"].unique().to_list())
    )
    j = got.join(ref, on=["model_id", "benchmark_id"], how="full", suffix="_r", coalesce=True)
    if j.height != ref.height or got.height != ref.height:
        raise SystemExit(f"cells differ: {got.height} rebuilt, {ref.height} in the fit")
    worst = {
        c: float((j[c] - j[f"{c}_r"]).abs().max() or 0.0)  # ty: ignore[invalid-argument-type]
        for c in COLS[2:]
    }
    print(f"{ref.height} cells of {got['model_id'].n_unique()} fitted models; largest differences:")
    print(worst)
    if max(worst.values()) > 1e-8:
        raise SystemExit("rebuilt cells differ from the fit's")


def main() -> None:
    """Score the new models, or check the path on fitted ones."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--workers", type=int, default=3, help="each holds the suite's labels (1-2 GB)")
    ap.add_argument("--check", type=int, default=0, help="rebuild this many fitted models instead")
    a = ap.parse_args()
    if a.check:
        rows = list(pl.read_csv(RUNS).sort("model_id").iter_rows(named=True))
        rows = rows[:: max(1, len(rows) // a.check)][: a.check]
        jobs = [(str(results_file(r)), r["model_id"]) for r in rows]
    else:
        rows = list(pl.read_csv(RUNS_NEW).iter_rows(named=True))
        jobs = [(str(new_results_file(r)), r["model_id"]) for r in rows]
    if gone := [p for p, _ in jobs if not Path(p).exists()]:
        raise SystemExit(f"missing run files: {gone}")
    t0 = time.time()
    kept, kept_custom = frozen_questions()
    print(f"{kept.height + kept_custom.height:,} frozen questions, {time.time() - t0:.0f} s")
    got = []
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(kept, kept_custom)) as ex:
        for (_, m), df in zip(jobs, ex.map(score_model, jobs), strict=True):
            print(f"{m}: {df.height} cells, {time.time() - t0:.0f} s", flush=True)
            got.append(df)
    cell = pl.concat(got, how="vertical_relaxed").sort("benchmark_id", "model_id")
    if a.check:
        check(cell)
        return
    persistent(a.out).mkdir(parents=True, exist_ok=True)
    cell.write_parquet(a.out / "cells.parquet", compression="zstd")
    print(f"{cell.height:,} cells, {cell['model_id'].n_unique()} new models")


if __name__ == "__main__":
    main()
