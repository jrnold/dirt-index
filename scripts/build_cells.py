"""Per-cell scores on the common questions, and the per-benchmark reference scores.

    uv run python scripts/build_cells.py

From data/scores/: drop the benchmarks in EXCLUDED_BENCHMARKS (those the kit's index leaves
out), keep the questions at
least 95% of the index models answered (GSM8K whole), drop cells covering under half their
benchmark's kept questions, and summarize each (model, benchmark) cell under the benchmark's
scoring method (scoring.toml, src/dirt/scoring/methods.py). Also, on the kept questions: each
benchmark's uniform guess (1/K on every option) under its method, as U = 2 y, and its share correct
when always picking the most common answer.

Then adds BRIGHT, ToolRet, ChessBench and Habermas from data/scores_custom/, each under its own
method (src/dirt/scoring/custom.py, same coverage rules), in the same columns: their y on [0, 1]
is s_pri / 2, the uniform guess's is U / 2, their dscn_pri and mcbn_pri come from custom.py's
out-of-fold recalibration (scaled by the uniform guess, as their skill is), and they have no
majority-answer accuracy.

Writes data/cells/ (cells, uniform_brier and base_accuracy parquet) and compares each table with
the snapshot first built in system1-bench (data/reference/), printing the largest differences
(the four benchmarks aren't in it).
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import duckdb
import numpy as np
import polars as pl

from dirt.board import EXCLUDED_BENCHMARKS
from dirt.paths import CELL_DIR, REFERENCE, RUNS, SCORES, SCORES_CUSTOM, persistent
from dirt.scoring import custom, methods
from dirt.scoring.score import cells, kept_questions, thin_cells

COLS = [
    "model_id",
    "benchmark_id",
    "n",
    "n_cases",
    "accuracy",
    "s_pri",
    "c_pri",
    "ss_pri",
    "se_ss_pri",
    "dscn_pri",
    "mcbn_pri",
]


def compare(name: str, new: pl.DataFrame, keys: list[str]) -> None:
    """Print how a built table differs from its reference snapshot."""
    ref_path = REFERENCE / f"{name}.parquet"
    if not ref_path.exists():
        return
    ref = pl.read_parquet(ref_path)
    if "benchmark_id" in ref.columns:
        ref = ref.filter(~pl.col("benchmark_id").is_in(list(EXCLUDED_BENCHMARKS)))
    j = new.join(ref, on=keys, how="full", suffix="_ref", coalesce=True)
    only = j.filter(pl.any_horizontal(pl.col(c).is_null() for c in ref.columns if c not in keys))
    diffs = {}
    for c in ref.columns:
        if c in keys or c not in new.columns:
            continue
        a, b = j[c].cast(pl.Float64).to_numpy(), j[f"{c}_ref"].cast(pl.Float64).to_numpy()
        ok = ~np.isnan(a) & ~np.isnan(b)
        diffs[c] = float(np.abs(a[ok] - b[ok]).max()) if ok.any() else float("nan")
    worst = max(diffs.values()) if diffs else 0.0
    print(
        f"{name} vs reference: {new.height} rows ({ref.height} in reference), "
        f"{only.height} unmatched; largest difference {worst:.2e} "
        + ", ".join(f"{k} {v:.1e}" for k, v in diffs.items() if v > 0)
    )


def main() -> None:
    """Build and compare."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=CELL_DIR)
    ap.add_argument("--scoring", type=Path, default=methods.SCORING, help="scoring choices")
    a = ap.parse_args()
    out = persistent(a.out)
    out.mkdir(parents=True, exist_ok=True)
    n_models = pl.read_csv(RUNS).height
    con = duckdb.connect()
    # One thread: parallel float sums change the last bits from run to run, and a change of 1e-12
    # in the cells sends the sampler down a different path (same posterior, different draws).
    con.sql("set memory_limit='7GB'; set threads=1")
    counts = cast_pl(
        con.sql(
            f"select benchmark_id, item_id, count(*) m from '{SCORES}/item_scores.parquet' "  # noqa: S608
            "group by 1, 2"
        )
    ).filter(~pl.col("benchmark_id").is_in(list(EXCLUDED_BENCHMARKS)))
    print("left out: " + "; ".join(f"{b} ({why})" for b, why in EXCLUDED_BENCHMARKS.items()))
    kept = kept_questions(counts, n_models)
    print(f"{n_models} models; kept {kept.height:,} of {counts.height:,} questions")
    items = pl.read_parquet(SCORES / "items.parquet").join(
        kept.select("item_id"), on="item_id", how="semi"
    )
    scores = pl.read_parquet(SCORES_CUSTOM / "item_scores.parquet")
    by = methods.load(a.scoring).check(
        [*items["benchmark_id"].unique().to_list(), *scores["benchmark_id"].unique().to_list()]
    )
    n_by = Counter(by.values())
    print("scoring methods: " + ", ".join(f"{m} {k} benchmarks" for m, k in sorted(n_by.items())))
    con.register("items", items.select("benchmark_id", "item_id", "case_id").to_arrow())
    con.register("kept", kept.select("item_id").to_arrow())
    con.sql(
        f"create view item_scores as select s.* from '{SCORES}/item_scores.parquet' s "  # noqa: S608
        "join kept using (item_id)"
    )
    n = cast_pl(con.sql("select model_id, benchmark_id, count(*) n from item_scores group by 1, 2"))
    thin = thin_cells(n, kept)
    print(f"thin cells dropped: {thin.height}")
    parts = []
    for bid in sorted(items["benchmark_id"].unique().to_list()):
        lit = bid.replace("'", "''")
        parts.append(cells(con, f"benchmark_id = '{lit}'", by[bid]))
    cell = (
        pl.concat(parts)
        .join(thin.select("model_id", "benchmark_id"), on=["model_id", "benchmark_id"], how="anti")
        .select(COLS)
    )
    custom_by = {b: by[b] for b in scores["benchmark_id"].unique().to_list()}
    c_new, u_new = custom.build_cells(scores, custom_by, n_models)
    print(
        f"added {u_new.height} benchmarks scored with their own units: "
        + ", ".join(f"{b} {m}" for b, m in sorted(custom_by.items()))
    )
    cell = pl.concat([cell, c_new.select(COLS)], how="vertical_relaxed").sort(
        "benchmark_id", "model_id"
    )
    cell.write_parquet(out / "cells.parquet", compression="zstd")
    print(
        f"cells: {cell.height:,} cells, {cell['model_id'].n_unique()} models, "
        f"{cell['benchmark_id'].n_unique()} benchmarks"
    )

    con.register("kitems", items.select("benchmark_id", "item_id", "option_ids", "gold_probs"))
    # brier: the uniform guess's Brier score less the label's spread (1 - 1/K for one answer);
    # log: 2 y of the mean log K
    uniform = cast_pl(
        con.sql(
            "select benchmark_id, count(*) n_items, "
            "avg(list_sum(list_transform(gold_probs, lambda g: g * g)) - 1.0 / len(option_ids)) U, "
            "2 * (1 - exp(-avg(ln(len(option_ids))))) U_log "
            "from kitems group by 1 order by 1"
        )
    )
    use_log = [b for b in uniform["benchmark_id"].to_list() if by[b] != "brier"]
    if any(by[b] != "log" for b in use_log):
        raise ValueError("score.py's benchmarks take brier or log")
    uniform = uniform.with_columns(
        U=pl.when(pl.col("benchmark_id").is_in(use_log)).then("U_log").otherwise("U")
    ).drop("U_log")
    uniform = pl.concat([uniform, u_new.select(uniform.columns)], how="vertical_relaxed")
    uniform.write_parquet(out / "uniform_brier.parquet", compression="zstd")
    base = cast_pl(
        con.sql(
            """
            with u as (select benchmark_id, item_id, unnest(option_ids) o, unnest(gold_probs) g
                       from kitems),
            top as (select benchmark_id, arg_max(o, p) o
                    from (select benchmark_id, o, avg(g) p from u group by all) group by all)
            select u.benchmark_id, sum(g) filter (where u.o = top.o) / count(distinct item_id) acc0
            from u join top using (benchmark_id) group by all order by 1
            """
        )
    )
    base = pl.concat(
        [base, u_new.select("benchmark_id", acc0=pl.lit(None, pl.Float64))], how="vertical_relaxed"
    )
    base.write_parquet(out / "base_accuracy.parquet", compression="zstd")
    compare("cells", cell, ["model_id", "benchmark_id"])
    compare("uniform_brier", uniform, ["benchmark_id"])
    compare("base_accuracy", base, ["benchmark_id"])


def cast_pl(rel: duckdb.DuckDBPyRelation | None) -> pl.DataFrame:
    """A DuckDB relation as a polars DataFrame."""
    if rel is None:
        raise RuntimeError("query returned nothing")
    df = rel.pl()
    if not isinstance(df, pl.DataFrame):
        raise TypeError("expected a polars DataFrame")
    return df


if __name__ == "__main__":
    main()
