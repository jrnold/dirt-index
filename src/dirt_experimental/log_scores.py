"""Experimental: the index with every benchmark scored by the log score and its variants (JRN-720).

The index scores each benchmark with the Brier score. With three or more options, the log score is
the only proper score that depends only on the probability given to the right answer; the Brier
score also rewards how the rest is spread over the wrong options. This module fits the index on log
scores instead, under several ways of bounding them.

The 34 benchmarks the index scores with score.py have one-hot labels, so each question's loss is a
function of p, the stated probability of the right answer (of K options):

    log      -log max(p, 1e-6)                  the current floor (proper.EPS)
    log_f4   -log max(p, 1e-4)
    log_f2   -log max(p, 1e-2)
    log_mix  -log((1 - d) p + d / K), d = 0.01  the probability after mixing in a little uniform
                                                 guess: bounded by log(K / d), and proper
    log_oh   as log; only BRIGHT, ToolRet, ChessBench and Habermas differ (their log_oh labels)

BRIGHT, ToolRet, ChessBench and Habermas enter with custom.py's `log` family in every variant but
log_oh, where they take `log_oh`: their losses aren't one probability each (retrieval sums binary
losses over candidates; Habermas is a cross-entropy against resampled panels), so the floors and
mixture apply to the 34 only.

A cell's y is 1 - exp(-mean loss), one minus the geometric mean probability on the right answer,
as custom.to_unit puts log losses; its reference is the uniform guess's y (the loss of 1/K under the
same variant), its SE the case-clustered SE of the mean loss through the delta method, and its
calibration terms come from score.py's out-of-fold recalibration map (fitted by log likelihood):
dscn = (y_u - y_r) / y_u, mcbn = (y - y_r) / y_u. Questions kept and thin cells dropped follow
build_cells.py.

    score    per (model, benchmark, case) loss sums for every variant, from the run files
    cells    the cells of each variant, in data/experimental/log_scores/<variant>/
    compare  the fits against the Brier index
"""

from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import duckdb
import numpy as np
import polars as pl

from dirt import model
from dirt.board import EXCLUDED_BENCHMARKS, bench_areas
from dirt.paths import CELL_DIR, RUNS, SCORES, SCORES_CUSTOM, persistent
from dirt.scoring import custom
from dirt.scoring import proper as sc
from dirt.scoring.score import N_FOLDS, _canon, kept_questions, responses, thin_cells

OUT = Path("data/experimental/log_scores")
DELTA = 0.01
FLOORS = {"log": 1e-6, "log_f4": 1e-4, "log_f2": 1e-2}
LOSSES = (*FLOORS, "log_mix")
VARIANTS = (*LOSSES, "log_oh")
CUSTOM_LOSS = dict.fromkeys(LOSSES, "log") | {"log_oh": "log_oh"}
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
_ITEMS: list[pl.DataFrame] = []


def losses(p: np.ndarray, k: np.ndarray) -> dict[str, np.ndarray]:
    """Each variant's loss for probabilities p on the right answer, among k options."""
    out = {v: -np.log(np.maximum(p, f)) for v, f in FLOORS.items()}
    out["log_mix"] = -np.log((1 - DELTA) * p + DELTA / k)
    return out


def kept_items() -> pl.DataFrame:
    """The questions the index keeps (build_cells.py's rules), with what scoring them needs."""
    rel = duckdb.sql(
        f"select benchmark_id, item_id, count(*) m from '{SCORES}/item_scores.parquet' "  # noqa: S608
        "group by 1, 2"
    )
    if rel is None:
        raise RuntimeError("no result")
    counts = rel.pl().filter(~pl.col("benchmark_id").is_in(list(EXCLUDED_BENCHMARKS)))
    kept = kept_questions(counts, pl.read_csv(RUNS).height)
    return pl.read_parquet(SCORES / "items.parquet").join(
        kept.select("item_id"), on="item_id", how="semi"
    )


def _init() -> None:
    _ITEMS.append(kept_items())


def score_model(args: tuple[str, str]) -> pl.DataFrame:
    """One model's loss sums per (benchmark, case) under every variant, stated and recalibrated."""
    path, model_id = args
    items = _ITEMS[0]
    resp = responses(Path(path), model_id, items).join(
        items.select("item_id", "benchmark_id", "n_options", "question_type").with_row_index("i"),
        on="item_id",
    )
    parts = []
    for bid in resp["benchmark_id"].unique().sort().to_list():
        rb = resp.filter(benchmark_id=bid).sort("i")
        it_all = items.filter(benchmark_id=bid)
        shape = it_all["question_type"][0]
        blocks, meta = [], []
        for k in sorted(rb["n_options"].unique().to_list()):
            r = rb.filter(n_options=k)
            it = it_all.join(r.select("item_id"), on="item_id", how="semi")
            it = r.select("item_id").join(it, on="item_id", how="left")  # response order
            perm = np.array(it["perm"].to_list())
            Q = _canon(it["gold_probs"], perm, k)
            fold = it["fold"].to_numpy()
            blocks.append(
                sc.Block(
                    P=_canon(r["probs"], perm, k),
                    Q=Q,
                    fold=fold,
                    clim=sc.climatology(Q, fold, N_FOLDS),
                )
            )
            meta.append((it["case_id"], k))
        recal, _ = sc.crossfit(shape, blocks, N_FOLDS)
        for b, R, (case, k) in zip(blocks, recal, meta, strict=True):
            g = b.Q.argmax(axis=1)
            rows = np.arange(len(g))
            p, pr = b.P[rows, g], R[rows, g]
            kk = np.full(len(g), float(k))
            s, rr, u = losses(p, kk), losses(pr, kk), losses(1.0 / kk, kk)
            parts.append(
                pl.DataFrame(
                    {
                        "benchmark_id": bid,
                        "n_q": 1,
                        "case_id": case,
                        "correct": (b.P.argmax(axis=1) == g).astype(float),
                        **{f"s_{v}": s[v] for v in LOSSES},
                        **{f"r_{v}": rr[v] for v in LOSSES},
                        **{f"u_{v}": u[v] for v in LOSSES},
                    }
                )
            )
    if not parts:
        return pl.DataFrame()
    num = [c for c in parts[0].columns if c not in ("benchmark_id", "case_id")]  # n_q counts
    return (
        pl.concat(parts)
        .group_by("benchmark_id", "case_id")
        .agg(pl.col(c).sum() for c in num)
        .with_columns(n=pl.col("n_q"))
        .drop("n_q")
        .with_columns(model_id=pl.lit(model_id))
    )


def cmd_score(workers: int) -> None:
    """Score every model; writes OUT/case_sums.parquet."""
    sys.path.insert(0, "scripts")
    from score import results_file  # noqa: PLC0415  # ty: ignore[import-not-found]

    out = persistent(OUT)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(str(results_file(r)), r["model_id"]) for r in pl.read_csv(RUNS).iter_rows(named=True)]
    got = []
    with ProcessPoolExecutor(workers, initializer=_init) as ex:
        for (_, m), df in zip(jobs, ex.map(score_model, jobs), strict=True):
            print(f"{m}: {df.height:,} cases", flush=True)
            got.append(df)
    pl.concat([g for g in got if g.height], how="vertical_relaxed").write_parquet(
        out / "case_sums.parquet", compression="zstd"
    )


def cells34(sums: pl.DataFrame, v: str) -> pl.DataFrame:
    """The 34 benchmarks' cells under one loss (one of LOSSES)."""
    s, r, u = f"s_{v}", f"r_{v}", f"u_{v}"
    g = sums.group_by("model_id", "benchmark_id").agg(
        n=pl.col("n").sum(),
        n_cases=pl.len(),
        accuracy=pl.col("correct").sum() / pl.col("n").sum(),
        m=pl.col(s).sum() / pl.col("n").sum(),
        mr=pl.col(r).sum() / pl.col("n").sum(),
        mu=pl.col(u).sum() / pl.col("n").sum(),
        # case-clustered SE of the mean loss
        se_m=(
            ((pl.col(s) - pl.col("n") * pl.col(s).sum() / pl.col("n").sum()) ** 2).sum()
            * pl.len()
            / (pl.len() - 1).clip(1)
        ).sqrt()
        / pl.col("n").sum(),
    )
    y, yr, yu = (1 - (-pl.col(c)).exp() for c in ("m", "mr", "mu"))
    return g.with_columns(
        s_pri=2 * y,
        c_pri=2 * yu,
        ss_pri=1 - y / yu,
        se_ss_pri=(-pl.col("m")).exp() * pl.col("se_m") / yu,
        dscn_pri=(yu - yr) / yu,
        mcbn_pri=(y - yr) / yu,
    ).drop("m", "mr", "mu", "se_m")


def cmd_cells() -> None:
    """Each variant's cells and uniform references."""
    sums = pl.read_parquet(OUT / "case_sums.parquet")
    n_models = pl.read_csv(RUNS).height
    counts = sums.group_by("model_id", "benchmark_id").agg(n=pl.col("n").sum())
    kept = kept_items()
    thin = thin_cells(counts, kept)
    custom_scores = pl.read_parquet(SCORES_CUSTOM / "item_scores.parquet")
    for v in VARIANTS:
        loss = "log" if v == "log_oh" else v
        c34 = cells34(sums, loss).join(
            thin.select("model_id", "benchmark_id"), on=["model_id", "benchmark_id"], how="anti"
        )
        k = kept["n_options"].to_numpy().astype(float)
        u34 = (
            pl.DataFrame({"benchmark_id": kept["benchmark_id"], "u": losses(1.0 / k, k)[loss]})
            .group_by("benchmark_id")
            .agg(n_items=pl.len(), U=2 * (1 - (-pl.col("u").mean()).exp()))
        )
        c4, u4 = custom.build_cells(custom_scores, CUSTOM_LOSS[v], n_models)
        c = pl.concat([c34.select(COLS), c4.select(COLS)], how="vertical_relaxed").with_columns(
            metric=pl.lit(v)
        )
        u = pl.concat(
            [u34.select("benchmark_id", "n_items", "U"), u4.select("benchmark_id", "n_items", "U")],
            how="vertical_relaxed",
        )
        d = persistent(OUT / v)
        d.mkdir(parents=True, exist_ok=True)
        c.sort("benchmark_id", "model_id").write_parquet(d / "cells.parquet", compression="zstd")
        u.sort("benchmark_id").write_parquet(d / "uniform_brier.parquet", compression="zstd")
        print(
            f"{v}: {c.height:,} cells, {c['benchmark_id'].n_unique()} benchmarks; "
            f"median skill {c['ss_pri'].median():.3f}"
        )


def _models(cells_dir: Path, fit: Path, tag: str) -> pl.DataFrame:
    c = model.load(cells_dir / "cells.parquet", cells_dir / "uniform_brier.parquet")
    th = model.post(fit)["theta"]
    ids = c.select("j", "model_id").unique().sort("j")["model_id"]
    return pl.DataFrame(
        {
            "variant": tag,
            "model_id": ids,
            "theta": th.mean(0),
            "rank": (-th.mean(0)).argsort().argsort() + 1,
        }
    )


def _benches(cells_dir: Path, fit: Path, tag: str) -> pl.DataFrame:
    c = model.load(cells_dir / "cells.parquet", cells_dir / "uniform_brier.parquet")
    p = model.post(fit)
    names = c.select("b", "benchmark_id").unique().sort("b")["benchmark_id"].to_list()
    return pl.DataFrame(
        {
            "variant": tag,
            "benchmark_id": names,
            "area": bench_areas(names),
            "alpha": p["alpha_bs"].mean(0),
            "tau_rel": p["tau"].mean(0) / (p["Cref_bs"].mean(0) / model.W_MAX),
            "info_share": model.information(p, c),
        }
    )


def cmd_compare() -> None:
    """The log-score fits against the Brier index."""
    out = persistent(OUT / "compare")
    out.mkdir(parents=True, exist_ok=True)
    runs = [("brier", CELL_DIR, Path("data/fits/index.nc"))] + [
        (v, OUT / v, OUT / "fits" / v / "index.nc") for v in VARIANTS
    ]
    th = pl.concat([_models(d, f, v) for v, d, f in runs])
    th.write_parquet(out / "models.parquet")
    base = th.filter(variant="brier").select("model_id", theta0="theta", rank0="rank")
    j = th.join(base, on="model_id")
    print("capability against the Brier index:")
    print(
        j.group_by("variant", maintain_order=True).agg(
            r=pl.corr("theta", "theta0"),
            rank_r=pl.corr("rank", "rank0", method="spearman"),
            max_rank_move=(pl.col("rank") - pl.col("rank0")).abs().max(),
            median_rank_move=(pl.col("rank") - pl.col("rank0")).abs().median(),
            top10_kept=((pl.col("rank") <= 10) & (pl.col("rank0") <= 10)).sum(),
        )
    )
    be = pl.concat([_benches(d, f, v) for v, d, f in runs])
    be.write_parquet(out / "benchmarks.parquet")
    with pl.Config(tbl_rows=45, tbl_cols=10):
        print(be.pivot("variant", index="benchmark_id", values="info_share").sort("brier"))
        ar = be.group_by("variant", "area").agg(info=pl.col("info_share").sum())
        ar.write_parquet(out / "areas.parquet")
        print(ar.pivot("variant", index="area", values="info").sort("area"))
    # calibration: each model's mean miscalibration, Brier against each log variant
    mis = pl.concat(
        [
            pl.read_parquet(d / "cells.parquet")
            .group_by("model_id")
            .agg(miscal=100 * pl.col("mcbn_pri").mean())
            .with_columns(variant=pl.lit(v))
            for v, d, _ in runs
        ]
    )
    mis.write_parquet(out / "miscalibration.parquet")
    b0 = mis.filter(variant="brier").select("model_id", miscal0="miscal")
    print("each model's mean miscalibration against Brier's (Spearman):")
    print(
        mis.join(b0, on="model_id")
        .group_by("variant", maintain_order=True)
        .agg(rho=pl.corr("miscal", "miscal0", method="spearman"), median=pl.col("miscal").median())
    )
    ho = []
    for v in VARIANTS:
        h = pl.read_parquet(OUT / "fits" / v / "holdout_cells.parquet")
        ho.append(
            h.with_columns(
                variant=pl.lit(v),
                covered=(pl.col("ss") >= pl.col("pred_lo90"))
                & (pl.col("ss") <= pl.col("pred_hi90")),
            )
        )
    h = pl.concat(ho)
    h.write_parquet(out / "holdout.parquet")
    print(
        h.group_by("variant", maintain_order=True).agg(
            cells=pl.len(), coverage90=pl.col("covered").mean()
        )
    )


def main() -> None:
    """Command line."""
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--workers", type=int, default=min(5, os.cpu_count() or 1))
    sub.add_parser("cells")
    sub.add_parser("compare")
    a = ap.parse_args()
    if a.cmd == "score":
        cmd_score(a.workers)
    elif a.cmd == "cells":
        cmd_cells()
    else:
        cmd_compare()


if __name__ == "__main__":
    main()
