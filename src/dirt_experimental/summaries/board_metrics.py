"""Summary of JRN-719: the index scored with the Decision Index's own metrics."""

import polars as pl

from dirt.board import board_file
from dirt.paths import RUNS
from dirt_experimental.board_metrics import OUT, _board_name
from dirt_experimental.summaries import brier_index, num, side_by_side
from dirt_experimental.summary import Summary, covered

TITLE = "The index scored with the Decision Index's own metrics"
ISSUE = "JRN-719"
# runs whose response files differ from the ones the board scored, so their scores can't match
DIFFERENT_RUNS = {
    "di__pplxdeciderflashv13": "our local rerun",
    "di__pplxdeciderv13": "our local rerun",
    "di__d1omni600m": "the pinned file is a partial run",
}
BOARD_R = 0.999  # the issue's criterion: our scores against the board's, per benchmark
BOARD_TOL = 0.005  # a model matches the board on a benchmark within this (rounding)
INFLUENCE = [
    "Home appliance simulator",
    "POP909-CL",
    "ChessBench",
    "iSarcasmEval",
    "ACOS",
    "WinoGrande",
]


def board_agreement() -> pl.DataFrame:
    """Our scores against the pinned board: one row per model and benchmark."""
    s = pl.read_parquet(OUT / "scores.parquet")
    bm = board_file("benchmarks.parquet")
    names = bm["benchmark"].unique().to_list()
    runs = pl.read_csv(RUNS).select("model_id", "di_model")
    out = []
    for d in s["dataset"].unique().sort().to_list():
        b = bm.filter(benchmark=_board_name(d, names)).select(di_model="model", board="score")
        m = s.filter(dataset=d).join(runs, on="model_id").join(b, on="di_model")
        out.append(m.drop_nulls("board").select("model_id", "dataset", "value", "board"))
    return pl.concat(out).with_columns(diff=(pl.col("value") - pl.col("board")).abs())


def se_floor_binds() -> int:
    """How many cells the SE floor raises (board_metrics.cmd_cells)."""
    s = pl.read_parquet(OUT / "scores.parquet").filter(
        pl.col("value").is_not_null() & (pl.col("scored") >= 0.5 * pl.col("requests"))
    )
    y0 = 0.5 / (pl.col("scored") + 1)
    floor = (y0 * (1 - y0) / pl.col("scored")).sqrt()
    return s.filter(pl.col("se").is_null() | (pl.col("se") < floor)).height


def build() -> Summary:
    """Read the board-metric outputs."""
    s = Summary("board_metrics", TITLE, ISSUE)
    s.upstream("board-score", "board-cells", "board-fit", "board-compare")
    cmp = OUT / "compare"
    s.inputs += [OUT / "scores.parquet", OUT / "cells" / "cells.parquet"]
    s.inputs += [cmp / f"{t}.parquet" for t in ("models", "benchmarks", "areas", "holdout")]

    # the board check, without the runs that differ from the board's
    a = board_agreement()
    same = a.filter(~pl.col("model_id").is_in(list(DIFFERENT_RUNS)))
    per_bench = same.group_by("dataset").agg(
        r=pl.corr("value", "board"), max_diff=pl.col("diff").max()
    )
    s.check(
        f"board check: min r per benchmark (without the {len(DIFFERENT_RUNS)} differing runs)",
        num(per_bench["r"].min()),
        ">=",
        BOARD_R,
    )
    per_model = a.group_by("model_id").agg(ok=(pl.col("diff") <= BOARD_TOL).all())
    s.metric("board_check.models", per_model.height)
    s.metric("board_check.models_matching", int(per_model["ok"].sum()))
    s.metric("board_check.max_diff", num(per_bench["max_diff"].max()))
    s.notes.append(
        f"{int(per_model['ok'].sum())} of {per_model.height} models match the board within "
        f"{BOARD_TOL} on every benchmark. Runs that differ from the board's: "
        + "; ".join(f"{k} ({v})" for k, v in DIFFERENT_RUNS.items())
        + "."
    )

    cells = pl.read_parquet(OUT / "cells" / "cells.parquet")
    s.metric("cells.cells", cells.height)
    s.metric("cells.benchmarks", cells["benchmark_id"].n_unique())
    s.metric("cells.se_floor_binds", se_floor_binds())

    # the fits
    fb = s.fit("index", OUT / "index.nc", OUT / "index_summary.parquet")
    s.fit("holdout", OUT / "holdout.nc", OUT / "holdout_summary.parquet")
    cov = s.coverage("holdout", covered(pl.read_parquet(OUT / "holdout_cells.parquet")))
    s.inputs.append(OUT / "holdout_cells.parquet")
    fbr, covb = brier_index(s)

    m = pl.read_parquet(cmp / "models.parquet")
    long = pl.concat(
        [
            m.select("model_id", theta=f"theta_{v}", rank=f"rank_{v}").with_columns(
                variant=pl.lit(v)
            )
            for v in ("brier", "board")
        ]
    )
    s.table(
        "compare",
        "Against the Brier index",
        side_by_side(
            long,
            base="brier",
            labels={"brier": "Brier (index)", "board": "Board metrics"},
            fits={"brier": fbr, "board": fb},
            coverage={"brier": covb, "board": cov},
            base_label="Brier",
        ),
    )
    r = m.drop_nulls("board_index").select(
        brier=pl.corr("theta_brier", "board_index", method="spearman"),
        board=pl.corr("theta_board", "board_index", method="spearman"),
        move_miscal=pl.corr("rank_move", "miscal", method="spearman"),
    )
    s.metric("spearman_with_board_index.brier", num(r["brier"][0]))
    s.metric("spearman_with_board_index.board_metrics", num(r["board"][0]))
    s.metric("rank_move_vs_miscalibration", num(r["move_miscal"][0]))
    s.metric("capability_r", num(m.select(pl.corr("theta_board", "theta_brier")).item()))
    s.metric("max_rank_move", int(num(m["rank_move"].abs().max())))

    movers = (
        m.with_columns(abs_move=pl.col("rank_move").abs())
        .sort("abs_move", descending=True)
        .head(10)
        .select(
            Model=pl.col("model_id").str.strip_prefix("di__"),
            Brier="rank_brier",
            **{"Board metrics": "rank_board"},
            Miscalibration="miscal",
        )
    )
    s.table("movers", "The ten largest rank moves", movers, {"Miscalibration": "{:.1f}"})

    b = pl.read_parquet(cmp / "benchmarks.parquet").with_columns(
        name=pl.col("benchmark_id").str.strip_prefix("di:")
    )
    infl = (
        b.filter(pl.col("name").is_in(INFLUENCE))
        .sort(pl.col("name").replace_strict(INFLUENCE, list(range(len(INFLUENCE)))))
        .select(
            Benchmark="name",
            **{
                "Influence, Brier": pl.col("info_brier") * 100,
                "Influence, board metric": pl.col("info_board") * 100,
                "α Brier": "alpha_brier",
                "α board": "alpha_board",
            },
        )
    )
    pct = "{:.2g}%"
    s.table(
        "influence",
        "Influence of the benchmarks that move most",
        infl,
        {
            "Influence, Brier": pct,
            "Influence, board metric": pct,
            "α Brier": "{:.2f}",
            "α board": "{:.2f}",
        },
    )
    ar = pl.read_parquet(cmp / "areas.parquet").select(
        Area="area",
        Brier=pl.col("info_brier") * 100,
        **{"Board metrics": pl.col("info_board") * 100},
    )
    s.table("areas", "Influence by domain", ar, {"Brier": "{:.1f}%", "Board metrics": "{:.1f}%"})
    return s
