"""Summary of JRN-720: the index scored with the log score and its variants.

The side-by-side table and the movers include the board-metric variant (JRN-719), so the note can
set the three rules beside each other.
"""

import polars as pl

from dirt.paths import CELL_DIR
from dirt_experimental import board_metrics as bm
from dirt_experimental.log_scores import OUT, VARIANTS
from dirt_experimental.summaries import brier_index, num, side_by_side
from dirt_experimental.summary import Summary, covered, fit_diagnostics

TITLE = "The index scored with the log score and its variants"
ISSUE = "JRN-720"
LABELS = {
    "brier": "Brier (index)",
    "board": "Board metrics",
    "log": "Log, floor 10⁻⁶",
    "log_f4": "Log, floor 10⁻⁴",
    "log_f2": "Log, floor 10⁻²",
    "log_mix": "Log, mixture",
    "log_oh": "Log, own labels",
}
MOVER_COLUMNS = ("board", "brier", "log_f2", "log")
MANY_OPTIONS = ["ChessBench", "BANKING77", "CLINC150+OOS", "POP909-CL", "API-Bank"]


def build() -> Summary:
    """Read the log-score outputs."""
    s = Summary("log_scores", TITLE, ISSUE)
    s.upstream("log-score", "log-cells", "log-fit@", "log-compare")
    cmp = OUT / "compare"
    s.inputs += [cmp / f"{t}.parquet" for t in ("models", "benchmarks", "areas", "holdout")]
    s.inputs += [cmp / "miscalibration.parquet", bm.OUT / "compare" / "models.parquet"]

    # every cell has an SE and a uniform-guess reference, in every variant
    for v in VARIANTS:
        c = pl.read_parquet(OUT / v / "cells.parquet")
        ok = c.select(
            (pl.col("se_ss_pri").is_not_null() & pl.col("c_pri").is_not_null()).mean()
        ).item()
        s.check(f"{v}: share of cells with an SE and a reference", num(ok), "==", 1.0)
        s.metric(f"cells.{v}", c.height)
        s.inputs.append(OUT / v / "cells.parquet")
    s.metric(
        "benchmarks", pl.read_parquet(OUT / "log" / "cells.parquet")["benchmark_id"].n_unique()
    )

    h = pl.read_parquet(cmp / "holdout.parquet")
    fits, cov = {}, {}
    for v in VARIANTS:
        f = OUT / "fits" / v
        fits[v] = s.fit(f"{v} index", f / "index.nc", f / "index_summary.parquet")
        s.fit(f"{v} holdout", f / "holdout.nc", f / "holdout_summary.parquet")
        cov[v] = s.coverage(v, covered(h.filter(variant=v)))
    fits["brier"], cov["brier"] = brier_index(s)
    # the board-metric fit's diagnostics, for its column (its checks are in its own summary)
    fits["board"] = fit_diagnostics(bm.OUT / "index.nc", bm.OUT / "index_summary.parquet")
    cov["board"] = num(covered(pl.read_parquet(bm.OUT / "holdout_cells.parquet")).mean())

    m = pl.read_parquet(cmp / "models.parquet")
    b = pl.read_parquet(bm.OUT / "compare" / "models.parquet").select(
        "model_id", theta="theta_board", rank="rank_board", variant=pl.lit("board")
    )
    long = pl.concat([m, b.select(m.columns)])
    s.table(
        "compare",
        "Every rule against the Brier index",
        side_by_side(
            long, base="brier", labels=LABELS, fits=fits, coverage=cov, base_label="Brier"
        ),
    )
    for v in VARIANTS:
        j = m.filter(variant=v).join(m.filter(variant="brier"), on="model_id", suffix="0")
        s.metric(f"capability_r.{v}", num(j.select(pl.corr("theta", "theta0")).item()))
        s.metric(f"max_rank_move.{v}", int(num((j["rank"] - j["rank0"]).abs().max())))

    wide = long.pivot("variant", index="model_id", values="rank")
    spread = pl.max_horizontal(*MOVER_COLUMNS) - pl.min_horizontal(*MOVER_COLUMNS)
    # mean accuracy and miscalibration (skill points) over each model's Brier cells
    acc = (
        pl.read_parquet(CELL_DIR / "cells.parquet")
        .group_by("model_id")
        .agg(acc=100 * pl.col("accuracy").mean(), miscal=100 * pl.col("mcbn_pri").mean())
    )
    s.inputs.append(CELL_DIR / "cells.parquet")
    s.metric("median_model.accuracy", num(acc["acc"].median()))
    s.metric("median_model.miscalibration", num(acc["miscal"].median()))
    movers = (
        wide.with_columns(spread=spread)
        .sort("spread", descending=True)
        .head(4)
        .join(acc, on="model_id", maintain_order="left")
        .select(
            Model=pl.col("model_id").str.strip_prefix("di__"),
            **{LABELS[v]: v for v in MOVER_COLUMNS},
            Accuracy="acc",
            Miscalibration="miscal",
        )
    )
    s.table(
        "movers",
        "The four models whose rank spreads most across the board's metrics, Brier and log",
        movers,
        {"Accuracy": "{:.0f}%", "Miscalibration": "{:.1f}"},
    )

    be = pl.read_parquet(cmp / "benchmarks.parquet").with_columns(
        name=pl.col("benchmark_id").str.strip_prefix("di:")
    )
    s.metric("hle_max_influence", num(be.filter(name="HLE")["info_share"].max()))
    a = be.pivot("variant", index="name", values="alpha")
    i = be.pivot("variant", index="name", values="info_share")
    many = (
        a.filter(pl.col("name").is_in(MANY_OPTIONS))
        .join(i.select("name", ib="brier", il="log"), on="name")
        .sort(pl.col("name").replace_strict(MANY_OPTIONS, list(range(len(MANY_OPTIONS)))))
        .select(
            Benchmark="name",
            **{
                "α Brier": "brier",
                "α log": "log",
                "α log 10⁻²": "log_f2",
                "Influence, Brier": pl.col("ib") * 100,
                "Influence, log": pl.col("il") * 100,
            },
        )
    )
    s.table(
        "many_options",
        "Discrimination (α) and influence on the many-option benchmarks",
        many,
        {
            "α Brier": "{:.2f}",
            "α log": "{:.2f}",
            "α log 10⁻²": "{:.2f}",
            "Influence, Brier": "{:.2g}%",
            "Influence, log": "{:.2g}%",
        },
    )
    ar = pl.read_parquet(cmp / "areas.parquet").pivot("variant", index="area", values="info")
    ar = ar.sort("area").select(
        Area="area", **{LABELS[v]: pl.col(v) * 100 for v in ("brier", *VARIANTS)}
    )
    s.table(
        "areas",
        "Influence by domain",
        ar,
        {LABELS[v]: "{:.1f}%" for v in ("brier", *VARIANTS)},
    )

    mis = pl.read_parquet(cmp / "miscalibration.parquet")
    b0 = mis.filter(variant="brier").select("model_id", miscal0="miscal")
    rho = (
        mis.join(b0, on="model_id")
        .group_by("variant", maintain_order=True)
        .agg(rho=pl.corr("miscal", "miscal0", method="spearman"), median=pl.col("miscal").median())
    )
    for r in rho.iter_rows(named=True):
        s.metric(f"miscalibration.{r['variant']}.spearman_with_brier", r["rho"])
        s.metric(f"miscalibration.{r['variant']}.median", r["median"])
    return s
