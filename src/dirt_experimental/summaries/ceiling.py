"""Summary of the index model with a plateau for each benchmark (a benchmark-level 4PL)."""

import polars as pl

from dirt.paths import CELLS, UNIFORM
from dirt_experimental.ceiling import OUT
from dirt_experimental.summary import Summary

TITLE = "The index model with a ceiling for each benchmark"
LEARNED = 0.8  # the posterior is at least 80% narrower than the prior: the data pin phi down


def build() -> Summary:
    """Read the ceiling fits and their comparison with the index model."""
    s = Summary("ceiling", TITLE)
    s.upstream("ceiling-fit@", "ceiling-compare")
    s.fit("ceiling index", OUT / "fits" / "index.nc")
    s.fit("ceiling holdout", OUT / "fits" / "holdout.nc")

    e = pl.read_parquet(OUT / "elpd.parquet").row(0, named=True)
    s.check("held-out elpd gain over the index model, in SEs", e["elpd_diff"] / e["se"], ">=", 2)
    for k in ("held_out", "elpd_diff", "se", "theta_spearman", "top20_shared"):
        s.metric(k, e[k])

    # the best observed Brier skill on each benchmark, on the plateau's scale
    best = (
        pl.read_parquet(CELLS)
        .join(pl.read_parquet(UNIFORM).select("benchmark_id", "U"), on="benchmark_id")
        .group_by("benchmark_id")
        .agg(best=100 * (1 - pl.col("s_pri") / pl.col("U")).max())
    )
    b = (
        pl.read_parquet(OUT / "benchmarks.parquet")
        .join(best, on="benchmark_id", how="left", validate="1:1")
        .with_columns(
            name=pl.col("benchmark_id").str.strip_prefix("di:"),
            pinned=pl.col("phi_learned") >= LEARNED,
            above=pl.col("best") > pl.col("max_skill_hi"),  # beyond its 90% interval
        )
    )
    s.inputs += [OUT / "elpd.parquet", OUT / "benchmarks.parquet", CELLS, UNIFORM]
    s.metric("benchmarks", b.height)
    s.metric("plateaus_pinned_down", b.filter("pinned").height)
    s.metric("pinned_with_best_model_above_90", b.filter("pinned", "above").height)

    s.notes.append(
        "Pinned down: the plateau's posterior is at least 80% narrower than its prior. The other "
        "benchmarks' plateaus and slopes should not be read."
    )
    s.table(
        "benchmarks",
        "Each benchmark's plateau (Brier skill), the ones the data pin down first",
        b.sort("pinned", "max_skill", descending=[True, False]).select(
            Benchmark="name",
            **{
                "Pinned down": "pinned",
                "Plateau": "max_skill",
                "90% low": "max_skill_lo",
                "90% high": "max_skill_hi",
                "Best model": "best",
                "Slope, index": "alpha_index",
                "Slope, ceiling": "alpha_ceiling",
                "Held-out elpd gain": "elpd_diff",
            },
        ),
        {
            "Plateau": "{:.0f}",
            "90% low": "{:.0f}",
            "90% high": "{:.0f}",
            "Best model": "{:.0f}",
            "Slope, index": "{:.2f}",
            "Slope, ceiling": "{:.2f}",
            "Held-out elpd gain": "{:+.1f}",
        },
    )
    return s
