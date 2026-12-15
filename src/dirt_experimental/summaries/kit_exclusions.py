"""Summary (archived): how index v0.1 handled the benchmarks the kit leaves out of its index.

Reads the archived outputs (data/experimental/archive/kit_exclusions, added with `dvc add`): they
came from the v0.1 fit with 39 benchmarks, which no longer exists.
"""

from pathlib import Path

import polars as pl

from dirt_experimental.summary import Summary

TITLE = "How index v0.1 handled the benchmarks the Decision Index leaves out (archived)"
ISSUE = None
OUT = Path("data/experimental/archive/kit_exclusions")


def build() -> Summary:
    """Read the archived kit-exclusion outputs."""
    s = Summary("kit_exclusions", TITLE, ISSUE)
    s.inputs += [OUT / "information.parquet", OUT / "refits.parquet"]
    s.notes.append("Archived: made at commit 884bf09 from the v0.1 fit, which can't be rebuilt.")
    info = (
        pl.read_parquet(OUT / "information.parquet")
        .filter("kit_excludes")
        .sort("info_all", descending=True)
    )
    pct = "{:.1f}%"
    s.table(
        "information",
        "Information about capability carried by the benchmarks the kit leaves out",
        info.select(
            Benchmark="name",
            **{
                "All models": pl.col("info_all") * 100,
                "Weakest third": pl.col("info_weak") * 100,
                "Middle third": pl.col("info_mid") * 100,
                "Strongest third": pl.col("info_strong") * 100,
                "α": "alpha",
                "τ": "tau",
            },
        ),
        {
            "All models": pct,
            "Weakest third": pct,
            "Middle third": pct,
            "Strongest third": pct,
            "α": "{:.2f}",
            "τ": "{:.3f}",
        },
    )
    r = pl.read_parquet(OUT / "refits.parquet")
    s.table(
        "refits",
        "Refits without them, against the full fit",
        r.select(
            Refit="refit",
            r="r",
            Spearman="spearman",
            **{
                "Mean rank move": "mean_abs_rank_change",
                "Max rank move": "max_rank_change",
                "Top 20 kept": "top20_overlap",
            },
        ),
        {"r": "{:.4f}", "Spearman": "{:.3f}", "Mean rank move": "{:.1f}"},
    )
    for row in r.iter_rows(named=True):
        key = row["refit"].replace(" ", "_")
        s.metric(f"{key}.spearman", row["spearman"])
        s.metric(f"{key}.mean_rank_move", row["mean_abs_rank_change"])
    s.metric("excluded_information_share", float(info["info_all"].sum()))
    return s
