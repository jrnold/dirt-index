"""Summary: how many capabilities the benchmarks measure (parallel analysis, held-out rank)."""

from pathlib import Path

import polars as pl

from dirt_experimental.summaries import num
from dirt_experimental.summary import Summary

TITLE = "How many capabilities the index measures"
ISSUE = None
OUT = Path("data/experimental/dimensions")
SHOW = 5  # ranks in the table


def build() -> Summary:
    """Read the factor-analysis outputs."""
    s = Summary("dimensions", TITLE, ISSUE)
    s.upstream("model-meta", "dimensions")
    s.inputs += [OUT / "eigen.parquet", OUT / "cv_rank.parquet", OUT / "loadings_k3.parquet"]
    eig = pl.read_parquet(OUT / "eigen.parquet")
    cv = pl.read_parquet(OUT / "cv_rank.parquet")
    total = num(eig["eigen"].sum())
    t = (
        eig.join(cv.select("k", "heldout_mse"), on="k", how="left")
        .head(SHOW)
        .select(
            Rank="k",
            Eigenvalue="eigen",
            **{
                "Shuffled 95th pct.": "perm95",
                "Share of variance": pl.col("eigen") / total * 100,
                "Held-out MSE (z units)": "heldout_mse",
            },
        )
    )
    s.table(
        "ranks",
        "Parallel analysis and held-out rank",
        t,
        {
            "Eigenvalue": "{:.1f}",
            "Shuffled 95th pct.": "{:.1f}",
            "Share of variance": "{:.0f}%",
            "Held-out MSE (z units)": "{:.2f}",
        },
    )
    # parallel analysis keeps the leading factors whose eigenvalue beats the shuffled 95th pct.
    above = (eig["eigen"] > eig["perm95"]).to_list()
    keep = above.index(False) if False in above else len(above)
    best = cv.sort("heldout_mse").row(0, named=True)
    near = (
        cv.filter(pl.col("heldout_mse") <= best["heldout_mse"] + best["se"])["k"].sort().to_list()
    )
    s.metric("parallel_analysis_factors", keep)
    s.metric("cv_best_rank", best["k"])
    s.metric("cv_best_mse_se", best["se"])
    s.metric("cv_smallest_rank_within_1se", min(near))
    s.metric("first_factor_share", num(eig["eigen"][0]) / total)
    s.notes.append(
        f"Parallel analysis keeps {keep} factors. Held-out error is lowest at rank {best['k']}; "
        f"ranks within one SE ({best['se']:.3f}) of it: {', '.join(map(str, near))}."
    )
    return s
