"""Summary: the index model with domain-specific capability or K factors, by held-out elpd.

The fits have no saved summaries, so their R-hat and ESS are computed here from the posteriors
(about a second each).
"""

import warnings
from pathlib import Path

import polars as pl

from dirt_experimental.summary import Summary

TITLE = "Index models with capability specific to each domain, or K factors"
ISSUE = None
OUT = Path("data/experimental/domain_factors")
MODELS = ["one", "testlet", "bifactor", "bifactor_r", "lkj", "nn2p", "nn3p"]
LABEL = {"one": "one skill"}  # elpd.parquet's names


def build() -> Summary:
    """Read the domain-factor outputs."""
    s = Summary("domain_factors", TITLE, ISSUE)
    s.upstream("fit-holdout@", "fit-index@", "compare-elpd")
    fits = OUT / "fits"
    with warnings.catch_warnings():  # R-hat of constants is NaN; the max skips them
        warnings.simplefilter("ignore", RuntimeWarning)
        for m in MODELS:
            s.fit(f"{m} index", fits / f"{m}_index.nc")
            s.fit(f"{m} holdout", fits / f"{m}_holdout.nc")
    cmp = OUT / "compare"
    s.inputs += [cmp / "elpd.parquet", cmp / "elpd_diffs.parquet"]
    e = pl.read_parquet(cmp / "elpd.parquet")
    d = pl.read_parquet(cmp / "elpd_diffs.parquet")
    base = LABEL["one"]
    t = (
        e.join(
            d.filter(versus=base).select("model", "elpd_diff", "se", "share_better"),
            on="model",
            how="left",
        )
        .sort("elpd", descending=True)
        .select(
            Model="model",
            **{
                "Held-out cells": "held_out",
                "elpd": "elpd",
                f"elpd − {base}": "elpd_diff",
                "SE": "se",
                "Share of cells better": "share_better",
                "RMSE": "rmse_mean_y",
                "elpd without ACOS": "elpd_no_acos",
            },
        )
    )
    s.table(
        "elpd",
        "Held-out elpd of each model (the same held-out cells for every model)",
        t,
        {
            "elpd": "{:.1f}",
            f"elpd − {base}": "{:.1f}",
            "SE": "{:.1f}",
            "Share of cells better": "{:.2f}",
            "RMSE": "{:.4f}",
            "elpd without ACOS": "{:.1f}",
        },
    )
    s.table(
        "elpd_diffs",
        "Pairwise elpd differences",
        d.select(
            Model="model",
            Versus="versus",
            **{"elpd difference": "elpd_diff", "SE": "se", "Share of cells better": "share_better"},
        ),
        {"elpd difference": "{:.1f}", "SE": "{:.1f}", "Share of cells better": "{:.2f}"},
    )
    best = t.row(0, named=True)
    s.metric("best_model", best["Model"])
    for r in e.iter_rows(named=True):
        s.metric(f"elpd.{r['model'].replace(' ', '_')}", r["elpd"])
    return s
