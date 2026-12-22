"""Summary of the benchmark scorecard: can each benchmark rank the strongest models?"""

import polars as pl

from dirt.paths import CELLS
from dirt_experimental.scorecard import OUT
from dirt_experimental.summary import Summary, num

TITLE = "Benchmark scorecards: can each benchmark rank the strongest models?"


def build() -> Summary:
    """Read the scorecard's outputs. question_flags.parquet names questions, so it isn't read."""
    s = Summary("scorecard", TITLE)
    s.upstream("scorecard")
    s.inputs += [OUT / "scorecard.parquet", OUT / "pairs.parquet", CELLS]
    c = pl.read_parquet(OUT / "scorecard.parquet").with_columns(
        name=pl.col("benchmark_id").str.strip_prefix("di:")
    )
    pairs = pl.read_parquet(OUT / "pairs.parquet")

    # every index benchmark has one complete row, and every neighbouring pair is in pairs.parquet
    index = set(pl.read_parquet(CELLS, columns=["benchmark_id"])["benchmark_id"])
    s.check(
        "index benchmarks without a scorecard row, or the reverse",
        len(index ^ set(c["benchmark_id"])),
        "==",
        0,
    )
    s.check("repeated benchmarks", c.height - c["benchmark_id"].n_unique(), "==", 0)
    s.check(
        "neighbouring pairs missing",
        num((c["frontier"] - 1).sum()) - pairs.height,
        "==",
        0,
    )
    key = ["r_theta", "alpha_frontier", "mdd_over_gap", "pairs_separated", "model_share_top"]
    bad = c.select(pl.any_horizontal(~pl.col(k).is_finite().fill_null(value=False) for k in key))
    s.check("benchmarks with a missing headline value", num(bad.to_series().sum()), "==", 0)

    s.metric("benchmarks", c.height)
    s.metric("mdd_exceeds_gap", c.filter(pl.col("mdd_over_gap") > 1).height)
    s.metric("median_pairs_told_apart", num(c["pairs_separated"].median()))
    s.metric("reliability_above_0_9", c.filter(pl.col("alpha_frontier") > 0.9).height)
    s.metric(
        "spearman_capability_and_pairs",
        num(c.select(pl.corr("r_theta", "pairs_separated", method="spearman")).item()),
    )
    s.metric("skill_falls_with_capability", c.filter(pl.col("r_theta") < 0).height)

    s.table(
        "benchmarks",
        "Each benchmark among its strongest models, most neighbouring pairs told apart first",
        c.sort("pairs_separated", "name", descending=[True, False]).select(
            Benchmark="name",
            **{
                "Tracks capability (ρ)": "r_theta",
                "Reliability (α)": "alpha_frontier",
                "Detectable ÷ gap": "mdd_over_gap",
                "Pairs told apart": pl.col("pairs_separated") * 100,
                "Rank interval": "rank_width_median",
                "Information left at the top": pl.col("model_share_top") * 100,
            },
        ),
        {
            "Tracks capability (ρ)": "{:.2f}",
            "Reliability (α)": "{:.2f}",
            "Detectable ÷ gap": "{:.1f}",
            "Pairs told apart": "{:.0f}%",
            "Rank interval": "{:.1f}",
            "Information left at the top": "{:.0f}%",
        },
    )
    return s
