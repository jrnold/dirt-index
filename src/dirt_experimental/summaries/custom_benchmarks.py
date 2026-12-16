"""Summary of JRN-700: ways to add BRIGHT, ToolRet, ChessBench and Habermas to the index."""

from pathlib import Path

import polars as pl

from dirt_experimental.summaries import num
from dirt_experimental.summary import Summary

TITLE = "Adding BRIGHT, ToolRet, ChessBench and Habermas"
ISSUE = "JRN-700"
OUT = Path("data/experimental/custom_benchmarks")
VARIANTS = ["none", "brier", "log", "brier_oh", "log_oh", "kit", "kit_c"]
FOUR = ["BRIGHT", "ToolRet", "ChessBench", "Habermas Machine"]
AREA = "Retrieval & classification"
PAIRS = [  # cell-level Spearman rows: (a, b, label)
    ("brier", "theta_none", "brier with capability (index without the four)"),
    ("log", "theta_none", "log with capability"),
    ("kit", "theta_none", "kit with capability"),
    ("brier", "log", "brier with log"),
    ("brier", "kit", "brier with kit"),
]


def build() -> Summary:
    """Read the custom-benchmark outputs."""
    s = Summary("custom_benchmarks", TITLE, ISSUE)
    s.upstream("custom-cells@", "custom-fit@", "custom-compare", "custom-diagnose")
    cmp = OUT / "compare"
    tables = ("models", "benchmarks", "areas", "holdout", "cell_corr", "reliability", "board")
    s.inputs += [cmp / f"{t}.parquet" for t in tables]
    h = pl.read_parquet(cmp / "holdout.parquet")
    for v in VARIANTS:
        d = OUT / v
        s.fit(f"{v} index", d / "index.nc", d / "index_summary.parquet")
        s.fit(f"{v} holdout", d / "holdout.nc", d / "holdout_summary.parquet")
        s.coverage(v, h.filter(variant=v)["covered"])

    m = pl.read_parquet(cmp / "models.parquet")
    base = m.filter(variant="none").select("model_id", theta0="theta", rank0="rank")
    mv = (
        m.join(base, on="model_id")
        .group_by("variant")
        .agg(
            r=pl.corr("theta", "theta0"),
            move=(pl.col("rank") - pl.col("rank0")).abs().max(),
            top10=((pl.col("rank") <= 10) & (pl.col("rank0") <= 10)).sum(),
        )
    )
    b = pl.read_parquet(cmp / "benchmarks.parquet").with_columns(
        name=pl.col("benchmark_id").str.strip_prefix("di:")
    )
    info = b.filter(pl.col("name").is_in(FOUR)).pivot("name", index="variant", values="info_share")
    area = pl.read_parquet(cmp / "areas.parquet").filter(area=AREA).select("variant", area="info")
    cov4 = h.filter("new").group_by("variant").agg(cov4=pl.col("covered").mean(), n4=pl.len())
    t = (
        mv.join(info, on="variant")
        .join(area, on="variant")
        .join(cov4, on="variant")
        .filter(pl.col("variant") != "none")
        .sort(pl.col("variant").replace_strict(VARIANTS, list(range(len(VARIANTS)))))
    )
    for r in t.iter_rows(named=True):
        s.metric(f"capability_r.{r['variant']}", r["r"])
        s.metric(f"max_rank_move.{r['variant']}", r["move"])
        s.metric(f"top10_kept.{r['variant']}", r["top10"])
    pct = "{:.2g}%"
    s.table(
        "variants",
        "Each way of scoring the four against the index without them (none)",
        t.select(
            Variant="variant",
            **{
                "Capability r with none": "r",
                "Largest rank move": "move",
                "Top 10 kept": "top10",
                **{n: pl.col(n) * 100 for n in FOUR},
                AREA: pl.col("area") * 100,
                f"Coverage, the four ({t['n4'][0]} cells)": "cov4",
            },
        ),
        {"Capability r with none": "{:.4f}", AREA: "{:.1f}%"}
        | dict.fromkeys(FOUR, pct)
        | {f"Coverage, the four ({t['n4'][0]} cells)": "{:.2f}"},
    )

    cc = pl.read_parquet(cmp / "cell_corr.parquet").with_columns(
        name=pl.col("benchmark_id").str.strip_prefix("di:")
    )
    rows = []
    for a, bb, label in PAIRS:
        row = {"": label}
        for n in FOUR:
            v = cc.filter(name=n, a=a, b=bb)["spearman"]
            row[n] = f"{v[0]:.2f}" if v.len() else ""
        rows.append(row)
    rel = pl.read_parquet(cmp / "reliability.parquet").with_columns(
        name=pl.col("benchmark_id").str.strip_prefix("di:")
    )
    row = {"": "split-half reliability, brier"}
    for n in FOUR:
        v = rel.filter(name=n, loss="brier")["split_half"]
        row[n] = f"{v[0]:.2f}" if v.len() else ""
    rows.append(row)
    s.table("cells", "Cell level (Spearman across models)", pl.DataFrame(rows))

    bd = pl.read_parquet(cmp / "board.parquet").select(
        Benchmark=pl.col("benchmark_id").str.strip_prefix("di:"),
        Metric="metric",
        Models="models",
        r="r",
        **{"Max difference": "max_abs_diff", "Share within 0.005": "share_within_0.005"},
    )
    s.table(
        "board",
        "Our kit-metric scores against the pinned board",
        bd,
        {"r": "{:.4f}", "Max difference": "{:.3f}", "Share within 0.005": "{:.3f}"},
    )
    s.metric("board_min_r", num(bd["r"].min()))
    return s
