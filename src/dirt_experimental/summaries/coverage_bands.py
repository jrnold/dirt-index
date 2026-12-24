"""Summary of interval coverage by score band (JRN-692)."""

import polars as pl

from dirt_experimental.coverage_bands import BANDS, OUT
from dirt_experimental.summary import Summary, num

TITLE = "Interval coverage by score band"
LABELS = {
    "observed_band": "Observed Brier skill",
    "predicted_band": "Predicted Brier skill",
    "third": "Third of models by capability",
}
ORDER = [*BANDS, "bottom", "middle", "top"]
SHOW = {
    "Covered": pl.col("coverage"),
    "Missed above": pl.col("above"),
    "Missed below": pl.col("below"),
    "Models missed": pl.col("models"),
    "Expected": pl.col("expected"),
    "Expected, 90% range": pl.format(
        "{} to {}", pl.col("expected_lo").round(1), pl.col("expected_hi").round(1)
    ),
}
FORMATS = dict.fromkeys(("Covered", "Missed above", "Missed below", "Expected"), "{:.1f}")


def build() -> Summary:
    """Read the coverage tables. Checks: the diagnostics hold and coverage matches the model's."""
    s = Summary("coverage_bands", TITLE, "JRN-692")
    s.upstream("coverage-bands")
    s.inputs += [OUT / "cells.parquet", OUT / "coverage.parquet"]
    d = pl.read_parquet(OUT / "cells.parquet")
    r = pl.read_parquet(OUT / "coverage.parquet")
    s.check("cells with Pareto k above 0.7", d.filter(pl.col("pareto_k") > 0.7).height, "==", 0)

    low = pl.col("coverage") < pl.col("expected_lo") - 1e-6
    at90 = r.filter(level=90)
    for by, label in LABELS.items():
        t = at90.filter(by=by)
        s.check(f"{label}: groups below the expected range (90%)", t.filter(low).height, "==", 0)
    bench = at90.filter(by="benchmark_id")
    s.check("benchmarks below the expected range (90%)", bench.filter(low).height, "==", 0)

    s.metric("cells", d.height)
    s.metric("coverage_90", 100 * num(d["pit"].is_between(0.05, 0.95).mean()))
    for by, groups in (
        ("observed_band", ("below 0", "97 and above")),
        ("predicted_band", ("below 0", "97 and above")),
        ("third", ("bottom", "top")),
    ):
        for g in groups:
            row = at90.filter(by=by, group=g)
            key = f"{by}.{g.replace(' ', '_')}"
            s.metric(f"{key}.covered", num(row["coverage"].item()))
            s.metric(f"{key}.expected", num(row["expected"].item()))

    rank = pl.col("group").replace_strict({g: i for i, g in enumerate(ORDER)})
    for by, label in LABELS.items():
        t = at90.filter(by=by).sort(rank)
        s.table(
            by,
            f"90% intervals by {label[0].lower() + label[1:]}, in % of cells",
            t.select(pl.col("group").alias(label), pl.col("cells").alias("Cells"), **SHOW),
            FORMATS,
        )
    wide = (
        r.filter(pl.col("by") != "benchmark_id")
        .sort(pl.col("by").replace_strict({b: i for i, b in enumerate(LABELS)}), rank, "level")
        .with_columns(
            cell=pl.format("{} ({})", pl.col("coverage").round(1), pl.col("expected").round(1))
        )
        .pivot(on="level", index=["by", "group"], values="cell", maintain_order=True)
        .with_columns(pl.col("by").replace_strict(LABELS))
        .rename({"by": "Grouping", "group": "Group"})
    )
    s.table("levels", "Coverage at each level, with the expected coverage in brackets", wide)
    s.table(
        "benchmarks",
        "90% intervals by benchmark, least covered first",
        bench.sort("coverage", "group").select(
            pl.col("group").str.strip_prefix("di:").alias("Benchmark"), **SHOW
        ),
        FORMATS,
    )
    return s
