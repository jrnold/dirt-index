"""Experimental, archived: how index v0.1 handled the benchmarks the kit leaves out of its index.

No stage: it needs the v0.1 fit (39 benchmarks), and the cells and data/fits/index.nc now have
34. Its outputs, made at commit 884bf09, are in data/experimental/archive/kit_exclusions (DVC).
Kept as the record of how they were made; it won't reproduce them on the current cells.

    uv run --frozen --group experimental python -m dirt_experimental.kit_exclusions

The kit's 0.3 recipe (data/raw/kit/index-0.3.json, `not_in_index`) leaves out RouterBench, SGD,
MMLU, ARC-Easy, ARC-Challenge and SimpleBench. Our index v0.1 scores all but RouterBench. For
each benchmark this reports, from the fitted index (data/fits/index.nc):

- its share of the information about capability, overall and among the weakest, middle and
  strongest thirds of models (where on the capability scale it measures);
- its slope alpha, benchmark noise tau, and the capability at which it is half-way between the
  uniform guess and perfect;

and, from posterior-mode refits, how capability estimates change when SGD alone, or all five, are
left out. Writes {information,refits}.parquet in OUT (aggregates only).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import spearmanr

from dirt import model
from dirt.paths import persistent

OUT = Path("data/experimental/archive/kit_exclusions")
FIT = Path("data/fits/index.nc")
RECIPE = Path("data/raw/kit/index-0.3.json")


def excluded_names() -> dict[str, str]:
    """Kit name -> reason, for the benchmarks the kit's index leaves out."""
    r = json.loads(RECIPE.read_text())
    return {x["name"]: x.get("note", "No reason given.") for x in r["not_in_index"]}


def info_by_region(p: dict[str, np.ndarray], c: pl.DataFrame) -> pl.DataFrame:
    """Per benchmark: information share overall and within capability thirds, at posterior means."""
    m = {k: p[k].mean(0) for k in model.POST_VARS}
    j, b = c["j"].to_numpy(), c["b"].to_numpy()
    mu = model.sigmoid(m["c_bs"][b] - m["alpha_bs"][b] * m["theta"][j])
    m0 = m["Cref_bs"] / (2 * model.W_MAX)
    h = mu * (1 - mu) / (m0 * (1 - m0))[b]
    se = c["se_ss_pri"].to_numpy() * c["c_pri"].to_numpy() / model.W_MAX
    s2 = (se**2 + m["tau"][b] ** 2 * h) / 3
    cell = (m["alpha_bs"][b] * mu * (1 - mu)) ** 2 / s2
    th = m["theta"]
    third = np.digitize(th, np.quantile(th, [1 / 3, 2 / 3]))[j]
    B = len(m0)
    rows = {"b": np.arange(B), "info_all": np.bincount(b, cell, minlength=B)}
    for k, name in enumerate(("info_weak", "info_mid", "info_strong")):
        rows[name] = np.bincount(b[third == k], cell[third == k], minlength=B)
    df = pl.DataFrame(rows)
    df = df.with_columns([(pl.col(x) / pl.col(x).sum()).alias(x) for x in rows if x != "b"])
    # capability at which the expected Brier score is halfway from the uniform guess to perfect:
    # mu = m0 / 2  ->  c - alpha * theta = logit(m0 / 2)
    half = (m["c_bs"] - np.log((m0 / 2) / (1 - m0 / 2))) / m["alpha_bs"]
    return df.with_columns(
        alpha=pl.Series(m["alpha_bs"]),
        tau=pl.Series(m["tau"] / m0 / 2),  # noise relative to the uniform-guess score
        theta_half=pl.Series(half),
    )


def refit(c: pl.DataFrame, drop: list[int]) -> np.ndarray:
    """Posterior-mode capability with the benchmarks in drop left out (all models kept)."""
    keep = ~np.isin(c["b"].to_numpy(), drop)
    m = model.build(c, keep)
    point = model.find_map(m, model.start(c, keep))
    return np.asarray(point["theta"])


def compare(base: np.ndarray, other: np.ndarray) -> dict[str, float]:
    """How far a refit's capability estimates move from the base fit's."""
    rb = (-base).argsort().argsort()
    ro = (-other).argsort().argsort()
    top = 20
    return {
        "r": float(np.corrcoef(base, other)[0, 1]),
        "spearman": float(spearmanr(base, other).statistic),
        "mean_abs_rank_change": float(np.abs(rb - ro).mean()),
        "max_rank_change": int(np.abs(rb - ro).max()),
        "top20_overlap": len(set(np.where(rb < top)[0]) & set(np.where(ro < top)[0])) / top,
        "max_abs_theta_change": float(np.abs(base - other).max()),
    }


def main() -> None:
    """Report information by benchmark and the effect of leaving the kit's exclusions out."""
    c = model.load()
    p = model.post(FIT)
    names = (
        c.select("b", "benchmark_id")
        .unique()
        .sort("b")
        .with_columns(name=pl.col("benchmark_id").str.strip_prefix("di:"))
    )
    reasons = excluded_names()
    alias = {"SGD/SGD-X": "SGD"}
    tab = (
        info_by_region(p, c)
        .join(names, on="b")
        .with_columns(kit_excludes=pl.col("name").replace(alias).is_in(list(reasons)))
    )
    out = persistent(OUT)
    out.mkdir(parents=True, exist_ok=True)
    tab.write_parquet(out / "information.parquet")
    with pl.Config(tbl_rows=-1, float_precision=3, fmt_str_lengths=28, tbl_width_chars=200):
        print(
            tab.sort("info_all", descending=True).select(
                "name",
                "kit_excludes",
                "info_all",
                "info_weak",
                "info_mid",
                "info_strong",
                "alpha",
                "tau",
                "theta_half",
            )
        )
        print(
            tab.group_by("kit_excludes").agg(
                pl.len(), pl.col("info_all", "info_weak", "info_mid", "info_strong").sum()
            )
        )

    ex = tab.filter("kit_excludes")
    sgd = tab.filter(pl.col("name") == "SGD/SGD-X")["b"].to_list()
    base = refit(c, [])
    rows = []
    thetas = {"full": base}
    third = np.digitize(base, np.quantile(base, [1 / 3, 2 / 3]))
    for label, drop in (("drop SGD", sgd), ("drop all five", ex["b"].to_list())):
        th = refit(c, drop)
        thetas[label] = th
        rk = np.abs((-base).argsort().argsort() - (-th).argsort().argsort())
        by = {
            f"rank_change_{n}": float(rk[third == k].mean())
            for k, n in enumerate(("weak", "mid", "strong"))
        }
        rows.append({"refit": label, **compare(base, th), **by})
    pl.DataFrame(thetas).write_parquet(out / "refit_thetas.parquet")
    ref = pl.DataFrame(rows)
    full_mean = p["theta"].mean(0)
    print(
        f"posterior mean vs posterior-mode refit of the full data: r = "
        f"{np.corrcoef(full_mean, base)[0, 1]:.4f}"
    )
    with pl.Config(float_precision=3, tbl_width_chars=200):
        print(ref)
    ref.write_parquet(out / "refits.parquet")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
