"""Do the index model's prediction intervals cover as often at the extremes as in the middle?

    python -m dirt_experimental.coverage_bands [--reps 200] [--seed 0]

Each cell's leave-one-out predictive distribution comes from the full fit by PSIS-LOO
(scripts/fit_checks.py), and the cell's PIT is where its score falls in it. Two ways to band the
cells give two different questions:

- By the observed score. This is how JRN-692 found undercoverage below 0 and near 100. A band
  picked by the outcome fills up with cells that landed far from their prediction, so coverage in
  the extreme bands is below nominal even for a perfect model. So each cell is also replaced by a
  draw from its own predictive distribution, `reps` times, and banded the same way: `expected` is
  the coverage a correct model would show, with a 90% range over the replicates.
- By the predicted score (the predictive mean). This selects nothing on the outcome, so a correct
  model's coverage is nominal in every band.

Replicates are drawn independently by cell. Real misses cluster in models, so the range is too
narrow; `models` says how many models a band's misses come from.

Writes data/experimental/coverage_bands/: cells.parquet (one row per cell: PIT, Pareto k, bands)
and coverage.parquet (one row per grouping, group and interval level).
"""

import argparse
import sys
from pathlib import Path
from typing import Any, cast

import numpy as np
import polars as pl
import xarray as xr
from arviz_stats.loo.loo import loo

from dirt import model
from dirt.anchor import t3_trunc_logp
from dirt.model import W_MAX
from dirt.paths import FITS, persistent

sys.path.insert(0, "scripts")
from fit_checks import (  # ty: ignore[import-not-found]
    cell_params,
    exact_pit,
    psis_loo,
    sample_t3_trunc,
    t3_cdf,
)

OUT = Path("data/experimental/coverage_bands")
LEVELS = (50, 80, 90, 95, 99)
EDGES = [0.0, 50.0, 90.0, 97.0]
BANDS = ["below 0", "0 to 50", "50 to 90", "90 to 97", "97 and above"]
N_REF = 1000  # draws standing in for each cell's weighted posterior when scoring replicates


def band(ss: np.ndarray) -> np.ndarray:
    """The index of each Brier skill's band in BANDS."""
    return np.digitize(ss, EDGES)


def replicates(
    mu: np.ndarray, s3: np.ndarray, w: np.ndarray, *, reps: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Scores drawn from each cell's leave-one-out predictive, and their PITs: (reps, cells)."""
    n = mu.shape[1]
    y, pit = np.empty((reps, n)), np.empty((reps, n))
    for i in range(n):
        idx = rng.choice(len(w), size=N_REF + reps, p=w[:, i] / w[:, i].sum())
        ref, own = idx[:N_REF], idx[N_REF:]
        y[:, i] = sample_t3_trunc(mu[own, i][:, None], s3[own, i][:, None], rng)[:, 0]
        m, s = mu[ref, i][:, None], s3[ref, i][:, None]
        lo, hi = t3_cdf(-m / s), t3_cdf((1 - m) / s)
        pit[:, i] = ((t3_cdf((y[:, i] - m) / s) - lo) / (hi - lo)).mean(0)
    return y, pit


def coverage(
    d: pl.DataFrame, by: str, rep_group: np.ndarray, rep_pit: np.ndarray
) -> list[dict[str, object]]:
    """Coverage in each group of `by`, against what the replicates show in the same group.

    rep_group holds the replicates' groups, in the same labels: (reps, cells).
    """
    out: list[dict[str, object]] = []
    groups, pit = d[by].to_numpy(), d["pit"].to_numpy()
    models = d["model_id"].to_numpy()
    for g in np.unique(groups):
        at, rep_at = groups == g, rep_group == g
        size = rep_at.sum(1)
        for level in LEVELS:
            a = (100 - level) / 200
            # y is error, so a low PIT is a skill above the interval
            above, below = at & (pit < a), at & (pit > 1 - a)
            inside = ((rep_pit >= a) & (rep_pit <= 1 - a) & rep_at).sum(1)
            per = 100 * inside[size > 0] / size[size > 0]
            out.append(
                {
                    "by": by,
                    "group": str(g),
                    "level": level,
                    "cells": int(at.sum()),
                    "coverage": 100 * (1 - (above.sum() + below.sum()) / at.sum()),
                    "above": 100 * above.sum() / at.sum(),
                    "below": 100 * below.sum() / at.sum(),
                    "models": len(set(models[above | below])),
                    "expected": 100 * inside.sum() / size.sum(),
                    "expected_lo": float(np.percentile(per, 5)),
                    "expected_hi": float(np.percentile(per, 95)),
                }
            )
    return out


def main() -> None:
    """Compute the PITs and the coverage tables."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = persistent(OUT)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    c = model.load()
    dt = xr.open_datatree(FITS / "index.nc")
    post = {str(k): v.to_numpy() for k, v in dt["posterior"].to_dataset().data_vars.items()}
    y, ss, c_obs, mu, s3 = cell_params(post, c)
    _, w = psis_loo(dt, y, mu, s3)
    pit = (w * exact_pit(y, mu, s3)).sum(0)
    mu, s3 = mu.reshape(-1, len(y)), s3.reshape(-1, len(y))
    k = pareto_k(dt, y, mu, s3)

    y_rep, pit_rep = replicates(mu, s3, w, reps=a.reps, rng=rng)
    ss_rep = 100 * (1 - W_MAX * y_rep / c_obs)
    pred = ss_rep.mean(0)
    names = np.array(BANDS)
    theta = post["theta"].mean((0, 1))
    third = np.array(["bottom", "middle", "top"])[
        np.digitize(theta, np.quantile(theta, [1 / 3, 2 / 3]))
    ]
    d = c.select("model_id", "benchmark_id").with_columns(
        brier_skill=pl.Series(ss),
        predicted=pl.Series(pred),
        pit=pl.Series(pit),
        pareto_k=pl.Series(k),
        observed_band=pl.Series(names[band(ss)]),
        predicted_band=pl.Series(names[band(pred)]),
        third=pl.Series(third[c["j"].to_numpy()]),
    )
    rows = coverage(d, "observed_band", names[band(ss_rep)], pit_rep)
    for by in ("predicted_band", "third", "benchmark_id"):
        g = d[by].to_numpy()
        rows += coverage(d, by, np.broadcast_to(g, pit_rep.shape), pit_rep)
    d.write_parquet(out / "cells.parquet", compression="zstd")
    pl.DataFrame(rows).write_parquet(out / "coverage.parquet", compression="zstd")
    print(pl.DataFrame(rows).filter(level=90))


def pareto_k(dt: xr.DataTree, y: np.ndarray, mu: np.ndarray, s3: np.ndarray) -> np.ndarray:
    """Each cell's Pareto k, as arviz computes it in fit_checks.psis_loo."""
    shape = (dt["posterior"].sizes["chain"], dt["posterior"].sizes["draw"], len(y))
    ll = t3_trunc_logp(y[None], mu, s3).reshape(shape)
    data = {
        "posterior": dt["posterior"].to_dataset(),
        "log_likelihood": xr.Dataset({"y": (("chain", "draw", "obs"), ll)}),
    }
    return np.asarray(cast("Any", loo(xr.DataTree.from_dict(data), pointwise=True)).pareto_k)


if __name__ == "__main__":
    main()
