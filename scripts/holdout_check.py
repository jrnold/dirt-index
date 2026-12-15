"""Score the held-out cells of a fit with a share of cells left out.

    uv run python scripts/holdout_check.py --fit data/fits/holdout.nc

Draws each held-out cell's posterior predictive Brier skill (every 4th draw) and reports the
median absolute error of the predictive median and the 90% predictive interval's coverage, with
and without ACOS (the benchmark with by far the largest noise). Writes data/checks/holdout.parquet,
one row per held-out cell.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import t as student_t

from dirt import model
from dirt.model import W_MAX, post
from dirt.paths import CHECKS, persistent

THIN = 4


def predictive(p: dict[str, np.ndarray], se: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Posterior predictive draws of every cell's Brier skill, (draws, models, benches)."""
    k = slice(None, None, THIN)
    C = p["Cref_bs"][k, None]
    th = p["theta"][:, :, None]
    e_mean = 1 / (1 + np.exp(-(p["c_bs"][:, None] - p["alpha_bs"][:, None] * th)))
    ss = 1 - W_MAX * e_mean / p["Cref_bs"][:, None]
    mu = np.clip((1 - ss[k]) * C / W_MAX, 1e-12, 1 - 1e-12)
    m0 = C / (2 * W_MAX)
    h = mu * (1 - mu) / (m0 * (1 - m0))
    sd = np.sqrt(((se[None] * C / W_MAX) ** 2 + p["tau"][k, None] ** 2 * h) / 3)
    lo, hi = student_t.cdf(-mu / sd, 3), student_t.cdf((1 - mu) / sd, 3)
    u = lo + (hi - lo) * rng.random(mu.shape)
    e = mu + sd * student_t.ppf(np.clip(u, 1e-12, 1 - 1e-12), 3)
    return 1 - W_MAX * e / C


def main() -> None:
    """Score and save."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=CHECKS / "holdout.parquet")
    ap.add_argument(
        "--cells", type=Path, default=None, help="a directory with cells and uniform_brier parquet"
    )
    a = ap.parse_args()
    out = persistent(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    c = (
        model.load()
        if a.cells is None
        else model.load(a.cells / "cells.parquet", a.cells / "uniform_brier.parquet")
    )
    J, B = c["j"].n_unique(), c["b"].n_unique()
    test = ~np.load(str(a.fit).removesuffix(".nc") + "_train.npy")
    p = post(a.fit)
    se, y = np.full((J, B), np.nan), np.full((J, B), np.nan)
    jj, bb = c["j"].to_numpy(), c["b"].to_numpy()
    se[jj, bb], y[jj, bb] = c["se_ss_pri"].to_numpy(), c["ss_pri"].to_numpy()
    pp = predictive(p, np.nan_to_num(se), np.random.default_rng(a.seed))
    tj, tb = jj[test], bb[test]
    ys = y[tj, tb]
    med = np.median(pp[:, tj, tb], axis=0)
    q5, q95 = np.percentile(pp[:, tj, tb], [5, 95], axis=0)
    tm = c.filter(pl.Series(test))
    res = pl.DataFrame(
        {
            "model_id": tm["model_id"],
            "benchmark_id": tm["benchmark_id"],
            "ss": ys,
            "pred_median": med,
            "pred_lo90": q5,
            "pred_hi90": q95,
        }
    )
    res.write_parquet(out, compression="zstd")
    err = ys - med
    cov = (ys >= q5) & (ys <= q95)
    keep = tm["benchmark_id"].to_numpy() != "di:ACOS"
    print(
        f"held out: {test.sum()} cells; median |err| {np.median(np.abs(err)):.4f}, RMSE "
        f"{np.sqrt(np.mean(err**2)):.3f} (without ACOS {np.sqrt(np.mean(err[keep] ** 2)):.3f}); "
        f"90% predictive coverage {cov.mean():.3f} (without ACOS {cov[keep].mean():.3f})"
    )


if __name__ == "__main__":
    main()
