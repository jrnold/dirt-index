"""How well the single capability fits each capability domain.

    uv run python scripts/domain_fit.py [--draws 100]

For each of the five capability domains and each posterior draw, every model is placed twice on
that draw's fixed benchmark curves (the model's likelihood: truncated t3, noise shrinking near the
bounds, a flat prior on a grid of capability): once from its cells in the domain (theta_in) and once
from its cells in the other domains (theta_out). If one capability drives every domain, the two
differ only by noise. The same placements on cells simulated from the draw (its curves, noise and
capabilities) give that noise exactly, including each model's number of cells, so the observed
statistics are compared with their replicates (a posterior predictive check):

- r: Spearman correlation of theta_in and theta_out over the models with cells in both.
- spread: SD of theta_in - theta_out; a ratio above 1 to its replicate is capability specific to the
  domain that the single capability doesn't carry.
- per model, z = (observed gap - replicate mean) / replicate SD, averaged over draws.

Writes data/checks/domain_fit.parquet (per domain) and data/checks/domain_fit_models.parquet (per
model and domain).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import expit

from dirt import model
from dirt.anchor import t3_trunc_logp
from dirt.board import bench_areas
from dirt.model import W_MAX, post
from dirt.paths import CHECKS, FITS, persistent

GRID = np.linspace(-6.0, 5.0, 551)


def t3_trunc_draw(mu: np.ndarray, s: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Draws from t3(mu, s) truncated to [0, 1], by rejection."""
    out = np.full(mu.shape, np.nan)
    todo = np.ones(mu.shape, bool)
    while todo.any():
        y = mu[todo] + s[todo] * rng.standard_t(3, todo.sum())
        ok = (y >= 0) & (y <= 1)
        idx = np.flatnonzero(todo)[ok]
        out[idx] = y[ok]
        todo[idx] = False
    return out


def place(
    y: np.ndarray,
    b: np.ndarray,
    se: np.ndarray,
    pd: dict[str, np.ndarray],
    *,
    groups: np.ndarray,
    n: int,
) -> np.ndarray:
    """Capability of each (model, group) from its cells, on fixed curves.

    The likelihood's mode, (n,).
    """
    mu = expit(pd["c"][None, b] - pd["a"][None, b] * GRID[:, None])  # (grid, cells)
    g = mu * (1 - mu) / (pd["m0"] * (1 - pd["m0"]))[None, b]
    s = np.sqrt((se[None] ** 2 + pd["tau"][None, b] ** 2 * g) / 3)
    lp = t3_trunc_logp(y[None], mu, s)
    tot = np.zeros((len(GRID), n))
    np.add.at(tot.T, groups, lp.T)
    th = GRID[np.argmax(tot, axis=0)]
    th[np.bincount(groups, minlength=n) == 0] = np.nan
    return th


def main() -> None:  # noqa: PLR0915
    """Run the check and write the tables."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", type=Path, default=FITS / "index.nc")
    ap.add_argument("--out", type=Path, default=CHECKS / "domain_fit.parquet")
    ap.add_argument("--draws", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--selftest", action="store_true", help="observed cells replaced by one simulated set"
    )
    a = ap.parse_args()
    c = model.load()
    models = sorted(c["model_id"].unique())
    benches = sorted(c["benchmark_id"].unique())
    areas = np.array(bench_areas(benches))
    doms = sorted(set(areas))
    jj = c["model_id"].replace_strict({m: i for i, m in enumerate(models)}).to_numpy()
    bb = c["benchmark_id"].replace_strict({x: i for i, x in enumerate(benches)}).to_numpy()
    y = c["s_pri"].to_numpy() / W_MAX
    se = c["se_ss_pri"].to_numpy() * c["c_pri"].to_numpy() / W_MAX
    J, K = len(models), len(doms)

    p = post(a.fit)
    rng = np.random.default_rng(a.seed)
    if a.selftest:  # a world where one capability is exactly true: the ratios should be near 1
        d0 = len(p["theta"]) // 2
        C0 = p["Cref_bs"][d0]
        m00 = C0 / (2 * W_MAX)
        mu0 = expit(p["c_bs"][d0][bb] - p["alpha_bs"][d0][bb] * p["theta"][d0][jj])
        g0 = mu0 * (1 - mu0) / (m00 * (1 - m00))[bb]
        y = t3_trunc_draw(mu0, np.sqrt((se**2 + p["tau"][d0][bb] ** 2 * g0) / 3), rng)
    pick = np.linspace(0, len(p["theta"]) - 1, a.draws).round().astype(int)
    # gap[d, draw, model, (obs, rep)]: theta_in - theta_out, and the placements themselves
    gap = np.full((K, a.draws, J, 2), np.nan)
    tin = np.full((K, a.draws, J, 2), np.nan)
    tout = np.full((K, a.draws, J, 2), np.nan)
    for i, d in enumerate(pick):
        C = p["Cref_bs"][d]
        pd = {"c": p["c_bs"][d], "a": p["alpha_bs"][d], "tau": p["tau"][d], "m0": C / (2 * W_MAX)}
        mu = expit(pd["c"][bb] - pd["a"][bb] * p["theta"][d][jj])
        g = mu * (1 - mu) / (pd["m0"] * (1 - pd["m0"]))[bb]
        yrep = t3_trunc_draw(mu, np.sqrt((se**2 + pd["tau"][bb] ** 2 * g) / 3), rng)
        for k, dom in enumerate(doms):
            groups = jj * 2 + (areas[bb] == dom)  # 2 j: other domains, 2 j + 1: this one
            for r, yy in enumerate((y, yrep)):
                th = place(yy, bb, se, pd, groups=groups, n=2 * J).reshape(J, 2)
                gap[k, i, :, r] = th[:, 1] - th[:, 0]
                tin[k, i, :, r], tout[k, i, :, r] = th[:, 1], th[:, 0]
        if i % 10 == 0:
            print(f"draw {i + 1}/{a.draws}", flush=True)

    def spearman(x: np.ndarray, z: np.ndarray) -> float:
        ok = ~np.isnan(x) & ~np.isnan(z)
        rx, rz = np.argsort(np.argsort(x[ok])), np.argsort(np.argsort(z[ok]))
        return float(np.corrcoef(rx, rz)[0, 1])

    rows, mrows = [], []
    for k, dom in enumerate(doms):
        nb = int((areas == dom).sum())
        ok = ~np.isnan(gap[k, 0, :, 0])
        r_obs, r_rep = (
            np.array([spearman(tin[k, i, :, r], tout[k, i, :, r]) for i in range(a.draws)])
            for r in (0, 1)
        )
        sd_obs = np.nanstd(gap[k, :, :, 0], axis=1)
        sd_rep = np.nanstd(gap[k, :, :, 1], axis=1)
        mrep, srep = np.nanmean(gap[k, :, :, 1], axis=0), np.nanstd(gap[k, :, :, 1], axis=0)
        z = (np.nanmean(gap[k, :, :, 0], axis=0) - mrep) / srep
        rows.append(
            {
                "domain": dom,
                "benchmarks": nb,
                "models": int(ok.sum()),
                "r_obs": float(np.median(r_obs)),
                "r_rep": float(np.median(r_rep)),
                "r_rep_lo": float(np.percentile(r_rep, 5)),
                "r_rep_hi": float(np.percentile(r_rep, 95)),
                "p_r": float(np.mean(r_rep <= r_obs)),
                "spread_ratio": float(np.median(sd_obs / sd_rep)),
                "spread_ratio_lo": float(np.percentile(sd_obs / sd_rep, 5)),
                "spread_ratio_hi": float(np.percentile(sd_obs / sd_rep, 95)),
                "p_spread": float(np.mean(sd_rep >= sd_obs)),
                "share_abs_z_gt2": float(np.mean(np.abs(z[ok]) > 2)),
            }
        )
        mrows.extend(
            {
                "model_id": models[j],
                "domain": dom,
                "theta_in": float(np.nanmean(tin[k, :, j, 0])),
                "theta_out": float(np.nanmean(tout[k, :, j, 0])),
                "z": float(z[j]),
                "cells_in": int(((jj == j) & (areas[bb] == dom)).sum()),
            }
            for j in np.flatnonzero(ok)
        )
    out = pl.DataFrame(rows)
    with pl.Config(tbl_cols=-1, tbl_width_chars=200, fmt_str_lengths=30):
        print(out)
    base = persistent(a.out)
    base.parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(base, compression="zstd")
    pl.DataFrame(mrows).write_parquet(
        str(base).replace(".parquet", "_models.parquet"), compression="zstd"
    )
    print(f"wrote {base}")


if __name__ == "__main__":
    main()
