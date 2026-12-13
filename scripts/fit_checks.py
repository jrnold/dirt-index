"""Sampling, predictive accuracy, calibration, and posterior predictive checks for the index fit.

    uv run python scripts/fit_checks.py [--fit data/fits/index.nc]

Computes the model-fit checks modeled on Epoch AI's Bayesian ECI evaluation:
1. Sampling diagnostics (R-hat, bulk & tail ESS, divergences, E-BFMI, max tree depth hits).
2. In-sample, PSIS-LOO, and 10%-holdout predictive accuracy (MedAE, MAE, RMSE, mean bias, CRPS)
   in Brier skill points and on the fitted [0, 1] Brier score scale, plus PSIS-LOO ELPD and
   Pareto k-hat diagnostics.
3. Predictive interval calibration at 50/80/90/95/99% and 90% coverage at the extremes
   (Brier skill >= 90 and <= 0).
4. Distributional checks: LOO-PIT KS statistic and mean, and posterior predictive p-values (PPP)
   for variance and interquartile range on y = BS / 2.

Writes data/checks/fit_checks.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, cast

import numpy as np
import polars as pl
import xarray as xr
from arviz_stats.base import array_stats
from arviz_stats.loo.loo import loo
from arviz_stats.sampling_diagnostics import bfmi
from scipy.stats import kstest

from dirt import model
from dirt.anchor import t3_trunc_logp
from dirt.model import W_MAX
from dirt.paths import CHECKS, FITS, persistent


def t3_cdf(x: np.ndarray) -> np.ndarray:
    """Closed-form CDF of a standard Student t distribution with 3 degrees of freedom."""
    u = x / np.sqrt(3.0)
    return 0.5 + (np.arctan(u) + u / (1.0 + u**2)) / np.pi


def cell_params(
    post: dict[str, np.ndarray], c: pl.DataFrame, mask: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Observed scores and draw-by-cell location and scale for the selected cells."""
    sub = c if mask is None else c.filter(pl.Series(mask))
    j = sub["j"].to_numpy()
    b = sub["b"].to_numpy()
    y = sub["s_pri"].to_numpy() / W_MAX
    ss_obs = 100.0 * sub["ss_pri"].to_numpy()
    c_obs = sub["c_pri"].to_numpy()
    se = sub["se_ss_pri"].to_numpy() * c_obs / W_MAX

    mu = 1.0 / (
        1.0 + np.exp(-(post["c_bs"][:, :, b] - post["alpha_bs"][:, :, b] * post["theta"][:, :, j]))
    )
    m0 = post["Cref_bs"][:, :, b] / (2.0 * W_MAX)
    h = mu * (1.0 - mu) / (m0 * (1.0 - m0))
    s3 = np.sqrt((se[None, None, :] ** 2 + post["tau"][:, :, b] ** 2 * h) / 3.0)
    return y, ss_obs, c_obs, mu, s3


def sample_t3_trunc(mu: np.ndarray, s3: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Draw one replicate per posterior draw and cell from t3(mu, s3) truncated to [0, 1]."""
    n_obs = mu.shape[-1]
    mu_f = np.ascontiguousarray(mu.reshape(-1, n_obs))
    s3_f = np.ascontiguousarray(s3.reshape(-1, n_obs))
    y_rep = np.empty_like(mu_f)
    todo = np.ones(mu_f.shape, dtype=bool)
    while todo.any():
        draw = mu_f[todo] + s3_f[todo] * rng.standard_t(3, int(todo.sum()))
        ok = (draw >= 0.0) & (draw <= 1.0)
        good = np.flatnonzero(todo)[ok]
        y_rep.flat[good] = draw[ok]
        todo.flat[good] = False
    if not np.all((y_rep >= 0.0) & (y_rep <= 1.0)):
        raise RuntimeError("truncated t3 draws fell outside [0, 1]")
    return y_rep


def crps_samples(samples: np.ndarray, obs: np.ndarray, weights: np.ndarray | None = None) -> float:
    """Mean continuous ranked probability score over observations from (draws, obs) samples."""
    n_draws, n_obs = samples.shape
    out = np.empty(n_obs)
    idx = np.arange(n_draws)
    for i in range(n_obs):
        x = samples[:, i]
        order = np.argsort(x)
        xs = x[order]
        if weights is None:
            term1 = float(np.mean(np.abs(xs - obs[i])))
            term2 = float(np.sum((2 * idx - n_draws + 1) * xs) / (n_draws * n_draws))
        else:
            ws = weights[order, i]
            cdf = np.cumsum(ws)
            term1 = float(np.sum(ws * np.abs(xs - obs[i])))
            term2 = float(np.sum(ws * xs * (2.0 * cdf - ws - 1.0)))
        out[i] = term1 - term2
    return float(out.mean())


def accuracy_metrics(
    rep: np.ndarray, obs: np.ndarray, weights: np.ndarray | None = None
) -> dict[str, float]:
    """Point and distributional prediction accuracy metrics (err = predicted - observed)."""
    pred = rep.mean(axis=0) if weights is None else (weights * rep).sum(axis=0)
    err = pred - obs
    return {
        "medae": float(np.median(np.abs(err))),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "bias": float(np.mean(err)),
        "crps": crps_samples(rep, obs, weights=weights),
    }


def coverage_from_pit(pit: np.ndarray, ss_obs: np.ndarray) -> dict[str, object]:
    """Empirical coverage at 50/80/90/95/99% and 90% boundary coverage from exact PIT values."""
    out: dict[str, object] = {}
    for lvl in (50, 80, 90, 95, 99):
        a = (100 - lvl) / 200.0
        out[str(lvl)] = 100.0 * float(np.mean((pit >= a) & (pit <= 1.0 - a)))
    for label, mask in (("near_perfect", ss_obs >= 90.0), ("below_uniform", ss_obs <= 0.0)):
        out[label] = {
            "cov90": 100.0 * float(np.mean((pit[mask] >= 0.05) & (pit[mask] <= 0.95)))
            if mask.any()
            else None,
            "n": int(mask.sum()),
        }
    return out


def exact_pit(y: np.ndarray, mu: np.ndarray, s3: np.ndarray) -> np.ndarray:
    """Exact draw-by-cell truncated-t3 CDF evaluated at y, shape (draws, obs)."""
    lo = t3_cdf(-mu / s3)
    hi = t3_cdf((1.0 - mu) / s3)
    cdf = (t3_cdf((y[None, None, :] - mu) / s3) - lo) / (hi - lo)
    return cdf.reshape(-1, len(y))


def sampling_diagnostics(dt: xr.DataTree, summary_path: Path) -> dict[str, object]:
    """Extract MCMC convergence and energy diagnostics from InferenceData and summary table."""
    ss = dt["sample_stats"].to_dataset()
    depth = np.asarray(ss["depth"])
    max_depth_hit = np.asarray(ss["maxdepth_reached"])
    diverging = np.asarray(ss["diverging"])

    bfmi_dt = cast("Any", bfmi(dt))
    bfmi_ds = (
        bfmi_dt["sample_stats"].to_dataset() if "sample_stats" in bfmi_dt else bfmi_dt.to_dataset()
    )
    bfmi_vals = [float(x) for x in np.asarray(bfmi_ds["energy"]).ravel()]

    summ = pl.read_parquet(summary_path)
    n_chains = int(depth.shape[0])
    n_draws = int(depth.shape[1])
    return {
        "n_chains": n_chains,
        "n_draws": n_draws,
        "n_total_draws": n_chains * n_draws,
        "divergences": int(diverging.sum()),
        "max_rhat": float(cast("float", summ["r_hat"].max())),
        "min_ess_bulk": float(cast("float", summ["ess_bulk"].min())),
        "min_ess_tail": float(cast("float", summ["ess_tail"].min())),
        "bfmi_min": min(bfmi_vals),
        "bfmi_max": max(bfmi_vals),
        "bfmi_chains": bfmi_vals,
        "max_treedepth_pct": 100.0 * float(max_depth_hit.mean()),
        "max_depth_seen": int(depth.max()),
    }


def psis_loo(
    dt_orig: xr.DataTree,
    y: np.ndarray,
    mu: np.ndarray,
    s3: np.ndarray,
) -> tuple[dict[str, object], np.ndarray]:
    """Compute PSIS-LOO ELPD, Pareto k diagnostics, and normalized weights (draws, obs)."""
    ll_y = t3_trunc_logp(y[None, None, :], mu, s3)
    post_ds = dt_orig["posterior"].to_dataset()
    dt = xr.DataTree.from_dict(
        {
            "posterior": post_ds,
            "log_likelihood": xr.Dataset({"y": (("chain", "draw", "obs"), ll_y)}),
        }
    )
    loo_res = cast("Any", loo(dt, pointwise=True))
    pk_loo = np.asarray(loo_res.pareto_k)

    n_total = ll_y.shape[0] * ll_y.shape[1]
    ess_ds = cast("xr.Dataset", cast("Any", post_ds).azstats.ess(method="mean"))
    reff = float(
        np.hstack([np.asarray(ess_ds[v]).ravel() for v in ess_ds.data_vars]).mean() / n_total
    )

    # arviz_stats psislw negates its input internally, so pass +log_lik (not -log_lik).
    ll_flat = ll_y.reshape(-1, len(y))
    log_w, pk_w = cast("Any", array_stats).psislw(ll_flat.T, r_eff=reff)
    if not np.allclose(pk_w, pk_loo, atol=1e-6):
        raise RuntimeError("psislw pareto_k mismatch against arviz_stats.loo")
    w_t = np.exp(log_w)
    if not np.allclose(w_t.sum(axis=1), 1.0, atol=1e-6):
        raise RuntimeError("PSIS-LOO importance weights do not sum to 1")

    n_obs = len(y)
    summary = {
        "elpd_total": float(loo_res.elpd),
        "elpd_se": float(loo_res.se),
        "elpd_per_obs": float(loo_res.elpd) / n_obs,
        "elpd_per_obs_se": float(loo_res.se) / n_obs,
        "p_loo": float(loo_res.p),
        "pareto_k_max": float(pk_loo.max()),
        "pareto_k_gt_05": int((pk_loo > 0.5).sum()),
        "pareto_k_gt_07": int((pk_loo > 0.7).sum()),
    }
    return summary, w_t.T


def holdout_checks(
    c: pl.DataFrame, holdout_fit: Path, rng: np.random.Generator
) -> tuple[int, dict[str, float], dict[str, float], dict[str, object], np.ndarray]:
    """Accuracy, calibration, and PIT on the held-out cells of the holdout fit."""
    train_path = Path(str(holdout_fit).removesuffix(".nc") + "_train.npy")
    test = ~np.load(train_path)
    post_h = model.draws(holdout_fit)
    y_t, ss_t, c_t, mu_h, s3_h = cell_params(post_h, c, mask=test)
    y_rep_h = sample_t3_trunc(mu_h, s3_h, rng)
    ss_rep_h = 100.0 * (1.0 - W_MAX * y_rep_h / c_t[None, :])
    pit_ho = exact_pit(y_t, mu_h, s3_h).mean(axis=0)
    return (
        int(test.sum()),
        accuracy_metrics(ss_rep_h, ss_t),
        accuracy_metrics(y_rep_h, y_t),
        coverage_from_pit(pit_ho, ss_t),
        pit_ho,
    )


def iqr(a: np.ndarray, axis: int = -1) -> np.ndarray:
    """Interquartile range along `axis`."""
    return np.percentile(a, 75, axis=axis) - np.percentile(a, 25, axis=axis)


def run_checks(
    fit_path: Path, summary_path: Path, holdout_fit: Path, seed: int
) -> dict[str, object]:
    """Compute all model checks and return a JSON-serializable summary."""
    c = model.load()
    dt_orig = xr.open_datatree(fit_path)
    post_ds = dt_orig["posterior"].to_dataset()
    post = {str(k): v.to_numpy() for k, v in post_ds.data_vars.items()}
    y, ss_obs, c_obs, mu, s3 = cell_params(post, c)

    sampling = sampling_diagnostics(dt_orig, summary_path)
    loo_summary, w_loo = psis_loo(dt_orig, y, mu, s3)

    rng = np.random.default_rng(seed)
    y_rep = sample_t3_trunc(mu, s3, rng)
    ss_rep = 100.0 * (1.0 - W_MAX * y_rep / c_obs[None, :])

    cdf_obs = exact_pit(y, mu, s3)
    pit_in = cdf_obs.mean(axis=0)
    pit_loo = (w_loo * cdf_obs).sum(axis=0)

    n_holdout, acc_ss_ho, acc_y_ho, cov_ho, pit_ho = holdout_checks(c, holdout_fit, rng)

    return {
        "n_cells": len(y),
        "n_holdout": n_holdout,
        "sampling": sampling,
        "psis_loo": loo_summary,
        "accuracy_ss": {
            "in_sample": accuracy_metrics(ss_rep, ss_obs),
            "psis_loo": accuracy_metrics(ss_rep, ss_obs, weights=w_loo),
            "holdout": acc_ss_ho,
        },
        "accuracy_y": {
            "in_sample": accuracy_metrics(y_rep, y),
            "psis_loo": accuracy_metrics(y_rep, y, weights=w_loo),
            "holdout": acc_y_ho,
        },
        "coverage": {
            "in_sample": coverage_from_pit(pit_in, ss_obs),
            "psis_loo": coverage_from_pit(pit_loo, ss_obs),
            "holdout": cov_ho,
        },
        "calibration": {
            "pit_loo_ks": float(kstest(pit_loo, "uniform").statistic),
            "pit_loo_mean": float(pit_loo.mean()),
            "pit_in_ks": float(kstest(pit_in, "uniform").statistic),
            "pit_in_mean": float(pit_in.mean()),
            "pit_ho_ks": float(kstest(pit_ho, "uniform").statistic),
            "pit_ho_mean": float(pit_ho.mean()),
            "ppp_var": float(np.mean(np.var(y_rep, axis=1) >= np.var(y))),
            "ppp_iqr": float(np.mean(iqr(y_rep, axis=1) >= iqr(y))),
        },
    }


def main() -> None:
    """Compute and write the fit checks JSON."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", type=Path, default=FITS / "index.nc")
    ap.add_argument("--fit-summary", type=Path, default=FITS / "index_summary.parquet")
    ap.add_argument("--holdout-fit", type=Path, default=FITS / "holdout.nc")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=CHECKS / "fit_checks.json")
    a = ap.parse_args()
    out = persistent(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    res = run_checks(a.fit, a.fit_summary, a.holdout_fit, a.seed)
    out.write_text(json.dumps(res, indent=2) + "\n")
    s = cast("dict[str, Any]", res["sampling"])
    loo_d = cast("dict[str, Any]", res["psis_loo"])
    cal = cast("dict[str, Any]", res["calibration"])
    cov_l = cast("dict[str, Any]", cast("dict[str, Any]", res["coverage"])["psis_loo"])
    acc_l = cast("dict[str, Any]", cast("dict[str, Any]", res["accuracy_ss"])["psis_loo"])
    print(
        f"sampling: div {s['divergences']}, max R-hat {s['max_rhat']:.3f}, "
        f"min bulk ESS {s['min_ess_bulk']:.0f}, min tail ESS {s['min_ess_tail']:.0f}, "
        f"BFMI {s['bfmi_min']:.2f}-{s['bfmi_max']:.2f}"
    )
    print(
        f"PSIS-LOO: ELPD/obs {loo_d['elpd_per_obs']:.3f} (SE {loo_d['elpd_per_obs_se']:.3f}), "
        f"max Pareto k {loo_d['pareto_k_max']:.3f} (>0.7: {loo_d['pareto_k_gt_07']}); "
        f"RMSE {acc_l['rmse']:.1f}, CRPS {acc_l['crps']:.1f}, 90% cov {cov_l['90']:.1f}%, "
        f"PIT KS {cal['pit_loo_ks']:.3f} (mean {cal['pit_loo_mean']:.3f})"
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
