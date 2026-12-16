"""Experimental: the index model with a ceiling for each benchmark (a benchmark-level 4PL).

    cd experimental
    dvc repro -s ceiling-fit@index -s ceiling-fit@holdout -s ceiling-compare

    M=dirt_experimental.ceiling
    uv run --group experimental python -m $M fit --out data/experimental/ceiling/fits/index --seed 1
    uv run --group experimental python -m $M compare

The index model fixes both ends of every benchmark's curve: as capability rises, the predicted
Brier score goes to 0, a perfect score. Where keys are noisy or a matter of taste, no model can
get there, and the index model has to explain the flattening with a shallower slope and more
benchmark noise. This model adds a floor to the scaled Brier score,

    mu_jb = F_b + (1 - F_b) sigmoid(c_b - alpha_b theta_j),   F_b = (C_b / W_MAX) phi_b,

where phi_b in (0, 1) is the best achievable Brier score as a share of the uniform guess's, so
the benchmark's maximum Brier skill is 1 - phi_b. logit phi_b = m + s z_b, pooled across
benchmarks, m ~ N(logit 0.08, 1.5), s ~ HalfNormal(1.5). Everything else is model.build: the
same priors, t3 noise and benchmark noise that shrinks near the bounds (h is unchanged, so the
noise does not shrink toward the floor).

Not part of the index. All 38 benchmarks and every model, as in the index fit, so `compare`
scores held-out cells with the same mask as the main pipeline's holdout fit (data/fits/holdout.nc,
seed 0, 10%) and compares the two directly.

Writes data/experimental/ceiling/: fits/{index,holdout}.nc (and _summary.parquet, _train.npy),
benchmarks.parquet (each benchmark's ceiling, slope and noise under both models, and its held-out
elpd difference) and elpd.parquet (the totals).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
import nutpie
import polars as pl
import pymc as pm
import pytensor.tensor as pt
from pytensor.graph.basic import Variable
from scipy.special import expit, logit, logsumexp
from scipy.stats import spearmanr

from dirt import model
from dirt.anchor import t3_trunc_logp as t3_np
from dirt.model import INTERCEPT_SD, W_MAX, bench_c, t3_trunc_logp
from dirt.paths import FITS, persistent

OUT = Path("data/experimental/ceiling")
PHI_MU, PHI_MU_SD, PHI_SD_SD = float(logit(0.08)), 1.5, 1.5


def build(c: pl.DataFrame, train: np.ndarray) -> pm.Model:
    """model.build with a floor F_b on each benchmark's scaled Brier score."""
    J, B = c["j"].n_unique(), c["b"].n_unique()
    t = c.filter(pl.Series(train))
    j, b = t["j"].to_numpy(), t["b"].to_numpy()
    C = bench_c(c)
    m = pm.Model()
    with m:
        z = pm.Normal("theta_z", 0.0, 1.0, shape=J)
        theta = pm.Deterministic("theta", (z - z.mean()) / z.std())
        log_a = pm.Normal("log_a_bs", 0.0, 1.5, shape=B)
        alpha = pm.Deterministic("alpha_bs", pm.math.exp(log_a))
        cc = pm.Normal("c_bs", logit(0.5 * C / W_MAX), INTERCEPT_SD, shape=B)
        pm.Deterministic("Cref_bs", pt.as_tensor(C))
        tau_mu = pm.Normal("log_tau_ss_mu", np.log(0.1), 1.0)
        tau_sd = pm.HalfNormal("log_tau_ss_sd", 1.0)
        log_tau_ss = tau_mu + tau_sd * pm.Normal("log_tau_ss_z", 0.0, 1.0, shape=B)
        tau = pm.Deterministic("tau", C / W_MAX * pm.math.exp(log_tau_ss))
        phi_m = pm.Normal("phi_m", PHI_MU, PHI_MU_SD)
        phi_s = pm.HalfNormal("phi_s", PHI_SD_SD)
        phi = pm.Deterministic(
            "phi", pm.math.sigmoid(phi_m + phi_s * pm.Normal("phi_z", 0, 1, shape=B))
        )
        floor = pm.Deterministic("floor_bs", pt.as_tensor(C / W_MAX) * phi)
        mu = floor[b] + (1 - floor[b]) * pm.math.sigmoid(cc[b] - alpha[b] * theta[j])
        se = t["se_ss_pri"].to_numpy() * t["c_pri"].to_numpy() / W_MAX
        m0 = C / (2 * W_MAX)
        h = mu * (1 - mu) / (m0 * (1 - m0))[b]
        s3 = pm.math.sqrt((se**2 + tau[b] ** 2 * h) / 3)
        pm.Potential("y", t3_trunc_logp(t["s_pri"].to_numpy() / W_MAX, mu, s3))
    return m


def sample(c: pl.DataFrame, train: np.ndarray, seed: int, draws: int, tune: int) -> Any:  # noqa: ANN401
    """NUTS from the posterior mode, 4 chains, as scripts/fit.py."""
    m = build(c, train)
    init0 = model.start(c, train) | {
        "phi_m": np.asarray(PHI_MU),
        "phi_s": np.asarray(0.5),
        "phi_z": np.zeros(len(bench_c(c))),
    }
    mp = model.find_map(m, init0)
    init: dict[str | Variable[Any, Any], np.ndarray | float | int] = {
        v.name: mp[v.name] for v in m.free_RVs
    }
    compiled = nutpie.compile_pymc_model(m, initial_points=init, jitter_rvs=set())
    return nutpie.sample(
        compiled,
        draws=draws,
        tune=tune,
        chains=4,
        seed=seed,
        adaptation="low_rank",
        progress_bar=False,
    )


def fit(a: argparse.Namespace) -> None:
    """Fit the ceiling model, all cells or with the main holdout's mask."""
    out = persistent(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    c = model.load()
    rng = np.random.default_rng(a.seed)
    train = rng.random(c.height) >= a.holdout  # as scripts/fit.py, so the masks match
    t0 = time.time()
    idata = sample(c, train, a.seed, a.draws, a.tune)
    idata.to_netcdf(f"{out}.nc")
    np.save(f"{out}_train.npy", train)
    div = int(idata.sample_stats["diverging"].sum())
    print(f"{out.name}: {time.time() - t0:.0f} s, divergences {div}")


def cell_logp(p: dict[str, np.ndarray], c: pl.DataFrame, mask: np.ndarray) -> np.ndarray:
    """Log density of each masked cell under each draw, (draws, cells); either model."""
    t = c.filter(pl.Series(mask))
    j, b = t["j"].to_numpy(), t["b"].to_numpy()
    mu = expit(p["c_bs"][:, b] - p["alpha_bs"][:, b] * p["theta"][:, j])
    if "floor_bs" in p:
        mu = p["floor_bs"][:, b] + (1 - p["floor_bs"][:, b]) * mu
    C = p["Cref_bs"][:, b]
    m0 = C / (2 * W_MAX)
    h = mu * (1 - mu) / (m0 * (1 - m0))
    se = t["se_ss_pri"].to_numpy() * t["c_pri"].to_numpy() / W_MAX
    s = np.sqrt((se**2 + p["tau"][:, b] ** 2 * h) / 3)
    return t3_np(t["s_pri"].to_numpy() / W_MAX, mu, s)


def prior_phi(n: int = 200_000, seed: int = 0) -> np.ndarray:
    """Draws of one benchmark's phi_b from the prior."""
    rng = np.random.default_rng(seed)
    m = rng.normal(PHI_MU, PHI_MU_SD, n)
    s = np.abs(rng.normal(0, PHI_SD_SD, n))
    return expit(m + s * rng.normal(0, 1, n))


def compare(a: argparse.Namespace) -> None:
    """Held-out elpd against the index model, and each benchmark's ceiling."""
    out = persistent(a.out_dir)
    c = model.load()
    benches = c.select("b", "benchmark_id").unique().sort("b")["benchmark_id"].to_list()
    base_h, ceil_h = FITS / "holdout.nc", out / "fits" / "holdout.nc"
    train = np.load(str(ceil_h).removesuffix(".nc") + "_train.npy")
    if not np.array_equal(train, np.load(FITS / "holdout_train.npy")):
        raise ValueError("the holdout masks differ; refit with the main holdout's seed and share")
    test = ~train
    lp0 = cell_logp(model.post(base_h), c, test)
    lp1 = cell_logp(model.post(ceil_h), c, test)
    lpd0 = logsumexp(lp0, axis=0) - np.log(lp0.shape[0])
    lpd1 = logsumexp(lp1, axis=0) - np.log(lp1.shape[0])
    d = lpd1 - lpd0
    tb = c.filter(pl.Series(test))["b"].to_numpy()
    totals = pl.DataFrame(
        [
            {
                "held_out": int(test.sum()),
                "elpd_index": float(lpd0.sum()),
                "elpd_ceiling": float(lpd1.sum()),
                "elpd_diff": float(d.sum()),
                "se": float(np.sqrt(len(d)) * d.std()),
            }
        ]
    )

    p0, p1 = model.post(FITS / "index.nc"), model.post(out / "fits" / "index.nc")
    pr = prior_phi()
    pr_w = np.subtract(*np.quantile(pr, [0.95, 0.05]))
    th0, th1 = p0["theta"].mean(0), p1["theta"].mean(0)
    rows = []
    for b, bid in enumerate(benches):
        phi = p1["phi"][:, b]
        lo, mid, hi = np.quantile(1 - phi, [0.05, 0.5, 0.95])
        rows.append(
            {
                "benchmark_id": bid,
                "max_skill": 100 * mid,
                "max_skill_lo": 100 * lo,
                "max_skill_hi": 100 * hi,
                # how much the data narrowed phi: 1 - posterior 90% width / prior 90% width
                "phi_learned": float(1 - np.subtract(*np.quantile(phi, [0.95, 0.05])) / pr_w),
                "alpha_index": float(np.median(p0["alpha_bs"][:, b])),
                "alpha_ceiling": float(np.median(p1["alpha_bs"][:, b])),
                "tau_index": float(np.median(p0["tau"][:, b] / p0["Cref_bs"][:, b] * W_MAX)),
                "tau_ceiling": float(np.median(p1["tau"][:, b] / p1["Cref_bs"][:, b] * W_MAX)),
                "held_out": int((tb == b).sum()),
                "elpd_diff": float(d[tb == b].sum()),
                "elpd_diff_se": float(np.sqrt((tb == b).sum()) * d[tb == b].std()),
            }
        )
    bench = pl.DataFrame(rows)
    rho = spearmanr(th0, th1).statistic
    top0, top1 = set(np.argsort(-th0)[:20]), set(np.argsort(-th1)[:20])
    totals = totals.with_columns(
        theta_spearman=pl.lit(float(rho)),
        top20_shared=pl.lit(len(top0 & top1)),
        phi_m=pl.lit(float(np.median(p1["phi_m"]))),
        phi_s=pl.lit(float(np.median(p1["phi_s"]))),
    )
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=220, float_precision=2):
        print(totals)
        print(bench.sort("max_skill"))
    totals.write_parquet(out / "elpd.parquet", compression="zstd")
    bench.write_parquet(out / "benchmarks.parquet", compression="zstd")


def main() -> None:
    """Fit or compare."""
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--out", type=Path, required=True, help="output path without extension")
    f.add_argument("--holdout", type=float, default=0.0)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--draws", type=int, default=1000)
    f.add_argument("--tune", type=int, default=1000)
    f.set_defaults(fn=fit)
    k = sub.add_parser("compare")
    k.add_argument("--out-dir", type=Path, default=OUT)
    k.set_defaults(fn=compare)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
