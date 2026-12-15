"""The index's latent capability model (m2b3hp), its data, and posterior access.

Model (j a decision model, b a benchmark). A cell's observed score is its Brier score as a share
of the worst possible Brier score W = 2, y_jb = BS_jb / W in [0, 1]:

    y_jb ~ t3(mu_jb, s_jb) truncated to [0, 1]
    mu_jb = sigmoid(c_b - alpha_b theta_j)
    s_jb^2 = (se_jb^2 + tau_b^2 h_jb) / 3,   h_jb = mu_jb (1 - mu_jb) / (m_b (1 - m_b))

where se_jb is the cell's case-clustered standard error (on the same scale), C_b the benchmark's
uniform-guess Brier score, m_b = C_b / (2 W) the prior's average model, and tau_b the benchmark's
noise SD at that model; h_jb shrinks the noise near both bounds. With nu = 3 the scale is matched
so se_jb and tau_b are standard deviations, and the truncation has a closed-form CDF.

Priors: theta standardized within each draw (mean 0, SD 1 over models); log alpha_b ~ N(0, 1.5);
c_b ~ N(logit(C_b / (2 W)), 3); log(W tau_b / C_b) ~ N(m_tau, s_tau) pooled, m_tau ~ N(log 0.1, 1),
s_tau ~ HalfNormal(1).

Brier skill is measured against the uniform guess (1/K on every option): ss = 1 - BS / C_b.

BRIGHT, ToolRet, ChessBench and Habermas are scored with their own units and labels
(dirt.scoring.custom), and enter as the same y on [0, 1] with their uniform guess's y as C_b / W.
Each benchmark's scoring method is set in scoring.toml (dirt.scoring.methods); every method gives y
on [0, 1], so the curve and likelihood don't depend on it. With brier, the default, y is a Brier
score / 2:
for retrieval, of the probabilities that each candidate is relevant given how many are, as the
stated P(relevant) imply; for ChessBench, against the tied best moves; for Habermas, against the
share of resampled panels choosing each statement. The other families put the log loss (as 1 -
the geometric mean probability on the outcome) or the kit's metric (as 1 - metric) on the same
[0, 1] scale, so the curve and likelihood are unchanged.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pymc as pm
import pytensor.tensor as pt
import xarray as xr
from scipy.special import logit
from scipy.stats import norm
from scipy.stats import t as student_t

from dirt.paths import CELLS, UNIFORM

type Tensor = pt.TensorVariable[Any, Any]

W_MAX = 2.0  # worst possible Brier score (sum form, one-hot labels); every benchmark's floor is 0
INTERCEPT_SD = 3.0  # sd of the intercept prior on the logit scale


def to_uniform(c: pl.DataFrame, uniform: Path = UNIFORM) -> pl.DataFrame:
    """Re-reference Brier skill from the base rate to the uniform guess.

    With k = c_pri / U_b: ss = 1 - s / U_b, its SE scales by k, and the decomposition
    ss = dscn - mcbn still holds with dscn' = (1 - k) + k dscn and mcbn' = k mcbn, where 1 - k is
    the skill of knowing the base rate. The Brier score s_pri itself is unchanged, and the
    base-rate Brier score is kept as c_base_pri.
    """
    u = pl.read_parquet(uniform).select("benchmark_id", pl.col("U").alias("u_b"))
    k = pl.col("c_pri") / pl.col("u_b")
    return (
        c.join(u, on="benchmark_id", how="left", validate="m:1")
        .with_columns(
            ss_pri=1 - pl.col("s_pri") / pl.col("u_b"),
            se_ss_pri=pl.col("se_ss_pri") * k,
            dscn_pri=(1 - k) + k * pl.col("dscn_pri"),
            mcbn_pri=k * pl.col("mcbn_pri"),
            c_base_pri=pl.col("c_pri"),
        )
        .with_columns(c_pri=pl.col("u_b"))
        .drop("u_b")
    )


def load(cells: Path = CELLS, uniform: Path = UNIFORM) -> pl.DataFrame:
    """The cells against the uniform guess, with integer model (j) and benchmark (b) indexes."""
    c = to_uniform(pl.read_parquet(cells), uniform)
    models = sorted(c["model_id"].unique())
    benches = sorted(c["benchmark_id"].unique())
    return c.with_columns(
        j=pl.col("model_id").replace_strict({m: i for i, m in enumerate(models)}),
        b=pl.col("benchmark_id").replace_strict({x: i for i, x in enumerate(benches)}),
    ).sort("b", "j")


def bench_c(c: pl.DataFrame) -> np.ndarray:
    """Each benchmark's reference (uniform-guess) Brier score C_b, in b order."""
    return c.group_by("b").agg(pl.col("c_pri").mean()).sort("b")["c_pri"].to_numpy()


def t3_trunc_logp(y: np.ndarray, mu: Tensor, s: Tensor) -> Tensor:
    """Log density of a t3(mu, s) truncated to [0, 1], per observation."""

    def cdf(x: Tensor) -> Tensor:
        u = x / np.sqrt(3.0)
        return 0.5 + (pt.arctan(u) + u / (1 + u**2)) / np.pi

    z = (y - mu) / s
    logpdf = np.log(2 / (np.pi * np.sqrt(3.0))) - pt.log(s) - 2 * pt.log1p(z**2 / 3)
    return logpdf - pt.log(cdf((1 - mu) / s) - cdf(-mu / s))


def build(
    c: pl.DataFrame, train: np.ndarray | None = None, w: np.ndarray | None = None
) -> pm.Model:
    """The PyMC model on the training cells (all by default).

    w weights each cell's log likelihood (0 leaves a cell out; resampling counts per benchmark
    are passed as per-cell weights).
    """
    J, B = c["j"].n_unique(), c["b"].n_unique()
    if train is None:
        train = np.ones(c.height, bool)
    t = c.filter(pl.Series(train))
    j, b = t["j"].to_numpy(), t["b"].to_numpy()
    C = bench_c(c)
    m = pm.Model()
    with m:
        # Capability standardized within each draw fixes location and scale exactly.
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
        mu = pm.math.sigmoid(cc[b] - alpha[b] * theta[j])
        se = t["se_ss_pri"].to_numpy() * t["c_pri"].to_numpy() / W_MAX
        m0 = C / (2 * W_MAX)
        h = mu * (1 - mu) / (m0 * (1 - m0))[b]
        s3 = pm.math.sqrt((se**2 + tau[b] ** 2 * h) / 3)
        lp = t3_trunc_logp(t["s_pri"].to_numpy() / W_MAX, mu, s3)
        pm.Potential("y", lp if w is None else lp * w[train])
    return m


def start(c: pl.DataFrame, train: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Initial capability near the data: each model's mean rank-normal Brier skill, standardized.

    Random starts left chains in a worse local mode.
    """
    t = c if train is None else c.filter(pl.Series(train))
    z = (
        t.with_columns(
            z=((pl.col("ss_pri").rank().over("b") - 0.5) / pl.len().over("b")).map_batches(
                lambda s: pl.Series(norm.ppf(s.to_numpy()))
            )
        )
        .group_by("j")
        .agg(pl.col("z").mean())
        .sort("j")["z"]
        .to_numpy()
    )
    return {"theta_z": (z - z.mean()) / z.std()}


def find_map(m: pm.Model, init: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The posterior mode from init."""
    with m:
        point = pm.find_MAP(
            start=init,
            progressbar=False,
            maxeval=20000,
            jitter=False,
            return_inferencedata=False,
        )
    if not isinstance(point, dict):
        raise TypeError("find_MAP returned a DataTree; expected a point dict")
    return point


def draws(path: Path) -> dict[str, np.ndarray]:
    """Posterior arrays of a saved fit, (chain, draw, ...)."""
    node = xr.open_datatree(path)["posterior"]
    if not isinstance(node, xr.DataTree):
        raise TypeError(f"{path}: no posterior group")
    return {str(k): v.to_numpy() for k, v in node.to_dataset().data_vars.items()}


POST_VARS = ("theta", "c_bs", "alpha_bs", "tau", "Cref_bs")


def post(path: Path) -> dict[str, np.ndarray]:
    """Posterior arrays flattened over chains, (draws, ...)."""
    return {k: v.reshape(-1, *v.shape[2:]) for k, v in draws(path).items()}


def means(path: Path) -> dict[str, np.ndarray]:
    """Posterior means of the curve parameters and capabilities."""
    P = draws(path)
    return {v: P[v].mean(axis=(0, 1)) for v in POST_VARS}


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Logistic function."""
    return 1 / (1 + np.exp(-x))


def simulate(c: pl.DataFrame, m: dict[str, np.ndarray], rng: np.random.Generator) -> pl.DataFrame:
    """Cells drawn from the model at parameters m (posterior means), for recovery checks."""
    j, b = c["j"].to_numpy(), c["b"].to_numpy()
    C = m["Cref_bs"]
    mu = 1 / (1 + np.exp(-(m["c_bs"][b] - m["alpha_bs"][b] * m["theta"][j])))
    se = c["se_ss_pri"].to_numpy() * c["c_pri"].to_numpy() / W_MAX
    m0 = C / (2 * W_MAX)
    h = mu * (1 - mu) / (m0 * (1 - m0))[b]
    sd = np.sqrt((se**2 + m["tau"][b] ** 2 * h) / 3)
    lo, hi = student_t.cdf(-mu / sd, 3), student_t.cdf((1 - mu) / sd, 3)
    u = lo + (hi - lo) * rng.random(len(mu))
    y = np.clip(mu + sd * student_t.ppf(np.clip(u, 1e-12, 1 - 1e-12), 3), 1e-12, 1 - 1e-12)
    s = W_MAX * y
    return c.with_columns(s_pri=pl.Series(s), ss_pri=pl.Series(1 - s / c["c_pri"].to_numpy()))


def information(p: dict[str, np.ndarray], c: pl.DataFrame) -> np.ndarray:
    """Each benchmark's share of the information about capability, at the posterior means.

    Sum over the benchmark's cells of (d mu / d theta)^2 / s^2.
    """
    m = {k: p[k].mean(0) for k in POST_VARS}
    j, b = c["j"].to_numpy(), c["b"].to_numpy()
    mu = sigmoid(m["c_bs"][b] - m["alpha_bs"][b] * m["theta"][j])
    m0 = m["Cref_bs"] / (2 * W_MAX)
    h = mu * (1 - mu) / (m0 * (1 - m0))[b]
    se = c["se_ss_pri"].to_numpy() * c["c_pri"].to_numpy() / W_MAX
    s2 = (se**2 + m["tau"][b] ** 2 * h) / 3
    info = np.bincount(b, (m["alpha_bs"][b] * mu * (1 - mu)) ** 2 / s2, minlength=len(m0))
    return info / info.sum()
