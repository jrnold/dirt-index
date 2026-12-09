"""Exploratory: the index model with skill specific to each capability domain, or two factors.

    S=scripts/explore_domain_factors.py
    uv run python $S fit --model lkj --out data/explore/lkj_holdout --holdout 0.1 --seed 0
    uv run python $S fit --model lkj --out data/explore/lkj_index --seed 1
    uv run python $S compare
    uv run python $S compare-lkj --name lkj
    uv run python $S compare-nn2 --name nn2p

The models, all as model.build except for the curve (d(b) the benchmark's domain):

- testlet: mu_jb = sigmoid(c_b - alpha_b (theta_j + sigma_d u_{j,d(b)})), u_{.,d} standardized
  within each draw and sigma_d ~ HalfNormal(0.5). theta is the general skill.
- lkj: mu_jb = sigmoid(c_b - alpha_b theta_{j,d(b)}), a skill per domain, theta_j. ~ MVN(0, R)
  with R ~ LKJ(2) and unit SDs (the prior, not standardization, sets location and scale). The
  index is a fixed weighted average of the domain skills (equal or official weights), standardized.
- lkj2: lkj with centered log tau_b (fit with the low-rank mass matrix).
- nn2: mu_jb = sigmoid(c_b - lambda_b . theta_j), two factors, theta_j ~ MVN(0, R) with
  R ~ LKJ(2), lambda_bk >= 0 ~ HalfNormal(1.5). Two anchor benchmarks, chosen by a
  varimax-rotated SVD of the training cells, load on one factor only; that fixes the rotation.
  The index is the skill on a benchmark with the average loadings, lambda_bar . theta_j.
- nn2o: nn2 with orthogonal factors, standardized and Gram-Schmidt orthogonalized within draws.
- nn2p: nn2o with polar loadings lambda_b = r_b (cos phi_b, sin phi_b), phi_b in [0, pi/2], and
  centered log tau_b.

Not part of the pipeline.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import nutpie
import polars as pl
import pymc as pm
import pytensor.tensor as pt
from scipy.special import expit, logit, logsumexp
from scipy.stats import norm

from skill_index import board, model
from skill_index.anchor import t3_trunc_logp as t3_np
from skill_index.board import bench_areas
from skill_index.model import INTERCEPT_SD, W_MAX, bench_c, t3_trunc_logp
from skill_index.paths import FITS, KIT_SPEC, persistent

EXPLORE = Path("data/explore")


def domains(c: pl.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Each benchmark's domain index, in b order, and the domain names."""
    benches = c.group_by("b").agg(pl.col("benchmark_id").first()).sort("b")["benchmark_id"]
    areas = bench_areas(list(benches))
    names = sorted(set(areas))
    return np.array([names.index(a) for a in areas]), names


def build(c: pl.DataFrame, train: np.ndarray) -> pm.Model:
    """model.build with a domain deviation per model."""
    J, B = c["j"].n_unique(), c["b"].n_unique()
    dom, names = domains(c)
    D = len(names)
    t = c.filter(pl.Series(train))
    j, b = t["j"].to_numpy(), t["b"].to_numpy()
    C = bench_c(c)
    m = pm.Model()
    with m:
        z = pm.Normal("theta_z", 0.0, 1.0, shape=J)
        theta = pm.Deterministic("theta", (z - z.mean()) / z.std())
        uz = pm.Normal("u_z", 0.0, 1.0, shape=(J, D))
        u = pm.Deterministic("u", (uz - uz.mean(0)) / uz.std(0))
        sigma = pm.HalfNormal("sigma_dom", 0.5, shape=D)
        log_a = pm.Normal("log_a_bs", 0.0, 1.5, shape=B)
        alpha = pm.Deterministic("alpha_bs", pm.math.exp(log_a))
        cc = pm.Normal("c_bs", logit(0.5 * C / W_MAX), INTERCEPT_SD, shape=B)
        pm.Deterministic("Cref_bs", pt.as_tensor(C))
        tau_mu = pm.Normal("log_tau_ss_mu", np.log(0.1), 1.0)
        tau_sd = pm.HalfNormal("log_tau_ss_sd", 1.0)
        log_tau_ss = tau_mu + tau_sd * pm.Normal("log_tau_ss_z", 0.0, 1.0, shape=B)
        tau = pm.Deterministic("tau", C / W_MAX * pm.math.exp(log_tau_ss))
        db = dom[b]
        mu = pm.math.sigmoid(cc[b] - alpha[b] * (theta[j] + sigma[db] * u[j, db]))
        se = t["se_ss_pri"].to_numpy() * t["c_pri"].to_numpy() / W_MAX
        m0 = C / (2 * W_MAX)
        h = mu * (1 - mu) / (m0 * (1 - m0))[b]
        s3 = pm.math.sqrt((se**2 + tau[b] ** 2 * h) / 3)
        pm.Potential("y", t3_trunc_logp(t["s_pri"].to_numpy() / W_MAX, mu, s3))
    return m


def build_lkj(
    c: pl.DataFrame, train: np.ndarray, eta: float = 2.0, *, centered_tau: bool = False
) -> pm.Model:
    """model.build with a correlated skill per domain; each benchmark loads on its own domain.

    centered_tau: log tau_b ~ N(m, s) directly, as in nn2p (every benchmark has ~184 cells).
    """
    J, B = c["j"].n_unique(), c["b"].n_unique()
    dom, names = domains(c)
    D = len(names)
    t = c.filter(pl.Series(train))
    j, b = t["j"].to_numpy(), t["b"].to_numpy()
    C = bench_c(c)
    m = pm.Model()
    with m:
        L = pm.LKJCorr("chol_corr", n=D, eta=eta)
        pm.Deterministic("corr_dom", L @ L.T)
        z = pm.Normal("theta_z", 0.0, 1.0, shape=(J, D))
        # Not standardized within draws: that frees each domain's scale from z, and the joint
        # mode then shrinks z and loses R. The MVN(0, R) prior sets location and scale.
        theta = pm.Deterministic("theta_dom", z @ L.T)
        log_a = pm.Normal("log_a_bs", 0.0, 1.5, shape=B)
        alpha = pm.Deterministic("alpha_bs", pm.math.exp(log_a))
        cc = pm.Normal("c_bs", logit(0.5 * C / W_MAX), INTERCEPT_SD, shape=B)
        pm.Deterministic("Cref_bs", pt.as_tensor(C))
        tau_mu = pm.Normal("log_tau_ss_mu", np.log(0.1), 1.0)
        tau_sd = pm.HalfNormal("log_tau_ss_sd", 1.0)
        if centered_tau:
            log_tau_ss = pm.Normal("log_tau_ss", tau_mu, tau_sd, shape=B)
        else:
            log_tau_ss = tau_mu + tau_sd * pm.Normal("log_tau_ss_z", 0.0, 1.0, shape=B)
        tau = pm.Deterministic("tau", C / W_MAX * pm.math.exp(log_tau_ss))
        mu = pm.math.sigmoid(cc[b] - alpha[b] * theta[j, dom[b]])
        se = t["se_ss_pri"].to_numpy() * t["c_pri"].to_numpy() / W_MAX
        m0 = C / (2 * W_MAX)
        h = mu * (1 - mu) / (m0 * (1 - m0))[b]
        s3 = pm.math.sqrt((se**2 + tau[b] ** 2 * h) / 3)
        pm.Potential("y", t3_trunc_logp(t["s_pri"].to_numpy() / W_MAX, mu, s3))
    return m


def domain_z(c: pl.DataFrame, train: np.ndarray) -> np.ndarray:
    """Each model's mean rank-normal Brier skill within each domain, (models, domains)."""
    dom, _ = domains(c)
    t = c.filter(pl.Series(train)).with_columns(
        d=pl.col("b").replace_strict(dict(enumerate(dom.tolist()))),
        z=((pl.col("ss_pri").rank().over("b") - 0.5) / pl.len().over("b")).map_batches(
            lambda s: pl.Series(norm.ppf(s.to_numpy()))
        ),
    )
    zjd = np.zeros((c["j"].n_unique(), dom.max() + 1))
    g = t.group_by("j", "d").agg(pl.col("z").mean())
    zjd[g["j"].to_numpy(), g["d"].to_numpy()] = g["z"].to_numpy()
    return zjd


def start_lkj(c: pl.DataFrame, train: np.ndarray) -> dict[str, np.ndarray]:
    """Domain skills near the data; the correlation starts at the LKJ's default point."""
    zjd = domain_z(c, train)
    zjd = (zjd - zjd.mean(0)) / zjd.std(0)
    # z for an identity correlation; find_MAP moves both from there.
    return {"theta_z": zjd}


def rank_matrix(c: pl.DataFrame, train: np.ndarray) -> np.ndarray:
    """Rank-normal Brier skill, (models, benchmarks), missing cells at the benchmark mean 0."""
    t = c.filter(pl.Series(train)).with_columns(
        z=((pl.col("ss_pri").rank().over("b") - 0.5) / pl.len().over("b")).map_batches(
            lambda s: pl.Series(norm.ppf(s.to_numpy()))
        )
    )
    Z = np.zeros((c["j"].n_unique(), c["b"].n_unique()))
    Z[t["j"].to_numpy(), t["b"].to_numpy()] = t["z"].to_numpy()
    return Z


def varimax(L: np.ndarray, it: int = 200) -> np.ndarray:
    """Varimax rotation matrix of loadings L, (k, k)."""
    R = np.eye(L.shape[1])
    for _ in range(it):
        Lr = L @ R
        u, _, vt = np.linalg.svd(L.T @ (Lr**3 - Lr @ np.diag((Lr**2).sum(0)) / L.shape[0]))
        R = u @ vt
    return R


def svd2(c: pl.DataFrame, train: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Two varimax factors of the rank matrix: scores (J, 2), loadings (B, 2), anchor benchmarks.

    Factor 1 is the one the Knowledge & reasoning benchmarks load on most. Each anchor is, of the
    benchmarks loading at least half the most on its factor, the one with the smallest share of
    cross-loading.
    """
    Z = rank_matrix(c, train)
    U, S, Vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
    L = Vt[:2].T * S[:2] / np.sqrt(len(Z))
    R = varimax(L)
    L, F = L @ R, U[:, :2] @ R * np.sqrt(len(Z))
    sg = np.sign(L.sum(0))
    L, F = L * sg, F * sg
    dom, names = domains(c)
    know = dom == names.index("Knowledge & reasoning")
    if L[know, 0].mean() < L[know, 1].mean():
        L, F = L[:, ::-1], F[:, ::-1]
    anchors = []
    for k in range(2):
        own, other = L[:, k], np.abs(L[:, 1 - k])
        ratio = np.where(own >= 0.5 * own.max(), other / np.maximum(own, 1e-9), np.inf)
        anchors.append(int(np.argmin(ratio)))
    return F / F.std(0), L, anchors


def build_nn2(
    c: pl.DataFrame,
    train: np.ndarray,
    eta: float = 2.0,
    *,
    orthogonal: bool = False,
    polar: bool = False,
) -> pm.Model:
    """Two factors (correlated, or independent if orthogonal), non-negative loadings, anchors.

    polar (implies orthogonal): lambda_b = r_b (cos phi_b, sin phi_b), log r_b ~ N(0, 1.5) as
    log alpha_b, phi_b / (pi / 2) ~ Beta(1.2, 1.2), the anchors at phi = 0 and pi / 2; and the
    noise SDs centered, log tau_b ~ N(m, s), since every benchmark has ~184 cells.
    """
    orthogonal = orthogonal or polar
    J, B = c["j"].n_unique(), c["b"].n_unique()
    _, _, (a1, a2) = svd2(c, train)
    t = c.filter(pl.Series(train))
    j, b = t["j"].to_numpy(), t["b"].to_numpy()
    C = bench_c(c)
    mask = np.ones((B, 2))
    mask[a1, 1] = mask[a2, 0] = 0.0
    m = pm.Model()
    with m:
        z = pm.Normal("theta_z", 0.0, 1.0, shape=(J, 2))
        if orthogonal:
            # Exact within each draw, as model.build does for theta: factor 1 standardized, factor
            # 2 the standardized part of z_2 uncorrelated with it (Gram-Schmidt). With only the
            # prior fixing them, chains drifted along a location ridge traded against c_b.
            pm.Deterministic("corr_f", pt.eye(2))
            f1 = (z[:, 0] - z[:, 0].mean()) / z[:, 0].std()
            r = z[:, 1] - z[:, 1].mean()
            r = r - (r * f1).mean() * f1
            theta = pm.Deterministic("theta_f", pt.stack([f1, r / r.std()], axis=1))
        else:
            L = pm.LKJCorr("chol_corr", n=2, eta=eta)
            pm.Deterministic("corr_f", L @ L.T)
            theta = pm.Deterministic("theta_f", z @ L.T)
        if polar:
            free = np.setdiff1d(np.arange(B), [a1, a2])
            r = pm.Deterministic("r_bs", pm.math.exp(pm.Normal("log_r_bs", 0.0, 1.5, shape=B)))
            phi_u = pm.Beta("phi_u", 1.2, 1.2, shape=len(free))
            phi = pt.set_subtensor(pt.zeros(B)[free], phi_u * np.pi / 2)
            phi = pm.Deterministic("phi_bs", pt.set_subtensor(phi[a2], np.pi / 2))
            lam = pm.Deterministic("lam", r[:, None] * pt.stack([pt.cos(phi), pt.sin(phi)], 1))
        else:
            lam = pm.Deterministic("lam", pm.HalfNormal("lam_raw", 1.5, shape=(B, 2)) * mask)
        cc = pm.Normal("c_bs", logit(0.5 * C / W_MAX), INTERCEPT_SD, shape=B)
        pm.Deterministic("Cref_bs", pt.as_tensor(C))
        tau_mu = pm.Normal("log_tau_ss_mu", np.log(0.1), 1.0)
        tau_sd = pm.HalfNormal("log_tau_ss_sd", 1.0)
        if polar:
            log_tau_ss = pm.Normal("log_tau_ss", tau_mu, tau_sd, shape=B)
        else:
            log_tau_ss = tau_mu + tau_sd * pm.Normal("log_tau_ss_z", 0.0, 1.0, shape=B)
        tau = pm.Deterministic("tau", C / W_MAX * pm.math.exp(log_tau_ss))
        mu = pm.math.sigmoid(cc[b] - (lam[b] * theta[j]).sum(-1))
        se = t["se_ss_pri"].to_numpy() * t["c_pri"].to_numpy() / W_MAX
        m0 = C / (2 * W_MAX)
        h = mu * (1 - mu) / (m0 * (1 - m0))[b]
        s3 = pm.math.sqrt((se**2 + tau[b] ** 2 * h) / 3)
        pm.Potential("y", t3_trunc_logp(t["s_pri"].to_numpy() / W_MAX, mu, s3))
    return m


def start_nn2(c: pl.DataFrame, train: np.ndarray) -> dict[str, np.ndarray]:
    """Scores and loadings from the varimax SVD; masked and negative loadings start small."""
    F, Lv, (a1, a2) = svd2(c, train)
    print(
        f"anchors: factor 1 {c.filter(pl.col('b') == a1)['benchmark_id'][0]}, "
        f"factor 2 {c.filter(pl.col('b') == a2)['benchmark_id'][0]}"
    )
    lam = np.clip(Lv, 0.05, None)
    return {"theta_z": F, "lam_raw": lam}


def start_nn2p(c: pl.DataFrame, train: np.ndarray) -> dict[str, np.ndarray]:
    """start_nn2 in polar form: lengths and angles of the varimax loadings, off the bounds."""
    F, Lv, (a1, a2) = svd2(c, train)
    print(
        f"anchors: factor 1 {c.filter(pl.col('b') == a1)['benchmark_id'][0]}, "
        f"factor 2 {c.filter(pl.col('b') == a2)['benchmark_id'][0]}"
    )
    Lc = np.clip(Lv, 0.0, None)
    r = np.maximum(np.hypot(Lc[:, 0], Lc[:, 1]), 0.05)
    u = np.clip(np.arctan2(Lc[:, 1], Lc[:, 0]) / (np.pi / 2), 0.02, 0.98)
    free = np.setdiff1d(np.arange(len(r)), [a1, a2])
    return {"theta_z": F, "log_r_bs": np.log(r), "phi_u": u[free]}


def official_weights(names: list[str]) -> np.ndarray:
    """The kit's fixed domain weights, in names order, summing to 1."""
    fixed = json.loads(KIT_SPEC.read_text())["area_sizing"]["fixed"]
    w = {label: fixed[aid] for aid, label in board.AREA_LABEL.items()}
    x = np.array([w[n] for n in names], float)
    return x / x.sum()


def composite(theta_dom: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted average of domain skills, standardized within each draw, (draws, models)."""
    x = theta_dom @ w
    return (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True)


def start(c: pl.DataFrame, train: np.ndarray) -> dict[str, np.ndarray]:
    """model.start for theta; u from each model's mean rank-normal skill within the domain."""
    dom, _ = domains(c)
    t = c.filter(pl.Series(train)).with_columns(
        d=pl.col("b").replace_strict(dict(enumerate(dom.tolist()))),
        z=((pl.col("ss_pri").rank().over("b") - 0.5) / pl.len().over("b")).map_batches(
            lambda s: pl.Series(norm.ppf(s.to_numpy()))
        ),
    )
    J, D = c["j"].n_unique(), dom.max() + 1
    zjd = np.zeros((J, D))
    g = t.group_by("j", "d").agg(pl.col("z").mean())
    zjd[g["j"].to_numpy(), g["d"].to_numpy()] = g["z"].to_numpy()
    dev = zjd - zjd.mean(1, keepdims=True)
    dev = (dev - dev.mean(0)) / dev.std(0)
    return {**model.start(c, train), "u_z": dev}


def fit(a: argparse.Namespace) -> None:
    """Sample and save, like scripts/fit.py."""
    out = persistent(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    c = model.load()
    train = np.random.default_rng(a.seed).random(c.height) >= a.holdout
    builder, starter = {
        "testlet": (build, start),
        "lkj": (build_lkj, start_lkj),
        "lkj2": (lambda c, t: build_lkj(c, t, centered_tau=True), start_lkj),
        "nn2": (build_nn2, start_nn2),
        "nn2o": (lambda c, t: build_nn2(c, t, orthogonal=True), start_nn2),
        "nn2p": (lambda c, t: build_nn2(c, t, polar=True), start_nn2p),
    }[a.model]
    m = builder(c, train)
    mp = model.find_map(m, starter(c, train))
    init: dict[Any, Any] = {v.name: mp[v.name] for v in m.free_RVs}
    t0 = time.time()
    compiled = nutpie.compile_pymc_model(m, initial_points=init, jitter_rvs=set())
    idata = nutpie.sample(
        compiled,
        draws=a.draws,
        tune=a.tune,
        chains=4,
        seed=a.seed,
        adaptation=a.adaptation,
        progress_bar=False,
    )
    idata.to_netcdf(f"{out}.nc")
    np.save(f"{out}_train.npy", train)
    from arviz_stats.summary import summary  # noqa: PLC0415

    keep = [v for v in idata.posterior.data_vars if not v.endswith("_z")]
    s = summary(idata, var_names=keep)
    div = int(idata.sample_stats["diverging"].sum())
    print(
        f"{out.name}: {time.time() - t0:.0f} s, divergences {div}, "
        f"max R-hat {float(s['r_hat'].max()):.3f}, min bulk ESS {float(s['ess_bulk'].min()):.0f}"
    )
    print(s.loc[[i for i in s.index if i.startswith(("sigma_dom", "corr_dom", "corr_f"))]])


def cell_logp(
    p: dict[str, np.ndarray], c: pl.DataFrame, mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Log density of each masked cell under each draw, (draws, cells); handles every model."""
    dom, _ = domains(c)
    t = c.filter(pl.Series(mask))
    j, b = t["j"].to_numpy(), t["b"].to_numpy()
    if "lam" in p:
        eta = (p["lam"][:, b] * p["theta_f"][:, j]).sum(-1)
    else:
        th = p["theta_dom"][:, j, dom[b]] if "theta_dom" in p else p["theta"][:, j]
        if "sigma_dom" in p:
            th = th + p["sigma_dom"][:, dom[b]] * p["u"][:, j, dom[b]]
        eta = p["alpha_bs"][:, b] * th
    mu = expit(p["c_bs"][:, b] - eta)
    C = p["Cref_bs"][:, b]
    m0 = C / (2 * W_MAX)
    h = mu * (1 - mu) / (m0 * (1 - m0))
    se = t["se_ss_pri"].to_numpy() * t["c_pri"].to_numpy() / W_MAX
    s = np.sqrt((se**2 + p["tau"][:, b] ** 2 * h) / 3)
    lp = t3_np(t["s_pri"].to_numpy() / W_MAX, mu, s)
    return lp, mu


def compare(args: argparse.Namespace) -> None:  # noqa: ARG001
    """Held-out cells under both models, and the full fits side by side."""
    c = model.load()
    _, names = domains(c)
    acos = c["benchmark_id"].to_numpy() == "di:ACOS"
    rows: list[dict[str, Any]] = []
    for name, path in (
        ("one skill", FITS / "holdout.nc"),
        ("testlet", EXPLORE / "domain_holdout.nc"),
        ("lkj", EXPLORE / "lkj_holdout.nc"),
        ("lkj2", EXPLORE / "lkj2_holdout.nc"),
        ("nn2", EXPLORE / "nn2_holdout.nc"),
        ("nn2o", EXPLORE / "nn2o_holdout.nc"),
        ("nn2p", EXPLORE / "nn2p_holdout.nc"),
    ):
        if not path.exists():
            continue
        test = ~np.load(str(path).removesuffix(".nc") + "_train.npy")
        p = model.post(path)
        lp, mu = cell_logp(p, c, test)
        lpd = logsumexp(lp, axis=0) - np.log(lp.shape[0])
        y = c.filter(pl.Series(test))["s_pri"].to_numpy() / W_MAX
        err = y - np.median(mu, 0)
        keep = ~acos[test]
        rows.append(
            {
                "model": name,
                "held_out": int(test.sum()),
                "elpd": float(lpd.sum()),
                "elpd_no_acos": float(lpd[keep].sum()),
                "rmse_mean_y": float(np.sqrt(np.mean(err**2))),
                "rmse_mean_y_no_acos": float(np.sqrt(np.mean(err[keep] ** 2))),
                "_lpd": lpd,
            }
        )
    for r in rows[1:]:
        d = r["_lpd"] - rows[0]["_lpd"]
        print(
            f"held-out elpd difference ({r['model']} - one skill): {d.sum():.1f} "
            f"(SE {np.sqrt(len(d)) * d.std():.1f}); per cell positive share {np.mean(d > 0):.2f}"
        )
    if len(rows) == 3:
        d = rows[2]["_lpd"] - rows[1]["_lpd"]
        print(
            f"held-out elpd difference (lkj - testlet): {d.sum():.1f} (SE "
            f"{np.sqrt(len(d)) * d.std():.1f})"
        )
    for r in rows:
        r.pop("_lpd")
    with pl.Config(tbl_cols=-1, tbl_width_chars=200):
        print(pl.DataFrame(rows))

    full = EXPLORE / "domain_index.nc"
    if full.exists():
        p0, p1 = model.post(FITS / "index.nc"), model.post(full)
        t0, t1 = p0["theta"].mean(0), p1["theta"].mean(0)
        r0 = np.argsort(np.argsort(-t0))
        r1 = np.argsort(np.argsort(-t1))
        print(
            f"general skill vs current skill: Pearson {np.corrcoef(t0, t1)[0, 1]:.4f}, "
            f"Spearman {np.corrcoef(r0, r1)[0, 1]:.4f}, max rank move {np.abs(r0 - r1).max()}, "
            f"median rank move {np.median(np.abs(r0 - r1)):.0f}"
        )
        print(
            "posterior SD of skill, median over models: "
            f"one {np.median(p0['theta'].std(0)):.3f}, domain {np.median(p1['theta'].std(0)):.3f}"
        )
        sig = p1["sigma_dom"]
        for k, n in enumerate(names):
            lo, md, hi = np.percentile(sig[:, k], [5, 50, 95])
            print(f"  sigma[{n}]: {md:.3f} ({lo:.3f}, {hi:.3f})")
        ratio = p1["tau"].mean(0) / p0["tau"].mean(0)
        print(
            f"tau_b ratio domain/one: median {np.median(ratio):.3f}, "
            f"range {ratio.min():.3f} to {ratio.max():.3f}"
        )
        models = c.group_by("j").agg(pl.col("model_id").first()).sort("j")["model_id"].to_list()
        mv = r1 - r0
        for i in np.argsort(-np.abs(mv))[:8]:
            print(f"  {models[i]}: rank {r0[i] + 1} -> {r1[i] + 1}")
        um = p1["u"].mean(0) * sig.mean(0)  # domain deviation in skill units
        corr = np.corrcoef(um.T)
        print("correlation of domain deviations across models:")
        print(pl.DataFrame(corr.round(2), schema=[n[:12] for n in names]))
        out = persistent(EXPLORE / "domain_compare_models.parquet")
        pl.DataFrame(
            {
                "model_id": models,
                "theta_one": t0,
                "theta_general": t1,
                "rank_one": r0 + 1,
                "rank_general": r1 + 1,
                **{f"dev_{n}": um[:, k] for k, n in enumerate(names)},
            }
        ).write_parquet(out, compression="zstd")
        print(f"wrote {out}")


def compare_lkj(args: argparse.Namespace) -> None:
    """The full LKJ fit beside the current one-skill fit."""
    c = model.load()
    _, names = domains(c)
    p0, p1 = model.post(FITS / "index.nc"), model.post(EXPLORE / f"{args.name}_index.nc")
    td = p1["theta_dom"]
    R = p1["corr_dom"]
    S = np.stack([np.corrcoef(td[k].T) for k in range(len(td))])
    short = [n.split(" ")[0] for n in names]
    print("domain-skill correlation, posterior median (lower: prior R; upper: across models):")
    med_r, med_s = np.median(R, 0), np.median(S, 0)
    tab = np.where(np.tril(np.ones_like(med_r), -1) > 0, med_r, med_s)
    print(pl.DataFrame(tab.round(3), schema=short).with_columns(domain=pl.Series(short)))
    lo, hi = np.percentile(R, [5, 95], axis=0)
    print("prior-R 90% intervals, off-diagonal:")
    for a_ in range(len(names)):
        for b_ in range(a_):
            m_, l_, h_ = med_r[a_, b_], lo[a_, b_], hi[a_, b_]
            print(f"  {short[a_]}-{short[b_]}: {m_:.3f} ({l_:.3f}, {h_:.3f})")
    ev = np.linalg.eigvalsh(med_r)[::-1]
    print(f"eigenvalues of median R: {np.round(ev, 3)} (first {ev[0] / ev.sum():.1%} of the trace)")

    t0 = p0["theta"].mean(0)
    r0 = np.argsort(np.argsort(-t0))
    models = c.group_by("j").agg(pl.col("model_id").first()).sort("j")["model_id"].to_list()
    D = len(names)
    cols: dict[str, Any] = {"model_id": models, "theta_one": t0, "rank_one": r0 + 1}
    for label, w in (("equal", np.full(D, 1 / D)), ("official", official_weights(names))):
        ix = composite(td, w)
        t1 = ix.mean(0)
        r1 = np.argsort(np.argsort(-t1))
        print(
            f"index ({label} weights {np.round(w, 3)}) vs current skill: Pearson "
            f"{np.corrcoef(t0, t1)[0, 1]:.4f}, Spearman {np.corrcoef(r0, r1)[0, 1]:.4f}, "
            f"max rank move {np.abs(r0 - r1).max()}, median {np.median(np.abs(r0 - r1)):.0f}; "
            f"posterior SD median {np.median(ix.std(0)):.3f} (one skill "
            f"{np.median(p0['theta'].std(0)):.3f})"
        )
        for i in np.argsort(-np.abs(r1 - r0))[:6]:
            print(f"    {models[i]}: rank {r0[i] + 1} -> {r1[i] + 1}")
        cols |= {f"index_{label}": t1, f"rank_{label}": r1 + 1}
    ratio = p1["tau"].mean(0) / p0["tau"].mean(0)
    print(
        f"tau_b ratio lkj/one: median {np.median(ratio):.3f}, range {ratio.min():.3f} to "
        f"{ratio.max():.3f}"
    )
    tm = td.mean(0)
    for k, n in enumerate(names):
        cols[f"theta_{short[k]}"] = tm[:, k]
        rho = np.corrcoef(np.argsort(np.argsort(tm[:, k])), np.argsort(np.argsort(t0)))[0, 1]
        print(f"  {n}: Spearman with current skill {rho:.3f}")
    out = persistent(EXPLORE / f"{args.name}_compare_models.parquet")
    pl.DataFrame(cols).write_parquet(out, compression="zstd")
    print(f"wrote {out}")


def compare_nn2(args: argparse.Namespace) -> None:
    """The full two-factor fit beside the one-skill and LKJ fits."""
    c = model.load()
    dom, names = domains(c)
    p0, p2 = model.post(FITS / "index.nc"), model.post(EXPLORE / f"{args.name}_index.nc")
    benches = c.group_by("b").agg(pl.col("benchmark_id").first()).sort("b")["benchmark_id"]
    lam, th, rho = p2["lam"], p2["theta_f"], p2["corr_f"][:, 0, 1]
    lo, md, hi = np.percentile(rho, [5, 50, 95])
    print(f"factor correlation: {md:.3f} ({lo:.3f}, {hi:.3f})")
    print(f"theta SD per factor, median: {np.median(th.std(1), 0).round(3)}")
    lm = np.median(lam, 0)
    llo, lhi = np.percentile(lam, [5, 95], axis=0)
    share = lam[:, :, 1] / lam.sum(-1)
    rows = pl.DataFrame(
        {
            "benchmark": [x.removeprefix("di:")[:22] for x in benches],
            "domain": [names[d].split()[0] for d in dom],
            "lam1": lm[:, 0],
            "lam1_lo": llo[:, 0],
            "lam1_hi": lhi[:, 0],
            "lam2": lm[:, 1],
            "lam2_lo": llo[:, 1],
            "lam2_hi": lhi[:, 1],
            "f2_share": np.median(share, 0),
        }
    ).sort("f2_share")
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200, float_precision=3):
        print(rows)
        print(rows.group_by("domain").agg(pl.col("f2_share").median(), pl.len()).sort("f2_share"))
    t0 = p0["theta"].mean(0)
    rk = lambda x: np.argsort(np.argsort(-x))  # noqa: E731
    r0 = rk(t0)
    lbar = lam.mean(1)  # (draws, 2): the average benchmark's loadings
    ix = np.einsum("djk,dk->dj", th, lbar)
    ix = (ix - ix.mean(1, keepdims=True)) / ix.std(1, keepdims=True)
    r1 = rk(ix.mean(0))
    print(
        f"index (average loadings, median {np.median(lbar, 0).round(3)}) vs current: Spearman "
        f"{np.corrcoef(r0, r1)[0, 1]:.4f}, max rank move {np.abs(r0 - r1).max()}, median "
        f"{np.median(np.abs(r0 - r1)):.0f}; posterior SD median {np.median(ix.std(0)):.3f}"
    )
    models = c.group_by("j").agg(pl.col("model_id").first()).sort("j")["model_id"].to_list()
    for i in np.argsort(-np.abs(r1 - r0))[:6]:
        print(f"    {models[i]}: rank {r0[i] + 1} -> {r1[i] + 1}")
    lkj = EXPLORE / "lkj_index.nc"
    if lkj.exists():
        p1 = model.post(lkj)
        off = composite(p1["theta_dom"], official_weights(names)).mean(0)
        print(
            f"index vs LKJ official-weights index: Spearman {np.corrcoef(rk(off), r1)[0, 1]:.4f}, "
            f"max rank move {np.abs(rk(off) - r1).max()}"
        )
    f = th.mean(0)
    for k in range(2):
        print(f"factor {k + 1} vs current skill: Spearman {np.corrcoef(rk(f[:, k]), r0)[0, 1]:.3f}")
    out = persistent(EXPLORE / f"{args.name}_compare_models.parquet")
    pl.DataFrame(
        {
            "model_id": models,
            "theta_one": t0,
            "rank_one": r0 + 1,
            "f1": f[:, 0],
            "f2": f[:, 1],
            "index_nn2": ix.mean(0),
            "rank_nn2": r1 + 1,
        }
    ).write_parquet(out, compression="zstd")
    print(f"wrote {out}")


def main() -> None:
    """Dispatch."""
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--out", type=Path, required=True)
    f.add_argument("--holdout", type=float, default=0.0)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--draws", type=int, default=1000)
    f.add_argument("--tune", type=int, default=2000)
    f.add_argument(
        "--model", choices=("testlet", "lkj", "lkj2", "nn2", "nn2o", "nn2p"), default="testlet"
    )
    # scripts/fit.py's default; the fits before nn2p used nutpie's diagonal default.
    f.add_argument("--adaptation", choices=("diag", "low_rank"), default="low_rank")
    f.set_defaults(func=fit)
    sub.add_parser("compare").set_defaults(func=compare)
    g = sub.add_parser("compare-lkj")
    g.add_argument("--name", default="lkj", choices=("lkj", "lkj2"))
    g.set_defaults(func=compare_lkj)
    g = sub.add_parser("compare-nn2")
    g.add_argument("--name", default="nn2", choices=("nn2", "nn2o", "nn2p"))
    g.set_defaults(func=compare_nn2)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
