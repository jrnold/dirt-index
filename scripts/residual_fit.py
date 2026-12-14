"""What the single capability tracks, and what it leaves out.

    uv run python scripts/residual_fit.py [--draws 100]

Two questions about the fitted index, answered on posterior draws of data/fits/index.nc:

1. Size. How closely capability follows log parameter count (from the pinned board snapshot),
   across all models and within developers whose models differ in size (their "size ladders").
2. Residual patterns. Each cell's standardized residual is (mu - y) / sd, where sd is the cell's
   standard deviation under the model (sampling error plus benchmark noise, shrinking near the
   bounds), so a positive residual is a model doing better than its capability predicts. If one
   capability explained the scores, residuals would be uncorrelated across benchmarks. The
   eigenvalues of their pairwise correlations are compared with the same eigenvalues after each
   benchmark's residuals are shuffled across models (parallel analysis). For the leading
   dimensions, each model's score (its residuals weighted by the loadings) is related to log size,
   to its developer (the share of variance between developers with two or more models, and the
   same share with developer labels shuffled), and to the miscalibration and discrimination parts
   of its Brier skill on the six benchmarks that load most.

Each statistic is computed on each posterior draw. Estimates are medians over draws; 90%
intervals are the 5th and 95th percentiles, over draws for eigenvalues and loadings, and over draws
with the models resampled in each for model-level statistics (so those carry sampling as well as
posterior uncertainty). The dimensions are fixed by the eigenvectors of the posterior-mean
residuals, signed so their loadings sum to a positive number; each draw's eigenvectors are aligned
to them by sign, and the six benchmarks that load most on them define the calibration check.
Model scores are averaged over draws.

Writes data/checks/residuals.parquet (one row per statistic and dimension, with dimension 0 the
capability itself), data/checks/residuals_benchmarks.parquet (loadings) and
data/checks/residuals_models.parquet (model scores).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from scipy.special import expit

from dirt import board, model
from dirt.model import W_MAX, post
from dirt.paths import CHECKS, FITS, RUNS, persistent

MIN_PAIRS = 50  # models scored on both benchmarks for a residual correlation
LADDER_SD = (
    0.3  # a developer's models form a size ladder if their log sizes vary at least this much
)
TOP = 6  # benchmarks per dimension for the calibration check
N_EIG = 6  # eigenvalues reported


def corr(z: np.ndarray) -> np.ndarray:
    """Pairwise correlations of the columns of z over rows where both are present."""
    r = pd.DataFrame(z).corr(min_periods=MIN_PAIRS).to_numpy()
    return np.nan_to_num(r)


def eig(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Eigenvalues (descending) and eigenvectors (columns) of the residual correlations."""
    vals, vecs = np.linalg.eigh(corr(z))
    return vals[::-1], vecs[:, ::-1]


def shuffled(z: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Each column's present values shuffled across the rows that have them."""
    out = z.copy()
    for k in range(z.shape[1]):
        ok = ~np.isnan(z[:, k])
        out[ok, k] = rng.permutation(z[ok, k])
    return out


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    """Pearson correlation over pairs where both are present."""
    ok = ~np.isnan(x) & ~np.isnan(y)
    return float(np.corrcoef(x[ok], y[ok])[0, 1])


def within(x: np.ndarray, org: np.ndarray) -> np.ndarray:
    """Center x within each developer."""
    s = pd.Series(x)
    return (s - s.groupby(org).transform("mean")).to_numpy()


def org_share(x: np.ndarray, org: np.ndarray) -> float:
    """Share of the variance of x between developers."""
    s = pd.Series(x)
    return float(s.groupby(org).transform("mean").var() / s.var())


def stats(
    theta: np.ndarray,
    scores: np.ndarray,
    meta: dict[str, np.ndarray],
    cal: dict[str, np.ndarray],
    rng: np.random.Generator,
    *,
    resample: bool,
) -> dict[tuple[str, int], float]:
    """Model-level statistics, optionally on models resampled with replacement.

    The chance level of the developer share shuffles the developer labels once.
    """
    J = len(theta)
    idx = rng.integers(0, J, J) if resample else np.arange(J)
    ls, org, ladder = meta["log_size"][idx], meta["org"][idx], meta["ladder"][idx]
    multi = meta["multi"][idx]
    out: dict[tuple[str, int], float] = {}
    sized = ~np.isnan(ls)
    out["size_r", 0] = pearson(theta[idx][sized], ls[sized])
    lad = ladder & sized
    out["size_r_within", 0] = pearson(within(theta[idx][lad], org[lad]), within(ls[lad], org[lad]))
    for k in range(scores.shape[1]):
        d = scores[idx, k]
        out["size_r", k + 1] = pearson(d[sized], ls[sized])
        out["org_share", k + 1] = org_share(d[multi], org[multi])
        out["org_share_shuffled", k + 1] = org_share(d[multi], rng.permutation(org[multi]))
        out["miscalibration_r", k + 1] = pearson(d, cal["miscal"][idx, k])
        out["discrimination_r", k + 1] = pearson(d, cal["disc"][idx, k])
    return out


def main() -> None:  # noqa: PLR0915
    """Run the analysis and write the tables."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", type=Path, default=FITS / "index.nc")
    ap.add_argument("--out", type=Path, default=CHECKS / "residuals.parquet")
    ap.add_argument("--draws", type=int, default=100)
    ap.add_argument("--dims", type=int, default=2, help="residual dimensions to describe")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    c = model.load()
    models = sorted(c["model_id"].unique())
    benches = sorted(c["benchmark_id"].unique())
    J, B, K = len(models), len(benches), a.dims
    jj = c["model_id"].replace_strict({m: i for i, m in enumerate(models)}).to_numpy()
    bb = c["benchmark_id"].replace_strict({x: i for i, x in enumerate(benches)}).to_numpy()
    y = c["s_pri"].to_numpy() / W_MAX
    se = c["se_ss_pri"].to_numpy() * c["c_pri"].to_numpy() / W_MAX
    p = post(a.fit)

    # Board metadata: parameter count and developer, matched by the board's model name.
    names = dict(pl.read_csv(RUNS).select("model_id", "di_model").unique().iter_rows())
    lb, _ = board.board()
    bmeta = {r["model"]: r for r in lb.iter_rows(named=True)}
    rows = [bmeta.get(names.get(m) or m, {}) for m in models]
    size = np.array([r.get("params_b") or np.nan for r in rows], float)
    org = np.array(
        [r.get("organization") or f"unknown:{m}" for r, m in zip(rows, models, strict=True)]
    )
    log_size = np.where(size > 0, np.log(np.where(size > 0, size, 1)), np.nan)
    sd_size = pd.Series(log_size).groupby(org).transform("std").to_numpy()
    n_org = pd.Series(org).groupby(org).transform("size").to_numpy()
    meta = {
        "log_size": log_size,
        "org": org,
        "ladder": np.nan_to_num(sd_size) > LADDER_SD,
        "multi": (n_org >= 2) & ~pd.Series(org).str.startswith("unknown:").to_numpy(),
    }

    def residuals(d: int) -> np.ndarray:
        """Standardized residuals of draw d, (models, benchmarks), NaN where a model has no cell."""
        C = p["Cref_bs"][d]
        m0 = C / (2 * W_MAX)
        mu = expit(p["c_bs"][d][bb] - p["alpha_bs"][d][bb] * p["theta"][d][jj])
        g = mu * (1 - mu) / (m0 * (1 - m0))[bb]
        z = np.full((J, B), np.nan)
        z[jj, bb] = (mu - y) / np.sqrt(se**2 + p["tau"][d][bb] ** 2 * g)
        return z

    pick = np.linspace(0, len(p["theta"]) - 1, a.draws).round().astype(int)
    zs = np.stack([residuals(d) for d in pick])  # (draws, models, benchmarks)

    # Point estimates: the posterior-mean residuals and capability.
    zbar = zs.mean(0)
    _, vec = eig(zbar)
    load = vec[:, :K] * np.sign(vec[:, :K].sum(0))

    # Calibration inputs: mean miscalibration and discrimination on each dimension's top benchmarks.
    mis = np.full((J, B), np.nan)
    dis = np.full((J, B), np.nan)
    mis[jj, bb] = c["mcbn_pri"].to_numpy()
    dis[jj, bb] = c["dscn_pri"].to_numpy()
    top = [np.argsort(-load[:, k])[:TOP] for k in range(K)]
    cal = {
        "miscal": np.stack([np.nanmean(mis[:, t], 1) for t in top], 1),
        "disc": np.stack([np.nanmean(dis[:, t], 1) for t in top], 1),
    }

    def score(z: np.ndarray, ld: np.ndarray) -> np.ndarray:
        return np.nan_to_num(z) @ ld

    # Draws: eigenvalues, shuffled eigenvalues, aligned loadings, and model-level statistics.
    evs, nulls, loads, post_only, per, scs = [], [], [], [], [], []
    for i in range(a.draws):
        e, v = eig(zs[i])
        v = v[:, :K] * np.sign((v[:, :K] * load).sum(0))
        evs.append(e[:N_EIG])
        nulls.append(eig(shuffled(zs[i], rng))[0][:N_EIG])
        loads.append(v)
        th, sc_i = p["theta"][pick[i]], score(zs[i], v)
        post_only.append(stats(th, sc_i, meta, cal, rng, resample=False))
        per.append(stats(th, sc_i, meta, cal, rng, resample=True))
        scs.append(sc_i)
        if i % 10 == 0:
            print(f"draw {i + 1}/{a.draws}", flush=True)
    evs_a, nulls_a, loads_a = np.array(evs), np.array(nulls), np.array(loads)

    out = [
        {
            "stat": "eigenvalue",
            "dimension": k + 1,
            "est": float(np.median(evs_a[:, k])),
            "lo": float(np.percentile(evs_a[:, k], 5)),
            "hi": float(np.percentile(evs_a[:, k], 95)),
        }
        for k in range(N_EIG)
    ] + [
        {
            "stat": "eigenvalue_shuffled_p95",
            "dimension": k + 1,
            "est": float(np.percentile(nulls_a[:, k], 95)),
            "lo": None,
            "hi": None,
        }
        for k in range(N_EIG)
    ]
    for key in per[0]:
        vals = np.array([d[key] for d in per])
        est = float(np.nanmedian([d[key] for d in post_only]))
        out.append(
            {
                "stat": key[0],
                "dimension": key[1],
                "est": est,
                "lo": float(np.nanpercentile(vals, 5)),
                "hi": float(np.nanpercentile(vals, 95)),
            }
        )
    counts = {
        "models_sized": int((~np.isnan(log_size)).sum()),
        "models_ladder": int((meta["ladder"] & ~np.isnan(log_size)).sum()),
        "developers_ladder": len(set(org[meta["ladder"] & ~np.isnan(log_size)])),
        "models_multi": int(meta["multi"].sum()),
    }
    out += [
        {"stat": k, "dimension": 0, "est": float(v), "lo": None, "hi": None}
        for k, v in counts.items()
    ]
    res = pl.DataFrame(out, schema_overrides={"lo": pl.Float64, "hi": pl.Float64})
    with pl.Config(tbl_rows=-1, tbl_width_chars=200):
        print(res)

    base = persistent(a.out)
    base.parent.mkdir(parents=True, exist_ok=True)
    res.write_parquet(base, compression="zstd")
    pl.DataFrame(
        [
            {
                "benchmark_id": benches[b],
                "dimension": k + 1,
                "loading": float(np.median(loads_a[:, b, k])),
                "lo": float(np.percentile(loads_a[:, b, k], 5)),
                "hi": float(np.percentile(loads_a[:, b, k], 95)),
                "top": bool(b in top[k]),
            }
            for k in range(K)
            for b in range(B)
        ]
    ).write_parquet(str(base).replace(".parquet", "_benchmarks.parquet"), compression="zstd")
    sc = np.mean(scs, axis=0)
    pl.DataFrame(
        [
            {"model_id": models[j], "dimension": k + 1, "score": float(sc[j, k])}
            for k in range(K)
            for j in range(J)
        ]
    ).write_parquet(str(base).replace(".parquet", "_models.parquet"), compression="zstd")
    print(f"wrote {base}")


if __name__ == "__main__":
    main()
