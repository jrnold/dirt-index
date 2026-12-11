"""Interval coverage on data simulated from the fitted model.

    uv run python scripts/coverage_check.py --n-seeds 20

For each seed: draw every cell from the model at the fit's posterior means (the truth), refit with
the site's sampler settings, and score the 90% posterior intervals of capability, the index
(anchored per draw, as on the site) and rank against the truth. The true index anchors on the true
uniform guess capability, located on the true curves the way the site locates it on each draw's.

Each refit's curve parameters and capabilities are kept in data/checks/coverage_draws/s<seed>.nc so
the scoring can be rerun without refitting. Writes one row per (seed, model) to
data/checks/coverage.parquet. Seeds are the independent unit: the anchors are shared by every
model in a seed, so per-model coverage within a seed is correlated.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import xarray as xr
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parent))
from dirt import model
from dirt.anchor import GRID, anchored, pseudo_loglik, theta0_mode
from dirt.paths import CHECKS, FITS, persistent
from fit import diagnostics, sample


def ranks(x: np.ndarray) -> np.ndarray:
    """Rank 1 = highest along the last axis."""
    return np.argsort(np.argsort(-x, axis=-1), axis=-1) + 1


def refit(c: pl.DataFrame, truth: dict[str, np.ndarray], seed: int, a: argparse.Namespace) -> Path:
    """Simulate from the truth, refit, and keep the curve parameters and capabilities."""
    path = persistent(a.draws_dir / f"s{seed}.nc")
    if path.exists():
        return path
    rng = np.random.default_rng(seed)
    cs = model.simulate(c, truth, rng)
    train = rng.random(cs.height) >= 0.0  # consumed as in fit.py, so seeds match its streams
    t0 = time.time()
    idata = sample(cs, train, seed, a.draws, a.tune, "low_rank")
    _, line = diagnostics(idata)
    print(f"  seed {seed:2d}: {time.time() - t0:.0f} s, {line}", flush=True)
    post = idata.posterior
    path.parent.mkdir(parents=True, exist_ok=True)
    post.to_dataset()[list(model.POST_VARS)].to_netcdf(path, engine="h5netcdf")
    return path


def score_seed(path: Path, truth: dict[str, np.ndarray], jr: int) -> pl.DataFrame:
    """Per-model truth, estimate and 90% interval for theta, index and rank in one refit."""
    ds = xr.open_dataset(path, engine="h5netcdf")
    p = {k: ds[k].values.reshape(-1, *ds[k].shape[2:]) for k in model.POST_VARS}
    th = p["theta"]
    t0 = theta0_mode(p["c_bs"], p["alpha_bs"], p["tau"], p["Cref_bs"])
    idx = anchored(th, t0[:, None], th[:, [jr]])
    rk = ranks(th)
    cols: dict[str, np.ndarray] = {}
    for name, x in (("theta", th), ("index", idx), ("rank", rk)):
        cols[f"{name}_true"] = truth[name]
        cols[f"{name}_est"] = x.mean(0)
        cols[f"{name}_lo"] = np.percentile(x, 5, 0)
        cols[f"{name}_hi"] = np.percentile(x, 95, 0)
    cols["t0_est"] = np.full(th.shape[1], t0.mean())
    return pl.DataFrame(cols)


def report(df: pl.DataFrame, n_seeds: int) -> None:
    """Print coverage by group, with SEs across seeds, and the per-model capability bias."""
    cov = [
        (pl.col(f"{n}_true") >= pl.col(f"{n}_lo")) & (pl.col(f"{n}_true") <= pl.col(f"{n}_hi"))
        for n in ("theta", "index", "rank")
    ]
    df = df.with_columns(
        *(c.alias(f"cov_{n}") for c, n in zip(cov, ("theta", "index", "rank"), strict=True)),
        err_index=pl.col("index_est") - pl.col("index_true"),
        err_theta=pl.col("theta_est") - pl.col("theta_true"),
        tail=pl.col("theta_true").abs() > 1.5,
    )
    print(f"\n90% coverage, mean across {n_seeds} seeds (SE across seeds)")
    for label, f in (
        ("all models", pl.lit(True)),
        ("true top 10", pl.col("top10")),
        ("|theta| > 1.5", pl.col("tail")),
        ("|theta| <= 1.5", ~pl.col("tail")),
    ):
        per = (
            df.filter(f)
            .group_by("seed")
            .agg(
                pl.col("cov_theta", "cov_index", "cov_rank").mean(),
                pl.col("err_theta", "err_index").mean(),
                (pl.col("err_index") ** 2).mean().sqrt().alias("rmse_index"),
                pl.len().alias("n"),
            )
        )
        k = per.height
        parts = [
            f"{c.removeprefix('cov_')} {per[c].mean():.3f} "
            f"({(per[c].std() or 0.0) / np.sqrt(k):.3f})"
            for c in ("cov_theta", "cov_index", "cov_rank")
        ]
        print(
            f"  {label:15s} n/seed {per['n'].mean():5.1f}: " + ", ".join(parts) + "; "
            f"theta bias {per['err_theta'].mean():+.3f}, index bias "
            f"{per['err_index'].mean():+.2f}, index RMSE {per['rmse_index'].mean():.2f}"
        )
    b = df.group_by("model_id").agg(pl.col("theta_true").first(), pl.col("err_theta").mean())
    e = b["err_theta"].to_numpy()
    print(
        f"\nper-model theta bias (mean over seeds): RMS {np.sqrt(np.mean(e**2)):.3f}, "
        f"corr with theta {np.corrcoef(b['theta_true'], b['err_theta'])[0, 1]:+.2f}, "
        f"with |theta| {np.corrcoef(b['theta_true'].abs(), b['err_theta'])[0, 1]:+.2f}"
    )


def main() -> None:
    """Refit every seed, score it, print the summary, write the rows."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", type=Path, default=FITS / "index.nc")
    ap.add_argument("--anchor", default="di__jev1140")
    ap.add_argument("--n-seeds", type=int, default=20, help="seeds 1 to n")
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--tune", type=int, default=3000)
    ap.add_argument("--draws-dir", type=Path, default=CHECKS / "coverage_draws")
    ap.add_argument("--out", type=Path, default=CHECKS / "coverage.parquet")
    a = ap.parse_args()
    out = persistent(a.out)
    c = model.load()
    models = sorted(c["model_id"].unique())
    jr = models.index(a.anchor)
    mt = model.means(a.fit)
    t0_true = GRID[np.argmax(pseudo_loglik(mt["c_bs"], mt["alpha_bs"], mt["tau"], mt["Cref_bs"]))]
    th_true = mt["theta"]
    truth = {
        "theta": th_true,
        "index": anchored(th_true, t0_true, th_true[jr]),
        "rank": ranks(th_true).astype(float),
    }
    print(f"{len(models)} models, true uniform-guess capability {t0_true:.3f}")
    rows = []
    for s in range(1, a.n_seeds + 1):
        d = score_seed(refit(c, mt, s, a), truth, jr).with_columns(
            seed=pl.lit(s), model_id=pl.Series(models), top10=pl.Series(truth["rank"] <= 10)
        )
        rows.append(d)
        print(
            f"  seed {s:2d}: theta rho {spearmanr(d['theta_est'], d['theta_true'])[0]:.4f}, "
            f"uniform-guess capability {d['t0_est'][0]:.3f}",
            flush=True,
        )
    df = pl.concat(rows)
    df.write_parquet(out, compression="zstd")
    report(df, len(rows))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
