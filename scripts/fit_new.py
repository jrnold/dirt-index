"""Place models that joined after the fit on its frozen benchmark curves.

    uv run python scripts/fit_new.py            # writes data/fits_new/
    uv run python scripts/fit_new.py --check    # place the fitted models too, and compare

The index model's benchmark parameters (slopes, intercepts, noise) stay as the fit left them. For
each posterior draw of them, a new model's capability has the fit's likelihood (truncated t3, noise
shrinking near the bounds) on its own cells and a N(0, 1) prior, the capability distribution the
fit standardizes to. One capability is drawn from that density per posterior draw, so a new
model's interval carries both its own uncertainty and the curves', and pairs with the fitted
models draw by draw. The new models' scores never change the curves or any fitted model.

The benchmark-resampling intervals work the same way: for each resample in data/boot/, the new
model's capability is the mode under that resample's curves and benchmark weights, as the refits
are modes.

Writes data/fits_new/capability.nc (theta by draw, family and area resamples) and
data/fits_new/domain_fit_models.parquet (each new model placed inside and outside each domain, as
scripts/domain_fit.py does for the fitted ones). --check puts the fitted models through the same
code, compares them with the fit, and fails if they disagree.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zlib import crc32

import numpy as np
import polars as pl
import xarray as xr
from domain_fit import place, t3_trunc_draw
from scipy.special import expit

from dirt import model
from dirt.anchor import t3_trunc_logp
from dirt.board import bench_areas
from dirt.model import W_MAX, post
from dirt.paths import BOOT, CELLS, FITS, UNIFORM, persistent

CELLS_NEW = Path("data/cells_new/cells.parquet")
OUT = Path("data/fits_new")
WIDE = np.linspace(-7.0, 7.0, 701)  # locates a model, and gives the resamples' modes
SDS = 9  # half-width of the window the per-draw densities are evaluated on, in posterior SDs
POINTS = 121  # grid points in that window, so 6 to 7 to a posterior SD
EDGE = 1e-4  # most probability a window's end points may hold


def load_new(cells: Path, benches: list[str]) -> pl.DataFrame:
    """Cells against the uniform guess, benchmarks indexed as in the fit."""
    c = model.to_uniform(pl.read_parquet(cells), UNIFORM)
    if extra := set(c["benchmark_id"]) - set(benches):
        raise ValueError(f"benchmarks not in the fit: {sorted(extra)}")
    models = sorted(c["model_id"].unique())
    return c.with_columns(
        j=pl.col("model_id").replace_strict({m: i for i, m in enumerate(models)}),
        b=pl.col("benchmark_id").replace_strict({x: i for i, x in enumerate(benches)}),
    ).sort("j", "b")


def logpost(  # noqa: PLR0917
    y: np.ndarray,
    se: np.ndarray,
    c_bs: np.ndarray,
    alpha: np.ndarray,
    tau: np.ndarray,
    C: np.ndarray,
    grid: np.ndarray,
    w: np.ndarray | None = None,
) -> np.ndarray:
    """One model's log posterior on grid for each parameter draw, (draws, grid).

    The parameters are (draws, cells), already picked for the model's benchmarks; y and se are its
    scores on [0, 1]; w weights each cell, as the resampling refits do.
    """
    mu = expit(c_bs[..., None] - alpha[..., None] * grid)
    m0 = C / (2 * W_MAX)
    h = mu * (1 - mu) / (m0 * (1 - m0))[None, :, None]
    s = np.sqrt((se[None, :, None] ** 2 + tau[..., None] ** 2 * h) / 3)
    lp = t3_trunc_logp(y[None, :, None], mu, s)
    if w is not None:
        lp = lp * w[..., None]
    return lp.sum(axis=1) - grid**2 / 2


def draw(lp: np.ndarray, grid: np.ndarray, u: np.ndarray) -> np.ndarray:
    """One draw per row from the density exp(lp) on an even grid, by its piecewise-linear CDF."""
    p = np.exp(lp - lp.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    if (worst := float(np.maximum(p[:, 0], p[:, -1]).max())) > EDGE:
        raise ValueError(f"the capability window cuts off probability ({worst:.1e} at its edge)")
    cdf = np.cumsum(p, axis=1)
    k = (cdf < u[:, None]).sum(axis=1).clip(0, len(grid) - 1)
    r = np.arange(len(p))
    below = cdf[r, k] - p[r, k]
    return grid[k] + (grid[1] - grid[0]) * ((u - below) / p[r, k] - 0.5)


def place_model(job: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """One model's capability per posterior draw and per resample."""
    y, se, C = job["y"], job["se"], job["C"]
    mean = [job[k].mean(axis=0, keepdims=True) for k in ("c_bs", "alpha_bs", "tau")]
    at_mean = logpost(y, se, *mean, C, WIDE)[0]
    q = np.exp(at_mean - at_mean.max())
    q /= q.sum()
    center = float((q * WIDE).sum())
    half = SDS * max(float(np.sqrt((q * (WIDE - center) ** 2).sum())), WIDE[1] - WIDE[0])
    grid = np.linspace(center - half, center + half, POINTS)
    out = []
    n = len(job["u"])
    for at in range(0, n, 250):
        k = slice(at, at + 250)
        lp = logpost(y, se, job["c_bs"][k], job["alpha_bs"][k], job["tau"][k], C, grid)
        out.append(draw(lp, grid, job["u"][k]))
    res = {"posterior": np.concatenate(out)}
    for g in ("family", "area"):
        cv = job[f"curves_{g}"]
        modes = []
        for at in range(0, len(cv), 50):
            k = slice(at, at + 50)
            lp = logpost(y, se, cv[k, 0], cv[k, 1], cv[k, 2], C, WIDE, job[f"w_{g}"][k])
            modes.append(WIDE[np.argmax(lp, axis=1)])
        res[g] = np.concatenate(modes)
    return res


def place_all(c: pl.DataFrame, p: dict[str, np.ndarray], workers: int) -> dict[str, np.ndarray]:
    """Every model in c placed on every draw and resample, (draws, models)."""
    boots = {g: xr.open_dataset(BOOT / f"{g}.nc", engine="h5netcdf") for g in ("family", "area")}
    jobs = []
    for _, g in c.group_by("j", maintain_order=True):
        b = g["b"].to_numpy()
        job = {k: p[k][:, b] for k in ("c_bs", "alpha_bs", "tau")}
        job |= {
            "y": g["s_pri"].to_numpy() / W_MAX,
            "se": (g["se_ss_pri"] * g["c_pri"]).to_numpy() / W_MAX,
            "C": p["Cref_bs"][0][b],
            # seeded by the model, so adding one leaves the others' draws as they were
            "u": np.random.default_rng(crc32(g["model_id"][0].encode())).random(len(p["tau"])),
        }
        for name, ds in boots.items():
            job[f"curves_{name}"] = ds["curves"].values[:, :, b]
            job[f"w_{name}"] = ds["weights"].values[:, b]
        jobs.append(job)
    with ProcessPoolExecutor(workers) as ex:
        got = list(ex.map(place_model, jobs))
    return {k: np.column_stack([g[k] for g in got]) for k in got[0]}


def _gap_draw(job: tuple[int, dict[str, np.ndarray]]) -> np.ndarray:
    """One posterior draw's placements, (domains, models, (obs, rep), (out, in))."""
    d, x = job
    rng = np.random.default_rng(d)
    jj, bb, y, se, areas = x["j"], x["b"], x["y"], x["se"], x["areas"]
    m0 = x["C"] / (2 * W_MAX)
    pd = {"c": x["c_bs"], "a": x["alpha_bs"], "tau": x["tau"], "m0": m0}
    mu = expit(pd["c"][bb] - pd["a"][bb] * x["theta"][jj])
    h = mu * (1 - mu) / (m0 * (1 - m0))[bb]
    yrep = t3_trunc_draw(mu, np.sqrt((se**2 + pd["tau"][bb] ** 2 * h) / 3), rng)
    n = len(x["theta"])
    doms = sorted(set(areas))
    out = np.full((len(doms), n, 2, 2), np.nan)
    for k, dom in enumerate(doms):
        groups = jj * 2 + (areas[bb] == dom)
        for r, yy in enumerate((y, yrep)):
            out[k, :, r] = place(yy, bb, se, pd, groups=groups, n=2 * n).reshape(n, 2)
    return out


def domain_gaps(
    c: pl.DataFrame,
    th: np.ndarray,
    p: dict[str, np.ndarray],
    benches: list[str],
    *,
    workers: int,
    draws: int = 100,
) -> pl.DataFrame:
    """Each model's capability inside and outside each domain, and its gap's z-score.

    As scripts/domain_fit.py: placements on fixed curves, against replicates simulated from the
    model at the same draw.
    """
    areas = np.array(bench_areas(benches))
    models = sorted(c["model_id"].unique())
    jj, bb = c["j"].to_numpy(), c["b"].to_numpy()
    doms = sorted(set(areas))
    fixed = {
        "j": jj,
        "b": bb,
        "y": c["s_pri"].to_numpy() / W_MAX,
        "se": (c["se_ss_pri"] * c["c_pri"]).to_numpy() / W_MAX,
        "areas": areas,
    }
    jobs = [
        (
            int(d),
            {
                **fixed,
                "C": p["Cref_bs"][d],
                "theta": th[d],
                **{k: p[k][d] for k in ("c_bs", "alpha_bs", "tau")},
            },
        )
        for d in np.linspace(0, len(th) - 1, draws).round().astype(int)
    ]
    with ProcessPoolExecutor(workers) as ex:
        got = np.stack(list(ex.map(_gap_draw, jobs)), axis=1)  # (domains, draws, models, 2, 2)
    rows = []
    for k, dom in enumerate(doms):
        gap = got[k, :, :, :, 1] - got[k, :, :, :, 0]
        for j in np.flatnonzero(~np.isnan(gap[0, :, 0])):
            rep = gap[:, j, 1]
            rows.append(
                {
                    "model_id": models[j],
                    "domain": dom,
                    "theta_in": float(got[k, :, j, 0, 1].mean()),
                    "theta_out": float(got[k, :, j, 0, 0].mean()),
                    "z": float((gap[:, j, 0].mean() - rep.mean()) / rep.std()),
                    "cells_in": int(((jj == j) & (areas[bb] == dom)).sum()),
                }
            )
    return pl.DataFrame(rows)


def check(p: dict[str, np.ndarray], benches: list[str], workers: int) -> None:
    """Place the fitted models on the frozen curves and compare them with the fit itself."""
    c = load_new(CELLS, benches)
    got = place_all(c, p, workers)
    th, new = p["theta"], got["posterior"]
    off = new.mean(0) - th.mean(0)
    sd = new.std(0) / th.std(0)
    print(
        f"{th.shape[1]} fitted models placed on the frozen curves, against the fit: capability "
        f"off by at most {np.abs(off).max():.4f} (median posterior SD {np.median(th.std(0)):.4f}); "
        f"SD ratio {sd.min():.3f} to {sd.max():.3f}, median {np.median(sd):.3f}"
    )
    for g in ("family", "area"):
        ref = xr.open_dataset(BOOT / f"{g}.nc", engine="h5netcdf")["theta"].values
        d = got[g] - ref
        r = got[g].std(0) / ref.std(0)
        print(
            f"{g} resamples: capability off by a median {np.median(np.abs(d)):.4f}, 99th "
            f"percentile {np.percentile(np.abs(d), 99):.4f}, at most {np.abs(d).max():.4f}; "
            f"SD ratio {r.min():.3f} to {r.max():.3f}"
        )
    if np.abs(off).max() > 0.02 or not 0.9 < np.median(sd) < 1.1:
        raise SystemExit("placement on the frozen curves disagrees with the fit")


def main() -> None:
    """Place the new models, or check the placement on the fitted ones."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", type=Path, default=FITS / "index.nc")
    ap.add_argument("--cells", type=Path, default=CELLS_NEW)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    p = post(a.fit)
    benches = sorted(pl.read_parquet(CELLS)["benchmark_id"].unique())
    if a.check:
        check(p, benches, a.workers)
        return
    c = load_new(a.cells, benches)
    got = place_all(c, p, a.workers)
    out = persistent(a.out)
    out.mkdir(parents=True, exist_ok=True)
    models = sorted(c["model_id"].unique())
    xr.Dataset(
        {
            "theta": (("draw", "model"), got["posterior"]),
            "theta_family": (("boot", "model"), got["family"]),
            "theta_area": (("boot", "model"), got["area"]),
        },
        coords={"model": models},
    ).to_netcdf(out / "capability.nc", engine="h5netcdf")
    domain_gaps(c, got["posterior"], p, benches, workers=a.workers).write_parquet(
        out / "domain_fit_models.parquet", compression="zstd"
    )
    print(f"{len(models)} new models placed on {len(p['tau'])} draws")


if __name__ == "__main__":
    main()
