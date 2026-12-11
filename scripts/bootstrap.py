"""Benchmark-resampling intervals for the index, by Bayesian-bootstrap MAP refits.

    uv run python scripts/bootstrap.py --group family --out data/boot/family.nc
    uv run python scripts/bootstrap.py --group area --out data/boot/area.nc

The posterior intervals condition on these 34 benchmarks. This reweights benchmark families (or
the board's five capability areas) with Bayesian bootstrap weights, n times a Dirichlet(1, ..., 1)
draw over the n units (Rubin 1981), weights every benchmark's cells by its unit's weight, and
refits the model by MAP from the full-data MAP, keeping the prior at full weight: the weighted
likelihood bootstrap of Newton and Raftery (1994). The refits approximate the posterior of
capability relative to the population of benchmarks (or areas) the suite is drawn from, and stay
valid when the one-capability model is misspecified. Saves each resample's capabilities, curve
parameters (the site anchors each resample on its own curves) and weights, and a weighted
mean-of-curves index for the printed summary.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import xarray as xr

from dirt import board, model
from dirt.paths import persistent


def bayes_weights(n_units: int, n: int, rng: np.random.Generator) -> np.ndarray:
    """Bayesian bootstrap weights, (n, units): n_units times a flat Dirichlet draw."""
    return n_units * rng.dirichlet(np.ones(n_units), size=n)


def mean_curves(mp: dict[str, np.ndarray], w_bench: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Weighted mean of the Brier skill curves at each model's capability, points."""
    x = mp["c_bs"][None] - mp["alpha_bs"][None] * mp["theta"][:, None]
    ss = 1 - model.W_MAX / (1 + np.exp(-x)) / C[None]
    return 100 * (ss * w_bench[None]).sum(axis=1) / w_bench.sum()


def units(benches: list[str], by: str) -> list[str]:
    """Each benchmark's resampling unit: its family, or its board capability area."""
    if by == "area":
        out = board.bench_areas(benches)
        print(dict(zip(*np.unique(out, return_counts=True), strict=True)))
        return out
    return [board.family_of(x) for x in benches]


def main() -> None:
    """Bootstrap."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--group", default="family", choices=("family", "area"), help="unit resampled")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    out = persistent(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    c = model.load()
    models = sorted(c["model_id"].unique())
    benches = sorted(c["benchmark_id"].unique())
    b = c["b"].to_numpy()
    C = model.bench_c(c)
    fams = units(benches, a.group)
    uniq = sorted(set(fams))
    fam_idx = np.array([uniq.index(f) for f in fams])
    ones = np.ones(len(benches))
    t0 = time.time()
    mp0 = model.find_map(model.build(c, w=ones[b]), model.start(c))
    base = mean_curves(mp0, ones, C)
    print(f"full-data MAP in {time.time() - t0:.0f} s")
    wts = bayes_weights(len(uniq), a.n_boot, np.random.default_rng(a.seed))[:, fam_idx]
    draws, thetas, curves = [], [], []
    for k, w in enumerate(wts):
        m = model.build(c, w=w[b])
        mp = model.find_map(m, {v.name: mp0[v.name] for v in m.free_RVs})
        draws.append(mean_curves(mp, w, C))
        thetas.append(mp["theta"])
        curves.append(np.stack([mp["c_bs"], mp["alpha_bs"], mp["tau"]]))
        if k % 20 == 0:
            print(f"  {k} resamples, {time.time() - t0:.0f} s", flush=True)
    D = np.vstack(draws)
    xr.Dataset(
        {
            "theta": (("boot", "model"), np.vstack(thetas)),
            "curves": (("boot", "param", "benchmark"), np.stack(curves)),
            "weights": (("boot", "benchmark"), wts),
            "mean_curves": (("boot", "model"), D),
            "theta_base": ("model", mp0["theta"]),
            "mean_curves_base": ("model", base),
        },
        coords={"model": models, "benchmark": benches, "param": ["c_bs", "alpha_bs", "tau"]},
        attrs={"group": a.group, "seed": a.seed, "weights": "bayesian bootstrap"},
    ).to_netcdf(out, engine="h5netcdf")
    r = np.argsort(np.argsort(-D, axis=1), axis=1) + 1
    lo, hi = np.percentile(r, [5, 95], axis=0)
    top = int(np.argmax(base))
    print(
        f"top model {models[top]} {base[top]:.1f}; first in {np.mean(r[:, top] == 1):.2f} of "
        f"resamples; top three in {np.mean(r[:, top] <= 3):.2f}; rank 90% range median width "
        f"{np.median(hi - lo):.0f}; done in {time.time() - t0:.0f} s"
    )


if __name__ == "__main__":
    main()
