"""Fit the index model and save the posterior.

    uv run python scripts/fit.py --out data/fits/index --seed 1 --tune 3000
    uv run python scripts/fit.py --out data/fits/holdout --holdout 0.1 --seed 0 --tune 2000

Writes <out>.nc (the full InferenceData), <out>_summary.parquet (R-hat and ESS per parameter) and
<out>_train.npy (which cells were fitted). --holdout leaves a random share of cells out.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
import nutpie
import polars as pl
import xarray as xr
from arviz_stats.summary import summary
from pytensor.graph.basic import Variable

from dirt import model
from dirt.paths import persistent

Adaptation = Literal["diag", "low_rank"]


def sample(  # noqa: PLR0917
    c: pl.DataFrame, train: np.ndarray, seed: int, draws: int, tune: int, adaptation: Adaptation
) -> xr.DataTree:
    """NUTS from the posterior mode, 4 chains; returns the InferenceData."""
    m = model.build(c, train)
    # MAP from the data-based start finds the dominant mode; chains then start there unjittered.
    # Random or jittered starts left chains in a local mode about 50 units of log density lower.
    mp = model.find_map(m, model.start(c, train))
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
        adaptation=adaptation,
        progress_bar=False,
    )


def diagnostics(idata: xr.DataTree) -> tuple[pl.DataFrame, str]:
    """Per-parameter summary and a one-line report."""
    post = idata.posterior
    keep = [v for v in post.data_vars if not v.endswith("_z")]
    s = summary(idata, var_names=keep)
    div = int(idata.sample_stats["diverging"].sum())
    line = (
        f"divergences {div}, max R-hat {float(s['r_hat'].max()):.3f}, "
        f"min bulk ESS {float(s['ess_bulk'].min()):.0f}"
    )
    df = pl.from_pandas(s.reset_index())
    if not isinstance(df, pl.DataFrame):
        raise TypeError("expected a DataFrame")
    return df, line


def main() -> None:
    """Fit one model and save it."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True, help="output path without extension")
    ap.add_argument("--holdout", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--tune", type=int, default=1000)
    ap.add_argument("--adaptation", default="low_rank", choices=("diag", "low_rank"))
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
    rng = np.random.default_rng(a.seed)
    train = rng.random(c.height) >= a.holdout
    t0 = time.time()
    idata = sample(c, train, a.seed, a.draws, a.tune, a.adaptation)
    secs = time.time() - t0
    idata.to_netcdf(f"{out}.nc")
    s, line = diagnostics(idata)
    print(f"{out.name}: {secs:.0f} s, {line}")
    s.write_parquet(f"{out}_summary.parquet", compression="zstd")
    np.save(f"{out}_train.npy", train)


if __name__ == "__main__":
    main()
