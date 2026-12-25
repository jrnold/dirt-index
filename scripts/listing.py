"""The models the page and dataset list: the fit's, plus the new ones.

The curves (slopes, intercepts, noise, information shares) always come from the fit and its own
models. Which models are listed changes only the listing: data/fits_new/ holds the capabilities of
models placed on the frozen curves since (scripts/fit_new.py). Without it, the listing is the fit.
data/raw/left_board.csv names fitted models that have left the Decision Index board; they stay
listed, marked as gone, with the board details they last had.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import xarray as xr
from fetch_new_runs import RUNS_NEW
from fit_new import CELLS_NEW, OUT, load_new

from dirt.paths import RUNS

LEFT = Path("data/raw/left_board.csv")


@dataclass
class Listing:
    """The listed models in order, with their cells and capability draws."""

    models: list[str]
    new: set[str]  # placed on the frozen curves, not in the fit
    left: set[str]  # fitted, and since gone from the board
    cells: pl.DataFrame  # j indexes models, b the fit's benchmarks
    theta: np.ndarray  # (posterior draws, models)
    runs: dict[str, dict[str, str]]  # each model's row of runs.csv or runs_new.csv
    fitted: list[str]  # the fit's models, in its order
    placed: xr.Dataset | None

    def _join(self, fitted: np.ndarray, placed: np.ndarray | None) -> np.ndarray:
        """Columns for the listed models, from the fit's and the placed models' arrays."""
        at = {m: fitted[:, i] for i, m in enumerate(self.fitted)}
        if self.placed is not None and placed is not None:
            at |= {str(m): placed[:, i] for i, m in enumerate(self.placed["model"].values)}
        return np.column_stack([at[m] for m in self.models])

    def resampled(self, theta: np.ndarray, group: str) -> np.ndarray:
        """A resampling refit's capabilities for the listed models; group is family or area."""
        placed = None if self.placed is None else self.placed[f"theta_{group}"].values
        return self._join(theta, placed)


def load(c: pl.DataFrame, theta: np.ndarray) -> Listing:
    """The listing, from the fit's cells and capability draws."""
    fitted = sorted(c["model_id"].unique())
    benches = sorted(c["benchmark_id"].unique())
    left = set(pl.read_csv(LEFT)["model_id"]) if LEFT.exists() else set()
    if stray := left - set(fitted):
        raise ValueError(f"{LEFT} names models that aren't in the fit: {sorted(stray)}")
    runs = {r["model_id"]: r for r in pl.read_csv(RUNS).iter_rows(named=True)}
    cells, new, placed = c, set(), None
    if (OUT / "capability.nc").exists():
        placed = xr.open_dataset(OUT / "capability.nc", engine="h5netcdf")
        new = {str(m) for m in placed["model"].values}
        if both := new & set(fitted):
            raise ValueError(f"both fitted and placed: {sorted(both)}")
        runs |= {r["model_id"]: r for r in pl.read_csv(RUNS_NEW).iter_rows(named=True)}
        cn = load_new(CELLS_NEW, benches)
        if set(cn["model_id"]) != new:
            raise ValueError("data/cells_new and data/fits_new hold different models")
        cells = pl.concat([cells, cn.select(cells.columns)], how="vertical_relaxed")
    models = sorted(set(fitted) | new)
    cells = cells.with_columns(
        j=pl.col("model_id").replace_strict({m: i for i, m in enumerate(models)})
    ).sort("b", "j")
    out = Listing(models, new, left, cells, theta, runs, fitted, placed)
    out.theta = out._join(theta, None if placed is None else placed["theta"].values)
    return out
