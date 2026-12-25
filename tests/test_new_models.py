"""New models are placed on the fit's frozen curves, and the lists of models stay consistent."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from scipy.stats import kstest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
from build_site import full_ranks  # ty: ignore[import-not-found]
from fit_new import draw, logpost, place_model  # ty: ignore[import-not-found]
from score_new import answered_sizes  # ty: ignore[import-not-found]

from dirt.model import W_MAX

RAW = Path(__file__).parent.parent / "data/raw"
B, D = 30, 400
C = np.full(B, 0.5)


def curves() -> dict[str, np.ndarray]:
    """The same benchmark parameters on every draw."""
    rng = np.random.default_rng(0)
    one = {
        "c_bs": rng.normal(-1.5, 0.5, B),
        "alpha_bs": rng.uniform(0.4, 1.2, B),
        "tau": np.full(B, 0.02),
    }
    return {k: np.tile(v, (D, 1)) for k, v in one.items()}


def job(theta: float) -> dict[str, np.ndarray]:
    """A model scoring exactly on its curves at theta."""
    p = curves()
    y = 1 / (1 + np.exp(-(p["c_bs"][0] - p["alpha_bs"][0] * theta)))
    boot = np.stack([p["c_bs"][:5], p["alpha_bs"][:5], p["tau"][:5]], axis=1)
    return {
        **p,
        "y": y,
        "se": np.full(B, 0.005),
        "C": C,
        "u": np.random.default_rng(1).random(D),
        "curves_family": boot,
        "w_family": np.ones((5, B)),
        "curves_area": boot,
        "w_area": np.ones((5, B)),
    }


@pytest.mark.parametrize("theta", [-1.5, 0.0, 1.8])
def test_placement_recovers_capability(theta: float) -> None:
    got = place_model(job(theta))
    sd = got["posterior"].std()
    assert abs(got["posterior"].mean() - theta) < 0.5 * sd
    assert np.allclose(got["family"], theta, atol=0.05)


def test_draws_follow_the_density() -> None:
    grid = np.linspace(-6, 6, 121)
    lp = np.tile(-(grid**2) / 2, (20_000, 1))
    x = draw(lp, grid, np.random.default_rng(2).random(20_000))
    assert kstest(x, "norm").pvalue > 0.001


def test_window_that_cuts_the_density_fails() -> None:
    grid = np.linspace(-1, 1, 121)
    with pytest.raises(ValueError, match="cuts off probability"):
        draw(-(grid[None] ** 2) / 2, grid, np.array([0.5]))


def test_zero_weight_drops_a_benchmark() -> None:
    j, grid = job(0.0), np.linspace(-3, 3, 61)
    par = [j[k][:1] for k in ("c_bs", "alpha_bs", "tau")]
    w = np.ones((1, B))
    w[0, 0] = 0
    wrong = j["y"].copy()
    wrong[0] = 0.999 / W_MAX
    a = logpost(j["y"], j["se"], *par, C, grid, w)
    assert np.allclose(a, logpost(wrong, j["se"], *par, C, grid, w))


def test_model_lists_agree() -> None:
    runs, new = pl.read_csv(RAW / "runs.csv"), pl.read_csv(RAW / "runs_new.csv")
    left = pl.read_csv(RAW / "left_board.csv")
    assert new.columns == runs.columns
    for col in ("model_id", "di_model"):
        both = pl.concat([runs[col], new[col]])
        assert both.is_unique().all()
    assert set(left["model_id"]) <= set(runs["model_id"])
    assert "di__jev1140" not in set(left["model_id"])  # the reference model stays listed
    assert new.filter(source="hf")["sha"].str.contains(r"^[0-9a-f]{40}$").all()


def test_rank_gap_counts_places_above_the_full_score_rank() -> None:
    # ranks by Full score: 4, 1, 2 (tied), 2 (tied), none
    got = full_ranks([1, 2, 3, 4, 5], [10.0, 90.0, 50.0, 50.0, None])
    assert got == [(4, 3), (1, -1), (2, -1), (2, -2), (None, None)]


def test_option_counts_without_answers_are_left_out() -> None:
    items = pl.DataFrame({"item_id": ["a", "b", "c"], "n_options": [2, 2, 5]})
    got = answered_sizes(items, pl.DataFrame({"item_id": ["a"]}))
    assert got["item_id"].to_list() == ["a", "b"]
