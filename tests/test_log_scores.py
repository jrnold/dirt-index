"""Checks of the experimental log-score variants (src/dirt_experimental/log_scores.py)."""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from dirt_experimental import log_scores as ls


def test_losses_floor_and_mixture() -> None:
    p, k = np.array([0.5, 1e-8, 1e-3]), np.array([2.0, 4.0, 10.0])
    out = ls.losses(p, k)
    assert out["log"] == pytest.approx([math.log(2), math.log(1e6), math.log(1e3)])
    assert out["log_f2"] == pytest.approx([math.log(2), math.log(100), math.log(100)])
    mix = -np.log(0.99 * p + 0.01 / k)
    assert out["log_mix"] == pytest.approx(mix)
    # the mixture is bounded by log(K / delta)
    assert (out["log_mix"] <= np.log(k / ls.DELTA) + 1e-12).all()


def _sums(rng: np.random.Generator, n_cases: int) -> pl.DataFrame:
    rows = []
    for c in range(n_cases):
        n = int(rng.integers(1, 4))
        p = rng.uniform(0.05, 1, n)
        pr = np.clip(p * rng.uniform(0.8, 1.2, n), 0.01, 1)
        k = np.full(n, 4.0)
        s, r, u = ls.losses(p, k), ls.losses(pr, k), ls.losses(1 / k, k)
        rows.append(
            {"model_id": "m", "benchmark_id": "b", "case_id": str(c), "n": n,
             "correct": float((p > 0.5).sum())}
            | {f"s_{v}": float(s[v].sum()) for v in ls.LOSSES}
            | {f"r_{v}": float(r[v].sum()) for v in ls.LOSSES}
            | {f"u_{v}": float(u[v].sum()) for v in ls.LOSSES}
        )  # fmt: skip
    return pl.DataFrame(rows)


def test_cells_decompose_and_unit_scale() -> None:
    sums = _sums(np.random.default_rng(1), 50)
    c = ls.cells34(sums, "log").row(0, named=True)
    m = float(sums["s_log"].sum()) / float(sums["n"].sum())
    y, yu = 1 - math.exp(-m), 1 - 0.25
    assert c["s_pri"] == pytest.approx(2 * y)
    assert c["c_pri"] == pytest.approx(2 * yu)
    assert c["ss_pri"] == pytest.approx(c["dscn_pri"] - c["mcbn_pri"])
    assert c["n_cases"] == 50
    assert c["se_ss_pri"] > 0
