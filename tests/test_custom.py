"""Checks of the losses for the four custom-scored benchmarks (src/dirt/scoring/custom.py)."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from dirt.scoring import custom


def test_log_esp_matches_brute_force() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=7)
    for k in range(8):
        brute = sum(math.exp(sum(x[list(s)])) for s in itertools.combinations(range(7), k))
        assert custom.log_esp(x, k) == pytest.approx(math.log(brute))


def test_retrieval_set_probability_sums_to_one() -> None:
    """P(R | p, |R| = k) over every set of size k adds up to 1, so the log loss is proper."""
    p = np.array([0.9, 0.2, 0.5, 0.05, 0.7])
    total = 0.0
    for s in itertools.combinations(range(5), 2):
        rel = np.zeros(5)
        rel[list(s)] = 1
        total += math.exp(-custom.retrieval_losses(p, rel)["log"])
    assert total == pytest.approx(1.0)


def test_retrieval_uniform_guess() -> None:
    rel = np.array([1.0, 0, 0, 1, 0, 0, 0, 0])
    d = custom.retrieval_losses(np.full(8, 0.3), rel)
    assert d["log"] == pytest.approx(math.log(math.comb(8, 2)))
    assert d["log"] == pytest.approx(d["log_u"])
    assert d["brier"] == pytest.approx(d["brier_u"])
    assert d["kit"] == pytest.approx(d["kit_u"])


def test_ndcg() -> None:
    rel = np.array([0.0, 1, 0, 1])
    assert custom.ndcg(np.array([0.1, 0.9, 0.2, 0.8]), rel) == pytest.approx(1.0)
    # all tied: each relevant document gets the mean discount over all positions
    disc = 1 / np.log2(np.arange(4) + 2)
    assert custom.ndcg(np.zeros(4), rel) == pytest.approx(2 * disc.mean() / disc[:2].sum())
    # the kit's ideal counts gold documents outside the candidates: a perfect ranking scores < 1
    d5 = 1 / np.log2(np.arange(5) + 2)
    assert custom.ndcg(np.array([0.1, 0.9, 0.2, 0.8]), rel, 5) == pytest.approx(
        d5[:2].sum() / d5.sum()
    )


def test_choice_losses_with_tied_best() -> None:
    gold = np.array([1.0, 1, 0, 0])
    q = gold / 2
    # all mass on one of two tied best moves: full credit for kit and log, not for brier
    d = custom.choice_losses(np.array([1.0, 0, 0, 0]), gold, q, np.array([0.8, 0.8, 0.1, 0.3]))
    assert d["kit"] == 0
    assert d["log"] == pytest.approx(0, abs=1e-12)
    assert d["brier"] == pytest.approx(0.5 + 1 - 0.5)
    assert d["regret"] == pytest.approx(0)
    assert d["kit_u"] == pytest.approx(0.5)
    # a tie in the top probability between a best and a non-best move: half credit
    d = custom.choice_losses(np.array([0.4, 0.2, 0.4, 0]), gold, q, None)
    assert d["kit"] == pytest.approx(0.5)


def test_habermas_q() -> None:
    opts = ["a", "b", "c"]
    same = [{"a": 0, "b": 1, "c": 2}] * 5
    assert custom._habermas_q(same, opts, "x") == pytest.approx([1, 0, 0])
    mixed = [{"a": 0, "b": 1, "c": 2}] * 3 + [{"a": 2, "b": 0, "c": 1}] * 2
    q = custom._habermas_q(mixed, opts, "x")
    assert q.sum() == pytest.approx(1)
    # summed ranks: a 4, b 3, c 8, so b is the full panel's choice but not every resample's
    assert q[1] > q[0] > 0
    assert q[2] == 0


def test_unit_scale() -> None:
    """Every family's y is on [0, 1], with the uniform guess below 1."""
    import polars as pl

    df = pl.DataFrame({"m": [0.0, 1.0, 5.0]})
    for loss in ("brier", "log", "kit"):
        y = df.select(custom.to_unit(loss, pl.col("m").clip(0, 1 if loss == "kit" else 2)))
        assert y.to_series().is_between(0, 1).all()


def test_inclusion_matches_enumeration() -> None:
    p = np.array([0.9, 0.2, 0.5, 0.05, 0.7, 0.3])
    lo = np.log(p / (1 - p))
    for k in (1, 2, 3):
        w = {s: math.exp(sum(lo[list(s)])) for s in itertools.combinations(range(6), k)}
        z = sum(w.values())
        brute = [sum(v for s, v in w.items() if j in s) / z for j in range(6)]
        assert custom.inclusion(lo, k) == pytest.approx(brute)
        assert custom.inclusion(lo, k).sum() == pytest.approx(k)


def test_inclusion_ignores_a_shift_in_logits() -> None:
    """Scaling every odds by one factor leaves the forecast given k unchanged."""
    lo = np.array([1.2, -0.5, 0.3, -2.0, 0.8])
    for k in (1, 2, 3):
        np.testing.assert_allclose(custom.inclusion(lo + 1.7, k), custom.inclusion(lo, k))


def test_retrieval_slope_recovers_a_known_map() -> None:
    """Stated logits half as sharp as the truth (plus any shift) give a fitted slope near 2."""
    rng = np.random.default_rng(1)
    lo, rel = [], []
    while len(lo) < 3000:
        x = rng.normal(0, 1.5, size=20)
        r = (rng.random(20) < 1 / (1 + np.exp(-(2 * x - 3.0)))).astype(float)
        if 0 < r.sum() < 20:
            lo.append(x)
            rel.append(r)
    assert custom.fit_retrieval_slope(lo, rel) == pytest.approx(2.0, abs=0.1)


def test_recalibrated_cells_decompose() -> None:
    """Ss = dscn - mcbn, and the stated score less mcbn * c is the recalibrated score."""
    import polars as pl

    rng = np.random.default_rng(2)
    n = 200
    for loss in ("brier", "log"):
        s = pl.DataFrame(
            {
                "model_id": "m",
                "benchmark_id": "di:ChessBench",
                "item_id": [str(i) for i in range(n)],
                "case_id": [str(i) for i in range(n)],
                loss: rng.uniform(0.5, 1.5, n),
                f"{loss}_u": np.full(n, 1.6),
                f"{loss}_r": rng.uniform(0.4, 1.3, n),
                "kit": rng.uniform(0, 1, n),
            }
        )
        c = custom.cells(s, loss).row(0, named=True)
        assert c["ss_pri"] == pytest.approx(c["dscn_pri"] - c["mcbn_pri"])
        yr = custom.to_unit(loss, pl.lit(s[f"{loss}_r"].mean()))
        assert c["s_pri"] - c["mcbn_pri"] * c["c_pri"] == pytest.approx(2 * pl.select(yr).item())
