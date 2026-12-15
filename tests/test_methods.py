"""Checks of the scoring-method registry and of scoring standard benchmarks under each method."""

from __future__ import annotations

import math
from pathlib import Path

import duckdb
import numpy as np
import polars as pl
import pytest

from dirt.scoring import custom, methods, proper
from dirt.scoring.score import cells, score_benchmark

STANDARD_IDS = ["di:ARC", "di:BoolQ"]
CUSTOM_IDS = list(methods.CUSTOM_KINDS)


def test_default_scores_every_benchmark() -> None:
    by = methods.Scoring().check(STANDARD_IDS + CUSTOM_IDS)
    assert set(by.values()) == {"brier"}


def test_overrides_and_their_checks() -> None:
    s = methods.Scoring("brier", {"di:ARC": "log", "di:ChessBench": "kit"})
    by = s.check(STANDARD_IDS + CUSTOM_IDS)
    assert by["di:ARC"] == "log"
    assert by["di:ChessBench"] == "kit"
    assert by["di:BoolQ"] == "brier"
    with pytest.raises(ValueError, match="can't score"):
        methods.Scoring("brier", {"di:ARC": "kit"}).check(STANDARD_IDS)
    with pytest.raises(ValueError, match="can't score"):
        methods.Scoring("kit").check(STANDARD_IDS)
    with pytest.raises(ValueError, match="lacks"):
        methods.Scoring("brier", {"di:Nope": "log"}).check(STANDARD_IDS)
    with pytest.raises(ValueError, match="unknown scoring method"):
        methods.Scoring("brierr")


def test_load_toml(tmp_path: Path) -> None:
    p = tmp_path / "scoring.toml"
    p.write_text('default = "log"\n\n[benchmarks]\n"di:ARC" = "brier"\n')
    s = methods.load(p)
    assert s.default == "log"
    assert s.benchmarks == {"di:ARC": "brier"}
    p.write_text('default = "log"\nloss = "brier"\n')
    with pytest.raises(ValueError, match="unknown keys"):
        methods.load(p)


def test_repo_scoring_file_loads() -> None:
    s = methods.load()
    assert s.default in methods.METHODS


def test_unit_slope_is_the_derivative_of_to_unit() -> None:
    for name in methods.METHODS:
        for m in (0.1, 0.7, 1.5):
            h = 1e-6
            y = pl.select(
                methods.to_unit(name, pl.lit(m + h)) - methods.to_unit(name, pl.lit(m - h))
            ).item()
            assert y / (2 * h) == pytest.approx(methods.unit_slope(name, m), rel=1e-6)


def _standard_benchmark(
    n: int = 120, k: int = 4, seed: int = 0
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """A choice benchmark with one-hot labels, cases of two questions, and three models."""
    rng = np.random.default_rng(seed)
    gold = rng.integers(0, k, n)
    items = pl.DataFrame(
        {
            "item_id": [f"q{i}" for i in range(n)],
            "benchmark_id": "di:ARC",
            "case_id": [f"c{i // 2}" for i in range(n)],
            "question_type": "choice",
            "n_options": k,
            "perm": [list(range(k))] * n,
            "gold_probs": [np.eye(k)[g].tolist() for g in gold],
            "fold": [(i // 2) % 5 for i in range(n)],
        }
    )
    rows = []
    for j, sharp in enumerate((0.5, 1.5, 3.0)):
        logits = sharp * np.eye(k)[gold] + rng.normal(0, 1, (n, k))
        P = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
        rows += [
            {"model_id": f"m{j}", "item_id": f"q{i}", "probs": P[i].tolist()} for i in range(n)
        ]
    return items, pl.DataFrame(rows)


def test_score_benchmark_gives_every_standard_method() -> None:
    items, resp = _standard_benchmark()
    s = score_benchmark(items, resp).sort("model_id", "item_id")
    for m in methods.STANDARD:
        assert {f"{p}_{m.name}" for p in "srcf"} <= set(s.columns)
    r = resp.join(items.select("item_id", "gold_probs"), on="item_id").sort("model_id", "item_id")
    P, Q = np.array(r["probs"].to_list()), np.array(r["gold_probs"].to_list())
    assert s["s_brier"].to_numpy() == pytest.approx(proper.brier(P, Q))
    assert s["s_log"].to_numpy() == pytest.approx(proper.log_score(P, Q))
    assert (s["f_log"] == 0).all()


def _cells(method: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    items, resp = _standard_benchmark()
    s = score_benchmark(items, resp)
    con = duckdb.connect()
    con.register("items", items.select("benchmark_id", "item_id", "case_id").to_arrow())
    con.register("item_scores", s.to_arrow())
    return cells(con, "true", method).sort("model_id"), s.join(
        items.select("item_id", "case_id"), on="item_id"
    )


def test_brier_cells_are_mean_brier_scores() -> None:
    c, s = _cells("brier")
    m = s.group_by("model_id").agg(pl.col("s_brier").mean()).sort("model_id")
    assert c["s_pri"].to_numpy() == pytest.approx(m["s_brier"].to_numpy())


def test_log_cells_on_the_unit_scale() -> None:
    """2 y of the mean log score, the decomposition, and the delta-method clustered SE."""
    c, s = _cells("log")
    assert c["ss_pri"].to_numpy() == pytest.approx((c["dscn_pri"] - c["mcbn_pri"]).to_numpy())
    for row in c.iter_rows(named=True):
        x = s.filter(model_id=row["model_id"])
        ms, mc = float(x["s_log"].to_numpy().mean()), float(x["c_log"].to_numpy().mean())
        assert row["s_pri"] == pytest.approx(2 * (1 - math.exp(-ms)))
        assert row["c_pri"] == pytest.approx(2 * (1 - math.exp(-mc)))
        assert row["ss_pri"] == pytest.approx((row["c_pri"] - row["s_pri"]) / row["c_pri"])
        # residual of 2 y_c - 2 y_s per question, summed by case
        e = x.with_columns(
            e=2 * math.exp(-mc) * (pl.col("c_log") - mc)
            - 2 * math.exp(-ms) * (pl.col("s_log") - ms)
        )
        d = e.group_by("case_id").agg(pl.col("e").sum())["e"].to_numpy()
        se = math.sqrt((d**2).sum() * len(d) / (len(d) - 1)) / x.height
        assert row["se_ss_pri"] == pytest.approx(se / row["c_pri"])


def test_cells_refuse_a_method_standard_benchmarks_lack() -> None:
    with pytest.raises(ValueError, match="can't score"):
        _cells("kit")


def test_custom_cells_take_a_method_per_benchmark() -> None:
    rng = np.random.default_rng(5)
    rows = []
    for b in ("di:ChessBench", "di:Habermas Machine"):
        for i in range(30):
            loss = {x: rng.uniform(0.2, 1.2) for x in custom.LOSSES}
            loss |= {f"{x}_u": 1.5 for x in custom.LOSSES}
            loss |= {f"{x}_r": rng.uniform(0.2, 1.0) for x in custom.RECAL}
            rows.append(
                {
                    "model_id": "m",
                    "benchmark_id": b,
                    "item_id": f"{b}{i}",
                    "case_id": f"{b}{i}",
                    **loss,
                }
            )
    s = pl.DataFrame(rows)
    by = {"di:ChessBench": "kit", "di:Habermas Machine": "log"}
    c, u = custom.build_cells(s, by, 1)
    assert dict(zip(c["benchmark_id"], c["metric"], strict=True)) == by
    alone = custom.build_cells(s.filter(benchmark_id="di:Habermas Machine"), "log", 1)[0]
    assert c.filter(benchmark_id="di:Habermas Machine")["s_pri"].item() == alone["s_pri"].item()
    assert u.height == 2
    with pytest.raises(ValueError, match="no scoring method"):
        custom.build_cells(s, {"di:ChessBench": "kit"}, 1)
