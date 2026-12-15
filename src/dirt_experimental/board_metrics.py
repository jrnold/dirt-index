"""Experimental: the index with every benchmark scored by the Decision Index's own metric (JRN-719).

The index scores each benchmark with a Brier score of the probabilities the model stated. The
Decision Index (the kit) scores one fixed way of using them: the model's own answer (its `choice`
field, or P(yes) >= 0.5) against the answer key, as accuracy, case exact accuracy, macro-F1, F1 on
one class, per-review F1 or nDCG@10. Most of these are not proper scores. This module fits the
index on those metrics instead, to see how much the choice of metric moves capability, the ranks
and the information shares.

    score    each model's board metric per benchmark, with the kit's own code (point estimate) and
             a delete-a-block jackknife over 20 blocks of cases (SE)
    board    check the scores against the pinned board
    cells    the metrics as index cells: y = 1 - metric, with the spec's chance value as the
             reference (C_b = 2 (1 - chance)), in data/experimental/board_metrics/cells/
    compare  the fit against the Brier index and the board

The kit is imported from its checkout (params.yaml local.kit), as the suite stage uses it. Rows are
the kit's: the edition's rows less its excluded rows (whole rows, unlike score.py, which drops
excluded questions). PhishNChips enters once, on its `verdict` field as the board scores it, so the
variant has 37 benchmarks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

from dirt import model
from dirt.board import bench_areas, board_file
from dirt.paths import CELL_DIR, KIT_SPEC, RUNS, persistent

OUT = Path("data/experimental/board_metrics")
N_BLOCKS = 20
MIN_COVERAGE = 0.5  # as score.py: a cell scoring under half its benchmark's requests is dropped
SARCASM_TRACK = "iSarcasmEval-A-En"  # the board's iSarcasmEval score: sarcastic F1, track A, En
_ROWS: dict[int, list[dict[str, Any]]] = {}


def kit_dir() -> Path:
    """The kit checkout, from params.yaml."""
    return Path(yaml.safe_load(Path("params.yaml").read_text())["local"]["kit"]).expanduser()


def _import_kit() -> None:
    if str(kit_dir()) not in sys.path:
        sys.path.insert(0, str(kit_dir()))


def spec() -> dict[str, Any]:
    """The 0.3 index recipe."""
    return json.loads(KIT_SPEC.read_text())


def index_rows() -> dict[int, list[dict[str, Any]]]:
    """The index benchmarks' rows, by catalog id, as the kit selects them."""
    _import_kit()
    from decision_index.suite.io import Suite  # noqa: PLC0415  # ty: ignore[import-not-found]

    from dirt.scoring.suite import SUITE  # noqa: PLC0415

    ids = {int(i) for a in spec()["areas"] for i in a["benchmarks"]}
    out: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in Suite(SUITE, "0.3").rows(apply_exclusions=True):
        n = r["_evaluation"]["catalog_id"]
        if n in ids:
            out[n].append(r)
    out[40] = [r for r in out[40] if r["_evaluation"]["track"] == SARCASM_TRACK]
    return dict(out)


def metric(n: int, rows: list[dict[str, Any]], res: dict[str, Any]) -> tuple[float | None, int]:
    """The board's metric for one benchmark and one model, and the requests it scored."""
    _import_kit()
    from decision_index.scoring import added, report  # noqa: PLC0415  # ty: ignore[import-not-found]

    sp = spec()
    if str(n) in sp["added"]:
        v = added.report(n, rows, res)
        return _num(v.get("score")), int(v.get("answered") or 0)
    over = {int(k): (v["name"], v["key"]) for k, v in sp["metrics"].items()}
    s = report.benchmark_summary(None, res, "dirt", rows=rows, metrics=over)["benchmarks"][0]
    if n == 40:
        f = (s.get("detail") or {}).get("positive_f1_by_field") or {}
        return _num(f.get("sarcastic")), int(s["scored_requests"])
    return _num(s["score"]), int(s["scored_requests"])


def _num(x: object) -> float | None:
    return None if x is None else float(x)  # ty: ignore[invalid-argument-type]


def _block(group_id: str) -> int:
    return (
        int(hashlib.md5(("jk" + group_id).encode(), usedforsecurity=False).hexdigest()[:8], 16)
        % N_BLOCKS
    )


def _init() -> None:
    _ROWS.update(index_rows())


def score_model(args: tuple[str, str]) -> list[dict[str, Any]]:
    """Every index benchmark's metric for one model, with its jackknife SE."""
    path, model_id = args
    _import_kit()
    from decision_index.scoring import report  # noqa: PLC0415  # ty: ignore[import-not-found]

    res = report.load_results(path)
    out = []
    for n, rows in _ROWS.items():
        value, scored = metric(n, rows, res)
        if value is None or not scored:
            continue
        blocks = [_block(r["_evaluation"]["group_id"]) for r in rows]
        reps = []
        for g in range(N_BLOCKS):
            keep = [r for r, b in zip(rows, blocks, strict=True) if b != g]
            v, k = metric(n, keep, res)
            if v is not None and k:
                reps.append(v)
        se = (
            math.sqrt(
                (len(reps) - 1) / len(reps) * float(np.sum((np.array(reps) - np.mean(reps)) ** 2))
            )
            if len(reps) > 1
            else None
        )
        out.append(
            {
                "model_id": model_id,
                "catalog_id": n,
                "value": float(value),
                "se": se,
                "scored": scored,
                "requests": len(rows),
            }
        )
    return out


def cmd_score(workers: int) -> None:
    """Score every model; writes OUT/scores.parquet."""
    sys.path.insert(0, "scripts")
    from score import results_file  # noqa: PLC0415  # ty: ignore[import-not-found]

    out = persistent(OUT)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(str(results_file(r)), r["model_id"]) for r in pl.read_csv(RUNS).iter_rows(named=True)]
    got = []
    with ProcessPoolExecutor(workers, initializer=_init) as ex:
        for (_, m), recs in zip(jobs, ex.map(score_model, jobs), strict=True):
            print(f"{m}: {len(recs)} benchmarks", flush=True)
            got += recs
    names = {n: rs[0]["_evaluation"]["dataset"] for n, rs in index_rows().items()}
    df = pl.DataFrame(got).with_columns(
        dataset=pl.col("catalog_id").replace_strict(names, return_dtype=pl.String)
    )
    df.write_parquet(out / "scores.parquet", compression="zstd")
    print(
        df.group_by("dataset")
        .agg(models=pl.len(), value=pl.col("value").median(), se=pl.col("se").median())
        .sort("dataset")
    )


def _board_name(dataset: str, names: list[str]) -> str | None:
    low = {x.lower(): x for x in names}
    if dataset.lower() in low:
        return low[dataset.lower()]
    hits = [x for x in names if dataset.lower().startswith(x.lower())]
    return max(hits, key=len) if hits else None


def cmd_board() -> None:
    """Check the scores against the pinned board, benchmark by benchmark."""
    s = pl.read_parquet(OUT / "scores.parquet")
    bm = board_file("benchmarks.parquet")
    names = bm["benchmark"].unique().to_list()
    runs = pl.read_csv(RUNS).select("model_id", "di_model")
    rows = []
    for d in s["dataset"].unique().sort().to_list():
        name = _board_name(d, names)
        b = bm.filter(benchmark=name).select(di_model="model", board="score", metric="metric")
        m = s.filter(dataset=d).join(runs, on="model_id").join(b, on="di_model").drop_nulls("board")
        diff = (m["value"] - m["board"]).abs()
        rows.append(
            {
                "dataset": d,
                "board": name,
                "metric": m["metric"][0] if m.height else None,
                "models": m.height,
                "r": m.select(pl.corr("value", "board")).item(),
                "median_abs_diff": diff.median(),
                "max_abs_diff": diff.max(),
            }
        )
    df = pl.DataFrame(rows)
    df.write_parquet(persistent(OUT) / "board_check.parquet")
    with pl.Config(tbl_rows=50, tbl_width_chars=200, fmt_str_lengths=40):
        print(df)


def cmd_cells() -> None:
    """The metrics as index cells, with the chance value as each benchmark's reference."""
    s = pl.read_parquet(OUT / "scores.parquet")
    chance = {int(k): v["chance"] for k, v in spec()["chance"].items()}
    s = s.with_columns(
        benchmark_id=pl.lit("di:") + pl.col("dataset"),
        chance=pl.col("catalog_id").replace_strict(chance, return_dtype=pl.Float64),
    ).filter(pl.col("scored") >= MIN_COVERAGE * pl.col("requests"))
    y, yu = 1 - pl.col("value"), 1 - pl.col("chance")
    # The model's noise shrinks to 0 at the bounds, so a cell at (or next to) 0 or 1 whose
    # jackknife SE is (nearly) 0, every case right or wrong, makes the likelihood unbounded or
    # nearly so, and the sampler can't move. Each SE is floored at the binomial SE of a cell at the
    # bound, with a continuity correction: y0 = 0.5 / (N + 1) over N scored requests, about 0.7 / N.
    # It binds only next to the bounds.
    y0 = 0.5 / (pl.col("scored") + 1)
    se = pl.max_horizontal(pl.col("se").fill_null(0.0), (y0 * (1 - y0) / pl.col("scored")).sqrt())
    c = s.select(
        "model_id",
        "benchmark_id",
        n=pl.col("scored"),
        n_cases=pl.col("scored"),
        accuracy=pl.lit(None, pl.Float64),
        s_pri=2 * y,
        c_pri=2 * yu,
        ss_pri=1 - y / yu,
        se_ss_pri=se / yu,
        dscn_pri=pl.lit(None, pl.Float64),
        mcbn_pri=pl.lit(None, pl.Float64),
        metric=pl.lit("board"),
    )
    d = persistent(OUT / "cells")
    d.mkdir(parents=True, exist_ok=True)
    c.sort("benchmark_id", "model_id").write_parquet(d / "cells.parquet", compression="zstd")
    u = s.group_by("benchmark_id").agg(
        n_items=pl.col("requests").first(), U=2 * (1 - pl.col("chance").first())
    )
    u.sort("benchmark_id").write_parquet(d / "uniform_brier.parquet", compression="zstd")
    print(
        c.group_by("benchmark_id")
        .agg(
            cells=pl.len(),
            y_chance=pl.col("c_pri").first() / 2,
            y_median=pl.col("s_pri").median() / 2,
            se=(pl.col("se_ss_pri") * pl.col("c_pri") / 2).median(),
        )
        .sort("benchmark_id")
    )


def _models(c: pl.DataFrame, p: dict[str, np.ndarray], tag: str) -> pl.DataFrame:
    ids = c.select("j", "model_id").unique().sort("j")["model_id"]
    th = p["theta"]
    return pl.DataFrame(
        {
            "model_id": ids,
            f"theta_{tag}": th.mean(0),
            f"rank_{tag}": (-th.mean(0)).argsort().argsort() + 1,
        }
    )


def _benches(c: pl.DataFrame, p: dict[str, np.ndarray], tag: str) -> pl.DataFrame:
    names = c.select("b", "benchmark_id").unique().sort("b")["benchmark_id"].to_list()
    return pl.DataFrame(
        {
            "benchmark_id": names,
            "area": bench_areas(names),
            f"info_{tag}": model.information(p, c),
            f"alpha_{tag}": p["alpha_bs"].mean(0),
        }
    )


def cmd_compare(fit: Path, holdout_cells: Path) -> None:
    """The board-metric index against the Brier index (data/fits/index.nc) and the board."""
    out = persistent(OUT / "compare")
    out.mkdir(parents=True, exist_ok=True)
    cb = model.load(CELL_DIR / "cells.parquet", CELL_DIR / "uniform_brier.parquet")
    pb = model.post(Path("data/fits/index.nc"))
    ck = model.load(OUT / "cells" / "cells.parquet", OUT / "cells" / "uniform_brier.parquet")
    pk = model.post(fit)
    m = _models(cb, pb, "brier").join(_models(ck, pk, "board"), on="model_id")
    # each model's mean miscalibration over its Brier cells (skill points), as a calibration proxy
    mis = (
        pl.read_parquet(CELL_DIR / "cells.parquet")
        .group_by("model_id")
        .agg(miscal=100 * pl.col("mcbn_pri").mean())
    )
    runs = pl.read_csv(RUNS).select("model_id", "di_model")
    lb = board_file("leaderboard.parquet")
    key = "full_score"  # the board's index over every benchmark
    lb = (
        lb.select(di_model="model", board_index=key)
        .group_by("di_model")
        .agg(pl.col("board_index").max())
    )
    m = (
        m.join(mis, on="model_id", how="left")
        .join(runs, on="model_id", how="left")
        .join(lb, on="di_model", how="left")
        .with_columns(rank_move=pl.col("rank_board") - pl.col("rank_brier"))
    )
    m.write_parquet(out / "models.parquet")
    print("capability, board metrics against Brier:")
    print(
        m.select(
            r=pl.corr("theta_board", "theta_brier"),
            rank_r=pl.corr("rank_board", "rank_brier", method="spearman"),
            max_rank_move=pl.col("rank_move").abs().max(),
            median_rank_move=pl.col("rank_move").abs().median(),
            top10_kept=((pl.col("rank_board") <= 10) & (pl.col("rank_brier") <= 10)).sum(),
        )
    )
    print("Spearman with the board's own index, and rank move against miscalibration:")
    print(
        m.drop_nulls("board_index").select(
            brier_vs_board=pl.corr("theta_brier", "board_index", method="spearman"),
            boardmetric_vs_board=pl.corr("theta_board", "board_index", method="spearman"),
            move_vs_miscal=pl.corr("rank_move", "miscal", method="spearman"),
            models=pl.len(),
        )
    )
    with pl.Config(tbl_rows=12):
        print(
            m.sort("rank_move")
            .select("model_id", "rank_brier", "rank_board", "rank_move", "miscal")
            .head(6)
        )
        print(
            m.sort("rank_move")
            .select("model_id", "rank_brier", "rank_board", "rank_move", "miscal")
            .tail(6)
        )
    b = _benches(cb, pb, "brier").join(
        _benches(ck, pk, "board").drop("area"), on="benchmark_id", how="full", coalesce=True
    )
    b.write_parquet(out / "benchmarks.parquet")
    with pl.Config(tbl_rows=45):
        print(b.sort("info_board", descending=True, nulls_last=True))
        a = (
            b.group_by("area")
            .agg(pl.col("info_brier").sum(), pl.col("info_board").sum())
            .sort("area")
        )
        a.write_parquet(out / "areas.parquet")
        print(a)
    h = pl.read_parquet(holdout_cells).with_columns(
        covered=(pl.col("ss") >= pl.col("pred_lo90")) & (pl.col("ss") <= pl.col("pred_hi90"))
    )
    h.write_parquet(out / "holdout.parquet")
    print(
        h.select(
            cells=pl.len(),
            coverage90=pl.col("covered").mean(),
            median_abs_err=(pl.col("ss") - pl.col("pred_median")).abs().median(),
        )
    )
    with pl.Config(tbl_rows=45):
        print(
            h.group_by("benchmark_id")
            .agg(cells=pl.len(), coverage90=pl.col("covered").mean())
            .sort("coverage90")
        )


def main() -> None:
    """Command line."""
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--workers", type=int, default=min(5, os.cpu_count() or 1))
    sub.add_parser("board")
    sub.add_parser("cells")
    k = sub.add_parser("compare")
    k.add_argument("--fit", type=Path, default=OUT / "index.nc")
    k.add_argument("--holdout-cells", type=Path, default=OUT / "holdout_cells.parquet")
    a = ap.parse_args()
    if a.cmd == "score":
        cmd_score(a.workers)
    elif a.cmd == "board":
        cmd_board()
    elif a.cmd == "cells":
        cmd_cells()
    else:
        cmd_compare(a.fit, a.holdout_cells)


if __name__ == "__main__":
    main()
