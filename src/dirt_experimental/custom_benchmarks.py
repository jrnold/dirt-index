"""Ways to add BRIGHT, ToolRet, ChessBench and Habermas to the index, compared (JRN-700).

    python -m dirt_experimental.custom_benchmarks cells --loss brier
    python -m dirt_experimental.custom_benchmarks compare --losses brier log kit brier_oh

`cells` writes the index's other cells plus the four benchmarks' cells under one loss family
(src/dirt/scoring/custom.py) to data/experimental/custom_benchmarks/<loss>/, in the index's cell
columns: each loss is a y on [0, 1], lower better, so the index model fits it unchanged
(y = s_pri / 2 around sigmoid(c_b - alpha_b theta)). scripts/fit.py --cells <dir> fits it.

`cells --loss none` writes the other 34 alone, the baseline every variant is compared with.
`compare` reads the fits and writes, under data/experimental/custom_benchmarks/compare/:
models.parquet (capability and rank per model under every variant), benchmarks.parquet (each
benchmark's slope, noise and information share per variant), areas.parquet (information share per
area), cell_corr.parquet (how the four benchmarks' cells agree across loss families, and with the
current capability), and holdout.parquet (90% predictive coverage of held-out cells, the four
benchmarks against the rest). Not part of the index.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl

from dirt import model
from dirt.board import bench_areas
from dirt.paths import CELL_DIR, RUNS, SCORES_CUSTOM, persistent
from dirt.scoring import custom

OUT = Path("data/experimental/custom_benchmarks")
NEW = ("di:BRIGHT", "di:ToolRet", "di:ChessBench", "di:Habermas Machine")
COLS = [
    "model_id",
    "benchmark_id",
    "n",
    "n_cases",
    "accuracy",
    "s_pri",
    "c_pri",
    "ss_pri",
    "se_ss_pri",
    "dscn_pri",
    "mcbn_pri",
]


def load_variant(loss: str) -> pl.DataFrame:
    """A variant's cells, as the model reads them; 'none' is the index without the four."""
    d = OUT / loss
    return model.load(d / "cells.parquet", d / "uniform_brier.parquet")


def fit_path(loss: str, kind: str = "index") -> Path:
    """Where a variant's fit is saved."""
    return OUT / loss / f"{kind}.nc"


def cmd_cells(loss: str) -> None:
    """Write the index cells plus the four benchmarks' cells under one loss family.

    'none' writes the index cells without the four: the baseline.
    """
    out = persistent(OUT / loss)
    out.mkdir(parents=True, exist_ok=True)
    keep = ~pl.col("benchmark_id").is_in(list(NEW))
    base = pl.read_parquet(CELL_DIR / "cells.parquet").filter(keep)
    uni = pl.read_parquet(CELL_DIR / "uniform_brier.parquet").filter(keep)
    if loss == "none":
        base.write_parquet(out / "cells.parquet", compression="zstd")
        uni.write_parquet(out / "uniform_brier.parquet", compression="zstd")
        return
    scores = pl.read_parquet(SCORES_CUSTOM / "item_scores.parquet").filter(
        pl.col("model_id").is_in(base["model_id"].unique().implode())
    )
    c, u = custom.build_cells(scores, loss, pl.read_csv(RUNS).height)
    c = pl.concat(
        [base.with_columns(metric=pl.lit("brier_index")), c.select(*COLS, "metric")],
        how="vertical_relaxed",
    )
    c.write_parquet(out / "cells.parquet", compression="zstd")
    u = u.select(uni.select("benchmark_id", "n_items", "U").columns)
    pl.concat(
        [uni.select("benchmark_id", "n_items", "U"), u], how="vertical_relaxed"
    ).write_parquet(out / "uniform_brier.parquet", compression="zstd")
    new = c.filter(pl.col("benchmark_id").is_in(list(NEW)))
    print(
        new.group_by("benchmark_id")
        .agg(
            cells=pl.len(),
            n=pl.col("n").median(),
            y_uniform=pl.col("c_pri").mean() / 2,
            y_median=pl.col("s_pri").median() / 2,
            ss_median=pl.col("ss_pri").median(),
            se_median=(pl.col("se_ss_pri") * pl.col("c_pri") / 2).median(),
        )
        .sort("benchmark_id")
    )


def _theta(loss: str) -> pl.DataFrame:
    c = load_variant(loss)
    p = model.post(fit_path(loss))
    ids = c.select("j", "model_id").unique().sort("j")["model_id"]
    th = p["theta"]
    return pl.DataFrame(
        {
            "variant": loss,
            "model_id": ids,
            "theta": th.mean(0),
            "theta_sd": th.std(0),
            "rank": (-th.mean(0)).argsort().argsort() + 1,
        }
    )


def _bench(loss: str) -> pl.DataFrame:
    c = load_variant(loss)
    p = model.post(fit_path(loss))
    names = c.select("b", "benchmark_id").unique().sort("b")["benchmark_id"].to_list()
    info = model.information(p, c)
    return pl.DataFrame(
        {
            "variant": loss,
            "benchmark_id": names,
            "area": bench_areas(names),
            "alpha": p["alpha_bs"].mean(0),
            "tau_rel": p["tau"].mean(0) / (p["Cref_bs"].mean(0) / model.W_MAX),
            "info_share": info,
            "cells": c.group_by("b").len().sort("b")["len"],
        }
    )


def _holdout(loss: str) -> pl.DataFrame:
    sys.path.insert(0, "scripts")
    from holdout_check import predictive  # noqa: PLC0415  # ty: ignore[import-not-found]

    c = load_variant(loss)
    J, B = c["j"].n_unique(), c["b"].n_unique()
    test = ~np.load(str(fit_path(loss, "holdout")).removesuffix(".nc") + "_train.npy")
    p = model.post(fit_path(loss, "holdout"))
    se, y = np.full((J, B), np.nan), np.full((J, B), np.nan)
    jj, bb = c["j"].to_numpy(), c["b"].to_numpy()
    se[jj, bb], y[jj, bb] = c["se_ss_pri"].to_numpy(), c["ss_pri"].to_numpy()
    pp = predictive(p, np.nan_to_num(se), np.random.default_rng(0))
    tj, tb = jj[test], bb[test]
    ys = y[tj, tb]
    q5, q95 = np.percentile(pp[:, tj, tb], [5, 95], axis=0)
    med = np.median(pp[:, tj, tb], axis=0)
    new = c.filter(pl.Series(test))["benchmark_id"].is_in(list(NEW)).to_numpy()
    return pl.DataFrame(
        {
            "variant": loss,
            "benchmark_id": c.filter(pl.Series(test))["benchmark_id"],
            "new": new,
            "covered": (ys >= q5) & (ys <= q95),
            "abs_err": np.abs(ys - med),
        }
    )


def cmd_compare(losses: list[str]) -> None:
    """Compare the variants' fits with the current index."""
    out = persistent(OUT / "compare")
    out.mkdir(parents=True, exist_ok=True)
    variants = ["none", *losses]
    th = pl.concat([_theta(v) for v in variants])
    th.write_parquet(out / "models.parquet")
    base = th.filter(variant="none").select("model_id", theta0="theta", rank0="rank")
    j = th.join(base, on="model_id")
    print("capability against the current index:")
    print(
        j.group_by("variant", maintain_order=True).agg(
            r=pl.corr("theta", "theta0"),
            rank_r=pl.corr("rank", "rank0", method="spearman"),
            max_rank_move=(pl.col("rank") - pl.col("rank0")).abs().max(),
            median_rank_move=(pl.col("rank") - pl.col("rank0")).abs().median(),
            top10_kept=((pl.col("rank") <= 10) & (pl.col("rank0") <= 10)).sum(),
        )
    )
    be = pl.concat([_bench(v) for v in variants])
    be.write_parquet(out / "benchmarks.parquet")
    with pl.Config(tbl_rows=40, tbl_cols=12):
        print(
            be.filter(pl.col("benchmark_id").is_in(list(NEW)))
            .select("variant", "benchmark_id", "alpha", "tau_rel", "info_share", "cells")
            .sort("benchmark_id", "variant")
        )
        ar = be.group_by("variant", "area").agg(info=pl.col("info_share").sum(), n=pl.len())
        ar.write_parquet(out / "areas.parquet")
        print(ar.pivot("variant", index="area", values="info").sort("area"))
    ho = [_holdout(v) for v in variants if fit_path(v, "holdout").exists()]
    if ho:
        h = pl.concat(ho)
        h.write_parquet(out / "holdout.parquet")
        print(
            h.group_by("variant", "new", maintain_order=True)
            .agg(cells=pl.len(), coverage90=pl.col("covered").mean(), mae=pl.col("abs_err").mean())
            .sort("variant", "new")
        )
    cmd_cell_corr(losses)


def cmd_cell_corr(losses: list[str]) -> None:
    """How the four benchmarks' cells agree across loss families and with current capability."""
    th0 = _theta("none").select("model_id", theta0="theta")
    rows = []
    cs = {
        v: load_variant(v).filter(pl.col("benchmark_id").is_in(list(NEW))).join(th0, on="model_id")
        for v in losses
    }
    for b in NEW:
        for i, v in enumerate(losses):
            a = cs[v].filter(benchmark_id=b).select("model_id", "ss_pri", "theta0")
            rows.append(
                {
                    "benchmark_id": b,
                    "a": v,
                    "b": "theta_none",
                    "spearman": a.select(pl.corr("ss_pri", "theta0", method="spearman")).item(),
                }
            )
            for w in losses[i + 1 :]:
                bb = cs[w].filter(benchmark_id=b).select("model_id", ss_w="ss_pri")
                m = a.join(bb, on="model_id")
                rows.append(
                    {
                        "benchmark_id": b,
                        "a": v,
                        "b": w,
                        "spearman": m.select(pl.corr("ss_pri", "ss_w", method="spearman")).item(),
                    }
                )
    r = pl.DataFrame(rows)
    out = persistent(OUT / "compare")
    out.mkdir(parents=True, exist_ok=True)
    r.write_parquet(out / "cell_corr.parquet")
    with pl.Config(tbl_rows=60):
        print(r.pivot("benchmark_id", index=["a", "b"], values="spearman"))


BOARD_NAME = {
    "di:BRIGHT": "BRIGHT",
    "di:ToolRet": "ToolRet",
    "di:ChessBench": "ChessBench",
    "di:Habermas Machine": "Habermas",
}


def cmd_board() -> None:
    """Check the scoring against the board: the kit-style metric per model against the board's."""
    from dirt.board import board_file  # noqa: PLC0415

    bm = board_file("benchmarks.parquet")
    names = bm["benchmark"].unique().to_list()
    pick = {
        b: next((x for x in names if x.lower().startswith(n.lower())), None)
        for b, n in BOARD_NAME.items()
    }
    print("board names:", pick)
    runs = pl.read_csv(RUNS).select("model_id", "di_model")
    s = pl.read_parquet(SCORES_CUSTOM / "item_scores.parquet")
    ours = s.group_by("model_id", "benchmark_id").agg(ours=1 - pl.col("kit").mean(), n=pl.len())
    rows = []
    for b, name in pick.items():
        if name is None:
            continue
        bb = bm.filter(benchmark=name).select(di_model="model", board="score", requests="requests")
        m = ours.filter(benchmark_id=b).join(runs, on="model_id").join(bb, on="di_model")
        d = (m["ours"] - m["board"]).abs()
        rows.append(
            {
                "benchmark_id": b,
                "board": name,
                "models": m.height,
                "r": m.select(pl.corr("ours", "board")).item(),
                "median_abs_diff": d.median(),
                "max_abs_diff": d.max(),
                "share_within_0.005": (d < 0.005).mean(),
                "metric": bm.filter(benchmark=name)["metric"][0],
            }
        )
    out = persistent(OUT / "compare")
    out.mkdir(parents=True, exist_ok=True)
    df = pl.DataFrame(rows)
    df.write_parquet(out / "board.parquet")
    with pl.Config(tbl_cols=12, tbl_width_chars=160):
        print(df)


def _split_half(scores: pl.DataFrame, loss: str) -> float:
    """Spearman-Brown split-half reliability of cell means across models (items split by hash)."""
    s = scores.with_columns(half=pl.col("item_id").hash(7) % 2)
    m = (
        s.group_by("model_id", "half")
        .agg(pl.col(loss).mean())
        .pivot("half", index="model_id", values=loss)
    )
    r = float(m.select(pl.corr("0", "1", method="spearman")).item())
    return 2 * r / (1 + r)


def cmd_diagnose() -> None:
    """What each loss family measures on the four benchmarks, without the fits."""
    out = persistent(OUT / "compare")
    out.mkdir(parents=True, exist_ok=True)
    s = pl.read_parquet(SCORES_CUSTOM / "item_scores.parquet")
    items = pl.read_parquet(SCORES_CUSTOM / "items.parquet")
    rel = []
    for b in NEW:
        sb = s.filter(benchmark_id=b)
        for loss in ("brier", "log", "kit", "regret"):
            if sb[loss].is_nan().all():
                continue
            rel.append({"benchmark_id": b, "loss": loss, "split_half": _split_half(sb, loss)})
    r = pl.DataFrame(rel)
    r.write_parquet(out / "reliability.parquet")
    print("split-half reliability across models:")
    print(r.pivot("loss", index="benchmark_id", values="split_half"))

    # Habermas: how much the panel's own noise caps the brier and log skill
    h = (
        items.filter(benchmark_id="di:Habermas Machine")
        .with_columns(
            n=pl.col("q").list.len(),
            floor_b=1 - pl.col("q").list.eval(pl.element() ** 2).list.sum(),
            floor_l=-pl.col("q")
            .list.eval(
                pl.when(pl.element() > 0).then(pl.element() * pl.element().log()).otherwise(0)
            )
            .list.sum(),
            qmax=pl.col("q").list.max(),
        )
        .with_columns(u_b=1 - 1 / pl.col("n"), u_l=pl.col("n").log())
    )
    qmax, floor_b, u_b, u_l = (
        float(h.select(pl.col(c).mean()).item()) for c in ("qmax", "floor_b", "u_b", "u_l")
    )
    gain_l = float(h.select((pl.col("u_l") - pl.col("floor_l")).mean()).item())
    print(
        "Habermas label: mean top share of q_boot",
        round(qmax, 3),
        "| best possible brier skill",
        round(1 - floor_b / u_b, 3),
        "| best possible log gain (nats)",
        round(gain_l, 3),
        "of",
        round(u_l, 3),
    )

    # ChessBench: sharpness (mean top probability) against accuracy, and what brier and log track
    resp = pl.read_parquet(SCORES_CUSTOM / "responses.parquet")
    ch = (
        resp.join(
            items.filter(benchmark_id="di:ChessBench").select("item_id"), on="item_id", how="semi"
        )
        .with_columns(top=pl.col("p").list.max())
        .group_by("model_id")
        .agg(sharp=pl.col("top").mean())
        .join(
            s.filter(benchmark_id="di:ChessBench")
            .group_by("model_id")
            .agg(
                acc=1 - pl.col("kit").mean(),
                brier=pl.col("brier").mean(),
                log=pl.col("log").mean(),
                regret=pl.col("regret").mean(),
            ),
            on="model_id",
        )
    )
    ch.write_parquet(out / "chess_models.parquet")
    print("ChessBench, Spearman across models:")
    print(
        ch.select(
            acc_sharp=pl.corr("acc", "sharp", method="spearman"),
            brier_acc=pl.corr("brier", "acc", method="spearman"),
            brier_sharp=pl.corr("brier", "sharp", method="spearman"),
            log_acc=pl.corr("log", "acc", method="spearman"),
            log_sharp=pl.corr("log", "sharp", method="spearman"),
            regret_acc=pl.corr("regret", "acc", method="spearman"),
        )
    )
    print(
        ch.select(pl.col("sharp", "acc").quantile(q).name.suffix(f"_q{q}") for q in (0.1, 0.5, 0.9))
    )

    # Retrieval: the overall level of P(relevant), which the set-based losses ignore
    rt = items.filter(pl.col("kind") == "retrieval").select("item_id", "benchmark_id", "gold")
    lv = (
        resp.join(rt, on="item_id")
        .explode("p", "gold")
        .group_by("model_id", "benchmark_id")
        .agg(
            p_gold=pl.col("p").filter(pl.col("gold") > 0).mean(),
            p_unjudged=pl.col("p").filter(pl.col("gold") == 0).mean(),
        )
    )
    th0 = _theta("none").select("model_id", "theta")
    lv = lv.join(th0, on="model_id")
    lv.write_parquet(out / "retrieval_levels.parquet")
    print("retrieval: mean P(relevant) on gold and unjudged candidates, across models")
    print(
        lv.group_by("benchmark_id").agg(
            pl.col("p_gold").median().alias("p_gold_med"),
            pl.col("p_unjudged").median().alias("p_unj_med"),
            pl.col("p_unjudged").quantile(0.1).alias("p_unj_q10"),
            pl.col("p_unjudged").quantile(0.9).alias("p_unj_q90"),
            r_level_theta=pl.corr("p_unjudged", "theta", method="spearman"),
        )
    )


def main() -> None:
    """Command line."""
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cells")
    c.add_argument("--loss", required=True, choices=("none", *custom.LOSSES))
    k = sub.add_parser("compare")
    k.add_argument("--losses", nargs="+", required=True)
    sub.add_parser("board")
    sub.add_parser("diagnose")
    k2 = sub.add_parser("cell-corr")
    k2.add_argument("--losses", nargs="+", required=True)
    a = ap.parse_args()
    if a.cmd == "cells":
        cmd_cells(a.loss)
    elif a.cmd == "diagnose":
        cmd_diagnose()
    elif a.cmd == "board":
        cmd_board()
    elif a.cmd == "compare":
        cmd_compare(a.losses)
    else:
        cmd_cell_corr(a.losses)


if __name__ == "__main__":
    main()
