"""Whether the index predicts out of sample better than simpler summaries.

    uv run python scripts/validation.py [--n-rep 5] [--mask 0.4] [--n-mask 10]

Compares four per-model summaries of the public suite:

- irt: the skill theta of the index model, refit by MAP. The index is increasing in theta, so
  ranks and monotone maps are the same for both.
- avg_ss: the mean Brier skill over the benchmarks the model ran.
- avg_acc: the mean accuracy over the benchmarks the model ran.
- jev: the Jev Decision Index's public score, recomputed from the board snapshot's per-benchmark
  native scores with the kit's 0.3 recipe (chance correction floored at 0, gold weights 1.2 inside
  an area, fixed area weights). It reproduces the board's public_score to a mean absolute 0.04
  points. jev_ours is the same recipe restricted to the benchmarks in our 39, which isolates the
  aggregation from the board's extra benchmarks. A cell hidden from a model (held out or masked)
  is hidden from both; jev still uses the board benchmarks outside our 39, which no test hides
  except a held-out domain's.

Tests:

1. Benchmark families held out (36: ARC, MMLU and PhishNChips pair two benchmarks). Each summary is
   recomputed without the family (irt by a MAP refit with that family's cells weighted 0; jev with
   its board benchmark dropped) and used to predict each model's accuracy and Brier skill on the
   held-out benchmarks.
2. The board's five capability domains held out, the same way (jev drops the whole board area,
   including the board benchmarks outside our 39).
3. Families held out with 40% of each model's remaining cells hidden at random (--mask), the
   incomplete-coverage case that plain averages handle worst.
4. The board's private Full score: Spearman and Pearson with each full-data summary, all models
   and the top 30 by Full, with model-bootstrap intervals; and again with cells hidden (--n-mask
   masks).

Prediction is the same for every summary: an increasing (isotonic) map from summary to held-out
score, fitted on the other models, 5-fold over models, repeated --n-rep times. Spearman needs no
map. For Brier skill, irt_curve also predicts with the IRT curve itself: the held-out benchmark's
bounded logistic in theta, fitted by least squares on the training models.

Writes data/checks/validation/: per_bench.parquet (held-out unit, benchmark, summary, target,
Spearman, RMSE, MAE, n), preds.parquet (cross-fitted predictions per cell), full.parquet (Full-score
correlations with bootstrap intervals), agg.parquet (the tables printed at the end), theta.parquet
(each refit's skills).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import duckdb
import numpy as np
import polars as pl
from scipy.optimize import isotonic_regression, least_squares
from scipy.stats import pearsonr, spearmanr

from skill_index import model
from skill_index.anchor import anchored as anchored_at
from skill_index.anchor import theta0_mode
from skill_index.board import AREA_NAME, bench_areas, board_file, family_of
from skill_index.model import W_MAX, post
from skill_index.paths import CHECKS, FITS, KIT_SPEC, RUNS, persistent

ANCHOR = "di__jev1140"
# Board names that differ from the 0.3 spec's names.
SPEC_ALIAS = {
    "CLINC150+OOS": 5,
    "Home appliance simulator": 9,
    "POP909-CL": 22,
    "Habermas Machine": 50,
    "PhishNChips phishing decisions": 56,
}
AREA_ID = {
    "Knowledge & reasoning": "knowledge",
    "Language understanding": "language",
    "Retrieval & classification": "retrieval",
    "Tools & automation": "tools",
    "Arts & human taste": "arts",
}
SUMMARIES = ["irt", "avg_ss", "avg_acc", "jev", "jev_ours"]


class Jev:
    """The board's 0.3 public score from per-benchmark native scores, with benchmarks dropped."""

    def __init__(self) -> None:
        """Read the 0.3 spec and the snapshot's per-benchmark scores."""
        self.s = json.loads(KIT_SPEC.read_text())
        bp = board_file("benchmarks.parquet")
        self.name2id = {v["name"]: int(k) for k, v in self.s["chance"].items()} | SPEC_ALIAS
        self.index_ids = {n for a in self.s["areas"] for n in a["benchmarks"]}
        self.area_of = {n: a["id"] for a in self.s["areas"] for n in a["benchmarks"]}
        # Per model and board benchmark id: chance-corrected skill, floored at 0.
        self.v: dict[str, dict[int, float]] = {}
        for r in bp.iter_rows(named=True):
            n = self.name2id.get(r["benchmark"])
            if n is None or n not in self.index_ids:
                continue
            ch = self.s["chance"][str(n)]["chance"]
            cov = r["answered"] / r["requests"] if r["requests"] else 1.0
            raw = (r["score"] or 0.0) * cov
            sk = min(1.0, max(0.0, (raw - ch) / (1 - ch))) if ch < 1 else raw
            self.v.setdefault(r["model"], {})[n] = sk

    def board_id(self, benchmark_id: str) -> int | None:
        """Our benchmark's board id in the index, or None if the index doesn't count it."""
        nm = benchmark_id.split(":", 1)[-1]
        n = self.name2id.get(AREA_NAME.get(nm, nm))
        return n if n in self.index_ids else None

    def score(
        self,
        model: str,
        keep: set[int] | None = None,
        drop: set[int] | frozenset[int] = frozenset(),
    ) -> float:
        """Public score of a model over the kept index benchmarks (all if keep is None)."""
        v = self.v.get(model)
        if v is None or len(v) == 0:
            return float("nan")
        tot = wsum = 0.0
        for a in self.s["areas"]:
            ids = [n for n in a["benchmarks"] if n in v and n not in drop]
            if keep is not None:
                ids = [n for n in ids if n in keep]
            if not ids:
                continue
            w = {n: self.s["gold"].get(str(n), 1.0) for n in ids}
            t = sum(w.values())
            aw = self.s["area_sizing"]["fixed"][a["id"]]
            tot += aw * sum(w[n] / t * v[n] for n in ids)
            wsum += aw
        return float(100 * tot / wsum) if wsum else float("nan")


def iso_predict(x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray) -> np.ndarray:
    """Increasing least-squares map fitted on (x_tr, y_tr), evaluated at x_te (flat beyond)."""
    o = np.argsort(x_tr, kind="stable")
    fit = isotonic_regression(y_tr[o]).x
    return np.interp(x_te, x_tr[o], fit)


def curve_predict(t_tr: np.ndarray, y_tr: np.ndarray, t_te: np.ndarray, C: float) -> np.ndarray:
    """Brier skill from the IRT curve 1 - (W/C) sigmoid(c - a theta), fitted on the training set."""

    def f(p: np.ndarray, t: np.ndarray) -> np.ndarray:
        return 1 - W_MAX / C / (1 + np.exp(-(p[0] - np.exp(p[1]) * t)))

    p = least_squares(lambda p: f(p, t_tr) - y_tr, x0=np.array([-2.0, 0.0])).x
    return f(p, t_te)


def predict_bench(  # noqa: PLR0917
    X: dict[str, np.ndarray],
    y: np.ndarray,
    C: float | None,
    n_rep: int,
    rng: np.random.Generator,
    folds: int = 5,
) -> dict[str, np.ndarray]:
    """Cross-fitted predictions of y from each summary, averaged over repeats."""
    n = len(y)
    out = {k: np.zeros(n) for k in X}
    if C is not None:
        out["irt_curve"] = np.zeros(n)
    for _ in range(n_rep):
        f = rng.permutation(n) % folds
        for k in range(folds):
            te, tr = f == k, f != k
            for s, x in X.items():
                out[s][te] += iso_predict(x[tr], y[tr], x[te]) / n_rep
            if C is not None:
                out["irt_curve"][te] += curve_predict(X["irt"][tr], y[tr], X["irt"][te], C) / n_rep
    return out


def summaries(  # noqa: PLR0917
    c: pl.DataFrame,
    w: np.ndarray,
    theta: np.ndarray,
    models: list[str],
    names: dict[str, str],
    jev: Jev,
    drop_board: set[int],
    keep_ours: set[int],
) -> dict[str, np.ndarray]:
    """Each model's summaries from its cells with weight 1 (masked and held-out cells excluded)."""
    k = c.with_columns(w=pl.Series(w)).filter(pl.col("w") > 0)
    rel = duckdb.sql("select model_id, avg(ss_pri) ss, avg(accuracy) acc from k group by 1")
    if rel is None:
        raise RuntimeError("summary query returned nothing")
    avg = {r[0]: (r[1], r[2]) for r in rel.fetchall()}
    # A cell hidden from a model (held out or masked) is hidden from its jev scores too: the
    # board benchmarks of ours the model keeps, per model.
    seen: dict[str, set[int]] = {}
    for m, b in k.select("model_id", "benchmark_id").iter_rows():
        n = jev.board_id(b)
        if n is not None:
            seen.setdefault(m, set()).add(n)
    return {
        "irt": theta,
        "avg_ss": np.array([avg.get(m, (np.nan, np.nan))[0] for m in models]),
        "avg_acc": np.array([avg.get(m, (np.nan, np.nan))[1] for m in models]),
        "jev": np.array(
            [
                jev.score(names.get(m, m), drop=drop_board | (keep_ours - seen.get(m, set())))
                for m in models
            ]
        ),
        "jev_ours": np.array(
            [jev.score(names.get(m, m), keep=keep_ours & seen.get(m, set())) for m in models]
        ),
    }


def boot_mean(
    v: np.ndarray, groups: np.ndarray, rng: np.random.Generator, n: int = 2000
) -> tuple[float, float, float]:
    """Mean of v and its 90% interval, resampling the groups (clusters) with replacement."""
    g = np.unique(groups)
    idx = [np.flatnonzero(groups == x) for x in g]
    bs = []
    for _ in range(n):
        pick = rng.integers(0, len(g), len(g))
        bs.append(np.mean(np.concatenate([v[idx[i]] for i in pick])))
    return float(np.mean(v)), float(np.percentile(bs, 5)), float(np.percentile(bs, 95))


def main() -> None:  # noqa: PLR0912, PLR0915
    """Run every test and save the tables."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-rep", type=int, default=5, help="repeats of the 5-fold model split")
    ap.add_argument("--mask", type=float, default=0.4, help="share of cells hidden in test 3")
    ap.add_argument("--n-mask", type=int, default=10, help="masks for the Full-score test")
    ap.add_argument("--fit", type=Path, default=FITS / "index.nc")
    ap.add_argument("--out", type=Path, default=CHECKS / "validation")
    ap.add_argument("--max-units", type=int, default=None, help="smoke test: first units only")
    ap.add_argument(
        "--full-only", action="store_true", help="rerun test 4 only; reuse per_bench.parquet"
    )
    a = ap.parse_args()
    out = persistent(a.out)
    out.mkdir(parents=True, exist_ok=True)
    c = model.load()
    models = sorted(c["model_id"].unique())
    benches = sorted(c["benchmark_id"].unique())
    names = dict(pl.read_csv(RUNS).select("model_id", "di_model").unique().iter_rows())
    jev = Jev()
    bid = {b: jev.board_id(b) for b in benches}
    ours = {v for v in bid.values() if v is not None}
    fam = {b: family_of(b) for b in benches}
    dom = dict(zip(benches, bench_areas(benches), strict=True))
    Cb = dict(c.group_by("benchmark_id").agg(pl.col("c_pri").mean()).iter_rows())
    bcol = c["benchmark_id"].to_numpy()
    ones = np.ones(c.height)
    t0 = time.time()
    mp0 = model.find_map(model.build(c, w=ones), model.start(c))
    print(f"full-data MAP in {time.time() - t0:.0f} s", flush=True)

    def refit(w: np.ndarray) -> np.ndarray:
        m = model.build(c, w=w)
        return model.find_map(m, {v.name: mp0[v.name] for v in m.free_RVs})["theta"]

    rng = np.random.default_rng(93)
    per, preds, thetas = [], [], []
    tests = [
        ("family", sorted(set(fam.values())), fam, 0.0),
        ("domain", sorted(set(dom.values())), dom, 0.0),
    ]
    if a.full_only:
        tests = []
    if a.mask > 0 and not a.full_only:
        tests.append(("family_masked", sorted(set(fam.values())), fam, a.mask))
    for test, units, unit_of, mask in tests:
        for u in units[: a.max_units]:
            held = [b for b in benches if unit_of[b] == u]
            w = np.where(np.isin(bcol, held), 0.0, 1.0)
            if mask > 0:
                w = np.where(rng.random(c.height) < mask, 0.0, w)
            th = refit(w)
            thetas.append(pl.DataFrame({"test": test, "unit": u, "model_id": models, "theta": th}))
            if test == "domain":
                area = AREA_ID[u]
                drop_board = {n for n, ar in jev.area_of.items() if ar == area}
            else:
                drop_board = {n for b in held if (n := bid[b]) is not None}
            keep_ours = ours - drop_board
            X = summaries(c, w, th, models, names, jev, drop_board, keep_ours)
            for b in held:
                cb = c.filter(benchmark_id=b)
                jj = cb["j"].to_numpy()
                ok = np.all([np.isfinite(X[s][jj]) for s in SUMMARIES], axis=0)
                jj = jj[ok]
                Xb = {s: X[s][jj] for s in SUMMARIES}
                for tgt, col in (("acc", "accuracy"), ("ss", "ss_pri")):
                    y = cb[col].to_numpy()[ok]
                    pr = predict_bench(Xb, y, Cb[b] if tgt == "ss" else None, a.n_rep, rng)
                    for s, p in pr.items():
                        rho = spearmanr(Xb["irt" if s == "irt_curve" else s], y).statistic
                        err = p - y
                        per.append(
                            {
                                "test": test,
                                "unit": u,
                                "benchmark_id": b,
                                "summary": s,
                                "target": tgt,
                                "spearman": float(rho),
                                "rmse": 100 * float(np.sqrt(np.mean(err**2))),
                                "mae": 100 * float(np.mean(np.abs(err))),
                                "n": len(y),
                            }
                        )
                        preds.append(
                            pl.DataFrame(
                                {
                                    "test": test,
                                    "unit": u,
                                    "benchmark_id": b,
                                    "summary": s,
                                    "target": tgt,
                                    "model_id": [models[j] for j in jj],
                                    "y": y,
                                    "pred": p,
                                }
                            )
                        )
            print(f"  {test} {u}: {len(held)} benchmarks, {time.time() - t0:.0f} s", flush=True)
    if a.full_only:
        per_df = pl.read_parquet(out / "per_bench.parquet")
    else:
        per_df = pl.DataFrame(per)
        per_df.write_parquet(out / "per_bench.parquet", compression="zstd")
        pl.concat(preds).write_parquet(out / "preds.parquet", compression="zstd")
        pl.concat(thetas).write_parquet(out / "theta.parquet", compression="zstd")

    # Test 4: the private Full score.
    lb = board_file("leaderboard.parquet")
    full = dict(lb.select("model", "full_score").iter_rows())
    pub = dict(lb.select("model", "public_score").iter_rows())
    fv = np.array([full.get(names.get(m, m)) or np.nan for m in models], dtype=float)
    p = post(a.fit)
    th = p["theta"]
    j_ref = models.index(ANCHOR)
    tz = theta0_mode(p["c_bs"], p["alpha_bs"], p["tau"], p["Cref_bs"])
    site_index = anchored_at(th, tz[:, None], th[:, [j_ref]]).mean(0)
    X0 = summaries(c, ones, site_index, models, names, jev, set(), ours)
    X0["jev_board"] = np.array([pub.get(names.get(m, m)) or np.nan for m in models], dtype=float)
    X0["irt_map"] = mp0["theta"]
    # Plain averages over one or two domains: is IRT's edge on Full its weighting? Knowledge &
    # reasoning carries 60% of the information about skill (14 of 39 benchmarks).
    for key, doms in (
        ("kr", {"Knowledge & reasoning"}),
        ("kl", {"Knowledge & reasoning", "Language understanding"}),
    ):
        wd = np.array([1.0 if dom[b] in doms else 0.0 for b in bcol])
        Xd = summaries(c, wd, mp0["theta"], models, names, jev, set(), ours)
        X0[f"avg_ss_{key}"], X0[f"avg_acc_{key}"] = Xd["avg_ss"], Xd["avg_acc"]
    print(
        f"MAP theta vs posterior-mean theta: Spearman "
        f"{spearmanr(mp0['theta'], th.mean(0)).statistic:.4f}"
    )
    rows = []

    def corr_block(X: dict[str, np.ndarray], label: str, keys: list[str]) -> None:
        ok = np.isfinite(fv) & np.all([np.isfinite(X[k]) for k in keys], axis=0)
        for sub, sel in (("all", ok), ("top30", ok & (fv >= np.sort(fv[ok])[-30]))):
            idx = np.flatnonzero(sel)
            B = rng.integers(0, len(idx), (2000, len(idx)))
            for k in keys:
                for meas, f in (("spearman", spearmanr), ("pearson", pearsonr)):
                    est = f(X[k][idx], fv[idx]).statistic
                    bs = np.array([f(X[k][idx[r]], fv[idx[r]]).statistic for r in B])
                    bi = np.array([f(X["irt"][idx[r]], fv[idx[r]]).statistic for r in B])
                    rows.append(
                        {
                            "test": label,
                            "subset": sub,
                            "summary": k,
                            "measure": meas,
                            "n": len(idx),
                            "est": float(est),
                            "lo": float(np.percentile(bs, 5)),
                            "hi": float(np.percentile(bs, 95)),
                            "irt_minus": float(f(X["irt"][idx], fv[idx]).statistic - est),
                            "diff_lo": float(np.percentile(bi - bs, 5)),
                            "diff_hi": float(np.percentile(bi - bs, 95)),
                        }
                    )

    corr_block(
        X0,
        "full",
        [
            *["irt", "irt_map", "avg_ss", "avg_acc", "jev", "jev_ours", "jev_board"],
            *["avg_ss_kr", "avg_acc_kr", "avg_ss_kl", "avg_acc_kl"],
        ],
    )
    # Full score with cells hidden: summaries from a random 60% of each model's cells.
    for k in range(a.n_mask):
        w = np.where(rng.random(c.height) < a.mask, 0.0, 1.0)
        thm = refit(w)
        Xm = summaries(c, w, thm, models, names, jev, set(), ours)
        corr_block(Xm, f"full_masked_{k}", ["irt", "avg_ss", "avg_acc"])
        print(f"  full masked {k}: {time.time() - t0:.0f} s", flush=True)
    full_df = pl.DataFrame(rows)
    full_df.write_parquet(out / "full.parquet", compression="zstd")

    # Aggregates: mean over held-out benchmarks; families resampled as clusters, domains by
    # benchmark (five domains are too few to resample).
    agg = []
    for test in per_df["test"].unique().sort():
        d = per_df.filter(test=test)
        for tgt in ("acc", "ss"):
            dt = d.filter(target=tgt)
            base = dt.filter(summary="irt").sort("benchmark_id")
            grp = base["benchmark_id"].to_numpy() if test == "domain" else base["unit"].to_numpy()
            for s in dt["summary"].unique().sort():
                ds = dt.filter(summary=s).sort("benchmark_id")
                for meas in ("spearman", "rmse", "mae"):
                    v = ds[meas].to_numpy()
                    est, lo, hi = boot_mean(v, grp, rng)
                    dv = base[meas].to_numpy() - v
                    dest, dlo, dhi = boot_mean(dv, grp, rng)
                    agg.append(
                        {
                            "test": test,
                            "target": tgt,
                            "summary": s,
                            "measure": meas,
                            "est": est,
                            "lo": lo,
                            "hi": hi,
                            "irt_minus": dest,
                            "diff_lo": dlo,
                            "diff_hi": dhi,
                        }
                    )
    agg_df = pl.DataFrame(agg)
    agg_df.write_parquet(out / "agg.parquet", compression="zstd")
    with pl.Config(tbl_rows=200, tbl_cols=12, float_precision=3):
        print(agg_df)
        print(full_df.filter(~pl.col("test").str.starts_with("full_masked")))
        fm = (
            full_df.filter(pl.col("test").str.starts_with("full_masked"))
            .group_by("subset", "summary", "measure")
            .agg(
                pl.col("est").mean(),
                pl.col("est").min().alias("min"),
                pl.col("est").max().alias("max"),
                pl.col("irt_minus").mean(),
            )
            .sort("subset", "measure", "summary")
        )
        print(fm)
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
