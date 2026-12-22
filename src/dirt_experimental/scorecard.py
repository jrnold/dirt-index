"""Experimental: one scorecard row per index benchmark, from its question-level scores.

    cd experimental && dvc repro -s scorecard
    uv run --frozen --group experimental python -m dirt_experimental.scorecard

Asks of each benchmark whether it can rank the strongest models, and whether its questions are
sound. The frontier is the `frontier` models with the highest index capability θ (posterior mean,
data/fits/index.nc) among those with a cell on the benchmark. Questions are those the index
scores (build_cells' kept questions), outcomes are each question's Brier score, the index's input,
and everything that resamples or counts questions does so by case, since questions that share a
case (one email, one contract, one select-all stem) are not independent.

Frontier precision, on the cases every frontier model answered:
- reliability: Cronbach's α of the frontier's case means, and the cases Spearman-Brown says
  would reach `target_rel`; split-half reliability over all models, by question and by case, for
  comparison with the research notes' figures (which split by question);
- adjacent pairs: the frontier ordered by its Brier score on the benchmark; for each neighbouring
  pair, the gap in Brier skill points (100 x the Brier difference over the uniform guess's), its
  case-bootstrap SE, the minimum detectable difference (2.8 SE: 80% power at the 5% level), and
  the share of resamples in which the pair swaps; and the median width of a frontier model's 90%
  case-bootstrap interval of rank among the frontier;
- subsampling: the fewest cases whose ranking of the frontier has median Kendall τ of
  `target_tau` with the full benchmark's.

Headroom (score.py's benchmarks; the four custom ones have no `correct`): the frontier's share
correct per question, split into solved (> 0.9), headroom (0.1 to 0.9) and unsolved (< 0.1),
and the effective headroom, the sum of p (1 - p) over questions as a share of its maximum 0.25.

Model headroom (`model_*` columns, `model_headroom`): the same questions answered by the index
model's own curves and benchmark noise, with posterior intervals, at and beyond the strongest
models' θ, where counts can't reach.

Validity: the Spearman correlation of the benchmark's Brier skill (cells, against the uniform
guess) with index θ over its models. θ includes the benchmark, one of 38.

Question flags, over all the benchmark's models, against index θ (which includes this benchmark;
with 38 benchmarks its own share is small): reversed (stronger models do worse, z < -3 for the
correlation of the question's correct or Brier outcome with θ), flat (|z| < 2), dead (over 99% or
under 1% correct), trap (weakest quarter below 1/k by 2 binomial SE, strongest quarter above
it), and duplicate response patterns among questions with at least 10 right and 10 wrong. These
follow docs/notes/2026-12-09-benchmark-tests.md, which judged questions against the capabilities
fitted without the benchmark.

Writes data/experimental/scorecard/: scorecard.parquet (one row per benchmark), pairs.parquet
(adjacent frontier pairs), subsample.parquet (the subsampling curves), and question_flags.parquet,
which names questions and stays local. Not part of the index.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import polars as pl
from scipy.stats import kendalltau, spearmanr

from dirt import model
from dirt.board import EXCLUDED_BENCHMARKS
from dirt.paths import CELLS, FITS, RUNS, SCORES, SCORES_CUSTOM, UNIFORM, persistent
from dirt.scoring.score import kept_questions
from dirt_experimental.cells import DROPPED_MODELS

OUT = Path("data/experimental/scorecard")
FRACTIONS = (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)
Z_MDD = 1.96 + 0.84  # two-sided 5% test with 80% power


def split_half(X: np.ndarray, rng: np.random.Generator, n: int = 50) -> float:
    """Mean Spearman-Brown corrected correlation of model means on random halves of the columns."""
    k = X.shape[1]
    if k < 4:
        return math.nan
    rs = []
    for _ in range(n):
        h = rng.permutation(k) < k // 2
        a, b = np.nanmean(X[:, h], axis=1), np.nanmean(X[:, ~h], axis=1)
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() < 3 or a[ok].std() == 0 or b[ok].std() == 0:
            continue
        r = np.corrcoef(a[ok], b[ok])[0, 1]
        rs.append(2 * r / (1 + r))
    return float(np.mean(rs)) if rs else math.nan


def cronbach(X: np.ndarray) -> float:
    """Cronbach's α of a complete (persons, items) matrix."""
    k = X.shape[1]
    total = X.sum(axis=1).var(ddof=1)
    if k < 2 or total == 0:
        return math.nan
    return float(k / (k - 1) * (1 - X.var(axis=0, ddof=1).sum() / total))


def sb_length(rho: float, k: int, target: float) -> float:
    """Items Spearman-Brown says reach `target` reliability, from `rho` on `k` items."""
    if not rho > 0:
        return math.inf
    return k * target * (1 - rho) / (rho * (1 - target))


def col_z(Y: np.ndarray, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per column, the correlation of the observed outcomes with θ and its t statistic."""
    ok = np.isfinite(Y)
    n = ok.sum(axis=0)
    T = np.where(ok, theta[:, None], 0.0)
    V = np.where(ok, Y, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mt, mv = T.sum(0) / n, V.sum(0) / n
        ct = np.where(ok, T - mt, 0.0)
        cv = np.where(ok, V - mv, 0.0)
        r = (ct * cv).sum(0) / np.sqrt((ct**2).sum(0) * (cv**2).sum(0))
        z = r * np.sqrt(n - 2) / np.sqrt(np.clip(1 - r**2, 1e-12, None))
    return r, z


def duplicate_share(C: np.ndarray, informative: np.ndarray) -> float:
    """Share of informative questions whose response pattern equals another one's."""
    cols = np.flatnonzero(informative)
    if len(cols) < 2:
        return math.nan
    P = np.where(np.isfinite(C[:, cols]), C[:, cols], -1).astype(np.int8).T
    _, inv, counts = np.unique(P, axis=0, return_inverse=True, return_counts=True)
    return float((counts[inv.ravel()] > 1).mean())


def bench_info(
    x: np.ndarray, *, a: np.ndarray, k: np.ndarray, t: np.ndarray, m0: float, se: float
) -> tuple[np.ndarray, np.ndarray]:
    """The index model's information about θ at x for one benchmark, and its curve mu(x)."""
    mu = 1 / (1 + np.exp(-(k - a * x)))
    h = mu * (1 - mu) / (m0 * (1 - m0))
    return 2 * (a * mu * (1 - mu)) ** 2 / (se**2 + t**2 * h), mu


def model_headroom(fit: Path, frontier: int, n_draws: int, sat_share: float) -> pl.DataFrame:
    """Headroom from the index model itself: each benchmark's information about capability.

    The index model gives benchmark b the curve mu(θ) = sigmoid(c_b - α_b θ) for its scaled Brier
    score, with t3 noise of variance se^2 + τ_b^2 h(mu), where h shrinks the benchmark noise near
    the bounds. The Fisher information of a t3 location is (ν + 1) / ((ν + 3) s^2) with s^2 a third
    of that variance, so I(θ) = 2 mu'(θ)^2 / (se^2 + τ_b^2 h), mu' = -α_b mu (1 - mu). se is the
    median standard error of the benchmark's top-`frontier` cells.

    The reference is the benchmark's information at its median model: on most benchmarks the
    information peaks below chance, where no model sits, so a share of the peak misleads. Per
    posterior draw, at the top models' θ (their median, and the strongest) and one SD of
    capability beyond the strongest: the information, its share of the median model's, the
    predicted Brier skill, and how far θ can rise past the strongest model before information
    falls under `sat_share` of the median model's (`model_headroom_sd`; negative when it already
    has; capped at θ = 10, with the share of draws capped in `model_headroom_censored`, where it is
    a lower bound). Posterior
    medians and 90% intervals.
    """
    c = model.load()
    c = c.with_columns(se_y=pl.col("se_ss_pri") * pl.col("c_pri") / model.W_MAX)
    benches = c.select("b", "benchmark_id").unique().sort("b")["benchmark_id"].to_list()
    p = model.post(fit)
    rng = np.random.default_rng(0)
    pick = rng.choice(p["theta"].shape[0], min(n_draws, p["theta"].shape[0]), replace=False)
    th = p["theta"][pick]  # (draws, J)
    alpha, cc, tau, C = p["alpha_bs"][pick], p["c_bs"][pick], p["tau"][pick], p["Cref_bs"][0]
    grid = np.linspace(-4.0, 10.0, 701)
    th_mean = th.mean(0)
    rows = []
    for b, bid in enumerate(benches):
        cb = c.filter(pl.col("b") == b, ~pl.col("model_id").is_in(list(DROPPED_MODELS)))
        js = cb["j"].to_numpy()
        top = js[np.argsort(-th_mean[js])[:frontier]]
        se = float(np.median(cb.filter(pl.col("j").is_in(top.tolist()))["se_y"].to_numpy()))
        par = {
            "a": alpha[:, b, None],
            "k": cc[:, b, None],
            "t": tau[:, b, None],
            "m0": float(C[b] / (2 * model.W_MAX)),
            "se": se,
        }
        t_mid = np.median(th[:, js], axis=1)
        t_top = th[:, top].max(1)
        t_med = np.median(th[:, top], axis=1)
        pts = np.stack([t_mid, t_med, t_top, t_top + 1.0], 1)  # (draws, 4)
        ip, mup = bench_info(pts, **par)
        ref = ip[:, 0]
        ig, _ = bench_info(grid[None, :], **par)  # (draws, grid)
        past = (grid[None, :] >= t_mid[:, None]) & (ig < sat_share * ref[:, None])
        # censored at the grid's end: the value is then a lower bound
        sat = np.where(past.any(1), grid[past.argmax(1)], grid[-1])
        skill = (1 - model.W_MAX * mup / C[b]) * 100
        row: dict[str, float | str] = {"benchmark_id": bid, "model_se": se}
        for name, v in {
            "model_info_mid": ref,
            "model_info_frontier": ip[:, 1],
            "model_info_top": ip[:, 2],
            "model_info_beyond": ip[:, 3],
            "model_share_top": ip[:, 2] / ref,
            "model_share_beyond": ip[:, 3] / ref,
            "model_headroom_sd": sat - t_top,
            "model_skill_top": skill[:, 2],
            "model_skill_beyond": skill[:, 3],
        }.items():
            mid, lo, hi = np.quantile(v, [0.5, 0.05, 0.95])
            row |= {name: float(mid), f"{name}_lo": float(lo), f"{name}_hi": float(hi)}
        row["model_headroom_censored"] = float((~past.any(1)).mean())
        rows.append(row)
    print(f"model headroom: {len(rows)} benchmarks, {len(pick)} draws")
    return pl.DataFrame(rows)


def load_benchmark(con: duckdb.DuckDBPyConnection, bid: str, custom: bool) -> pl.DataFrame:
    """model_id, item_id, case_id, brier, correct (null for the custom benchmarks), n_options."""
    lit = bid.replace("'", "''")
    if custom:
        q = f"""select model_id, item_id, case_id, brier, null::double correct, null::int k
                from '{SCORES_CUSTOM}/item_scores.parquet' s
                join kept using (item_id) where s.benchmark_id = '{lit}'"""  # noqa: S608
    else:
        q = f"""select s.model_id, s.item_id, i.case_id, s.s_brier brier, s.correct,
                       i.n_options::int k
                from '{SCORES}/item_scores.parquet' s join kept using (item_id)
                join '{SCORES}/items.parquet' i using (item_id)
                where s.benchmark_id = '{lit}'"""  # noqa: S608
    d = con.sql(q).pl()
    if not isinstance(d, pl.DataFrame):
        raise TypeError("expected a DataFrame")
    return d


def score_benchmark(  # noqa: PLR0915
    d: pl.DataFrame,
    theta: dict[str, float],
    u: float,
    a: argparse.Namespace,
    rng: np.random.Generator,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], pl.DataFrame]:
    """The scorecard row, adjacent pairs, subsampling curve and question flags of one benchmark."""
    models = sorted(set(d["model_id"]) & theta.keys(), key=lambda m: -theta[m])
    d = d.filter(pl.col("model_id").is_in(models))
    items = d.select("item_id", "case_id", "k").unique("item_id").sort("case_id", "item_id")
    mi = {m: i for i, m in enumerate(models)}
    qi = {q: i for i, q in enumerate(items["item_id"])}
    J, Q = len(models), items.height
    jj = d["model_id"].replace_strict(mi).to_numpy()
    qq = d["item_id"].replace_strict(qi).to_numpy()
    L = np.full((J, Q), np.nan)
    L[jj, qq] = d["brier"].to_numpy()
    custom = d["correct"].null_count() == d.height
    C = np.full((J, Q), np.nan)
    if not custom:
        C[jj, qq] = d["correct"].to_numpy()
    th = np.array([theta[m] for m in models])

    # case sums and counts per model, questions sorted by case
    case_ids = items["case_id"].to_numpy()
    starts = np.flatnonzero(np.r_[True, case_ids[1:] != case_ids[:-1]])
    K = len(starts)
    obs = np.isfinite(L)
    S = np.add.reduceat(np.where(obs, L, 0.0), starts, axis=1)
    N = np.add.reduceat(obs.astype(float), starts, axis=1)
    with np.errstate(invalid="ignore"):
        Lc = S / N  # (models, cases) case means

    F = min(a.frontier, J)
    full_cases = (N[:F] > 0).all(axis=0)
    Sf, Nf = S[:F, full_cases], N[:F, full_cases]
    kf = int(full_cases.sum())
    mean_f = Sf.sum(1) / Nf.sum(1)
    order = np.argsort(mean_f)  # best (lowest Brier) first
    W = rng.multinomial(kf, np.full(kf, 1 / kf), size=a.n_boot).astype(float)
    boot = (W @ Sf.T) / (W @ Nf.T)  # (n_boot, F)
    pairs = []
    for r in range(F - 1):
        hi, lo = order[r], order[r + 1]
        diff = (boot[:, lo] - boot[:, hi]) / u * 100
        se = float(diff.std(ddof=1))
        pairs.append(
            {
                "rank": r + 1,
                "model_hi": models[hi],
                "model_lo": models[lo],
                "gap": float((mean_f[lo] - mean_f[hi]) / u * 100),
                "se": se,
                "mdd": Z_MDD * se,
                "swap": float((diff < 0).mean()),
                "separated": bool(np.quantile(diff, 0.025) > 0),
            }
        )
    pr = pl.DataFrame(pairs)
    ranks = boot.argsort(axis=1).argsort(axis=1)  # 0 = best, per resample
    rank_width = np.quantile(ranks, 0.95, axis=0) - np.quantile(ranks, 0.05, axis=0)

    alpha_f = cronbach(Sf / Nf)
    need = sb_length(alpha_f, kf, a.target_rel)
    curve = []
    for f in FRACTIONS:
        n = max(2, round(f * kf))
        if n > kf:
            continue
        taus = []
        for _ in range(a.n_sub if n < kf else 1):
            pick = rng.choice(kf, n, replace=False)
            m = Sf[:, pick].sum(1) / Nf[:, pick].sum(1)
            taus.append(kendalltau(m, mean_f).statistic)
        curve.append({"fraction": f, "cases": n, "tau_median": float(np.nanmedian(taus))})
    cv = pl.DataFrame(curve)
    ok = cv.filter(pl.col("tau_median") >= a.target_tau)
    cases_tau = int(ok.select(pl.col("cases").min()).item()) if ok.height else None

    # question flags over all models
    _, zb = col_z(L, th)
    flags = {"item_id": items["item_id"], "case_id": items["case_id"], "z_brier": zb}
    row: dict[str, Any] = {}
    if not custom:
        acc = np.nanmean(C, axis=0)
        _, zc = col_z(C, th)
        q = max(1, J // 4)
        weak, strong = np.nanmean(C[-q:], axis=0), np.nanmean(C[:q], axis=0)
        n_weak = np.isfinite(C[-q:]).sum(0)
        chance = 1 / items["k"].to_numpy()
        trap = (weak < chance - 2 * np.sqrt(chance * (1 - chance) / np.maximum(n_weak, 1))) & (
            strong > chance
        )
        right, wrong = np.nansum(C, 0), np.isfinite(C).sum(0) - np.nansum(C, 0)
        p_f = np.nanmean(C[:F], axis=0)
        flags |= {
            "z_correct": zc,
            "acc": acc,
            "frontier_acc": p_f,
            "reversed": zc < -3,
            "flat": np.abs(zc) < 2,
            "dead": (acc > 0.99) | (acc < 0.01),
            "trap": trap,
        }
        row |= {
            "share_reversed": float((zc < -3).mean()),
            "share_flat": float((np.abs(zc) < 2).mean()),
            "share_dead": float(((acc > 0.99) | (acc < 0.01)).mean()),
            "share_trap": float(trap.mean()),
            "share_dup": duplicate_share(C, (right >= 10) & (wrong >= 10)),
            "solved": int((p_f > 0.9).sum()),
            "headroom": int(((p_f >= 0.1) & (p_f <= 0.9)).sum()),
            "unsolved": int((p_f < 0.1).sum()),
            "headroom_weighted": float(np.nansum(p_f * (1 - p_f)) / 0.25),
        }
    med = pr.select(pl.median("gap", "mdd", "swap")).row(0, named=True)
    row = {
        "models": J,
        "questions": Q,
        "cases": K,
        "frontier": F,
        "frontier_cases": kf,
        "share_reversed_brier": float((zb > 3).mean()),
        **row,
        "split_half_q_all": split_half(L, rng),
        "split_half_c_all": split_half(Lc, rng),
        "alpha_frontier": alpha_f,
        "cases_for_target_rel": need,
        "length_factor": need / kf if kf else math.nan,
        "gap_median": float(med["gap"]),
        "mdd_median": float(med["mdd"]),
        "mdd_over_gap": float(med["mdd"] / med["gap"]),
        "pairs_separated": float(pr.select(pl.col("separated").mean()).item()),
        "swap_median": float(med["swap"]),
        "rank_width_median": float(np.median(rank_width)),
        "cases_for_tau": cases_tau,
        "share_cases_for_tau": cases_tau / kf if cases_tau is not None else None,
        "frontier_skill_top": float((1 - mean_f.min() / u) * 100),
        "frontier_skill_spread": float((mean_f.max() - mean_f.min()) / u * 100),
    }
    return row, pairs, curve, pl.DataFrame(flags)


def main() -> None:
    """Score every index benchmark and write the tables."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--fit", type=Path, default=FITS / "index.nc")
    ap.add_argument("--frontier", type=int, default=20)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-sub", type=int, default=30)
    ap.add_argument("--target-rel", type=float, default=0.9)
    ap.add_argument("--target-tau", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model-draws", type=int, default=1000, help="posterior draws for headroom")
    ap.add_argument("--sat-share", type=float, default=0.1, help="share of peak information")
    ap.add_argument("--only", nargs="*", help="benchmark ids, for a quick run")
    a = ap.parse_args()
    out = persistent(a.out)
    out.mkdir(parents=True, exist_ok=True)

    cells = pl.read_parquet(CELLS)
    names = sorted(cells["model_id"].unique())
    th = model.means(a.fit)["theta"]
    theta = {m: float(t) for m, t in zip(names, th, strict=True) if m not in DROPPED_MODELS}
    uni = dict(pl.read_parquet(UNIFORM).select("benchmark_id", "U").iter_rows())
    custom_ids = set(
        pl.read_parquet(SCORES_CUSTOM / "item_scores.parquet", columns=["benchmark_id"])[
            "benchmark_id"
        ].unique()
    )

    n_models = pl.read_csv(RUNS).height
    con = duckdb.connect()
    con.sql("set memory_limit='8GB'")
    counts = pl.concat(
        [
            con.sql(
                "select benchmark_id, item_id, count(*) m "  # noqa: S608
                f"from '{p}/item_scores.parquet' group by 1, 2"
            ).pl()
            for p in (SCORES, SCORES_CUSTOM)
        ]
    ).filter(~pl.col("benchmark_id").is_in(list(EXCLUDED_BENCHMARKS)))
    kept = kept_questions(counts, n_models)
    con.register("kept", kept.select("item_id").to_arrow())

    benches = sorted(cells["benchmark_id"].unique())
    if a.only:
        benches = [b for b in benches if b in a.only]
    rng = np.random.default_rng(a.seed)
    rows, pairs, curves, flags = [], [], [], []
    for bid in benches:
        # the custom benchmarks' units are filtered by custom.build_cells' own rules; the 95%
        # rule above is the same one
        custom = bid in custom_ids
        cell_models = set(cells.filter(pl.col("benchmark_id") == bid)["model_id"])
        d = load_benchmark(con, bid, custom).filter(pl.col("model_id").is_in(list(cell_models)))
        row, pr, cv, fl = score_benchmark(d, theta, uni[bid], a, rng)
        cb = cells.filter(pl.col("benchmark_id") == bid, pl.col("model_id").is_in(list(theta)))
        r_theta = spearmanr(
            1 - cb["s_pri"].to_numpy() / uni[bid], [theta[m] for m in cb["model_id"]]
        ).statistic
        rows.append({"benchmark_id": bid, "custom": custom, **row, "r_theta": float(r_theta)})
        pairs += [{"benchmark_id": bid, **p} for p in pr]
        curves += [{"benchmark_id": bid, **c} for c in cv]
        flags.append(fl.with_columns(benchmark_id=pl.lit(bid)))
        print(
            f"{bid}: {row['questions']:,} q, {row['cases']:,} cases, "
            f"α_F {row['alpha_frontier']:.2f}, "
            f"MDD/gap {row['mdd_over_gap']:.1f}, separated {row['pairs_separated']:.0%}"
        )
    mh = model_headroom(a.fit, a.frontier, a.model_draws, a.sat_share)
    pl.DataFrame(rows).join(mh, on="benchmark_id", how="left", validate="1:1").write_parquet(
        out / "scorecard.parquet", compression="zstd"
    )
    pl.DataFrame(pairs).write_parquet(out / "pairs.parquet", compression="zstd")
    pl.DataFrame(curves).write_parquet(out / "subsample.parquet", compression="zstd")
    pl.concat(flags, how="diagonal_relaxed").write_parquet(
        out / "question_flags.parquet", compression="zstd"
    )


if __name__ == "__main__":
    main()
