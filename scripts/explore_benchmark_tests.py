"""Exploratory: each benchmark as a test, judged against capability from the other benchmarks.

    uv run --frozen python scripts/explore_benchmark_tests.py

External capability: for each benchmark b, the two robust capabilities of
dirt_experimental.dimensions
(varimax rank-2 of the model x benchmark Brier skill matrix) refitted *without b*, so b is never
judged against itself. f1 is general knowledge and reasoning; f2 is the classification and
retrieval capability that cuts across domains.

Per benchmark, from the binary question-level responses (`correct`, kept questions):

- shape: mean accuracy, share of models above 95%, questions every model gets right or wrong;
- reliability: split-half correlation of model accuracy, Spearman-Brown corrected;
- validity: correlation of the benchmark's skill score with f1, f2, and R^2 on both;
- questions: a ridge logistic regression of each question on (f1, f2). A question discriminates
  if either slope is above 2 SE; it is reversed if either slope is below -2 SE (stronger models
  do worse: the signature of a wrong key or a trick question); it is flat otherwise. A trap has
  the weakest quarter of models below chance while the strongest quarter is above it.
- information: where along f1 the questions discriminate, as test information at the 10th,
  50th and 90th percentiles of models;
- duplicates: questions sharing an exact response pattern with another (patterns with at least
  10 right and 10 wrong answers, so chance matches of near-constant patterns don't count);
- residual dimensionality: from the 3PL VI fits (explore_item_irt.py), the first eigenvalue of the
  standardized residual correlations against the same from data simulated from the fit;
- models far above prediction: cells more than 3 SD above what f1 and f2 predict.

Writes data/explore/tests/: benchmark_tests.parquet (one row per benchmark: aggregates only),
question_flags.parquet and model_outliers.parquet (local; they identify questions and models).
Not part of the pipeline.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl
import xarray as xr

sys.path.insert(0, str(Path(__file__).parent))
from explore_common import kit_excluded, load_cells
from explore_item_irt import OUT as IRT
from explore_item_irt import benchmarks, responses, slug

from dirt.paths import persistent
from dirt_experimental.dimensions import loadings, matrix, soft_impute, standardize

OUT = Path("data/explore/tests")
RNG = np.random.default_rng(0)
PRIOR_SD = 5.0  # ridge on question slopes and intercepts, so separated questions stay finite


def external_skill(
    Zf: np.ndarray, benches: list[str]
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Per benchmark, (models, 2) factor scores from a rank-2 fit without it; and the full fit."""
    R_all, F_all = loadings(Zf, 2)
    out = {}
    for b, name in enumerate(benches):
        keep = np.arange(Zf.shape[1]) != b
        _, F = loadings(Zf[:, keep], 2)
        # match the refit's factors and signs to the full fit's
        C = np.corrcoef(F.T, F_all.T)[:2, 2:]
        order = [int(np.argmax(np.abs(C[:, f]))) for f in range(2)]
        F = F[:, order] * np.sign(C[order, [0, 1]])
        out[name] = (F - F.mean(0)) / F.std(0)
    return out, R_all, F_all


def ridge_logit(
    Y: np.ndarray, M: np.ndarray, X: np.ndarray, iters: int = 30
) -> tuple[np.ndarray, np.ndarray]:
    """Ridge logistic regression of every question (column) on X, by vectorized Newton steps.

    Y, M: (models, questions) 0/1 and observed mask. X: (models, p) without intercept.
    Returns coefficients (questions, p + 1) with the intercept first, and their SEs.
    """
    J, Q = Y.shape
    Xd = np.column_stack([np.ones(J), X])  # (J, P)
    P = Xd.shape[1]
    beta = np.zeros((Q, P))
    pen = np.eye(P) / PRIOR_SD**2
    for _ in range(iters):
        eta = Xd @ beta.T  # (J, Q)
        p = 1 / (1 + np.exp(-eta))
        w = p * (1 - p) * M
        g = Xd.T @ ((Y - p) * M) - (pen @ beta.T)  # (P, Q)
        H = np.einsum("jq,jp,jr->qpr", w, Xd, Xd) + pen  # (Q, P, P)
        step = np.linalg.solve(H, g.T[..., None])[..., 0]
        beta += step
        if np.abs(step).max() < 1e-6:
            break
    eta = Xd @ beta.T
    p = 1 / (1 + np.exp(-eta))
    H = np.einsum("jq,jp,jr->qpr", p * (1 - p) * M, Xd, Xd) + pen
    se = np.sqrt(np.diagonal(np.linalg.inv(H), axis1=1, axis2=2))
    return beta, se


def split_half(Y: np.ndarray, M: np.ndarray, n: int = 20) -> float:
    """Mean Spearman-Brown corrected correlation of model accuracy on random question halves."""
    Q = Y.shape[1]
    rs = []
    for _ in range(n):
        h = RNG.permutation(Q) < Q // 2
        a = (Y[:, h] * M[:, h]).sum(1) / np.maximum(M[:, h].sum(1), 1)
        b = (Y[:, ~h] * M[:, ~h]).sum(1) / np.maximum(M[:, ~h].sum(1), 1)
        r = np.corrcoef(a, b)[0, 1]
        rs.append(2 * r / (1 + r))
    return float(np.mean(rs))


def residual_eigen(
    Y: np.ndarray, M: np.ndarray, P: np.ndarray, reps: int = 5
) -> tuple[float, float, float]:
    """First eigenvalue share of the standardized residual correlations, observed and simulated.

    Computed through the (models, models) Gram matrix, so it costs the same for 91,000 questions.
    Returns (observed share, mean simulated share, max simulated share).
    """

    def share(Yx: np.ndarray) -> float:
        E = np.where(M, (Yx - P) / np.sqrt(P * (1 - P)), 0.0)
        E = E - E.mean(0)
        sd = E.std(0)
        E = E[:, sd > 0] / sd[sd > 0]
        ev = np.linalg.eigvalsh(E @ E.T)
        return float(ev[-1] / ev.sum())

    sims = [share((RNG.random(P.shape) < P).astype(float)) for _ in range(reps)]
    return share(Y.astype(float)), float(np.mean(sims)), float(np.max(sims))


def fitted_p(bench: str, models: list[str], items: list[str]) -> np.ndarray | None:
    """Posterior mean P(correct) from the 3PL VI fit, aligned to (models, items), if it exists."""
    path = IRT / f"{slug(bench)}_3pl_vi.nc"
    if not path.exists():
        return None
    d = xr.open_dataset(path)
    d = d.sel(model=models, question=items)
    th = d["theta"].values[0].astype(float)  # (draws, models)
    al = d["alpha"].values[0].astype(float)
    dd = d["d"].values[0].astype(float)
    c = d["c"].values.astype(float)
    idx = np.linspace(0, len(th) - 1, 100).astype(int)
    P = np.zeros((len(models), len(items)))
    for k in idx:  # running sum: ACOS has 16.8 million cells per draw
        P += c + (1 - c) / (1 + np.exp(-(np.outer(th[k], al[k]) + dd[k])))
    return np.clip(P / len(idx), 1e-4, 1 - 1e-4)


def one_benchmark(
    bench: str, F: np.ndarray, models_all: list[str]
) -> tuple[dict[str, object], pl.DataFrame]:
    """The test statistics for one benchmark, and its per-question flags."""
    Y, M, models, items, k = responses(bench)
    pos = {m: i for i, m in enumerate(models_all)}
    X = F[[pos[m] for m in models]]  # external (f1, f2), standardized
    Yf = Y.astype(float)
    acc_m = (Yf * M).sum(1) / M.sum(1)
    p_q = (Yf * M).sum(0) / np.maximum(M.sum(0), 1)
    chance = 1.0 / k

    beta, se = ridge_logit(Yf, M, X)
    z = beta[:, 1:] / se[:, 1:]
    disc = (z > 2).any(1)
    rev = (z < -2).any(1)
    flat = ~disc & ~rev
    weak = np.argsort(X[:, 0])[: len(models) // 4]
    strong = np.argsort(X[:, 0])[-(len(models) // 4) :]
    pw = (Yf[weak] * M[weak]).sum(0) / np.maximum(M[weak].sum(0), 1)
    ps = (Yf[strong] * M[strong]).sum(0) / np.maximum(M[strong].sum(0), 1)
    sew = np.sqrt(chance * (1 - chance) / len(weak))
    trap = (pw < chance - 2 * sew) & (ps > chance)
    dead = (p_q > 0.99) | (p_q < 0.01)

    # test information along f1 (f2 at its mean), at the 10th, 50th and 90th model percentiles
    grid = np.percentile(X[:, 0], [10, 50, 90])
    info = []
    for g in grid:
        p = 1 / (1 + np.exp(-(beta[:, 0] + beta[:, 1] * g)))
        info.append(float((beta[:, 1] ** 2 * p * (1 - p)).sum()))

    # exact duplicate response patterns among questions with enough right and wrong answers
    n_right = (Y * M).sum(0)
    mixed = (n_right >= 10) & ((M.sum(0) - n_right) >= 10)
    pat = pl.DataFrame({"h": [Y[:, q].tobytes() for q in np.where(mixed)[0]]})
    dup = int(pat.group_by("h").len().filter(pl.col("len") > 1)["len"].sum()) if mixed.any() else 0

    P = fitted_p(bench, models, items)
    eig = residual_eigen(Yf, M, P) if P is not None else (np.nan, np.nan, np.nan)

    row = {
        "benchmark": bench.removeprefix("di:"),
        "questions": len(items),
        "models": len(models),
        "mean_acc": float(acc_m.mean()),
        "share_models_over_95": float((acc_m > 0.95).mean()),
        "share_dead": float(dead.mean()),
        "split_half": split_half(Yf, M),
        "share_discriminating": float(disc.mean()),
        "share_flat": float(flat.mean()),
        "share_reversed": float(rev.mean()),
        "share_trap": float(trap.mean()),
        "share_dup": dup / len(items),
        "info_p10": info[0],
        "info_p50": info[1],
        "info_p90": info[2],
        "resid_eig_share": eig[0],
        "resid_eig_share_sim": eig[1],
        "resid_eig_ratio": eig[0] / eig[1] if eig[1] == eig[1] else np.nan,
    }
    flags = pl.DataFrame(
        {
            "benchmark": [row["benchmark"]] * len(items),
            "item_id": items,
            "p_correct": p_q,
            "slope_f1": beta[:, 1],
            "z_f1": z[:, 0],
            "slope_f2": beta[:, 2],
            "z_f2": z[:, 1],
            "reversed": rev,
            "flat": flat,
            "trap": trap,
            "dead": dead,
        }
    )
    return row, flags


def validity(c: pl.DataFrame, ext: dict[str, np.ndarray]) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Per benchmark: correlation of its Brier skill with external f1 and f2, R^2, outlier cells."""
    X, S, models, benches = matrix(c)
    Z, _, rel = standardize(X, S)
    rows, outl = [], []
    for b, name in enumerate(benches):
        F = ext["di:" + name] if "di:" + name in ext else ext[name]
        ok = ~np.isnan(Z[:, b])
        Xd = np.column_stack([np.ones(ok.sum()), F[ok]])
        coef = np.linalg.lstsq(Xd, Z[ok, b], rcond=None)[0]
        res = Z[ok, b] - Xd @ coef
        r2 = 1 - res.var() / Z[ok, b].var()
        rows.append(
            {
                "benchmark": name,
                "r_f1": float(np.corrcoef(F[ok, 0], Z[ok, b])[0, 1]),
                "r_f2": float(np.corrcoef(F[ok, 1], Z[ok, b])[0, 1]),
                "r2_f1f2": float(r2),
                "reliability_cells": float(rel[b]),
            }
        )
        zres = res / res.std()
        outl.extend(
            {"benchmark": name, "model_id": np.array(models)[ok][j], "z_resid": float(zres[j])}
            for j in np.where(zres > 3)[0]
        )
    return pl.DataFrame(rows), pl.DataFrame(outl)


def main() -> None:
    """Compute the per-benchmark test statistics and write them."""
    c = load_cells()
    X, S, models, benches = matrix(c)
    Z, _, _ = standardize(X, S)
    Zf = np.where(np.isnan(Z), soft_impute(Z, 3), Z)
    ext_short, _, _ = external_skill(Zf, benches)
    ext = {"di:" + k: v for k, v in ext_short.items()}

    out = persistent(OUT)
    out.mkdir(parents=True, exist_ok=True)
    val, outl = validity(c, ext_short)
    rows, flags = [], []
    for b in benchmarks():
        if b not in ext or b in kit_excluded():
            continue
        print(f"{b} ...", flush=True)
        row, fl = one_benchmark(b, ext[b], models)
        rows.append(row)
        flags.append(fl)
    tab = pl.DataFrame(rows).join(val, on="benchmark", how="left")
    tab.write_parquet(out / "benchmark_tests.parquet")
    pl.concat(flags).write_parquet(out / "question_flags.parquet", compression="zstd")
    outl.write_parquet(out / "model_outliers.parquet")
    with pl.Config(
        tbl_rows=-1, tbl_cols=-1, tbl_width_chars=250, fmt_str_lengths=30, float_precision=2
    ):
        print(tab)
        print(outl.group_by("benchmark").len().sort("len", descending=True))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
