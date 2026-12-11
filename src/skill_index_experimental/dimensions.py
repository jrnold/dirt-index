"""Experimental: how many capabilities do the benchmarks measure, and what separates the models.

    cd experimental && dvc repro -s dimensions
    uv run --frozen --group experimental python -m skill_index_experimental.dimensions

Works on the model x benchmark matrix of Brier skill against the uniform guess (ss_pri, the
score the index uses), each benchmark standardized across models. Prints, and writes to
data/experimental/dimensions/:

1. Eigenvalues of the benchmark correlations against column-permuted data (parallel analysis).
2. Cross-validated rank-K reconstruction error (5 folds of held-out cells) against the noise
   floor that the cells' own standard errors set: rank K keeps paying until its error reaches the
   floor.
3. Varimax loadings for K = 2..4, set beside each benchmark's domain, its reliability, and its
   reliable variance that the K factors leave unexplained (benchmark-specific skill).
4. A difficulty-factor check: factor loadings against how hard or saturated each benchmark is.
5. Within each domain, the same eigenvalue and parallel analysis.
6. Model factor scores against what the run files and names say about each model
   (data/experimental/model_meta/model_meta.parquet, from model_meta.py): size, base family, encoder
   or decoder, mixture of experts.

Not part of the index: a stage of experimental/dvc.yaml.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import polars as pl

from skill_index import model
from skill_index.paths import persistent
from skill_index_experimental.cells import load_cells
from skill_index_experimental.domain_factors import domains, varimax

OUT = Path("data/experimental/dimensions")
META = Path("data/experimental/model_meta/model_meta.parquet")
RNG = np.random.default_rng(0)


def matrix(c: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """(models, benchmarks) skill and standard error, NaN where a cell is missing."""
    J, B = c["j"].n_unique(), c["b"].n_unique()
    X = np.full((J, B), np.nan)
    S = np.full((J, B), np.nan)
    X[c["j"], c["b"]] = c["ss_pri"].to_numpy()
    S[c["j"], c["b"]] = c["se_ss_pri"].to_numpy()
    models = c.group_by("j").agg(pl.col("model_id").first()).sort("j")["model_id"].to_list()
    benches = c.group_by("b").agg(pl.col("benchmark_id").first()).sort("b")["benchmark_id"]
    return X, S, models, [b.removeprefix("di:") for b in benches]


def soft_impute(Z: np.ndarray, k: int, iters: int = 200) -> np.ndarray:
    """Rank-k fit to the observed cells of Z, filling the rest iteratively."""
    obs = ~np.isnan(Z)
    F = np.where(obs, Z, 0.0)
    L = F
    for _ in range(iters):
        U, s, Vt = np.linalg.svd(F, full_matrices=False)
        L = (U[:, :k] * s[:k]) @ Vt[:k]
        F_new = np.where(obs, Z, L)
        if np.max(np.abs(F_new - F)) < 1e-6:
            break
        F = F_new
    return L


def standardize(X: np.ndarray, S: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Z scores per benchmark, standard errors in the same units, and each benchmark's reliability.

    Reliability is the share of a benchmark's variance across models that isn't the cells' own
    sampling noise: 1 - mean(se^2) / var.
    """
    mu, sd = np.nanmean(X, 0), np.nanstd(X, 0)
    Z, Sz = (X - mu) / sd, S / sd
    rel = 1 - np.nanmean(Sz**2, 0)
    return Z, Sz, rel


def parallel(Z: np.ndarray, n: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """Eigenvalues of the correlation matrix, and the 95th percentile under permuted columns."""
    F = np.where(np.isnan(Z), 0.0, Z)
    ev = np.linalg.eigvalsh(np.corrcoef(F.T))[::-1]
    perm = []
    for _ in range(n):
        P = np.column_stack([RNG.permutation(F[:, b]) for b in range(F.shape[1])])
        perm.append(np.linalg.eigvalsh(np.corrcoef(P.T))[::-1])
    return ev, np.percentile(perm, 95, axis=0)


def cv_rank(Z: np.ndarray, Sz: np.ndarray, ks: range, folds: int = 5) -> pl.DataFrame:
    """Held-out mean squared error of rank-k fits, and the noise floor of the held-out cells."""
    obs = np.argwhere(~np.isnan(Z))
    fold = RNG.integers(0, folds, len(obs))
    rows = []
    for k in ks:
        err, floor = [], []
        for f in range(folds):
            Zt = Z.copy()
            hold = obs[fold == f]
            Zt[hold[:, 0], hold[:, 1]] = np.nan
            L = soft_impute(Zt, k)
            err.append((L[hold[:, 0], hold[:, 1]] - Z[hold[:, 0], hold[:, 1]]) ** 2)
            floor.append(Sz[hold[:, 0], hold[:, 1]] ** 2)
        e = np.concatenate(err)
        rows.append(
            {
                "k": k,
                "heldout_mse": e.mean(),
                "se": e.std() / np.sqrt(len(e)),
                "noise_floor": np.concatenate(floor).mean(),
            }
        )
    return pl.DataFrame(rows)


def loadings(Zf: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Varimax-rotated loadings (benchmarks, k) and model scores (models, k) of a rank-k SVD."""
    U, s, Vt = np.linalg.svd(Zf - Zf.mean(0), full_matrices=False)
    L = Vt[:k].T * s[:k] / np.sqrt(len(Zf))
    T = varimax(L) if k > 1 else np.eye(1)  # orthogonal (k, k) rotation
    R = L @ T
    scores = (U[:, :k] * np.sqrt(len(Zf))) @ T
    for f in range(k):  # orient each factor so its loadings are mostly positive
        if R[:, f].sum() < 0:
            R[:, f], scores[:, f] = -R[:, f], -scores[:, f]
    return R, scores


GEMMA_SIZES = {12.0, 26.0, 31.0}
QWEN_SIZES = {0.8, 2.0, 4.0, 9.0, 27.0, 35.0}
ENCODER = re.compile(r"ettin|t5|bert|gli|embedding|crivo|amber \d+m|\d+m\b", re.IGNORECASE)


def family(row: dict[str, object]) -> str:
    """A base-family guess from names and size; 'unknown' when nothing points anywhere."""
    text = " ".join(str(row.get(k) or "") for k in ("di_model", "served_model", "model_id"))
    size = row.get("size_b")
    if ENCODER.search(text) and (not isinstance(size, float) or size < 1.0):
        return "encoder or small seq2seq"
    if re.search(r"gemma|e4b|e2b", text, re.IGNORECASE) or size in GEMMA_SIZES:
        return "Gemma 4 (inferred)"
    if re.search(r"qwen", text, re.IGNORECASE) or size in QWEN_SIZES:
        return "Qwen 3.5 (inferred)"
    return "unknown"


def model_side(scores: np.ndarray, models: list[str], theta: np.ndarray) -> pl.DataFrame:
    """Factor scores joined to model metadata, with the size and family summaries printed."""
    meta = pl.read_parquet(META)
    meta = meta.with_columns(
        family=pl.Series([family(r) for r in meta.to_dicts()]),
        moe=pl.col("di_model").str.contains(r"(?i)-A\d+B"),
        multimodal=pl.col("di_model").str.contains(r"(?i)\bVL\b|omni"),
    )
    df = pl.DataFrame(
        {"model_id": models, "theta": theta}
        | {f"f{f + 1}": scores[:, f] for f in range(scores.shape[1])}
    ).join(meta, on="model_id", how="left")
    df = df.with_columns(log_size=pl.col("size_b").log10())
    print("\nfactor scores against model traits (Pearson; n with the trait known):")
    for col in [c for c in df.columns if re.fullmatch(r"f\d|theta", c)]:
        ok = df.filter(pl.col("log_size").is_not_null())
        r = np.corrcoef(ok["log_size"], ok[col])[0, 1]
        print(f"  {col}: with log10 size r = {r:+.2f} (n {ok.height})")
    by = (
        df.group_by("family")
        .agg(
            pl.len().alias("n"),
            pl.col("size_b").median().alias("median_size_b"),
            *[pl.col(c).mean().round(2) for c in df.columns if re.fullmatch(r"f\d|theta", c)],
        )
        .sort("n", descending=True)
    )
    print("\nmean factor scores by inferred base family:")
    print(by)
    for flag in ("moe", "multimodal"):
        print(f"\nby {flag}:")
        print(
            df.group_by(flag)
            .agg(
                pl.len(),
                *[pl.col(c).mean().round(2) for c in df.columns if re.fullmatch(r"f\d|theta", c)],
            )
            .sort(flag)
        )
    return df


def checks(
    c: pl.DataFrame, Zf: np.ndarray, R: np.ndarray, scores: np.ndarray, mdf: pl.DataFrame
) -> None:
    """Is each K = 3 factor a capability, a difficulty artifact, a few models, or calibration?"""
    print("\nchecks on the K = 3 factors:")
    # difficulty: does a cubic in the first principal component explain more than a line?
    U, s, _ = np.linalg.svd(Zf - Zf.mean(0), full_matrices=False)
    pc1 = U[:, 0] * s[0]
    for name, deg in (("linear", 1), ("cubic", 3)):
        F = np.column_stack([pc1**d for d in range(deg + 1)])
        E = Zf - F @ np.linalg.lstsq(F, Zf, rcond=None)[0]
        ev, p95 = parallel(E, 100)
        print(
            f"  residual eigenvalues after a {name} in PC1: {np.round(ev[:4], 2)} (permuted "
            f"{np.round(p95[:4], 2)})"
        )
    # a few models: refit without models scoring beyond 3 SD on any factor
    keep = ~(np.abs(scores) > 3).any(1)
    Z2 = (Zf[keep] - Zf[keep].mean(0)) / Zf[keep].std(0)
    ev2, p2 = parallel(Z2, 100)
    R2, _ = loadings(Z2, R.shape[1])
    match = [
        max(abs(np.corrcoef(R[:, f], R2[:, g])[0, 1]) for g in range(R.shape[1]))
        for f in range(R.shape[1])
    ]
    print(
        f"  without the {(~keep).sum()} models beyond 3 SD: eigenvalues {np.round(ev2[:4], 2)} "
        f"(permuted {np.round(p2[:4], 2)}); loadings match the full fit at {np.round(match, 2)}"
    )
    # calibration: model miscalibration on each factor's top benchmarks
    mc = c.pivot(index="j", on="b", values="mcbn_pri").sort("j").drop("j").to_numpy()
    ds = c.pivot(index="j", on="b", values="dscn_pri").sort("j").drop("j").to_numpy()
    for f in range(R.shape[1]):
        top = np.argsort(-R[:, f])[:6]
        rm = np.corrcoef(scores[:, f], np.nanmean(mc[:, top], 1))[0, 1]
        rd = np.corrcoef(scores[:, f], np.nanmean(ds[:, top], 1))[0, 1]
        print(
            f"  f{f + 1} against miscalibration on its top 6 benchmarks r = {rm:+.2f}, "
            f"against discrimination r = {rd:+.2f}"
        )
    # training recipe or size: variance between and within publishing organizations
    org = mdf["repo"].fill_null("none").str.split("/").list.first()
    for f in range(R.shape[1]):
        x = mdf[f"f{f + 1}"].to_numpy()
        means = pl.DataFrame({"org": org, "x": x}).group_by("org").agg(pl.col("x").mean(), pl.len())
        between = (means["len"] * (means["x"] - x.mean()) ** 2).sum() / ((x - x.mean()) ** 2).sum()
        ok = mdf.filter(pl.col("log_size").is_not_null())
        o2 = ok["repo"].fill_null("none").str.split("/").list.first()
        d = (
            pl.DataFrame({"org": o2, "x": ok[f"f{f + 1}"], "s": ok["log_size"]})
            .with_columns(
                (pl.col("x") - pl.col("x").mean().over("org")).alias("xw"),
                (pl.col("s") - pl.col("s").mean().over("org")).alias("sw"),
            )
            .filter(pl.col("sw").abs() > 0)
        )
        rw = np.corrcoef(d["xw"], d["sw"])[0, 1]
        print(
            f"  f{f + 1}: share of variance between organizations {between:.2f}; within-org "
            f"correlation with log size r = {rw:+.2f} (n {d.height})"
        )


def main() -> None:
    """Run the analyses and write their tables."""
    c = load_cells()
    X, S, models, benches = matrix(c)
    dom, dnames = domains(c)
    Z, Sz, rel = standardize(X, S)
    Zf = np.where(np.isnan(Z), soft_impute(Z, 3), Z)

    ev, ev95 = parallel(Z)
    print("eigenvalues of the benchmark correlations (first 8) and the permuted 95th percentile:")
    for i in range(8):
        print(f"  {i + 1}: {ev[i]:6.2f}  permuted {ev95[i]:5.2f}  share {ev[i] / ev.sum():.1%}")
    print(f"  factors above the permuted line: {int(np.argmax(ev <= ev95))}")

    cv = cv_rank(Z, Sz, range(1, 9))
    print("\nheld-out MSE of rank-k fits (z units; noise floor from the cells' standard errors):")
    print(cv)

    out = persistent(OUT)
    out.mkdir(parents=True, exist_ok=True)
    cv.write_parquet(out / "cv_rank.parquet")
    pl.DataFrame({"k": np.arange(1, len(ev) + 1), "eigen": ev, "perm95": ev95}).write_parquet(
        out / "eigen.parquet"
    )

    acc = np.nanmean(
        c.pivot(index="j", on="b", values="accuracy").sort("j").drop("j").to_numpy(), 0
    )
    ceiling = np.nanmean(
        c.pivot(index="j", on="b", values="accuracy").sort("j").drop("j").to_numpy() > 0.95, 0
    )
    # The index fit keeps the models load_cells drops, so match its skills to ours by model id.
    full = model.load()
    fit_ids = full.group_by("j").agg(pl.col("model_id").first()).sort("j")["model_id"].to_list()
    fit_theta = model.post(Path("data/fits/index.nc"))["theta"].mean(0)
    by_id = dict(zip(fit_ids, fit_theta, strict=True))
    theta = np.array([by_id[m] for m in models])
    for k in (2, 3, 4):
        R, scores = loadings(Zf, k)
        h2 = (R**2).sum(1)
        tab = pl.DataFrame(
            {"benchmark": benches, "domain": [dnames[d].split(" ")[0] for d in dom]}
            | {f"f{f + 1}": R[:, f].round(2) for f in range(k)}
            | {
                "h2": h2.round(2),
                "reliability": rel.round(2),
                "specific": (rel - h2).round(2),
                "mean_acc": acc.round(2),
                "share_ceiling": ceiling.round(2),
            }
        ).sort("domain", "benchmark")
        tab.write_parquet(out / f"loadings_k{k}.parquet")
        print(
            f"\nK = {k}: varimax loadings, communality h2, reliability, specific = reliability - h2"
        )
        with pl.Config(tbl_rows=-1, tbl_width_chars=200, fmt_str_lengths=36):
            print(tab)
        print("  loadings against difficulty (Spearman: mean accuracy; share of models > 0.95):")
        for f in range(k):
            ra = np.corrcoef(np.argsort(np.argsort(R[:, f])), np.argsort(np.argsort(acc)))[0, 1]
            rc = np.corrcoef(np.argsort(np.argsort(R[:, f])), np.argsort(np.argsort(ceiling)))[0, 1]
            print(f"    f{f + 1}: {ra:+.2f}, {rc:+.2f}")
        if k == 3:
            mdf = model_side(scores, models, theta)
            mdf.write_parquet(out / "model_scores_k3.parquet")
            checks(c, Zf, R, scores, mdf)

    print("\nwithin each domain: eigenvalues of its benchmarks' correlations against permuted:")
    for d, name in enumerate(dnames):
        idx = np.where(dom == d)[0]
        ev_d, p_d = parallel(Z[:, idx], 200)
        n_above = int(np.argmax(np.append(ev_d <= p_d, True)))
        print(
            f"  {name} ({len(idx)} benchmarks): {np.round(ev_d[:4], 2)} "
            f"permuted {np.round(p_d[:4], 2)}; above the line: {n_above}; "
            f"mean reliability {rel[idx].mean():.2f}"
        )


if __name__ == "__main__":
    main()
