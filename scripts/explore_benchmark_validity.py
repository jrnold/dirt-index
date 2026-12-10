"""Exploratory: is one benchmark a valid test of what the index measures?

Its models, its questions, how many things it measures, and how its score relates to capability
measured on the other benchmarks.

    S="uv run --frozen --group explore python scripts/explore_benchmark_validity.py"
    $S general                              # one-skill index fit on all 34 benchmarks
    $S general --bench "di:HellaSwag"       # the same without HellaSwag (about a minute)
    $S run --bench "di:HellaSwag"           # needs both general fits and the robust IRT fit
    $S planted --bench "di:GPQA Diamond"    # plants known problems and reports what is caught

Inputs: the robust 3PL fit of explore_item_irt.py (--robust, data/explore/irt_robust/), and
"general capability", the one-skill index model (skill_index.model.build) fitted to the cells of
every other benchmark, so a benchmark is never judged against itself. prumo is left out
throughout (explore_common.DROPPED_MODELS).

`run` writes data/explore/validity/{slug}_summary.json, {slug}_models.parquet and
{slug}_questions.parquet, in four parts:

1. Models. Exactly uniform probabilities (a per-question score equal to the uniform guess's);
   accuracy that depends on where the gold answer sits (position bias: spread of accuracy across
   gold positions, and its chi-square p); person fit lz from the 3PL (very negative: the pattern
   doesn't fit, as for a model that misses easy questions and gets hard ones); and the gap
   between the model's theta on this benchmark and what its general capability predicts, scaled
   by the MAD of the gaps.
2. Questions. Each question regressed on general capability (ridge logistic): reversed if the
   slope is below -3 SE (stronger models do worse: a wrong key or a trick question); the
   strongest tenth of models scoring below the weakest tenth; a trap (weakest quarter below
   chance, strongest quarter above it); 3PL misfit (observed against fitted accuracy in ten theta
   bins, Benjamini-Hochberg q < 0.01); dead (over 99% or under 1% correct); and duplicate
   response patterns. Plus the share of gold answers in each position.
3. Dimensions. Eigenvalues of the standardized 3PL residual correlations against 20 data sets
   simulated from the fit (an extra dimension is an eigenvalue above the simulated 95th
   percentile); held-out log likelihood of a two-dimension 3PL against one dimension on 10% of
   responses; the explained common variance (ECV) of the two-dimension slopes; and, where the
   questions have subtasks (the task in BBH's case ids, the question key otherwise), the share
   of the second dimension's slope variance the subtasks explain.
4. Score against capability. Spearman of the benchmark's skill score (the index's input), its
   accuracy and its theta; theta against general capability without the benchmark, beside the
   ceiling the two reliabilities set; test information where models of low, middle and high
   general capability sit; and how far index ranks move when the benchmark is dropped.

The fitted probabilities are posterior means, and the simulations ignore estimation error: the
residual and misfit tests are approximate. Outputs identify questions and models: they stay local.
Not part of the pipeline.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from functools import partial
from pathlib import Path
from typing import Any

import duckdb
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import nutpie
import polars as pl
import xarray as xr
from numpyro.infer import SVI, Trace_ELBO
from numpyro.infer.autoguide import AutoNormal
from scipy.stats import chi2, chi2_contingency, spearmanr

sys.path.insert(0, str(Path(__file__).parent))
from explore_benchmark_tests import ridge_logit, split_half
from explore_common import load_cells
from explore_item_irt import OUT_ROBUST, responses, slug
from explore_item_irt import fit_vi as irt_fit_vi
from explore_item_irt import start as irt_start

from skill_index import model
from skill_index.paths import SCORES, persistent

OUT = Path("data/explore/validity")
RNG = np.random.default_rng(0)


# ---------------------------------------------------------------- general capability


def cells_without(bench: str | None) -> pl.DataFrame:
    """The index cells without one benchmark, benchmarks and models renumbered from 0."""
    c = load_cells()
    if bench is not None:
        c = c.filter(pl.col("benchmark_id") != bench)
    return c.with_columns(
        b=(pl.col("b").rank("dense") - 1).cast(c["b"].dtype),
        j=(pl.col("j").rank("dense") - 1).cast(c["j"].dtype),
    )


def general_path(bench: str | None) -> Path:
    """Where the general-capability fit (without bench, or on everything) goes."""
    return OUT / f"general_{'all' if bench is None else 'minus_' + slug(bench)}.parquet"


def general(a: argparse.Namespace) -> None:
    """Fit the one-skill index model without a.bench and save each model's theta mean and SD."""
    out = persistent(general_path(a.bench))
    out.parent.mkdir(parents=True, exist_ok=True)
    c = cells_without(a.bench)
    m = model.build(c)
    mp = model.find_map(m, model.start(c))
    init: dict[Any, Any] = {v.name: mp[v.name] for v in m.free_RVs}
    t0 = time.time()
    compiled = nutpie.compile_pymc_model(m, initial_points=init, jitter_rvs=set())
    idata = nutpie.sample(
        compiled, draws=1000, tune=1000, chains=4, seed=0, adaptation="low_rank", progress_bar=False
    )
    th = idata.posterior["theta"].values.reshape(-1, c["j"].n_unique())
    div = int(idata.sample_stats["diverging"].sum())
    ids = c.select("j", "model_id").unique().sort("j")["model_id"]
    pl.DataFrame({"model_id": ids, "theta": th.mean(0), "theta_sd": th.std(0)}).write_parquet(out)
    print(f"{out}: {time.time() - t0:.0f} s, {c['b'].n_unique()} benchmarks, divergences {div}")


# ---------------------------------------------------------------- helpers


def p3(theta: np.ndarray, alpha: np.ndarray, d: np.ndarray, c: np.ndarray) -> np.ndarray:
    """3PL probability of a correct answer, (models, questions)."""
    return c + (1 - c) / (1 + np.exp(-(np.outer(theta, alpha) + d)))


def posterior_p(ds: xr.Dataset, n: int = 100) -> np.ndarray:
    """Posterior mean P(correct), (models, questions), averaged over n draws."""
    th, al, dd = (ds[v].values[0].astype(float) for v in ("theta", "alpha", "d"))
    c = ds["c"].values.astype(float)
    P = np.zeros((th.shape[1], al.shape[1]))
    idx = np.linspace(0, len(th) - 1, n).astype(int)
    for k in idx:
        P += p3(th[k], al[k], dd[k], c)
    return np.clip(P / len(idx), 1e-4, 1 - 1e-4)


def bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg q values."""
    o = np.argsort(p)
    q = p[o] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[o] = np.minimum(q, 1.0)
    return out


def item_meta(bench: str, items: list[str]) -> pl.DataFrame:
    """Gold position (argmax of the gold probabilities) and subtask for each question, in order."""
    meta = duckdb.sql(
        f"select item_id, list_position(gold_probs, list_max(gold_probs)) - 1 gold_pos, "  # noqa: S608
        f"n_options, split_part(case_id, ':', 2) task, qkey from '{SCORES}/items.parquet' "
        "where benchmark_id = $b",
        params={"b": bench},
    ).pl()  # ty: ignore[missing-union-attribute]
    m = pl.DataFrame({"item_id": items}).join(meta, on="item_id", how="left", maintain_order="left")
    # the subtask: the task in the case id (BBH), else the question key (PhishNChips' questions)
    for col in ("task", "qkey"):
        if 2 <= m[col].n_unique() <= 60:
            return m.with_columns(subtask=pl.col(col))
    return m.with_columns(subtask=pl.lit(None, pl.String))


def uniform_share(bench: str, models: list[str]) -> np.ndarray:
    """Per model, the share of questions whose score equals the uniform guess's."""
    u = duckdb.sql(
        f"select model_id, avg((abs(s_pri - c_pri) < 1e-6)::int) u "  # noqa: S608
        f"from '{SCORES}/item_scores.parquet' where benchmark_id = $b group by 1",
        params={"b": bench},
    ).pl()  # ty: ignore[missing-union-attribute]
    return pl.DataFrame({"model_id": models}).join(u, on="model_id", how="left")["u"].to_numpy()


# ---------------------------------------------------------------- the checks


def model_checks(
    Y: np.ndarray,
    M: np.ndarray,
    P: np.ndarray,
    theta: np.ndarray,
    *,
    gen: np.ndarray,
    gold_pos: np.ndarray,
) -> dict[str, np.ndarray]:
    """Per model: position bias, person fit lz, and theta's gap from general capability."""
    J = Y.shape[0]
    spread, pos_p = np.full(J, np.nan), np.full(J, np.nan)
    pos = [g for g in np.unique(gold_pos[gold_pos >= 0]) if (gold_pos == g).sum() >= 20]
    if len(pos) >= 2:
        for j in range(J):
            right = np.array([(Y[j] * M[j])[gold_pos == g].sum() for g in pos], float)
            n = np.array([M[j][gold_pos == g].sum() for g in pos], float)
            acc = right / np.maximum(n, 1)
            spread[j] = acc.max() - acc.min()
            tab = np.vstack([right, n - right])
            pos_p[j] = (
                chi2_contingency(tab)[1]
                if (tab.sum(1) > 0).all()
                else (1.0 if right.sum() else 0.0)
            )
    l0 = np.where(M, Y * np.log(P) + (1 - Y) * np.log1p(-P), 0).sum(1)
    e = np.where(M, P * np.log(P) + (1 - P) * np.log1p(-P), 0).sum(1)
    v = np.where(M, P * (1 - P) * np.log(P / (1 - P)) ** 2, 0).sum(1)
    lz = (l0 - e) / np.sqrt(v)
    # gap: theta against a cubic in general capability, scaled by the MAD of the residuals
    X = np.column_stack([gen**k for k in range(4)])
    coef = np.linalg.lstsq(X, theta, rcond=None)[0]
    res = theta - X @ coef
    gap = (res - np.median(res)) / (1.4826 * np.median(np.abs(res - np.median(res))))
    return {"pos_spread": spread, "pos_p": pos_p, "lz": lz, "gap_z": gap}


def question_checks(
    Y: np.ndarray,
    M: np.ndarray,
    P: np.ndarray,
    theta: np.ndarray,
    *,
    gen: np.ndarray,
    k: np.ndarray,
) -> dict[str, np.ndarray]:
    """Per question: slope on general capability, reversals, traps, misfit, dead, duplicates."""
    Yf = Y.astype(float)
    g = (gen - gen.mean()) / gen.std()
    beta, se = ridge_logit(Yf, M, g[:, None])
    z = beta[:, 1] / se[:, 1]
    chance = 1.0 / k

    def acc(rows: np.ndarray) -> np.ndarray:
        return (Yf[rows] * M[rows]).sum(0) / np.maximum(M[rows].sum(0), 1)

    order = np.argsort(g)
    J = len(g)
    p_bot10, p_top10 = acc(order[: J // 10]), acc(order[-(J // 10) :])
    pw, ps = acc(order[: J // 4]), acc(order[-(J // 4) :])
    trap = (pw < chance - 2 * np.sqrt(chance * (1 - chance) / (J // 4))) & (ps > chance)
    # 3PL misfit: ten bins of the benchmark's own theta
    bins = np.array_split(np.argsort(theta), 10)
    x2 = np.zeros(Y.shape[1])
    for rows in bins:
        n = M[rows].sum(0)
        o = (Yf[rows] * M[rows]).sum(0)
        e = (P[rows] * M[rows]).sum(0)
        var = (P[rows] * (1 - P[rows]) * M[rows]).sum(0)
        x2 += np.where(n > 0, (o - e) ** 2 / np.maximum(var, 1e-9), 0)
    p_fit = chi2.sf(x2, df=8)
    p_q = acc(np.arange(J))
    n_right = (Y * M).sum(0)
    mixed = (n_right >= 10) & ((M.sum(0) - n_right) >= 10)
    h = pl.Series([Y[:, q].tobytes() if mixed[q] else b"" for q in range(Y.shape[1])])
    dup = mixed & h.is_duplicated().to_numpy()
    return {
        "p_correct": p_q,
        "slope_general": beta[:, 1],
        "z_general": z,
        "reversed": z < -3,
        "top10_below_bottom10": p_top10 < p_bot10 - 0.2,
        "trap": trap,
        "misfit": bh(p_fit) < 0.01,
        "misfit_x2": x2,
        "dead": (p_q > 0.99) | (p_q < 0.01),
        "duplicate": dup,
    }


def residual_eigen(
    Y: np.ndarray, M: np.ndarray, P: np.ndarray, reps: int = 20, top: int = 3
) -> tuple[np.ndarray, np.ndarray]:
    """Top eigenvalue shares of the standardized residual correlations, and the simulated 95th."""

    def shares(Yx: np.ndarray) -> np.ndarray:
        E = np.where(M, (Yx - P) / np.sqrt(P * (1 - P)), 0.0)
        E = E - E.mean(0)
        sd = E.std(0)
        E = E[:, sd > 0] / sd[sd > 0]
        ev = np.linalg.eigvalsh(E @ E.T)[::-1]
        return ev[:top] / ev.sum()

    sims = np.array([shares((RNG.random(P.shape) < P).astype(float)) for _ in range(reps)])
    return shares(Y.astype(float)), np.percentile(sims, 95, axis=0)


def mirt(Y: jax.Array, M: jax.Array, c: jax.Array, dims: int) -> None:
    """A 3PL with `dims` compensatory dimensions: theta ~ N(0, I), first slope positive."""
    J, Q = Y.shape
    theta = numpyro.sample("theta", dist.Normal(0.0, 1.0).expand([J, dims]).to_event(2))
    a1 = numpyro.sample("a1", dist.LogNormal(0.0, 1.0).expand([Q]).to_event(1))
    A = jnp.asarray(a1)[:, None]
    if dims > 1:
        a2 = numpyro.sample("a2", dist.Normal(0.0, 1.0).expand([Q, dims - 1]).to_event(2))
        A = jnp.concatenate([A, a2], axis=1)
    d = numpyro.sample("d", dist.Normal(0.0, 3.0).expand([Q]).to_event(1))
    eta = theta @ A.T + d
    log_p = jnp.logaddexp(jnp.log(c), jnp.log1p(-c) - jax.nn.softplus(-eta))
    log_q = jnp.log1p(-c) - jax.nn.softplus(eta)
    numpyro.factor("y", jnp.where(M, Y * log_p + (1 - Y) * log_q, 0.0).sum())


def mirt_heldout(Y: np.ndarray, M: np.ndarray, c: np.ndarray, steps: int = 6000) -> dict[str, Any]:
    """Held-out log likelihood of the 2-dimension 3PL minus the 1-dimension one, and the ECV."""
    obs = np.argwhere(M)
    test = obs[RNG.random(len(obs)) < 0.1]
    train = M.copy()
    train[test[:, 0], test[:, 1]] = False
    yt = Y[test[:, 0], test[:, 1]].astype(float)
    ll, ecv = {}, np.nan
    for dims in (1, 2):
        m = partial(mirt, dims=dims)
        guide = AutoNormal(m, init_scale=0.05)
        svi = SVI(m, guide, numpyro.optim.Adam(0.02), Trace_ELBO())
        args = (jnp.asarray(Y, jnp.float32), jnp.asarray(train), jnp.asarray(c, jnp.float32))
        res = svi.run(jax.random.PRNGKey(dims), steps, *args, progress_bar=False)
        losses = np.asarray(res.losses)
        if not np.isfinite(losses[-100:]).all():
            print(f"mirt {dims}D: non-finite ELBO at the end of the fit", flush=True)
        draws = guide.sample_posterior(jax.random.PRNGKey(9), res.params, sample_shape=(200,))
        th = np.asarray(draws["theta"])[:, test[:, 0]]  # (S, n, dims)
        A = np.asarray(draws["a1"])[..., None]
        if dims > 1:
            A = np.concatenate([A, np.asarray(draws["a2"])], axis=-1)
        A = A[:, test[:, 1]]
        eta = (th * A).sum(-1) + np.asarray(draws["d"])[:, test[:, 1]]
        ct = c[test[:, 1]]
        p = ct + (1 - ct) / (1 + np.exp(-eta))
        pm_ = np.clip(p.mean(0), 1e-6, 1 - 1e-6)
        ll[dims] = yt * np.log(pm_) + (1 - yt) * np.log1p(-pm_)
        if dims == 2:
            Am = np.column_stack([np.asarray(draws["a1"]).mean(0), np.asarray(draws["a2"]).mean(0)])
            s = np.linalg.svd(Am, compute_uv=False)
            ecv = float(s[0] ** 2 / (s**2).sum())
            _, _, Vt = np.linalg.svd(Am, full_matrices=False)
            ll["a_rot"] = Am @ Vt.T  # principal axes: column 0 general, 1 the second dimension
    diff = ll[2] - ll[1]
    return {
        "heldout_n": len(yt),
        "elpd_2d_minus_1d": float(diff.sum()),
        "elpd_se": float(diff.std() * np.sqrt(len(diff))),
        "ecv_2d": ecv,
        "a_rot": ll["a_rot"],
    }


def subtask_share(a2: np.ndarray, sub: pl.Series) -> float:
    """Share of the second dimension's slope variance that the subtasks explain (eta squared)."""
    if sub.null_count() == len(sub):
        return np.nan
    df = pl.DataFrame({"a": a2, "s": sub})
    tot = ((df["a"] - df["a"].mean()) ** 2).sum()
    between = (
        df.group_by("s")
        .agg(n=pl.len(), m=pl.col("a").mean())
        .select(((pl.col("m") - df["a"].mean()) ** 2 * pl.col("n")).sum())
        .item()
    )
    return float(between / tot)


def reliability(mean: np.ndarray, sd: np.ndarray) -> float:
    """Marginal reliability: variance of the posterior means over that plus mean posterior var."""
    return float(mean.var() / (mean.var() + (sd**2).mean()))


def test_info(theta: float, alpha: np.ndarray, d: np.ndarray, c: np.ndarray) -> float:
    """3PL test information at one theta."""
    p = c + (1 - c) / (1 + np.exp(-(alpha * theta + d)))
    return float((alpha**2 * ((p - c) / (1 - c)) ** 2 * (1 - p) / p).sum())


# ---------------------------------------------------------------- one benchmark


Responses = tuple[np.ndarray, np.ndarray, list[str], list[str], np.ndarray]


def checks(
    bench: str, data: Responses, ds: xr.Dataset, gen: pl.DataFrame, *, dims: bool = True
) -> tuple[dict[str, Any], pl.DataFrame, pl.DataFrame]:
    """All the checks for one response matrix (Y, M, models, items, k) and its robust 3PL fit."""
    Y, M, models, items, k = data
    P = posterior_p(ds)
    th_draws = ds["theta"].values[0].astype(float)
    theta, theta_sd = th_draws.mean(0), th_draws.std(0)
    g = pl.DataFrame({"model_id": models}).join(
        gen, on="model_id", how="left", maintain_order="left"
    )
    gm, gs = g["theta"].to_numpy(), g["theta_sd"].to_numpy()
    meta = item_meta(bench, items)
    gold = meta["gold_pos"].fill_null(-1).to_numpy()

    mc = model_checks(Y, M, P, theta, gen=gm, gold_pos=gold)
    qc = question_checks(Y, M, P, theta, gen=gm, k=k)
    models_df = pl.DataFrame(
        {"model_id": models, "theta": theta, "theta_sd": theta_sd, "general": gm, **mc}
    )
    q_df = pl.DataFrame({"item_id": items, "subtask": meta["subtask"], "gold_pos": gold, **qc})

    flags_q = ["reversed", "top10_below_bottom10", "trap", "misfit", "dead", "duplicate"]
    summ: dict[str, Any] = {
        "bench": bench,
        "models": len(models),
        "questions": len(items),
        "responses": int(M.sum()),
        "mean_correct": float((Y * M).sum() / M.sum()),
        "split_half": split_half(Y.astype(float), M),
        "irt_diag": json.loads(ds.attrs["diag"]),
        "gold_position_shares": {
            int(p): float((gold == p).mean()) for p in np.unique(gold) if p >= 0
        }
        if len(np.unique(gold)) <= 10
        else None,
        "questions_flagged": {f: int(qc[f].sum()) for f in flags_q},
        "questions_any_flag": int(np.any([qc[f] for f in flags_q if f != "dead"], axis=0).sum()),
    }
    if dims:
        obs, sim95 = residual_eigen(Y, M, P)
        h = mirt_heldout(Y, M, 1.0 / k)
        summ["residual_eig_share"] = obs.round(4).tolist()
        summ["residual_eig_sim95"] = sim95.round(4).tolist()
        summ["extra_dimensions"] = int(np.argmin(np.append(obs > sim95, False)))
        summ |= {kk: v for kk, v in h.items() if kk != "a_rot"}
        summ["subtask_share_dim2"] = subtask_share(h["a_rot"][:, 1], meta["subtask"])
        q_df = q_df.with_columns(a_general=h["a_rot"][:, 0], a_dim2=h["a_rot"][:, 1])

    # score against capability
    cl = (
        load_cells()
        .filter(pl.col("benchmark_id") == bench)
        .select("model_id", "ss_pri", "accuracy", "dscn_pri", "mcbn_pri")
    )
    md = models_df.join(cl, on="model_id", how="left")
    ok = md["ss_pri"].is_not_null().to_numpy()
    sp = lambda x, y: float(spearmanr(md[x].to_numpy()[ok], md[y].to_numpy()[ok]).statistic)  # noqa: E731
    rel_b, rel_g = reliability(theta, theta_sd), reliability(gm, gs)
    r = float(np.corrcoef(theta, gm)[0, 1])
    order = np.argsort(gm)
    info = {}
    for pct in (10, 50, 90):
        near = order[int(pct / 100 * (len(gm) - 1))]
        al, dd = (ds[v].values[0].astype(float).mean(0) for v in ("alpha", "d"))
        info[f"p{pct}"] = test_info(theta[near], al, dd, ds["c"].values.astype(float))
    full = pl.read_parquet(general_path(None)).rename({"theta": "full"}).select("model_id", "full")
    mv = gen.join(full, on="model_id").with_columns(
        r1=pl.col("theta").rank(descending=True), r2=pl.col("full").rank(descending=True)
    )
    moves = (mv["r1"] - mv["r2"]).abs().to_numpy()
    summ["score_vs_capability"] = {
        "spearman_ss_theta": sp("ss_pri", "theta"),
        "spearman_acc_theta": sp("accuracy", "theta"),
        "spearman_ss_acc": sp("ss_pri", "accuracy"),
        "spearman_ss_general": sp("ss_pri", "general"),
        "pearson_theta_general": r,
        "reliability_theta": rel_b,
        "reliability_general": rel_g,
        "ceiling": float(np.sqrt(rel_b * rel_g)),
        "disattenuated": float(r / np.sqrt(rel_b * rel_g)),
        "test_info_at_general_pct": info,
        "drop_rank_spearman": float(spearmanr(mv["theta"], mv["full"]).statistic),
        "drop_rank_max_move": float(moves.max()),
        "drop_rank_median_move": float(np.median(moves)),
    }
    flag_m = (md["lz"] < -4) | (md["gap_z"].abs() > 4) | (md["pos_spread"] > 0.6)
    summ["models_flagged"] = {
        "uniform_over_half": 0,  # filled by run (needs item scores)
        "lz_below_-4": int((md["lz"] < -4).sum()),
        "gap_over_4": int((md["gap_z"].abs() > 4).sum()),
        "position_spread_over_0.6": int((md["pos_spread"] > 0.6).sum()),
    }
    return summ, md.with_columns(flagged=flag_m), q_df


def run(a: argparse.Namespace) -> None:
    """All the checks on one benchmark, from its robust IRT fit and the general fits."""
    out = persistent(OUT)
    ds = xr.open_dataset(OUT_ROBUST / f"{slug(a.bench)}_3pl_vi.nc")
    gen = pl.read_parquet(general_path(a.bench))
    Y, M, models, items, k = responses(a.bench)
    summ, md, qd = checks(a.bench, (Y, M, models, items, k), ds, gen)
    md = md.with_columns(uniform_share=uniform_share(a.bench, models))
    summ["models_flagged"]["uniform_over_half"] = int((md["uniform_share"] > 0.5).sum())
    s = slug(a.bench)
    md.write_parquet(out / f"{s}_models.parquet")
    qd.write_parquet(out / f"{s}_questions.parquet", compression="zstd")
    (out / f"{s}_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))
    show = md.filter(pl.col("flagged") | (pl.col("uniform_share") > 0.5)).sort("lz")
    with pl.Config(tbl_rows=40, tbl_cols=-1, tbl_width_chars=200, float_precision=2):
        print(
            show.select(
                "model_id",
                "theta",
                "general",
                "lz",
                "gap_z",
                "pos_spread",
                "uniform_share",
                "ss_pri",
                "accuracy",
            )
        )


# ---------------------------------------------------------------- planted problems


def planted(a: argparse.Namespace) -> None:
    """Plant wrong keys, a guesser and a leaked-answers model, refit, and report what is caught.

    Also simulates a benchmark with a real second dimension and one from the fitted 1D model, to
    see whether the dimension checks find the first and pass the second.
    """
    out = persistent(OUT)
    gen = pl.read_parquet(general_path(a.bench))
    Y, M, models, items, k = responses(a.bench)
    J, Q = Y.shape
    Y = Y.copy()
    # wrong keys on 5% of questions: right becomes wrong; wrong becomes right if the model picked
    # the option now keyed (one of the k - 1 wrong ones)
    flip = RNG.choice(Q, max(10, Q // 20), replace=False)
    for q in flip:
        r = RNG.random(J) < 1.0 / (k[q] - 1)
        Y[:, q] = np.where(Y[:, q] == 1, 0, r.astype("int8"))
    # a guesser and a weak model that saw half the answers
    guess = (RNG.random(Q) < 1.0 / k).astype("int8")
    leak_items = RNG.random(Q) < 0.5
    weak = np.argsort((Y * M).sum(1) / M.sum(1))[J // 10]
    leak = np.where(leak_items, 1, Y[weak]).astype("int8")
    Y = np.vstack([Y, guess, leak])
    M = np.vstack([M, np.ones((2, Q), bool)])
    models = [*models, "planted__guesser", "planted__leaked"]
    gq = gen["theta"].to_numpy()
    gen = pl.concat(
        [
            gen,
            pl.DataFrame(
                {
                    "model_id": ["planted__guesser", "planted__leaked"],
                    "theta": [float(np.median(gq)), float(np.percentile(gq, 10))],
                    "theta_sd": [float(np.median(gen["theta_sd"].to_numpy()))] * 2,
                }
            ),
        ]
    )
    c = 1.0 / k
    fa = argparse.Namespace(
        robust=True, rank=20, lr=0.01, steps=20000, particles=1, seed=0, draws=1000
    )
    draws, diag = irt_fit_vi(
        jnp.asarray(Y, jnp.float32),
        jnp.asarray(M),
        jnp.asarray(c, jnp.float32),
        irt_start(Y, M, c, robust=True),
        fa,
    )
    ds = xr.Dataset(
        {
            "theta": (["chain", "draw", "model"], draws["theta"]),
            "alpha": (["chain", "draw", "question"], draws["alpha"]),
            "d": (["chain", "draw", "question"], draws["d"]),
        },
        coords={"model": models, "question": items},
        attrs={"diag": json.dumps(diag)},
    )
    ds["c"] = ("question", c)
    _, md, qd = checks(a.bench, (Y, M, models, items, k), ds, gen, dims=False)
    is_flip = np.isin(np.arange(Q), flip)
    caught = {}
    for f in ("reversed", "top10_below_bottom10", "misfit", "trap"):
        x = qd[f].to_numpy()
        caught[f] = {
            "planted_caught": float(x[is_flip].mean()),
            "others_flagged": float(x[~is_flip].mean()),
        }
    anyf = (
        qd.select(pl.any_horizontal("reversed", "top10_below_bottom10", "misfit"))
        .to_series()
        .to_numpy()
    )
    caught["any"] = {
        "planted_caught": float(anyf[is_flip].mean()),
        "others_flagged": float(anyf[~is_flip].mean()),
    }
    rep: dict[str, Any] = {"bench": a.bench, "wrong_keys": len(flip), "questions": caught}
    rep["planted_models"] = (
        md.filter(pl.col("model_id").str.starts_with("planted"))
        .select("model_id", "lz", "gap_z", "pos_spread", "flagged")
        .to_dicts()
    )
    rep["real_models_flagged"] = int(
        md.filter(~pl.col("model_id").str.starts_with("planted"))["flagged"].sum()
    )

    # dimension checks on simulated data: from the fitted 1D model (should pass) and with a
    # second dimension on half the questions (should be found)
    th = ds["theta"].values[0].mean(0)
    al, dd = ds["alpha"].values[0].mean(0), ds["d"].values[0].mean(0)
    P1 = p3(th, al, dd, c)
    second = RNG.standard_normal(len(th))
    on2 = RNG.random(Q) < 0.5
    eta2 = np.outer(th, al) + dd + np.outer(second, np.where(on2, np.median(al), 0.0))
    P2 = c + (1 - c) / (1 + np.exp(-eta2))
    for name, Ptrue in (("sim_1d", P1), ("sim_2d", P2)):
        Ys = (RNG.random(Ptrue.shape) < Ptrue).astype("int8")
        obs, sim95 = residual_eigen(Ys, M, P1)
        h = mirt_heldout(Ys, M, c)
        rep[name] = {
            "residual_eig_share": obs.round(4).tolist(),
            "residual_eig_sim95_under_1d": sim95.round(4).tolist(),
            "elpd_2d_minus_1d": h["elpd_2d_minus_1d"],
            "elpd_se": h["elpd_se"],
            "ecv_2d": h["ecv_2d"],
        }
    (out / f"{slug(a.bench)}_planted.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


def main() -> None:
    """Parse the command line and run a subcommand."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("general")
    g.add_argument("--bench", default=None)
    g.set_defaults(f=general)
    for name, fn in (("run", run), ("planted", planted)):
        r = sub.add_parser(name)
        r.add_argument("--bench", required=True)
        r.set_defaults(f=fn)
    a = p.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
