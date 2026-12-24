"""Build the DIRT Index page from the fit, the resampling refits and the checks.

    uv run python scripts/build_site.py

Reads the posterior (data/fits/index.nc), the family and area resampling refits (data/boot/), the
domain check (data/checks/domain_fit*.parquet), the cells and the pinned board snapshot, and writes
site/index.html from site/index.template.html with the data embedded.

The index reads capability through one reference curve: a balanced yes/no benchmark (uniform-guess
Brier score C = 0.5) whose curve puts the uniform guess at 0 and the anchor model (Jev 1.14) at 50,
with both anchors placed on every posterior draw and resample:

    I(theta) = 100 * (1 - sqrt((2 / C) * sigmoid(c - alpha * theta))).

The root of the sigmoid is the root-mean-square probability left on the wrong answer, so I is the
share of the uniform guess's 50% that a model removes, and a model scoring I does as well as always
putting 50 + I / 2 percent on the right answer. I is increasing in theta, so it ranks as theta does
in every draw. It is also a fixed increasing function of dirt.anchor.anchored, the Brier
capability scale the checks use (same 0 and 50), so their coverage and rank results hold for it.

Per model: the index with 90% posterior and resampling intervals, rank intervals, the board's
private Full score, size, kind and organization, and per benchmark the observed Brier skill,
% correct, discrimination and miscalibration. The models are the listing's (scripts/listing.py):
fitted ones still on the board, and new ones placed on the fit's frozen curves. Per benchmark: its
board area, saturation band, share of the information about capability, uniform-guess Brier score,
% correct when always picking the most common answer, and posterior 5/50/95% Brier skill curves on
a theta grid.
"""

from __future__ import annotations

import argparse
import base64
import json
from importlib.metadata import version
from pathlib import Path
from typing import cast

import listing
import numpy as np
import polars as pl
import xarray as xr
from fit_new import OUT as FITS_NEW
from holdout_check import predictive
from huggingface_hub import hf_hub_download
from scipy.special import expit, logit
from scipy.stats import norm, spearmanr
from scipy.stats import t as student_t

from dirt import board, model
from dirt.anchor import C_REF, t3_trunc_logp, theta0_mode
from dirt.model import POST_VARS, W_MAX, information, post, sigmoid
from dirt.paths import (
    BASE_ACCURACY,
    BOOT,
    CHECKS,
    FITS,
    KIT_SPEC,
    SITE,
    UNIFORM,
    persistent,
)

# Pseudo-models: fixed forecasters scored on every benchmark but kept out of the fit. Each one's
# capability is located on every draw's curves from its exact Brier scores, like a new model scored
# against fixed benchmark parameters. The uniform guess is the index's 0; the base-rate model,
# which states each benchmark's answer base rates, is shown beside it but anchors nothing.
UNIFORM_ID = "uniform_guess"
BASE_RATE_ID = "base_rate_model"
GAP_BADGE = 50  # places higher than by Full score; under 2% of the fitted models reach it
OFF_BOARD = Path("data/raw/off_board.csv")
N_DRAWS = 400  # posterior draws of the index shipped for the comparison tab


# The reference curve's sigmoid at the two anchors: the uniform guess leaves 50% on the wrong
# answer, and the anchor model half of that (root mean square).
MU_0 = C_REF / W_MAX
MU_REF = MU_0 / 4


def anchored_at(theta: np.ndarray, t0: np.ndarray | float, tref: np.ndarray | float) -> np.ndarray:
    """Index with 0 at t0 and 50 at tref; t0 and tref broadcast against theta."""
    alpha = (logit(MU_0) - logit(MU_REF)) / (tref - t0)
    return 100 * (1 - np.sqrt(expit(logit(MU_REF) - alpha * (theta - tref)) / MU_0))


def rnd(x: object, k: int = 1) -> float | None:
    """Round for the page; None for a missing or non-finite value."""
    if x is None:
        return None
    v = float(x)  # ty: ignore[invalid-argument-type]
    return round(v, k) if np.isfinite(v) else None


def summary(x: np.ndarray) -> dict[str, np.ndarray]:
    """Mean, 90% interval, and 90% rank interval of index draws x (draws, models)."""
    rk = np.argsort(np.argsort(-x, axis=1), axis=1) + 1
    return {
        "v": x.mean(0),
        "lo": np.percentile(x, 5, 0),
        "hi": np.percentile(x, 95, 0),
        "rlo": np.percentile(rk, 5, 0),
        "rhi": np.percentile(rk, 95, 0),
    }


def capability_at(c: pl.DataFrame, m: dict[str, np.ndarray], brier: np.ndarray) -> np.ndarray:
    """Each model's capability given one Brier score per cell, with the benchmark curves fixed at m.

    The fit's likelihood with a N(0, 1) prior on a grid of theta; returns the mean per model.
    """
    grid = np.linspace(-6.0, 6.0, 1201)
    j, b = c["j"].to_numpy(), c["b"].to_numpy()
    mu = sigmoid(m["c_bs"][b, None] - m["alpha_bs"][b, None] * grid)  # (cells, grid)
    m0 = (m["Cref_bs"] / (2 * W_MAX))[b, None]
    se = (c["se_ss_pri"] * c["c_pri"]).to_numpy()[:, None] / W_MAX
    sd = np.sqrt((se**2 + m["tau"][b, None] ** 2 * mu * (1 - mu) / (m0 * (1 - m0))) / 3)
    lp = np.tile(-(grid**2) / 2, (j.max() + 1, 1))
    np.add.at(lp, j, t3_trunc_logp(np.clip(brier / W_MAX, 0, 1)[:, None], mu, sd))
    w = np.exp(lp - lp.max(axis=1, keepdims=True))
    return (w * grid).sum(axis=1) / w.sum(axis=1)


def pack(x: np.ndarray) -> dict[str, object]:
    """Index draws (draws, models) as base64 little-endian int16 in tenths, model-major."""
    q = np.clip(np.round(10 * x), -32768, 32767).astype("<i2").T
    return {"n": int(x.shape[0]), "b64": base64.b64encode(q.tobytes()).decode()}


def unevenness(c: pl.DataFrame, m: dict[str, np.ndarray]) -> np.ndarray:
    """Each model's misses relative to the noise the fit expects, at parameters m; 1 is as expected.

    Every cell's score is turned into a normal score through its own truncated t, so a miss on a
    noisy benchmark counts for less; the result is their root mean square per model.
    """
    j, b = c["j"].to_numpy(), c["b"].to_numpy()
    mu = sigmoid(m["c_bs"][b] - m["alpha_bs"][b] * m["theta"][j])
    m0 = m["Cref_bs"][b] / (2 * W_MAX)
    se = (c["se_ss_pri"] * c["c_pri"]).to_numpy() / W_MAX
    sd = np.sqrt((se**2 + m["tau"][b] ** 2 * mu * (1 - mu) / (m0 * (1 - m0))) / 3)
    lo, hi = student_t.cdf(-mu / sd, 3), student_t.cdf((1 - mu) / sd, 3)
    u = (student_t.cdf((c["s_pri"].to_numpy() / W_MAX - mu) / sd, 3) - lo) / (hi - lo)
    z = norm.ppf(np.clip(u, 1e-6, 1 - 1e-6))
    return np.sqrt(np.bincount(j, z**2) / np.bincount(j))


def beat_chance(p: dict[str, np.ndarray], n_models: int) -> np.ndarray:
    """P(row model has the lower Brier score than column model on a benchmark picked at random).

    Averages over the benchmarks, weighted equally, and over posterior draws. Each score is the
    benchmark's curve at the model's capability plus a fresh draw of the benchmark's noise,
    independent between models, with no sampling error from a finite number of questions.
    """
    n_bench = p["tau"].shape[1]
    ss = predictive(p, np.zeros((n_models, n_bench)), np.random.default_rng(0))
    out = np.zeros((n_models, n_models))
    for k in range(n_bench):
        x = ss[:, :, k]
        out += (x[:, :, None] > x[:, None, :]).mean(axis=0)
    return out / n_bench


def script_json(data: object) -> str:
    """JSON safe to inline in a <script>: board strings can't close the tag or break the line.

    The escapes decode to the same values, so the page reads the same data.
    """
    s = json.dumps(data, separators=(",", ":"))
    for ch, esc in (("<", "\\u003c"), (">", "\\u003e"), ("&", "\\u0026")):
        s = s.replace(ch, esc)
    return s.replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


def full_ranks(rank: list[int], full: list[float | None]) -> list[tuple[int | None, int | None]]:
    """Each listed model's rank by Full score, and how many places higher its index ranks it.

    Ties share the better place. Both are None without a Full score.
    """
    got = [f for f in full if f is not None]
    by_full = [None if f is None else 1 + sum(g > f for g in got) for f in full]
    return [(b, None if b is None else b - r) for r, b in zip(rank, by_full, strict=True)]


def domain_fit(path: Path | None, models: list[str]) -> dict[str, object] | None:
    """Per-domain fit of the single capability and each model's in- and out-of-domain capability."""
    if path is None or not path.exists():
        return None
    dom = pl.read_parquet(path)
    mod = pl.read_parquet(str(path).replace(".parquet", "_models.parquet"))
    if (more := FITS_NEW / "domain_fit_models.parquet").exists():
        mod = pl.concat([mod, pl.read_parquet(more)], how="vertical_relaxed")
    mod = mod.filter(pl.col("model_id").is_in(models))
    pos = {m: i for i, m in enumerate(models)}
    per: dict[str, list[list[float | int]]] = {}
    for r in mod.iter_rows(named=True):
        per.setdefault(r["domain"], []).append(
            [
                pos[r["model_id"]],
                round(r["theta_in"], 3),
                round(r["theta_out"], 3),
                round(r["z"], 2),
                r["cells_in"],
            ]
        )
    rows = [
        {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}
        for r in dom.iter_rows(named=True)
    ]
    return {"domains": rows, "models": per}


def fit_diagnostics(
    fit_path: Path,
    summary_path: Path | None,
    coverage_path: Path | None,
    bench: list[dict[str, object]],
) -> dict[str, object]:
    """Sampling and coverage diagnostics for the Methodology prose."""
    dt = xr.open_datatree(fit_path)
    sample_stats = dt["sample_stats"]
    if not isinstance(sample_stats, xr.DataTree):
        raise TypeError(f"{fit_path}: no sample_stats group")
    divergences = int(np.asarray(sample_stats.to_dataset()["diverging"]).sum())
    max_rhat: float | None = None
    min_ess_bulk: int | None = None
    if summary_path is not None and summary_path.exists():
        s = pl.read_parquet(summary_path)
        max_rhat = rnd(s["r_hat"].max(), 3)
        ess_min = s["ess_bulk"].min()
        if ess_min is not None:
            min_ess_bulk = round(float(cast("float", ess_min)))
    cov_theta: float | None = None
    cov_index: float | None = None
    cov_rank: float | None = None
    n_cov_seeds: int | None = None
    if coverage_path is not None and coverage_path.exists():
        cov = pl.read_parquet(coverage_path)
        in_th = (cov["theta_true"] >= cov["theta_lo"]) & (cov["theta_true"] <= cov["theta_hi"])
        in_idx = (cov["index_true"] >= cov["index_lo"]) & (cov["index_true"] <= cov["index_hi"])
        in_rk = (cov["rank_true"] >= cov["rank_lo"]) & (cov["rank_true"] <= cov["rank_hi"])
        cov_theta = rnd(100 * float(in_th.to_numpy().mean()), 0)
        cov_index = rnd(100 * float(in_idx.to_numpy().mean()), 0)
        cov_rank = rnd(100 * float(in_rk.to_numpy().mean()), 0)
        n_cov_seeds = int(cov["seed"].n_unique())
    median_tau = rnd(float(np.median([cast("float", b["tau"]) for b in bench])), 0)
    return {
        "divergences": divergences,
        "max_rhat": max_rhat,
        "min_ess_bulk": min_ess_bulk,
        "cov_theta": cov_theta,
        "cov_index": cov_index,
        "cov_rank": cov_rank,
        "n_cov_seeds": n_cov_seeds,
        "median_tau": median_tau,
    }


def write_release(  # noqa: PLR0915
    out: Path,
    *,
    c: pl.DataFrame,
    c_fit: pl.DataFrame,
    p: dict[str, np.ndarray],
    listed: listing.Listing,
    benches: list[str],
    rows: list[dict[str, object]],
    bmeta: dict[str, dict[str, object]],
    area_of: dict[str, str],
    draws: dict[str, np.ndarray | None],
    summaries: dict[str, dict[str, np.ndarray] | None],
    info: np.ndarray,
    difficulty: np.ndarray,
    pseudos: list[dict[str, object]],
    domains: list[dict[str, object]],
) -> None:
    """The public dataset: one table per model, per cell and per benchmark, and the index draws.

    The same quantities as the page, unrounded. Only aggregates: no question text, answer keys or
    run files. Brier skill columns are in points (100 x the fraction), Brier scores on their own
    0 to 2 scale.
    """
    out.mkdir(parents=True, exist_ok=True)
    runs, models = listed.runs, listed.models
    n_cells = dict(c.group_by("model_id").len().iter_rows())
    th = p["theta"]
    s_post = summaries["posterior"]
    if s_post is None:
        raise ValueError("no posterior summary")
    rank = np.argsort(np.argsort(-s_post["v"])) + 1
    recs = []
    for j, m in enumerate(models):
        r, bm, run = rows[j], bmeta.get(str(rows[j]["name"]), {}), runs[m]
        rec: dict[str, object] = {
            "model_id": m,
            "model": r["name"],
            "organization": r["org"],
            "kind": r["kind"],
            "base_model": r["base"],
            "params_b": bm.get("params_b"),
            "params_estimated": bool(bm.get("params_estimated")),
            "capability": float(th[:, j].mean()),
            "capability_sd": float(th[:, j].std()),
            "index": float(s_post["v"][j]),
            "index_lo90": float(s_post["lo"][j]),
            "index_hi90": float(s_post["hi"][j]),
            "rank": int(rank[j]),
            "rank_lo90": int(s_post["rlo"][j]),
            "rank_hi90": int(s_post["rhi"][j]),
        }
        for key in ("families", "domains"):
            s = summaries[key]
            rec[f"index_lo90_{key}"] = None if s is None else float(s["lo"][j])
            rec[f"index_hi90_{key}"] = None if s is None else float(s["hi"][j])
            rec[f"rank_lo90_{key}"] = None if s is None else int(s["rlo"][j])
            rec[f"rank_hi90_{key}"] = None if s is None else int(s["rhi"][j])
        rec |= {
            "n_benchmarks": int(n_cells[m]),
            "is_anchor": bool(r["ref"]),
            "in_fit": m not in listed.new,
            "on_board": bool(r["on_board"]),
            "board_rank": bm.get("rank"),
            "board_full_score": bm.get("full_score"),
            "full_score_rank": r["full_rank"],
            "rank_gap": r["rank_gap"],
            "board_public_score": bm.get("public_score"),
            "run_source": "hub" if run["source"] == "hf" else "own run",
            "run_repo": run["repo"] if run["source"] == "hf" else None,
            "run_revision": run["sha"] if run["source"] == "hf" else None,
            "run_file": run["results_file"] if run["source"] == "hf" else None,
            "run_license": run["license"] if run["source"] == "hf" else None,
        }
        recs.append(rec)

    # The pseudo-models as extra rows: not fitted and not ranked, so the models keep their ranks.
    for ps in pseudos:
        pd = cast("dict[str, np.ndarray | None]", ps["draws"])
        sk = cast("np.ndarray", ps["capability"])
        u: dict[str, object] = {
            "model_id": ps["id"],
            "model": ps["name"],
            "kind": "pseudo-model",
            "params_estimated": False,
            "capability": float(sk.mean()),
            "capability_sd": float(sk.std()),
        }
        for key, suffix in (("posterior", ""), ("families", "_families"), ("domains", "_domains")):
            x = pd[key]
            if key == "posterior" and x is not None:
                u["index"] = float(x.mean())
            u[f"index_lo90{suffix}"] = None if x is None else float(np.percentile(x, 5))
            u[f"index_hi90{suffix}"] = None if x is None else float(np.percentile(x, 95))
        u |= {
            "n_benchmarks": len(benches),
            "is_anchor": False,
            "in_fit": False,
            "run_source": "none",
        }
        recs.append(u)
    pl.DataFrame(recs, infer_schema_length=None).with_columns(
        is_pseudo_model=pl.col("model_id").is_in([ps["id"] for ps in pseudos])
    ).sort("index", descending=True).write_parquet(out / "models.parquet", compression="zstd")

    pl.DataFrame(
        c.select(
            "model_id",
            "benchmark_id",
            benchmark=pl.col("benchmark_id").str.split(":").list.last(),
            n_questions="n",
            n_cases="n_cases",
            accuracy="accuracy",
            brier="s_pri",
            uniform_brier="c_pri",
            base_rate_brier="c_base_pri",
            brier_skill=100 * pl.col("ss_pri"),
            brier_skill_se=100 * pl.col("se_ss_pri"),
            discrimination=100 * pl.col("dscn_pri"),
            miscalibration=100 * pl.col("mcbn_pri"),
        )
    ).sort("benchmark_id", "model_id").write_parquet(out / "cells.parquet", compression="zstd")

    acc0 = dict(pl.read_parquet(BASE_ACCURACY).iter_rows())
    n_items = dict(pl.read_parquet(UNIFORM).select("benchmark_id", "n_items").iter_rows())
    brecs = []
    for k, b in enumerate(benches):
        nm = b.split(":", 1)[-1]
        cb = c.filter(b=k)
        area = board.AREA_EXTRA.get(nm) or area_of.get(board.AREA_NAME.get(nm, nm))
        cref = p["Cref_bs"][:, k]
        cf = c_fit.filter(b=k)
        cpri, cbase = cf["c_pri"].to_numpy(), cf["c_base_pri"].to_numpy()
        brecs.append(
            {
                "benchmark_id": b,
                "benchmark": nm,
                "domain": board.AREA_LABEL.get(str(area), "Other"),
                "family": board.family_of(b),
                "n_questions": n_items[b],
                "n_models": cb.height,
                "uniform_brier": float(cpri.mean()),
                "base_rate_brier": float(cbase.mean()),
                "base_rate_skill": float(100 * (1 - cbase.mean() / cpri.mean())),
                "majority_accuracy": None if acc0[b] is None else float(acc0[b]),
                "median_brier_skill": float(100 * np.median(cb["ss_pri"].to_numpy())),
                "information_share": float(100 * info[k]),
                "slope": float(p["alpha_bs"][:, k].mean()),
                "intercept": float(p["c_bs"][:, k].mean()),
                "difficulty": float(difficulty[k]),
                "noise": float(100 * W_MAX * p["tau"][:, k].mean() / cref.mean()),
            }
        )
    pl.DataFrame(brecs).write_parquet(out / "benchmarks.parquet", compression="zstd")
    pl.DataFrame(domains).write_parquet(out / "domains.parquet", compression="zstd")

    parts = []
    for key, xm in draws.items():
        got = [cast("dict[str, np.ndarray | None]", ps["draws"])[key] for ps in pseudos]
        extra = [e for e in got if e is not None]
        if xm is None or len(extra) < len(got):
            continue
        x = np.column_stack([xm, *extra])
        ids = np.array([*models, *(str(ps["id"]) for ps in pseudos)])
        parts.append(
            pl.DataFrame(
                {
                    "interval": key,
                    "draw": np.repeat(np.arange(x.shape[0]), x.shape[1]).astype(np.int32),
                    "model_id": np.tile(ids, x.shape[0]),
                    "index": x.reshape(-1).astype(np.float32),
                }
            )
        )
    pl.concat(parts).write_parquet(out / "index_draws.parquet", compression="zstd")

    # Parameter draws, for curves, bands and refits the tables above don't give: every posterior
    # draw's capability per model (pseudo-models included) and slope, intercept and noise per
    # benchmark.
    n_draws = th.shape[0]
    sk = np.column_stack([th, *(cast("np.ndarray", ps["capability"]) for ps in pseudos)])
    ids = np.array([*models, *(str(ps["id"]) for ps in pseudos)])
    pl.DataFrame(
        {
            "draw": np.repeat(np.arange(n_draws), sk.shape[1]).astype(np.int32),
            "model_id": np.tile(ids, n_draws),
            "capability": sk.reshape(-1),
        }
    ).write_parquet(out / "capability_draws.parquet", compression="zstd")
    nb = len(benches)
    pl.DataFrame(
        {
            "draw": np.repeat(np.arange(n_draws), nb).astype(np.int32),
            "benchmark_id": np.tile(np.array(benches), n_draws),
            "slope": p["alpha_bs"].reshape(-1),
            "intercept": p["c_bs"].reshape(-1),
            # in Brier skill points, like the benchmarks table
            "noise": (100 * W_MAX * p["tau"] / p["Cref_bs"]).reshape(-1),
        }
    ).write_parquet(out / "benchmark_draws.parquet", compression="zstd")
    print(f"{out}: {len(recs)} models, {c.height} cells, {len(brecs)} benchmarks")


def main() -> None:  # noqa: PLR0915
    """Write the site."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", type=Path, default=FITS / "index.nc")
    ap.add_argument("--fit-summary", type=Path, default=FITS / "index_summary.parquet")
    ap.add_argument("--coverage", type=Path, default=CHECKS / "coverage.parquet")
    ap.add_argument("--fit-checks", type=Path, default=CHECKS / "fit_checks.json")
    ap.add_argument("--anchor", default="di__jev1140", help="model_id placed at 50")
    ap.add_argument("--boot", type=Path, default=BOOT / "family.nc")
    ap.add_argument("--boot-area", type=Path, default=BOOT / "area.nc")
    ap.add_argument("--domain-fit", type=Path, default=CHECKS / "domain_fit.parquet")
    ap.add_argument("--board-revision", default=board.LEADERBOARD_REVISION)
    ap.add_argument("--board-date", default=board.LEADERBOARD_DATE, help="shown on the page")
    ap.add_argument("--built", required=True, help="build date shown on the page")
    ap.add_argument("--out", type=Path, default=SITE / "index.html")
    ap.add_argument("--release", type=Path, help="also write the public dataset tables here")
    a = ap.parse_args()
    # The fit: its cells and posterior set the curves and everything said about benchmarks' weight.
    c_fit, p_fit = model.load(), post(a.fit)
    # The listing: which models are shown, with their cells and capabilities on those curves.
    listed = listing.load(c_fit, p_fit["theta"])
    c, models = listed.cells, listed.models
    p = {**p_fit, "theta": listed.theta}
    benches = sorted(c_fit["benchmark_id"].unique())
    names = {m: r["di_model"] for m, r in listed.runs.items()}
    # Areas come from the snapshot the fit used; sizes, organizations and Full scores from the
    # listing's.
    _, area_of = board.board()
    lb = pl.read_parquet(
        hf_hub_download(
            board.LEADERBOARD,
            "leaderboard.parquet",
            repo_type="dataset",
            revision=a.board_revision,
        )
    )
    bmeta = {r["model"]: r for r in lb.iter_rows(named=True)}
    # Models that left the board keep the details they last had, but no current board rank.
    gone = {names[m] for m in listed.left}
    bmeta |= {
        r["model"]: {**r, "rank": None}
        for r in board.board()[0].iter_rows(named=True)
        if r["model"] in gone
    }
    on_board = set(lb["model"])
    # Models we ran that the board has never listed: only who makes them, and no scores.
    for r in pl.read_csv(OFF_BOARD).iter_rows(named=True):
        if r["model_id"] in names and names[r["model_id"]] not in bmeta:
            bmeta[names[r["model_id"]]] = {k: r[k] for k in ("organization", "kind")}
    th = p["theta"]
    theta = th.mean(0)

    # The reference curve, anchored on every draw: index 0 at the uniform guess's capability
    # theta_0, located against that draw's curves, and 50 at the anchor.
    j_ref = models.index(a.anchor)
    t0 = theta0_mode(p["c_bs"], p["alpha_bs"], p["tau"], p["Cref_bs"])
    t_ref = float(theta[j_ref])
    # Constants at the posterior means, for the benchmark-curve axis and the worked example only.
    alpha = float((logit(MU_0) - logit(MU_REF)) / (t_ref - t0.mean()))
    c_loc = float(logit(MU_REF) + alpha * t_ref)

    x_post = anchored_at(th, t0[:, None], th[:, [j_ref]])
    s_post = summary(x_post)

    # Calibration cost: the index points a model would gain if every Brier score were its
    # recalibrated one (out of fold), holding the benchmark curves at their posterior means.
    # The resolution index is the index plus this cost, so the two add up exactly.
    at_mean = {k: p[k].mean(0) for k in POST_VARS}
    brier = c["s_pri"].to_numpy()
    # A loss without a recalibrated value (the kit family for the four) has no cost there.
    recal = brier - (c["mcbn_pri"].fill_null(0.0) * c["c_pri"]).to_numpy()
    uneven = unevenness(c, at_mean)
    refit = capability_at(c, at_mean, brier)
    if (off := float(np.abs(refit - theta).max())) > 0.02:
        raise ValueError(f"capability at fixed curves differs from the fit's by up to {off:.3f}")
    cost = anchored_at(capability_at(c, at_mean, recal), t0.mean(), t_ref) - anchored_at(
        refit, t0.mean(), t_ref
    )
    print(f"calibration cost: median {np.median(cost):.1f}, max {cost.max():.1f} index points")

    # The uniform guess (1/K on every option), which is not fitted: its exact Brier score on each
    # benchmark, its capability located per draw, and its index.
    ub = dict(pl.read_parquet(UNIFORM).select("benchmark_id", "U").iter_rows())
    U = np.array([ub[b] for b in benches])
    t_u = theta0_mode(p["c_bs"], p["alpha_bs"], p["tau"], p["Cref_bs"], y=U / W_MAX)
    # 0 by construction: drop the 1e-14 noise of placing the anchors
    i_u = np.round(anchored_at(t_u, t0, th[:, j_ref]), 9)
    # The base-rate model: each benchmark's mean base-rate Brier score, in b order.
    CB = c_fit.group_by("b").agg(pl.col("c_base_pri").mean()).sort("b")["c_base_pri"].to_numpy()
    t_br = theta0_mode(p["c_bs"], p["alpha_bs"], p["tau"], p["Cref_bs"], y=CB / W_MAX)
    i_br = anchored_at(t_br, t0, th[:, j_ref])
    rank = np.argsort(np.argsort(-s_post["v"])) + 1

    def boot_summary(path: Path | None) -> dict[str, np.ndarray] | None:
        """Resampled index: each resample anchored on its own curves' theta_0 and the anchor."""
        if path is None or not path.exists():
            return None
        ds = xr.open_dataset(path, engine="h5netcdf")
        if list(ds["model"].values) != listed.fitted:
            raise ValueError(f"{path}: models differ from the fit's")
        bt = listed.resampled(ds["theta"].values, str(ds.attrs["group"]))
        cv, w = ds["curves"].values, ds["weights"].values
        C = p["Cref_bs"][0]
        tb = theta0_mode(cv[:, 0], cv[:, 1], cv[:, 2], C, w=w)
        tbu = theta0_mode(cv[:, 0], cv[:, 1], cv[:, 2], C, w=w, y=U / W_MAX)
        print(
            f"{path.name}: theta_0 {tb.mean():.3f} (90% {np.percentile(tb, 5):.3f} to "
            f"{np.percentile(tb, 95):.3f})"
        )
        xb = anchored_at(bt, tb[:, None], bt[:, [j_ref]])
        out = summary(xb)
        out["x"] = xb
        out["uniform"] = np.round(anchored_at(tbu, tb, bt[:, j_ref]), 9)
        tbr = theta0_mode(cv[:, 0], cv[:, 1], cv[:, 2], C, w=w, y=CB / W_MAX)
        out["base_rate"] = anchored_at(tbr, tb, bt[:, j_ref])
        return out

    s_boot, s_area = boot_summary(a.boot), boot_summary(a.boot_area)

    def pct90(x: np.ndarray) -> list[float | None]:
        return [rnd(np.percentile(x, 5)), rnd(np.percentile(x, 95))]

    def pseudo(tp: np.ndarray, ip: np.ndarray, key: str) -> dict[str, object]:
        """A pseudo-model's capability and index for the page, with both resampling intervals."""
        return {
            "theta": rnd(tp.mean(), 3),
            "idx": [rnd(ip.mean()), *pct90(ip)],
            "idx_b": pct90(s_boot[key]) if s_boot is not None else None,
            "idx_a": pct90(s_area[key]) if s_area is not None else None,
            "n_below": int((s_post["v"] < ip.mean()).sum()),
        }

    uniform = pseudo(t_u, i_u, "uniform")
    base_rate = pseudo(t_br, i_br, "base_rate")
    print(
        f"uniform guess: theta {t_u.mean():.3f}, index {uniform['idx']}, resampling "
        f"{uniform['idx_b']} (families), {uniform['idx_a']} (areas)"
    )
    print(
        f"base-rate model: theta {t_br.mean():.3f}, index {base_rate['idx']}, resampling "
        f"{base_rate['idx_b']} (families), {base_rate['idx_a']} (areas); "
        f"{base_rate['n_below']} models below it"
    )

    cells = {(r["model_id"], r["benchmark_id"]): r for r in c.iter_rows(named=True)}
    rows = []
    for j, m in enumerate(models):
        name = names.get(m) or m
        bm = bmeta.get(name, {})
        row = {
            "id": m,
            "name": name,
            "theta": rnd(theta[j], 3),
            "idx": [rnd(s_post["v"][j]), rnd(s_post["lo"][j]), rnd(s_post["hi"][j])],
            "cost": rnd(cost[j]),
            "uneven": rnd(uneven[j], 2),
            "rank": [int(rank[j]), int(s_post["rlo"][j]), int(s_post["rhi"][j])],
            "full": rnd(bm.get("full_score")),
            "board_rank": bm.get("rank"),
            "params": rnd(bm.get("params_b"), 2),
            "params_est": bool(bm.get("params_estimated")),
            "kind": bm.get("kind"),
            "org": bm.get("organization"),
            "base": bm.get("base_model"),
            "ref": j == j_ref,
            "new": m in listed.new,
            "left": m in listed.left,
            "on_board": name in on_board and m not in listed.left,
            "own": listed.runs[m]["source"] == "local",
        }
        if s_boot is not None:
            row["idx_b"] = [rnd(s_boot["lo"][j]), rnd(s_boot["hi"][j])]
            row["rank_b"] = [int(s_boot["rlo"][j]), int(s_boot["rhi"][j])]
        if s_area is not None:
            row["idx_a"] = [rnd(s_area["lo"][j]), rnd(s_area["hi"][j])]
            row["rank_a"] = [int(s_area["rlo"][j]), int(s_area["rhi"][j])]
        for key, col in (
            ("ss", "ss_pri"),
            ("acc", "accuracy"),
            ("dsc", "dscn_pri"),
            ("mcbb", "mcbn_pri"),
        ):
            row[key] = [
                None
                if (m, b) not in cells or cells[(m, b)][col] is None
                else rnd(100 * cells[(m, b)][col])
                for b in benches
            ]
        rows.append(row)

    grid = np.round(np.arange(np.floor(theta.min() * 10) / 10 - 0.2, theta.max() + 0.25, 0.1), 2)

    def q(x: np.ndarray) -> list[list[float]]:
        return [np.round(np.percentile(x, v, 0), 1).tolist() for v in (5, 50, 95)]

    acc0 = dict(pl.read_parquet(BASE_ACCURACY).iter_rows())
    info = information(p_fit, c_fit)
    # Difficulty on the index scale: the index of the capability at which a benchmark's curve
    # reaches Brier skill 50 (mu = C_b / 4), anchored on every draw, then the median over draws.
    with np.errstate(over="ignore", divide="ignore"):
        d50_ix = np.median(
            anchored_at(
                (p["c_bs"] - logit(p["Cref_bs"] / (2 * W_MAX))) / p["alpha_bs"],
                t0[:, None],
                th[:, [j_ref]],
            ),
            0,
        )
    bench = []
    area_ss: dict[str, list[tuple[float, np.ndarray]]] = {}
    for k, b in enumerate(benches):
        nm = b.split(":", 1)[-1]
        bs = sigmoid(p["c_bs"][:, k, None] - p["alpha_bs"][:, k, None] * grid)
        ss = 100 * (1 - W_MAX * bs / p["Cref_bs"][:, k, None])
        obs = np.array([cells[(m, b)]["ss_pri"] for m in models if (m, b) in cells])
        med = float(np.median(obs)) * 100
        area = board.AREA_EXTRA.get(nm) or area_of.get(board.AREA_NAME.get(nm, nm))
        area_ss.setdefault(board.AREA_LABEL.get(area, "Other"), []).append((info[k], ss))
        cb = c_fit.filter(b=k)
        bench.append(
            {
                "name": nm,
                "area": board.AREA_LABEL.get(area, "Other"),
                "sat": "under 30" if med < 30 else "30 to 70" if med <= 70 else "over 70",
                "med": rnd(med),
                "info": rnd(100 * info[k], 2),
                "ss": q(ss),
                "slope": rnd(p["alpha_bs"][:, k].mean(), 3),
                # difficulty: the capability where the curve reaches Brier skill 50 (mu = C_b / 4)
                "d50": rnd(
                    np.median(
                        (p["c_bs"][:, k] - logit(p["Cref_bs"][:, k] / (2 * W_MAX)))
                        / p["alpha_bs"][:, k]
                    ),
                    2,
                ),
                "d50i": rnd(d50_ix[k]),
                # delta_b = beta_b / alpha_b: capability where the expected score is half the worst
                "delta": rnd(np.median(p["c_bs"][:, k] / p["alpha_bs"][:, k]), 2),
                "c": rnd(p["c_bs"][:, k].mean(), 3),
                "C": rnd(cb["c_pri"].mean(), 4),
                "tau": rnd(100 * W_MAX * p["tau"][:, k].mean() / p["Cref_bs"][:, k].mean(), 1),
                "n": len(obs),
                "acc0": None if acc0[b] is None else rnd(100 * acc0[b]),
                # the base-rate forecast's Brier score and its Brier skill against the uniform guess
                "Cb": rnd(cb["c_base_pri"].mean(), 4),
                "base": rnd(
                    100 * (1 - cb["c_base_pri"].to_numpy().mean() / cb["c_pri"].to_numpy().mean())
                ),
            }
        )

    # A domain's curve: its benchmarks' curves averaged draw by draw, weighted by information share.
    domain_curves = {
        area: q(np.average([x for _, x in v], axis=0, weights=[w for w, _ in v]))
        for area, v in area_ss.items()
    }

    # Each domain's share of the information about capability, beside the official index's fixed
    # weight.
    fixed = json.loads(KIT_SPEC.read_text())["area_sizing"]["fixed"]
    if any(x["area"] not in board.AREA_LABEL.values() for x in bench):
        raise ValueError("a benchmark has no domain")
    domains = sorted(
        (
            {
                "domain": label,
                "n_benchmarks": sum(x["area"] == label for x in bench),
                "information_share": float(
                    100 * sum(info[k] for k, x in enumerate(bench) if x["area"] == label)
                ),
                "official_weight": 100 * fixed[aid],
            }
            for aid, label in board.AREA_LABEL.items()
        ),
        key=lambda d: -cast("float", d["information_share"]),
    )

    full = np.array([r["full"] if r["full"] is not None else np.nan for r in rows])
    gaps = full_ranks(
        [cast("list[int]", r["rank"])[0] for r in rows],
        [cast("float | None", r["full"]) for r in rows],
    )
    for r, (by_full, gap) in zip(rows, gaps, strict=True):
        r["full_rank"], r["rank_gap"] = by_full, gap
    pub = np.array(
        [bmeta.get(r["name"], {}).get("public_score") or np.nan for r in rows], dtype=float
    )
    ok = np.isfinite(full)
    okp = ok & np.isfinite(pub)
    beat = beat_chance(p, len(models))
    data = {
        "edition": "0.3",
        "board_revision": a.board_revision[:8],
        "board_date": a.board_date,
        "n_board": lb.height,
        "gap_badge": GAP_BADGE,
        "n_fit": len(listed.fitted),
        "n_new": len(listed.new),
        "n_left": len(listed.left),
        "versions": {k: version(k) for k in ("pymc", "nutpie")},
        "built": a.built,
        "grid": grid.tolist(),
        "domain_curves": domain_curves,
        "scale": {
            "C": C_REF,
            "c": round(c_loc, 4),
            "alpha": round(alpha, 4),
            "theta_0": round(float(t0.mean()), 3),
            "theta_0_lo": round(float(np.percentile(t0, 5)), 3),
            "theta_0_hi": round(float(np.percentile(t0, 95)), 3),
            "n_below": int((s_post["v"] < 0).sum()),
            "theta_ref": round(t_ref, 3),
            "ref_name": rows[j_ref]["name"],
        },
        "rho_full": rnd(100 * spearmanr(s_post["v"][ok], full[ok])[0]),
        "rho_public": rnd(100 * spearmanr(pub[okp], full[okp])[0]),
        "uniform": uniform,
        "base_rate": base_rate,
        "boot": s_boot is not None,
        "boot_area": s_area is not None,
        "models": rows,
        "domain_fit": domain_fit(a.domain_fit, models),
        "draws": {
            "post": pack(x_post[np.linspace(0, len(x_post) - 1, N_DRAWS).round().astype(int)]),
            "boot": pack(s_boot["x"]) if s_boot is not None else None,
            "area": pack(s_area["x"]) if s_area is not None else None,
        },
        # percent, for each pair of models i < j in row order, that i beats j
        "beat": base64.b64encode(
            np.round(100 * beat[np.triu_indices(len(models), 1)]).astype("u1").tobytes()
        ).decode(),
        "benchmarks": bench,
        "domain_weights": [
            {
                **d,
                "information_share": rnd(d["information_share"]),
                "official_weight": rnd(d["official_weight"]),
            }
            for d in domains
        ],
        "diagnostics": fit_diagnostics(a.fit, a.fit_summary, a.coverage, bench),
        "fit_checks": (
            json.loads(a.fit_checks.read_text())
            if a.fit_checks is not None and a.fit_checks.exists()
            else None
        ),
    }
    if a.release is not None:
        write_release(
            persistent(a.release),
            c=c,
            c_fit=c_fit,
            p=p,
            listed=listed,
            benches=benches,
            rows=rows,
            bmeta=bmeta,
            area_of=area_of,
            draws={
                "posterior": x_post,
                "families": None if s_boot is None else s_boot["x"],
                "domains": None if s_area is None else s_area["x"],
            },
            summaries={"posterior": s_post, "families": s_boot, "domains": s_area},
            info=info,
            difficulty=d50_ix,
            pseudos=[
                {
                    "id": i,
                    "name": name,
                    "capability": tp,
                    "draws": {
                        "posterior": ip,
                        "families": None if s_boot is None else s_boot[key],
                        "domains": None if s_area is None else s_area[key],
                    },
                }
                for i, name, tp, ip, key in (
                    (UNIFORM_ID, "Uniform guess", t_u, i_u, "uniform"),
                    (BASE_RATE_ID, "Base-rate model", t_br, i_br, "base_rate"),
                )
            ],
            domains=domains,
        )
    tpl = (SITE / "index.template.html").read_text()
    out = tpl.replace("/*__DATA__*/null", script_json(data))
    a.out.write_text(out)
    print(
        f"{a.out}: {len(out) / 1e3:.0f} kB, {len(rows)} models, {len(bench)} benchmarks; scale c "
        f"{c_loc:.3f} alpha {alpha:.3f}; Spearman with Full {data['rho_full']}%"
    )


if __name__ == "__main__":
    main()
