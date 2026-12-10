"""Exploratory: question-level IRT models, one per benchmark, with models as respondents.

    S="uv run --frozen --group explore python scripts/explore_item_irt.py"
    $S coverage
    $S fit --bench "di:GPQA Diamond" --model 3pl --method nuts
    $S fit --bench "di:GPQA Diamond" --model 3pl --method vi
    $S calibrate --bench "di:GPQA Diamond" --model 3pl
    $S fit-all --model 3pl --method vi
    $S fit --bench di:HellaSwag --model 3pl --method vi --robust

Responses are `correct` (argmax of the stated probabilities on the gold option), 0/1, for the
questions build_cells keeps (answered by at least 95% of models). The model:

    P(y_ji = 1) = c_i + (1 - c_i) sigmoid(alpha_i theta_j + d_i),
    theta = z standardized within each draw, z_j ~ N(0, 1),
    d_i ~ N(mu_d, sigma_d), log alpha_i ~ N(mu_a, sigma_a), both centered (each question
    has about 184 responses, so the data, not the hierarchy, determine it).

- 3pl: c_i = 1 / (number of options), a fixed guessing floor. Without it, near-floor benchmarks
  (HLE) had two posterior modes, one where a few questions became step functions with huge alpha.
  `below_floor` in the diagnostics is the share of questions the weakest quarter of models gets
  right significantly less often than c_i, which the floor cannot fit.
- 2pl: c_i = 0.
- Slope-intercept form: with alpha_i (theta_j - beta_i), a question with alpha near 0 leaves
  only alpha beta determined and beta drifts along the ridge.
- Standardizing theta removes the ridge along a shift or stretch of theta traded against d and
  alpha; with theta ~ N(0, 1) alone, NUTS and VI put theta's SD at 0.47 and 0.94 on BANKING77
  (`*_2pl-raw_*` files) while agreeing on the fitted probabilities.

Responses are held as a dense models x questions matrix with a mask (nearly every benchmark is
over 99% filled), so a gradient is a few matrix operations.

- nuts: NumPyro NUTS, 4 chains. (PyMC + nutpie on SATA-Bench, 2.85M responses, took 48 min for
  100 tune + 100 draws per chain with R-hat 3.9; NumPyro NUTS ran 2 h 40 min without finishing.)
- vi: SVI with a low-rank-plus-diagonal Gaussian over all unconstrained parameters, then draws
  from it. The PSIS k-hat it reports is always far above 0.7 at this dimension: calibrate
  against NUTS instead (`calibrate`, which also compares the fitted probabilities).

--robust (outputs in data/explore/irt_robust/): with theta standardized by mean and SD, a few
models at chance on a benchmark nearly every other model aces (nirnaya04b on HellaSwag, theta
-9.5) set the scale, squeeze the rest into an SD of 0.1, and alpha grows without bound to separate
them; more SVI steps only made it worse. The robust model gives z a Student-t(4) prior, centers
theta on the median and scales it by IQR / 1.349 (the SD for a normal), and fixes sigma_a = 1 so
questions that split the models perfectly can't send alpha to the thousands.

Models in explore_common.DROPPED_MODELS (prumo) are left out of every fit.

Outputs (data/explore/irt/) hold question-level parameters: they stay local, never committed.
Not part of the pipeline.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")

import argparse
import json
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
import polars as pl
import xarray as xr
from arviz_stats.base.array import array_stats
from jax.example_libraries.optimizers import exponential_decay
from numpyro.infer import MCMC, NUTS, SVI, Trace_ELBO
from numpyro.infer.autoguide import AutoLowRankMultivariateNormal
from numpyro.infer.initialization import init_to_value
from numpyro.infer.util import constrain_fn, potential_energy

sys.path.insert(0, str(Path(__file__).parent))
from explore_common import DROPPED_MODELS, kit_excluded

from skill_index.paths import RUNS, SCORES, persistent
from skill_index.scoring.score import kept_questions

OUT = Path("data/explore/irt")
OUT_ROBUST = Path("data/explore/irt_robust")
SITES = ("theta", "d", "alpha", "mu_d", "sigma_d", "mu_a", "sigma_a")


def slug(bench: str) -> str:
    """A file-name form of a benchmark id."""
    return bench.removeprefix("di:").replace(" ", "_").replace("/", "-").replace(":", "-")


def benchmarks() -> list[str]:
    """Every benchmark in the scores except those the kit's index leaves out."""
    rel = duckdb.sql(f"select distinct benchmark_id from '{SCORES}/item_scores.parquet'")  # noqa: S608
    ids = rel.pl()["benchmark_id"].to_list()  # ty: ignore[missing-union-attribute]
    return sorted(set(ids) - kit_excluded())


def responses(bench: str) -> tuple[np.ndarray, np.ndarray, list[str], list[str], np.ndarray]:
    """Dense (models, questions) 0/1 matrix, mask, ids, and each question's number of options."""
    con = duckdb.connect()
    n_models = pl.read_csv(RUNS).height
    counts = con.sql(
        f"select benchmark_id, item_id, count(*) m from '{SCORES}/item_scores.parquet' "  # noqa: S608
        "where benchmark_id = $b group by 1, 2",
        params={"b": bench},
    ).pl()
    kept = kept_questions(counts, n_models).select("item_id")
    con.register("kept", kept.to_arrow())
    r = con.sql(
        f"select model_id, item_id, correct from '{SCORES}/item_scores.parquet' "  # noqa: S608
        "join kept using (item_id) where benchmark_id = $b and correct is not null "
        "and not list_contains($drop, model_id)",
        params={"b": bench, "drop": sorted(DROPPED_MODELS)},
    ).pl()
    models = sorted(r["model_id"].unique().to_list())
    items = sorted(r["item_id"].unique().to_list())
    if not items:
        return np.zeros((0, 0), "int8"), np.zeros((0, 0), bool), models, items, np.zeros(0)
    j = r["model_id"].replace_strict(dict(zip(models, range(len(models)), strict=True)))
    i = r["item_id"].replace_strict(dict(zip(items, range(len(items)), strict=True)))
    Y = np.zeros((len(models), len(items)), "int8")
    M = np.zeros((len(models), len(items)), bool)
    Y[j.to_numpy(), i.to_numpy()] = r["correct"].to_numpy().astype("int8")
    M[j.to_numpy(), i.to_numpy()] = True
    k = (
        pl.DataFrame({"item_id": items})
        .join(
            pl.read_parquet(SCORES / "items.parquet", columns=["item_id", "n_options"]),
            on="item_id",
            how="left",
            maintain_order="left",
        )["n_options"]
        .to_numpy()
    )
    return Y, M, models, items, k


def robust_scale(z: jax.Array | np.ndarray) -> jax.Array:
    """Center z on its median and divide by IQR / 1.349 (the SD, for a normal)."""
    x = jnp.asarray(z)
    q1, q2, q3 = jnp.percentile(x, jnp.array([25.0, 50.0, 75.0]))
    return jnp.asarray((x - q2) / ((q3 - q1) / 1.349))


def model(Y: jax.Array, M: jax.Array, c: jax.Array, robust: bool = False) -> None:
    """The 2PL (c = 0) or 3PL with fixed guessing floor c, on a dense masked response matrix.

    theta is z standardized within each draw: mean 0 and SD 1 exactly (robust: median 0 and IQR
    1.349), so the likelihood has no ridge along a shift or stretch of theta traded against d and
    alpha.
    """
    n_models, n_items = Y.shape
    prior = dist.StudentT(4.0, 0.0, 1.0) if robust else dist.Normal(0.0, 1.0)
    z = jnp.asarray(numpyro.sample("z", prior.expand([n_models])))
    theta = numpyro.deterministic("theta", robust_scale(z) if robust else (z - z.mean()) / z.std())
    mu_d = numpyro.sample("mu_d", dist.Normal(0.0, 2.0))
    sigma_d = numpyro.sample("sigma_d", dist.HalfNormal(2.0))
    d = numpyro.sample("d", dist.Normal(mu_d, sigma_d).expand([n_items]))
    mu_a = numpyro.sample("mu_a", dist.Normal(0.0, 1.0))
    sigma_a = (
        numpyro.deterministic("sigma_a", jnp.array(1.0))
        if robust
        else numpyro.sample("sigma_a", dist.HalfNormal(1.0))
    )
    alpha = numpyro.sample("alpha", dist.LogNormal(mu_a, sigma_a).expand([n_items]))
    eta = jnp.outer(theta, jnp.asarray(alpha)) + jnp.asarray(d)[None, :]
    # P = c + (1 - c) sigmoid(eta); log(1 - P) = log(1 - c) - softplus(eta)
    log_p = jnp.logaddexp(jnp.log(c), jnp.log1p(-c) - jax.nn.softplus(-eta))
    log_q = jnp.log1p(-c) - jax.nn.softplus(eta)
    numpyro.factor("y", jnp.where(M, Y * log_p + (1 - Y) * log_q, 0.0).sum())


def start(
    Y: np.ndarray, M: np.ndarray, c: np.ndarray, *, robust: bool = False
) -> dict[str, np.ndarray]:
    """Data-based starting values: z from model accuracy, d from question accuracy above c."""
    acc = (Y * M).sum(1) / M.sum(1)
    z = np.asarray(robust_scale(acc)) if robust else (acc - acc.mean()) / acc.std()
    p = ((Y * M).sum(0) + 0.5) / (M.sum(0) + 1.0)
    p = np.clip((p - c) / (1 - c), 0.01, 0.99)
    d = np.log(p / (1 - p))
    init = {
        "z": z,
        "d": d,
        "mu_d": np.array(d.mean()),
        "sigma_d": np.array(d.std()),
        "alpha": np.ones_like(d),
        "mu_a": np.array(0.0),
    }
    return init if robust else {**init, "sigma_a": np.array(0.5)}


def fit_nuts(
    Y: jax.Array, M: jax.Array, c: jax.Array, init: dict[str, Any], a: argparse.Namespace
) -> tuple[dict[str, Any], dict[str, Any]]:
    """NUTS draws (chain, draw, ...) and diagnostics."""
    k = NUTS(partial(model, robust=a.robust), init_strategy=init_to_value(values=init))
    mcmc = MCMC(k, num_warmup=a.tune, num_samples=a.draws, num_chains=4, progress_bar=False)
    mcmc.run(jax.random.PRNGKey(a.seed), Y, M, c, extra_fields=("diverging", "num_steps"))
    draws = mcmc.get_samples(group_by_chain=True)
    ex = mcmc.get_extra_fields(group_by_chain=True)
    rhat, ess = [], []
    for s in (x for x in SITES if not (a.robust and x == "sigma_a")):  # sigma_a fixed
        x = np.asarray(draws[s]).reshape(*draws[s].shape[:2], -1)
        rhat.append(np.asarray(array_stats.rhat(np.moveaxis(x, -1, 0))).max())
        ess.append(np.asarray(array_stats.ess(np.moveaxis(x, -1, 0))).min())
    diag = {
        "divergences": int(ex["diverging"].sum()),
        "mean_steps": float(ex["num_steps"].mean()),
        "max_rhat": float(max(rhat)),
        "min_ess_bulk": float(min(ess)),
    }
    return {s: np.asarray(draws[s]) for s in SITES}, diag


def fit_vi(
    Y: jax.Array, M: jax.Array, c: jax.Array, init: dict[str, Any], a: argparse.Namespace
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Draws (1, draw, ...) from the low-rank Gaussian fit, PSIS log weights and diagnostics."""
    m = partial(model, robust=a.robust)
    guide = AutoLowRankMultivariateNormal(
        m, rank=a.rank, init_loc_fn=init_to_value(values=init), init_scale=0.01
    )
    sched = exponential_decay(a.lr, a.steps, 0.05)
    svi = SVI(m, guide, numpyro.optim.Adam(sched), Trace_ELBO(num_particles=a.particles))
    res = svi.run(jax.random.PRNGKey(a.seed), a.steps, Y, M, c, progress_bar=False)
    loss = np.asarray(res.losses)
    q = guide.get_posterior(res.params)
    z = q.sample(jax.random.PRNGKey(a.seed + 1), (a.draws,))
    log_q = q.log_prob(z)

    def one(zi: jax.Array) -> tuple[jax.Array, dict[str, Any]]:
        u = guide._unpack_latent(zi)
        args = (Y, M, c)
        cons = constrain_fn(m, args, {}, u, return_deterministic=True)
        return -potential_energy(m, args, {}, u), cons

    log_p, cons = jax.lax.map(one, z, batch_size=16)
    lw = np.asarray(log_p - log_q, float)
    lw_s, khat = array_stats.psislw(lw - lw.max())
    w = np.exp(lw_s - lw_s.max())
    tail = loss[-a.steps // 10 :]
    prev = loss[-a.steps // 5 : -a.steps // 10]
    diag = {
        "rank": a.rank,
        "steps": a.steps,
        "lr": a.lr,
        "elbo_last10pct": float(-tail.mean()),
        "elbo_change_vs_prior10pct": float(prev.mean() - tail.mean()),
        "khat": float(khat),
        "ess_is": float(w.sum() ** 2 / (w**2).sum()),
    }
    draws = {s: np.asarray(cons[s])[None] for s in SITES}
    draws["log_w"] = np.asarray(lw_s)[None]
    return draws, diag


def fit_one(bench: str, a: argparse.Namespace) -> dict[str, Any]:
    """Fit one benchmark with a.method and save the draws and diagnostics."""
    out = persistent(out_dir(a) / f"{slug(bench)}_{a.model}_{a.method}.nc")
    Y, M, models, items, k = responses(bench)
    c = 1.0 / k if a.model == "3pl" else np.zeros(len(items))
    # questions the weakest quarter of models gets right less often than the floor allows
    weak = np.argsort((Y * M).sum(1) / M.sum(1))[: len(models) // 4]
    p_weak = (Y * M)[weak].sum(0) / np.maximum(M[weak].sum(0), 1)
    below = float(np.mean(p_weak < 1.0 / k - 2 * np.sqrt((1.0 / k) * (1 - 1.0 / k) / len(weak))))
    print(
        f"{bench}: {len(models)} models, {len(items)} questions, {M.sum():,} responses, "
        f"{(Y * M).sum() / M.sum():.3f} correct",
        flush=True,
    )
    init = start(Y, M, c, robust=a.robust)
    t0 = time.time()
    fitter = fit_nuts if a.method == "nuts" else fit_vi
    draws, diag = fitter(
        jnp.asarray(Y, jnp.float32), jnp.asarray(M), jnp.asarray(c, jnp.float32), init, a
    )
    diag = {
        "bench": bench,
        "model": a.model,
        "method": a.method,
        "robust": a.robust,
        "models": len(models),
        "questions": len(items),
        "responses": int(M.sum()),
        "seconds": round(time.time() - t0, 1),
        "below_floor": below,
        **diag,
    }
    print(json.dumps(diag), flush=True)
    dims = {"theta": ["model"], "d": ["question"], "alpha": ["question"], "log_w": []}
    ds = xr.Dataset(
        {n: (["chain", "draw", *dims.get(n, [])], v.astype("float32")) for n, v in draws.items()},
        coords={"model": models, "question": items},
        attrs={"bench": bench, "model": a.model, "method": a.method, "diag": json.dumps(diag)},
    )
    ds["c"] = ("question", c.astype("float32"))
    out.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(out)
    persistent(out.with_suffix(".json")).write_text(json.dumps(diag, indent=1))
    return diag


def out_dir(a: argparse.Namespace) -> Path:
    """Where fits go: irt/, or irt_robust/ for the robust model."""
    return OUT_ROBUST if a.robust else OUT


def fit(a: argparse.Namespace) -> None:
    """Fit one benchmark."""
    fit_one(a.bench, a)


def fit_all(a: argparse.Namespace) -> None:
    """Fit every benchmark with kept questions, skipping ones already fitted."""
    for b in benchmarks():
        if (out_dir(a) / f"{slug(b)}_{a.model}_{a.method}.json").exists():
            continue
        _, _, _, items, _ = responses(b)
        if not items:
            print(f"{b}: no kept questions, skipped", flush=True)
            continue
        fit_one(b, a)


def calibrate(a: argparse.Namespace) -> None:
    """VI against NUTS on one benchmark: parameters, and the fitted probabilities P_ji."""
    v = xr.open_dataset(out_dir(a) / f"{slug(a.bench)}_{a.model}_vi.nc")
    n = xr.open_dataset(out_dir(a) / f"{slug(a.bench)}_{a.model}_nuts.nc")
    print(f"{a.bench} {a.model}: VI {json.loads(v.attrs['diag'])}")
    print(f"    NUTS {json.loads(n.attrs['diag'])}")
    for s in SITES:
        xv = v[s].values.reshape(-1, *v[s].shape[2:]).astype(float)
        xn = n[s].values.reshape(-1, *n[s].shape[2:]).astype(float)
        mv, mn, sv, sn = xv.mean(0), xn.mean(0), xv.std(0), xn.std(0)
        if np.ndim(mn):
            print(
                f"  {s:8s} corr(mean) {np.corrcoef(mv, mn)[0, 1]:.4f}  median |mean diff|/sd_nuts "
                f"{np.median(np.abs(mv - mn) / sn):.3f}  median sd ratio VI/NUTS "
                f"{np.median(sv / sn):.3f}"
            )
        else:
            print(f"  {s:8s} mean VI {mv:.3f} NUTS {mn:.3f};  sd VI {sv:.3f} NUTS {sn:.3f}")
    fp = {}
    for name, ds in (("vi", v), ("nuts", n)):
        th = ds["theta"].values.reshape(-1, ds.sizes["model"]).astype(float)
        al = ds["alpha"].values.reshape(-1, ds.sizes["question"]).astype(float)
        dd = ds["d"].values.reshape(-1, ds.sizes["question"]).astype(float)
        c = ds["c"].values.astype(float)
        ps = [
            c + (1 - c) / (1 + np.exp(-(np.outer(th[k], al[k]) + dd[k])))
            for k in np.linspace(0, len(th) - 1, 200).astype(int)
        ]
        fp[name] = (np.mean(ps, 0), np.std(ps, 0))
    (pv, sv), (pn, sn) = fp["vi"], fp["nuts"]
    ok = sn > 1e-3
    print(
        f"  fitted P corr {np.corrcoef(pv.ravel(), pn.ravel())[0, 1]:.5f}  mean |diff| "
        f"{np.abs(pv - pn).mean():.4f}  99th pct {np.percentile(np.abs(pv - pn), 99):.4f}  "
        f"median sd ratio VI/NUTS {np.median(sv[ok] / sn[ok]):.3f}"
    )


def main() -> None:
    """Parse the command line and run a subcommand."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("coverage").set_defaults(f=lambda _: print(coverage_table()))
    for name, fn in (("fit", fit), ("fit-all", fit_all)):
        f = sub.add_parser(name)
        if name == "fit":
            f.add_argument("--bench", required=True)
        f.add_argument("--model", choices=("2pl", "3pl"), default="3pl")
        f.add_argument("--method", choices=("vi", "nuts"), default="vi")
        f.add_argument("--draws", type=int, default=1000)
        f.add_argument("--tune", type=int, default=1000)
        f.add_argument("--steps", type=int, default=20000)
        f.add_argument("--lr", type=float, default=0.01)
        f.add_argument("--rank", type=int, default=20)
        f.add_argument("--particles", type=int, default=1)
        f.add_argument("--seed", type=int, default=0)
        f.add_argument("--robust", action="store_true", help="Student-t theta, fixed sigma_a")
        f.set_defaults(f=fn)
    c = sub.add_parser("calibrate")
    c.add_argument("--bench", required=True)
    c.add_argument("--model", choices=("2pl", "3pl"), default="3pl")
    c.add_argument("--robust", action="store_true")
    c.set_defaults(f=calibrate)
    a = p.parse_args()
    a.f(a)


def coverage_table() -> pl.DataFrame:
    """Kept questions, models and fill per benchmark."""
    rows = []
    for b in benchmarks():
        Y, M, models, items, _ = responses(b)
        rows.append(
            {
                "benchmark_id": b,
                "models": len(models),
                "questions": len(items),
                "responses": int(M.sum()),
                "fill": float(M.mean()) if M.size else np.nan,
                "p_correct": float((Y * M).sum() / M.sum()) if M.sum() else np.nan,
            }
        )
    pl.Config.set_tbl_rows(-1)
    return pl.DataFrame(rows).sort("responses", descending=True)


if __name__ == "__main__":
    main()
