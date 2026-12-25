# DIRT Index

Results: <https://jrnold.github.io/dirt-index/>

[![pages](https://github.com/jrnold/dirt-index/actions/workflows/pages.yml/badge.svg)](https://github.com/jrnold/dirt-index/actions/workflows/pages.yml)
![Code: MIT](https://img.shields.io/badge/code-MIT-blue)
![Dataset: CC BY 4.0](https://img.shields.io/badge/dataset-CC%20BY%204.0-lightgrey)

**Status: active.** Leaderboard updated as models are added.

**Alpha version 0.5, a work in progress:** the method, scores and ranks may change. See
[CHANGELOG.md](CHANGELOG.md).

The Decision IRT (item response theory) Index: one latent capability per decision model, estimated from Brier scores on the
[Jev Decision Index](https://github.com/apolinario/decision-index) 0.3 public suite (38
benchmarks, 295 models): every benchmark the kit's own index uses, with PhishNChips split into its
choice and yes/no questions. The benchmarks the kit's index leaves out are left out here too (see
`EXCLUDED_BENCHMARKS` in `src/dirt/board.py`; RouterBench is never scored). BRIGHT, ToolRet,
ChessBench and Habermas, which the kit scores with its own scorers, get Brier scores built for
their labels (`src/dirt/scoring/custom.py`). The index reads each model's capability on one imaginary yes/no
benchmark, as the share of a 50/50 guess's root-mean-square error the model removes, with 0 at a
uniform guess and 50 at Jev 1.14, and reports 90% posterior and
benchmark-resampling intervals for scores and ranks.

The page is `site/index.html`, a single file built from `site/index.template.html`.

## Layout

| Path | What it is |
|---|---|
| `src/dirt/` | The model (`model.py`), the index scale (`anchor.py`), the pinned board snapshot (`board.py`), paths |
| `src/dirt/scoring/` | Scoring runs against the suite: proper scores, recalibration, cells |
| `scoring.toml` | Each benchmark's scoring method (`src/dirt/scoring/methods.py` lists them) |
| `scripts/` | One entry point per pipeline stage, plus `rebuild_suite.sh`, `upload_release.py` and `version.py` (see "Versions and releases") |
| `data/raw/` | In git: the pinned run list (`runs.csv`) and the kit's 0.3 recipe |
| `data/reference/` | In git: the cells as first built in `system1-bench`, which `cells` compares against |
| `data/suite/`, `data/runs/`, `data/runs_new/`, `data/local_runs/`, `data/local_runs_new/`, `data/scores/`, `data/scores_custom/` | Questions, answer keys and run files: built locally, never distributed |
| `data/cells/`, `data/fits/`, `data/boot/`, `data/checks/` | Stage outputs, built by `dvc repro` and not distributed |
| `site/` | The page template and the built page (git) |
| `dvc.yaml`, `params.yaml` | The pipeline and its settings |

## Model

A cell is one model on one benchmark. Its Brier score as a share of the worst possible score
(2), y = BS / 2, follows a Student t with 3 degrees of freedom truncated to [0, 1], around the
curve mu = sigmoid(c_b − α_b θ_j). The scale combines the cell's own case-clustered standard error
with a per-benchmark noise SD τ_b that shrinks near both bounds. Capability θ is standardized within
each draw; slopes, intercepts and the pooled noise have the priors given in
`src/dirt/model.py` and on the page. Brier skill is measured against the uniform guess
(1/K on every option).

## Models added after the fit

The benchmark curves are frozen at the 0.4 fit of 184 models. To add a model, put its pinned run
file in `data/raw/runs_new.csv` and run `dvc repro site`: `runs-new` downloads it, `cells-new`
scores it on the fit's questions, and `fit-new` places it on every posterior draw of the frozen
curves. Fitted models' scores don't move. A fitted model that leaves the board goes in
`data/raw/left_board.csv`; it stays listed, with the details the board last had for it. After changing the scoring or
placement code, run `scripts/score_new.py --check 6` and `scripts/fit_new.py --check`, which put
fitted models through the same path and fail if they don't match the fit.

## Run it

The chain runs from public sources to the page:

1. **Suite.** `scripts/rebuild_suite.sh` rebuilds the Jev Decision Index 0.3 public suite
   (questions and answers) with the kit at a pinned commit; the `suite` stage checks it against the
   kit's published hashes. The kit asks that rebuilt copies stay private, so the suite is never
   committed or pushed anywhere public.
2. **Runs.** 181 of the 184 models' run files are public Hugging Face datasets, downloaded at the
   commits pinned in `data/raw/runs.csv`. The other three (Jev 1.14, the index's 50, and Perplexity
   Decider v1.3 and Decider Flash v1.3) were run for this index and their run files are not
   published; `scripts/run_local_models.py` reruns them through the kit with your API keys.
3. **Scores and cells.** Each answer is scored against the suite's label and summarized per (model,
   benchmark) cell; `cells` prints how the result compares with `data/reference/`.
4. **Index.** The fit, the resampling refits, the checks and the page.

Needs [uv](https://docs.astral.sh/uv/), git, about 40 GB of disk, and a Hugging Face login (`hf
auth login`) with access granted to the gated datasets `cais/hle` (for the suite) and one model's
run repository. From a clone:

```bash
uv sync
bash scripts/rebuild_suite.sh ~/data/decision-index   # about an hour; then set params.yaml `local`
TYPESAFE_API_KEY=... OPENROUTER_API_KEY=... \
  uv run python scripts/run_local_models.py --kit ~/data/decision-index/kit   # paid, hours
uv run dvc commit -f local-runs   # record the new runs as the frozen stage's output
uv run dvc repro                  # everything else, about 2.5 hours
```

The three local runs cost about $8 to $11 for Jev 1.14 on the TypeSafe API, with the two
Perplexity models on OpenRouter's free tier. API outputs aren't deterministic, so rerun cells for
those three models come out close to, not equal to, the published ones; the other 181 models'
cells are rebuilt exactly. `local-runs` is a frozen stage, so `dvc repro` never calls the APIs.

The intermediate outputs (suite, runs, scores, cells, fits, resampling refits, checks) are not
distributed, and no DVC remote
is configured in the repo. To cache them in a remote of your own, add it locally; the setting goes
in `.dvc/config.local`, which git ignores:

```bash
uv run dvc remote add -d --local myremote s3://bucket/path   # or gs://, a local folder, ...
uv run dvc push
```

Run stages singly with `dvc repro <stage>`. Times are on an Apple M-series laptop:

| Stage | What it does | Time |
|---|---|---|
| `suite` | Copy the rebuilt suite in, after checking its hashes | seconds |
| `runs` | Download the 181 public run files at their pinned commits (16 GB) | 10 min |
| `local-runs` | Frozen: our three runs, made by `scripts/run_local_models.py` | hours, paid |
| `score` | Score every answer: stated, recalibrated and base-rate Brier scores (7.3 GB peak) | 22 min |
| `score-custom` | Score BRIGHT, ToolRet, ChessBench and Habermas per query, position or group, every loss family | 5 min |
| `cells` | Common questions, cells, uniform-guess and most-common-answer references | 2 min |
| `runs-new` | Download the public run files of models added after the fit | 5 min |
| `local-runs-new` | Frozen: the six hosted models we ran after the fit, made by `scripts/run_new_local_models.py` | hours, paid |
| `cells-new` | Score them on the fit's questions | 12 min |
| `fit-new` | Place them on the frozen curves | 2 min |
| `fit` | Frozen: NUTS fit of the index model, 4 chains × 1,000 draws after 3,000 tuning steps | 3 min |
| `holdout` | The same with 10% of cells held out, and their predictive check | 2 min |
| `boot@family`, `boot@area` | 500 MAP refits each, with Bayesian bootstrap weights on families or capability areas | 20 min each |
| `domain-fit` | Does one capability fit each domain? | 4 min |
| `residuals` | What capability tracks (model size), and the patterns in its residuals | 1 min |
| `coverage` | 20 datasets simulated from the fit and refitted; interval coverage | 40 min |
| `validation` | Held-out benchmarks and domains, and the private Full score | 7 min |
| `fit-checks` | Sampling, PSIS-LOO, predictive accuracy, calibration, PIT and PPP checks | 20 sec |
| `site` | Embed everything into the page | seconds |

With a remote configured: after a stage runs, `dvc push`, then `git commit` and a pull request to `main`. The
pre-push hook checks this, and passes when no remote is configured.

### Gotchas

- Don't name a script after an installed package: a `scripts/coverage.py` shadowed the `coverage`
  package that numba imports, so every fit failed at import.
- The fit is bit-reproducible only when its inputs are. nutpie's draws for a seed depend on the
  environment (a newer transitive package moved every draw, so `[tool.uv] constraint-dependencies`
  pins them) and on the cells to the last bit: a change of 1e-12 in one cell gives the same
  posterior with different draws. `cells` therefore sums on one DuckDB thread, which makes it
  identical run to run. `system1-bench` summed in parallel, so its cells (`data/reference/`) differ
  from these by up to 7e-12 and its fit's draws can't be reproduced exactly; the numbers agree to
  Monte Carlo noise. Upgrading a pinned package means refitting and updating the page.
- After the 2026-12-01 package update, the first `dvc repro` in the new environment gave different
  draws, in both `fit` and `holdout`, from every later run with the same inputs, packages and
  settings (the full fit had 1 divergence and minimum ESS 878, against 0 and 797). Six later fits
  were bit-identical to each other: in sequence, two at once, from a cold PyTensor compile cache,
  and with `find_MAP`'s settings implicit or explicit. The cause is unknown. After upgrading, fit
  twice and check that the two fits match before trusting the draws.
- `score` holds every run in memory (several GB for 184 runs), because each benchmark is scored
  over all models at once. Run nothing else large alongside it on a 16 GB machine.
- `build_site.py` reads sampling diagnostics, simulation coverage, and fit checks from
  `data/fits/index.nc`, `data/fits/index_summary.parquet`, `data/checks/coverage.parquet`, and
  `data/checks/fit_checks.json` automatically. Other numbers in the page's prose (like the HLE
  correlations in the FAQ) are still in `site/index.template.html`.

## Versions and releases

`pyproject.toml` holds the version (such as `0.5.0`); readers see it as `0.5` in this README, the dataset
card, the page and the newest `CHANGELOG.md` heading. `scripts/version.py` keeps them in step, and
`tests/test_version.py` fails if they drift.

1. **Start a version** on its first branch: `uv run python scripts/version.py bump 0.5`. It sets
   every copy, updates `uv.lock`, and opens `## 0.5 (unreleased)` in `CHANGELOG.md`. A version that
   changes scores, ranks or the method bumps the minor number; a fix that changes none bumps the
   patch (`0.5.1`).
2. **Log each change** in that section as it lands: Benchmarks, Dataset, Method checks, Code.
3. **Release** on a branch once the work is merged and the pipeline is up to date
   (`dvc status`): `uv run python scripts/version.py release` dates the heading (today, or
   `--date`). Bring the dataset card's hand-written numbers in step with the build (see
   "Dataset release"), then open a pull request and merge it.
4. **Tag** the merge on `main`: `git tag -a v0.5.0 -m "0.5" && git push origin v0.5.0`.
5. **Upload the dataset** from that clean `main` (see below), so the Hub commit names the tagged
   commit.

`uv run python scripts/version.py check` reports any copy out of step.

## Dataset release

The `site` stage also writes the public dataset to `data/release/`: `models`, `cells`,
`benchmarks`, `domains`, `index_draws`, `capability_draws` and `benchmark_draws`, all parquet. They hold
aggregates and posterior draws only, never questions, answer keys or run files. Its card is
`release/README.md`. Upload it to the Hub by hand after reviewing it:

    uv run python scripts/upload_release.py [--repo jrnold/dirt-index] [--public]

The script refuses to run with uncommitted changes, creates the repo private unless `--public`,
and names this repo's commit in the Hub commit. Keep the card's hand-written numbers (model and
row counts, Spearman with Full, package versions) in step with the build.

## Deploy

The page is served at <https://jrnold.github.io/dirt-index/>. `.github/workflows/pages.yml`
publishes `site/index.html` to GitHub Pages on a push to `main` that changes it; run it by hand with
`gh workflow run pages.yml`. The repository's visibility and its Pages source ("GitHub Actions") are
set in `tf/github` of `jrnold/projects`.

`main` takes changes only through pull requests (no approvals needed) and can't be force-pushed.

## Provenance

The code was moved from `system1-bench` in `jrnold/projects` (as of commit `29cd31e5`), keeping
only what the current index needs; the history stays there. Its experiment log (E65 to E99) has
the reasoning for each modeling choice. `data/reference/` holds the cells that project built (its
x3 build); see `data/README.md`. `data/raw/kit/index-0.3.json` is from the
Jev Decision Index kit, under its MIT license (`data/raw/kit/LICENSE`).

## License

Code: MIT (`LICENSE`). The released dataset, built from aggregates and posterior draws, is
CC BY 4.0 (see `release/README.md` for its terms and the licenses of its sources).
