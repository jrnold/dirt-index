---
license: cc-by-4.0
pretty_name: DIRT Index
language:
  - en
tags:
  - evaluation
  - leaderboard
  - item-response-theory
  - calibration
  - brier-score
size_categories:
  - 100K<n<1M
configs:
  - config_name: models
    default: true
    data_files: models.parquet
  - config_name: cells
    data_files: cells.parquet
  - config_name: benchmarks
    data_files: benchmarks.parquet
  - config_name: domains
    data_files: domains.parquet
  - config_name: index_draws
    data_files: index_draws.parquet
  - config_name: capability_draws
    data_files: capability_draws.parquet
  - config_name: benchmark_draws
    data_files: benchmark_draws.parquet
---

# DIRT Index

**Alpha version 0.5, a work in progress:** the method, scores and ranks may change. Changes
from earlier versions are in `CHANGELOG.md` at `jrnold/dirt-index`.

The Decision IRT (item response theory) Index: one latent capability per decision model, estimated for 295 models from their Brier scores on 38
benchmarks of the [Jev Decision Index](https://github.com/apolinario/decision-index) 0.3 public
suite: every benchmark the kit's own index uses, with PhishNChips split into its choice and
yes/no questions. This dataset holds the index, its intervals, the per-benchmark scores behind it,
the fitted benchmark curves, and the posterior draws behind them. The page that presents it, and the code that rebuilds every
number here from public sources, are at `jrnold/dirt-index`.

It holds aggregates only: per model, per (model, benchmark) cell, per benchmark, and posterior
draws of those. It has no question text, answer keys, model outputs or run files.

```python
from datasets import load_dataset

models = load_dataset("jrnold/dirt-index", "models", split="train")
cells = load_dataset("jrnold/dirt-index", "cells", split="train")
```

## The index

Each benchmark's mean Brier skill is modeled as a bounded logistic curve in one capability θ per
model, with t₃ errors whose scale is the cell's sampling error plus a per-benchmark noise term
τ_b. The index reads capability through one reference curve, a balanced yes/no benchmark, as

    index = 100 × (1 − √(Brier score / 0.5)),

where 0.5 is the uniform guess's Brier score there. The curve is set so that a uniform guess (equal
probability on every option) scores **0** and Jev 1.14 scores **50**. Both anchors are placed again
on every posterior draw and every resample. 100 is a perfect score. The index is increasing in θ, so
it ranks models exactly as θ does.

A score of 50 means the model typically (root mean square) leaves 25% on the wrong answer, half of
what a 50/50 guess leaves. A model scoring I does as well as always putting 50 + I/2 percent on the
right answer, so one index point is half a percentage point of probability. That is not accuracy,
and it holds on the reference benchmark only.

Three kinds of 90% interval are given:

- **Posterior:** uncertainty from sampling noise and benchmark noise, given these 38
  benchmarks. Use it to compare models on this suite.
- **Families:** the 37 benchmark families (the two PhishNChips benchmarks count as one
  family) get Bayesian bootstrap weights (37 times a flat Dirichlet draw) and the model is
  refitted by MAP, 500 times: the weighted likelihood bootstrap. This counts the luck of which
  benchmarks were included, and approximates the posterior of capability across the population of
  benchmarks the suite is drawn from.
- **Domains:** the same with the five capability domains.

Brier scores here are the multi-option Brier score, on a 0 to 2 scale. Brier skill is
100 × (1 − Brier / uniform-guess Brier): 0 is the uniform guess and 100 is perfect, and it can
be negative.

The kit scores BRIGHT, ToolRet, ChessBench and Habermas Machine with its own scorers (nDCG@10
and accuracy), so their Brier scores are built for their labels:

- **BRIGHT and ToolRet** (retrieval): a query's candidates are labeled relevant or not. The
  Brier score compares each candidate's implied probability of being one of the relevant ones,
  given how many are relevant, with the relevant candidates.
- **ChessBench:** Brier score against an even share of the tied best moves.
- **Habermas Machine:** Brier score against the share of resampled five-person panels in which
  each statement wins.

The details are in `CHANGELOG.md` and `src/dirt/scoring/custom.py` at `jrnold/dirt-index`.

## Tables

### `models` (297 rows: the 295 models and two pseudo-models, sorted by index)

| Column | Meaning |
|---|---|
| `model_id` | Stable id, joins to `cells`, `index_draws` and `capability_draws`; `uniform_guess` and `base_rate_model` for the pseudo-models |
| `model`, `organization`, `kind`, `base_model`, `params_b`, `params_estimated` | From the Decision Index leaderboard snapshot; `params_b` in billions |
| `capability`, `capability_sd` | Posterior mean and SD of the capability θ (standardized: mean 0, SD 1 across the 184 fitted models in every draw) |
| `index`, `index_lo90`, `index_hi90` | Posterior mean and 90% interval of the index |
| `rank`, `rank_lo90`, `rank_hi90` | Rank by posterior mean index, and the 90% posterior rank interval |
| `index_lo90_families`, `index_hi90_families`, `rank_lo90_families`, `rank_hi90_families` | 90% intervals from resampling benchmark families |
| `index_lo90_domains`, `index_hi90_domains`, `rank_lo90_domains`, `rank_hi90_domains` | 90% intervals from resampling domains |
| `n_benchmarks` | Benchmarks with a score for this model (cells covering under half a benchmark's questions are dropped) |
| `is_anchor` | The model fixed at index 50 (Jev 1.14) |
| `in_fit` | Whether the model is one of the 184 whose scores set the benchmark curves. The others joined later and are placed on those curves, which stay fixed |
| `on_board` | False for the 16 fitted models that have left the leaderboard since; their board columns are from its 2026-11-12 snapshot, without a rank. Also false for the five hosted models we ran that it has never listed (GPT-6 Luna Decisions, Gemini Decision 2, Microsoft Decision 1.1, Liquid D1.3 Ultra, Solar Decide); they have no board scores |
| `is_pseudo_model` | One of the two pseudo-models (see below) |
| `board_rank`, `board_full_score`, `board_public_score` | The leaderboard's rank, its Full score (graded on private test sets) and its public score |
| `full_score_rank`, `rank_gap` | The model's rank by Full score among the models in this table, and how many places higher its index ranks it (negative if lower). The page marks gaps of 50 or more, since a large one means the index may not carry over to private questions |
| `run_source` | `hub`: a public run file on the Hugging Face Hub; `own run`: run by us through the kit (Jev 1.14, Jev 1.16, Perplexity Decider v1.3 and Decider Flash v1.3, GPT-6 Luna Decisions, Gemini Decision 2, Microsoft Decision 1.1, Liquid D1.3 Ultra, Solar Decide) |
| `run_repo`, `run_revision`, `run_file` | The run file scored, pinned to a commit |
| `run_license` | The license the run's submitter declared, if any |

Two pseudo-models are fixed rules rather than models. They are scored on every benchmark but
kept out of the fit. On each posterior draw and resample, a pseudo-model's capability is the value at
which that draw's curves best explain its exact Brier scores, the way a new model would be scored
against fixed benchmarks. They have no rank, so the models' ranks are the same with or without
them, and no rows in `cells`, since their Brier scores are columns there.

- **Uniform guess** (`uniform_guess`): equal probability on every option. It is the index's 0,
  so its index is 0 in every draw and its intervals are 0 to 0. Its Brier score on each
  benchmark is `uniform_brier`, and its Brier skill is 0 everywhere.
- **Base-rate model** (`base_rate_model`): states each benchmark's answer base rates, estimated
  on the other folds of its questions. Its Brier score on each benchmark is `base_rate_brier`.
  It is shown for comparison only and anchors nothing. It sits a little above the uniform
  guess, because the base rates beat a uniform guess on imbalanced benchmarks.

### `cells` (11,182 rows, one per model and benchmark)

| Column | Meaning |
|---|---|
| `model_id`, `benchmark_id`, `benchmark` | Keys; `benchmark` is the name without the `di:` prefix |
| `n_questions`, `n_cases` | Questions scored, and distinct cases they come from (standard errors cluster on cases) |
| `accuracy` | Share correct (0 to 1), taking the option given the highest probability, on the questions with one correct answer; empty for BRIGHT and ToolRet, which have no single correct answer |
| `brier` | Mean Brier score of the stated probabilities |
| `uniform_brier` | Mean Brier score of the uniform guess on the same questions |
| `base_rate_brier` | Mean Brier score of stating the benchmark's answer base rates, estimated on the other folds of its questions |
| `brier_skill`, `brier_skill_se` | Brier skill against the uniform guess, in points, and its case-clustered standard error. This is what the model is fitted to |
| `discrimination`, `miscalibration` | In points: the Brier skill of the model's probabilities after recalibration (fitted on the other folds of the questions), and the skill lost to miscalibration, so `brier_skill = discrimination − miscalibration` |

### `benchmarks` (38 rows)

| Column | Meaning |
|---|---|
| `benchmark_id`, `benchmark` | Keys |
| `domain`, `family` | Capability domain, and the family used for resampling |
| `n_questions`, `n_models` | Questions kept (those at least 95% of models answered; GSM8K kept whole), and models scored |
| `uniform_brier`, `base_rate_brier` | Brier score of the uniform guess and of the base rates |
| `base_rate_skill` | Brier skill of the base rates, in points |
| `majority_accuracy` | Share correct when always picking the most common answer |
| `median_brier_skill` | Median Brier skill across models, in points |
| `information_share` | Share of the information about capability this benchmark provides, in percent |
| `slope`, `intercept` | Posterior means of the curve's α_b and β_b (see `benchmark_draws`) |
| `difficulty` | The index a model needs for an expected `brier_skill` of 50 on the benchmark, halfway between a uniform guess and perfect (posterior median, from −100 to 100) |
| `noise` | Posterior mean of the benchmark noise τ_b, in Brier skill points |

### `domains` (5 rows)

Each capability domain's share of the information about capability: the sum of its benchmarks'
`information_share`, so the five add to 100%. It says how much of what the index knows about capability
comes from each kind of task, and so which benchmarks drive the ranking, not which domains matter.

| Column | Meaning |
|---|---|
| `domain`, `n_benchmarks` | The domain and its benchmarks in the index |
| `information_share` | Its share of the information about capability, in percent |
| `official_weight` | The fixed weight the official Decision Index 0.3 gives the domain, in percent, for comparison |

### `index_draws` (1,485,000 rows)

The index of every model in every posterior draw (4,000) and resample (500 families, 500
domains), for comparisons the intervals above can't answer, such as the gap between two models.
Columns: `interval` (`posterior`, `families` or `domains`), `draw`, `model_id`, `index`. Both
pseudo-models are included; the uniform guess is 0 in every draw.
Within one `interval` and `draw`, all models' values come from the same fit, so differences
between models cancel what they share.

### `capability_draws` (1,188,000 rows) and `benchmark_draws` (152,000 rows)

The posterior draws of the model's parameters, 4,000 per parameter, for curves, bands and other
quantities the tables above don't give. `draw` is the same draw in both tables and in
`index_draws` (`interval = "posterior"`), so they can be joined.

- `capability_draws`: `draw`, `model_id`, `capability` (θ). The pseudo-models are included.
- `benchmark_draws`: `draw`, `benchmark_id`, `slope` (α_b), `intercept` (β_b), and `noise`
  (τ_b in Brier skill points).

A benchmark's curve, the Brier skill expected from a model of capability θ, is

    S_b(θ) = 100 × (1 − (2 / C_b) × logistic(β_b − α_b θ)),

with C_b the benchmark's `uniform_brier`. A cell's observed Brier skill is S_b(θ) plus t₃ noise
truncated to the possible scores, with SD √(se² + τ_b² h_b(θ)). Here se is the cell's
`brier_skill_se`, and h_b(θ) = μ(1 − μ) / (μ*(1 − μ*)) with μ = logistic(β_b − α_b θ) and
μ* = C_b / 4, so h_b is 1 at Brier skill 50 and falls to 0 at a perfect or worst-possible score.
Applying the curve to each draw and taking percentiles gives the bands the page draws.

```python
import numpy as np
from datasets import load_dataset

bd = load_dataset("jrnold/dirt-index", "benchmark_draws", split="train").to_polars()
bm = load_dataset("jrnold/dirt-index", "benchmarks", split="train").to_polars()
anli = bd.filter(benchmark_id="di:ANLI")
C = bm.filter(benchmark_id="di:ANLI")["uniform_brier"][0]
theta = np.linspace(-2.4, 2.4, 49)
eta = anli["intercept"].to_numpy()[:, None] - anli["slope"].to_numpy()[:, None] * theta
curve = 100 * (1 - (2 / C) / (1 + np.exp(-eta)))
lo, mid, hi = np.percentile(curve, [5, 50, 95], axis=0)
```

## How it was built

- **Suite:** Jev Decision Index edition 0.3, rebuilt with the kit at commit `25c6ec7b` and
  checked against the kit's published hashes.
- **Runs:** the curves were fitted on 181 public run files pinned by commit, plus our own three
  runs through the kit. 16 of those models have left the leaderboard and stay listed (`on_board`). 105 newer
  public run files, and six more runs of ours (Jev 1.16, GPT-6 Luna Decisions, Gemini
  Decision 2, Microsoft Decision 1.1, Liquid D1.3 Ultra and Solar Decide, through OpenRouter in December 2026), are placed on the fitted curves. Questions a
  provider rejected or a model refused are left out. Gemini has 35 benchmarks: Google's API rejects
  Humicroedit, GPQA Diamond and ACOS. Solar has 33: its API takes at most 26 options per question.
- **Leaderboard:** `multimodalart/decision-index-leaderboard` at revision `c6b3e4ab`.
- **Fit:** PyMC 6.4 with nutpie, 4 chains × 1,000 draws after 3,000 tuning steps.

The repository gives the full chain, its checks and the exact package versions. Those checks are
a 10% held-out cell fit, coverage on 20 simulated datasets, a per-domain check of the single
capability, and the index's agreement with the leaderboard's private Full score (Spearman 93.4% over
the 290 models with a Full score). The index uses public questions only, so a model trained on them can score well
above what `board_full_score`, graded on private tests, supports.

## Terms

Released under CC BY 4.0. The inputs carry their own terms:

- The Decision Index kit is MIT licensed.
- The leaderboard is CC BY 4.0.
- Each benchmark's source dataset has its own license.
- Run files carry their submitters' licenses, some CC BY-NC and many none (`run_license`).

This dataset republishes none of those inputs, only scores computed from them.
