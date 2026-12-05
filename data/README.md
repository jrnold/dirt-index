# Data

`raw/` and `reference/` are in git (under 400 KB). Everything else under `data/` is built by
`dvc repro`, cached by DVC, and not distributed. `suite/`, `runs/`, `local_runs/` and `scores/` hold
questions, answer keys or model run files: keep them out of any public place.

## Sources

| Directory | Source | Retrieved | Version | License | How to fetch |
|---|---|---|---|---|---|
| `raw/runs.csv` | The index models' run files as chosen in `system1-bench` (`di_fetch select`): repository, commit and file on the Hugging Face Hub, or `local` for our three runs | 2026-12-01 | `jrnold/projects` commit `29cd31e5` | Metadata | In git |
| `raw/kit` | `index-0.3.json` from the Jev Decision Index kit (`decision_index/data/`) | 2026-12-01 | kit commit `25c6ec7b` | MIT, notice in `raw/kit/LICENSE` | In git |
| `reference/` | The cells, uniform-guess Brier scores and most-common-answer accuracies first built in `system1-bench` (`data/di_eci/x3_inputs/`, E84) | 2026-12-01 | `jrnold/projects` commit `29cd31e5` | Per-model aggregates | In git |
| `suite/` (stage) | The Jev Decision Index 0.3 public suite, rebuilt by `scripts/rebuild_suite.sh` | at run time | kit commit `25c6ec7b` with the SGD revert, checked against the kit's edition 0.3 hashes | Each source dataset's terms; the kit asks that rebuilt copies stay private | `dvc repro suite` |
| `runs/` (stage) | 181 public run files on the Hugging Face Hub | at run time | the commits in `raw/runs.csv` | Each submitter's license (`license` column; some none, some CC BY-NC) | `dvc repro runs` |
| `local_runs/` (frozen stage) | Our runs of Jev 1.14 (TypeSafe API) and Perplexity Decider v1.3 and Decider Flash v1.3 (OpenRouter) | 2026-11-21 | kit commit `25c6ec7b`, http engine | Not published | `scripts/run_local_models.py` with API keys |
| (not stored) | Board snapshot `multimodalart/decision-index-leaderboard` | at run time | revision `095e7a3d` (0.4.1, 2026-11-12) | The board's terms | `skill_index.board`, pinned by revision |

## Tables

| Table | One row per | Key | Stage | Notes |
|---|---|---|---|---|
| `scores/items.parquet` | scorable question | item_id | `score` | Labels, so answer keys |
| `scores/item_scores.parquet` | model and question | model_id, item_id | `score` | Stated, recalibrated and base-rate Brier scores |
| `cells/cells.parquet` | model and benchmark | model_id, benchmark_id | `cells` | 7,163 cells, 184 models, 39 benchmarks |
| `cells/uniform_brier.parquet` | benchmark | benchmark_id | `cells` | The uniform guess's mean Brier score on the common questions |
| `cells/base_accuracy.parquet` | benchmark | benchmark_id | `cells` | Share correct always picking the most common answer |
| `fits/index.nc` | posterior draw | chain, draw | `fit` | The index's posterior (InferenceData) |
| `fits/holdout.nc` | posterior draw | chain, draw | `holdout` | 10% of cells held out |
| `boot/family.nc`, `boot/area.nc` | resample | boot | `boot` | MAP skills and curves per resample |
| `checks/holdout.parquet` | held-out cell | model_id, benchmark_id | `holdout` | |
| `checks/domain_fit.parquet` | domain | domain | `domain-fit` | `_models`: per model and domain |
| `checks/coverage.parquet` | seed and model | seed, model_id | `coverage` | `coverage_draws/`: each refit's posterior |
| `checks/validation/` | see `scripts/validation.py` | | `validation` | |
