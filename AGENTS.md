# DIRT Index

The DIRT Index (Decision IRT Index): code, pipeline and page. See `README.md` for how to run it.

- The page's reader-facing text never says "forecast" or "forecaster" (say "stated
  probabilities", "model", "50/50 guess") and calls τ_b benchmark noise, not misfit.
- Never write fits, draws or other results to `/tmp`, `$TMPDIR` or a session scratchpad; scripts
  check their outputs with `dirt.paths.persistent`.
- Never commit or publish question text, answer keys or model run files: `data/suite/`,
  `data/runs/`, `data/runs_new/`, `data/local_runs/`, `data/local_runs_new/`, `data/scores/` and `data/scores_custom/` stay local (and in
  Jeff's private remote).
  Only per-cell aggregates and metadata are in git.
- `local-runs` is frozen: it calls paid APIs. Never unfreeze or run it without Jeff asking. The same
  goes for `scripts/run_new_local_models.py`.
- `fit` is frozen: the benchmark curves stay at the 0.4 fit, with Jev 1.14 at 50, and new models are
  placed on them (README, "Models added after the fit"). Don't refit without Jeff asking.
- Experimental models (not part of the index or the page) live in `src/dirt_experimental`,
  with their own pipeline, `experimental/dvc.yaml`, and outputs in `data/experimental/`. The main
  build never runs them. Run them from `experimental/` with `dvc repro --downstream lock`, or
  `dvc repro -s <stage>`; a bare `dvc repro` there would also rebuild the main pipeline. Packages
  used only there go in the `experimental` dependency group.
- Every experimental investigation ends in a `summarize-<name>` stage
  (`src/dirt_experimental/summaries/<name>.py`) that writes `experimental/summaries/<name>/`
  (summary.json, a DVC metrics file, and summary.md; `cache: false`, committed to git), and an
  entry in `experimental/experiments.yaml` (issue, question, status, verdict, note). The issue's
  "done when" criteria are checks in the summary. Tables in a note are generated blocks
  (`python -m dirt_experimental.summary notes`), not typed by hand; `tests/test_summaries.py`
  fails when they drift.

## Data (DVC)

This project follows the data baseline (`git show main:data-baseline/README.md` in
`jrnold/projects`). Its project type is empirical.

- No remote in `.dvc/config`: stage outputs are not distributed, and users build them with
  `dvc repro`. Jeff's remote, a GCS bucket, is set only in his
  `.dvc/config.local`. On a GCS auth error, ask him to run `! gcloud auth application-default login`.
- After a stage runs: `dvc push` (when a remote is set), `git commit`, then a pull request (`main` takes no direct pushes).
- Never run `dvc gc`, and never `git add` a DVC-tracked path.

Exceptions to the baseline, one line each:

Exception to L1: `data/raw/` and `data/reference/` are in git, not DVC, so the repo builds
without access to a remote (under 400 KB).
Exception to T1: the public runs and the suite are downloaded or rebuilt by stages (`runs`,
`suite`) rather than `dvc add`, so their pins live in `data/raw/runs.csv` and the kit commit.
Exception to T3: `data/experimental/archive/` holds code outputs added with `dvc add`, because
their inputs no longer exist (the v0.1 cells with 39 benchmarks); each says so in its module or
README.
Exception to C1: `.dvc/config` has no remote; the remote lives in `.dvc/config.local`, because
intermediate outputs are not distributed.
