# How good each benchmark is as a test

2026-12-09. For Jeff and anyone continuing the benchmark work. Exploratory; nothing here changes
the pipeline or the page. Follows `2026-12-09-benchmark-diagnostics.md`. Split from the earlier
capabilities-and-benchmark-tests note; the capabilities half is `2026-12-09-index-capabilities.md`
on `research/index-structure`.

The analyses use 34 benchmarks (the kit-excluded five are left out; see
`2026-12-09-kit-exclusions.md`). Each benchmark is judged against the index's two capabilities:
general knowledge and reasoning, and classification and retrieval. As tests, most benchmarks are
reliable and valid. Three fit poorly: HLE, where stronger models do worse on 27% of questions and
neither capability predicts the score (R^2 0.05), and cfcolor and Humicroedit, whose keys are
noisy. The answer audits (`2026-12-09-benchmark-answer-audits.md`) trace each cause. Five more
benchmarks are saturated at the top, and eleven have a second dimension inside them.

Scripts: `scripts/explore_benchmark_tests.py`, using the capability factors from
`scripts/explore_dimensions.py`; the benchmark list is in `scripts/explore_common.py`.

Each benchmark was judged against the two capabilities estimated *without it*, so no benchmark
is judged against itself. Question-level results use the binary `correct` responses: each
question's correctness was regressed on the two capabilities (a ridge logistic regression), and
the 3PL fits from the earlier note supplied the residual checks. `benchmark_tests.parquet` has the
full table; the question-level flags stay local.

## Three benchmarks fit poorly

| Benchmark | Questions | Stronger models worse | Flat | R^2 on both capabilities | Residual eigenvalue ratio |
|---|---|---|---|---|---|
| HLE | 500 | 27% | 45% | 0.05 | 3.8 |
| cfcolor | 5,000 | 22% | 15% | 0.23 | 7.8 |
| Humicroedit | 2,628 | 18% | 18% | 0.33 | 9.0 |

"Stronger models worse" counts questions whose slope on general knowledge is below -2 SE with no
positive slope on classification skill: the signature of a wrong key, a misleading question, or
a format that strong models misread. "Flat" counts questions with neither slope beyond 2 SE. The
residual eigenvalue ratio compares the first eigenvalue of the 3PL's residual correlations with
the same from data simulated from the fit; well above 1 means a second dimension inside the
benchmark.

The answer audits (`2026-12-09-benchmark-answer-audits.md`) found the cause of each:

- HLE is built correctly, but its questions were chosen to defeat strong models. Every quarter
  of models scores at or below chance, and on questions where strong models agree, they agree on
  a wrong option 93% of the time.
- cfcolor and Humicroedit have correct keys with a low ceiling. Strong models converge on the
  common judgment and lose where the key is one user's taste or a small difference between
  raters.

## Five benchmarks are saturated at the top

Test information shows where on the general-knowledge scale a benchmark's questions discriminate.
Five benchmarks combine little information at the top with many models near the ceiling:

| Benchmark | Information at 90th / 10th percentile of models | Models above 95% accuracy |
|---|---|---|
| BFCL | 0.04 | 85% |
| ACOS | 0.07 | 82% |
| Home appliance simulator | 0.04 | 70% |
| BPoMP | 0.07 | 39% |
| HellaSwag | 0.06 | 33% |

These benchmarks separate weak models from the rest but can't rank the top. SATA-Bench and
API-Bank also lose most of their information at the top (0.04 and 0.07) without a ceiling: their
questions are easy for middling models. HLE (1.6), POP909-CL (1.2), GSM8K (0.86), GPQA Diamond
(0.56), and MMLU-Pro (0.50) keep their information at the top. The ratio isn't meaningful for
factor 2 benchmarks such as BANKING77, whose questions barely load on general knowledge.

## Eleven benchmarks have a second dimension inside

The residual eigenvalue ratio is above 5 for PhishNChips:noul (9.4), Humicroedit (9.0), cfcolor
(7.8), SATA-Bench (6.3), RAGTruth (6.3), BPoMP (6.2), PhishNChips (6.0), API-Bank (5.6), MuSR
(5.2), VAST (5.1), and CLadder (5.1). For the multi-part benchmarks (SATA-Bench, BPoMP, MuSR,
API-Bank, CLadder), this probably reflects subtasks; checking the residual structure against each
benchmark's own task labels would confirm it.

## Smaller problems

- Duplicate response patterns, among questions with at least 10 right and 10 wrong answers:
  CLadder 12% of questions, SATA-Bench 9%, BPoMP 8%, ACOS 5%. These suggest templated
  questions whose variants behave identically, which inflates the benchmark's apparent size.
- Traps, where the weakest quarter of models is below chance while the strongest is above:
  CRUXEval 17%, ANLI 12%, WinoGrande 11%, NLI4CT 10%. For ANLI and WinoGrande this is by design
  (adversarial questions).
- Dead questions, answered right or wrong by more than 99% of models: BANKING77 21%, Amazon ESCI
  18%, BFCL 12%.
- Trade-off questions, where general-knowledge models do worse and classification-skilled
  models better: BANKING77 10%, iSarcasmEval 5%.

## Models far above their predicted score

A model scoring more than 3 SD above what the two capabilities predict on one benchmark is a
candidate for training on that benchmark, though a real specialty would look the same. There
are 21 such cells. Two patterns stand out: Dinah-1 on CRUXEval (+6.2 SD, and +3.8 on CLadder),
and all three OneJev 1.6 sizes on MuSR (+3.3 to +3.5), where a whole family is high on one
benchmark. Dinah-1, Prumo, and DecisionTune 10 are each high on three benchmarks.

## The strongest tests

ANLI, NLI4CT, MMLU-Pro, New Yorker caption matching, WinoGrande, and BBH have R^2 of 0.85 or more
on the two capabilities and split-half reliability of 0.99 or more. All but NLI4CT have 6% or
fewer questions where stronger models do worse; NLI4CT has 8%, and 10% traps. Among factor 2
benchmarks, ContractNLI (R^2 0.76) and When2Call (0.71) are the cleanest.

## Limits and next steps

These limits apply to every result above:

- The capabilities come from the same cells the benchmarks contribute to. Refitting without each
  benchmark removes its own influence, but the other 33 still define what counts as skill.
- Question-level results use binary correctness; the index uses Brier scores, which add
  calibration. HLE's hedging effect appears only in the Brier score.
- GSM8K's questions are 55% filled (it is exempt from the 95% filter), so its 47% flat questions
  partly reflect sparse data.

I recommend these next steps, in this order:

1. Follow the answer audits' next steps: the HLE decision, a comment on kit issue #274 about SGD,
   and a Humicroedit grade-gap filter.
2. Check the internal dimensions against each benchmark's task labels (SATA-Bench, BPoMP,
   PhishNChips, RAGTruth, CLadder).
3. Ask the developers of the flagged models (Dinah-1, OneJev 1.6) whether CRUXEval or MuSR data
   was in training, or test with held-out paraphrases.
4. Decide whether the saturated benchmarks need harder replacements. That is a change to the
   index and needs its own proposal.

## Reproduce

Run from the worktree, with `data/` linked from the main checkout:

    uv run --frozen python scripts/explore_model_meta.py
    uv run --frozen python scripts/explore_dimensions.py
    uv run --frozen python scripts/explore_benchmark_tests.py

The last needs the 3PL VI fits in `data/explore/irt/` (`dvc checkout data/explore/irt.dvc`).
Outputs go to `data/explore/dims/` and `data/explore/tests/`; the question flags and model
outliers stay local.
