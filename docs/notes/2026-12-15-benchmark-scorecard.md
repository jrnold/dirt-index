# Benchmark scorecards: can each benchmark rank the strongest models?

2026-12-15. For Jeff and anyone continuing the benchmark work. Exploratory; nothing here changes
the pipeline or the page. Follows the notes from 9 and 10 December, merged onto v0.4 in this
branch.

**Bottom line.** Almost no benchmark in the index can order neighbouring models among the 20
strongest. For 37 of 38 benchmarks the minimum detectable difference between two neighbours
exceeds the median gap between them, and the median benchmark tells apart about a quarter of the
19 neighbouring pairs. Reliability among those 20 is still high (Cronbach's α above 0.9 on 34
benchmarks), because α measures how well a benchmark spreads all 20, not how well it orders
neighbours. The benchmarks that order the top best (SATA-Bench, the two PhishNChips sets,
iSarcasmEval, ChessBench, cfcolor, POP909-CL) are among those that track index capability least
(Spearman −0.57 across benchmarks between tracking capability and pairs told apart). The earlier
validity check found response biases behind two of them. So precision and validity have to be
read together.

Stage: `scorecard` in `experimental/dvc.yaml` (`src/dirt_experimental/scorecard.py`, about 30
seconds). Outputs in `data/experimental/scorecard/`: `scorecard.parquet` (one row per benchmark),
`pairs.parquet`, `subsample.parquet`, and `question_flags.parquet` (local only).

## What the scorecard measures

The top 20 are the models with the highest index θ that have a cell on the benchmark. Outcomes
are per-question Brier scores, the index's input. Questions that share a case are resampled
together.

| Column | Question it answers |
|---|---|
| `r_theta` | Does the benchmark track index capability? (Spearman, all models; θ includes it) |
| `alpha_frontier`, `cases_for_target_rel` | How reliable is it among the top 20, and how many cases reach 0.9? |
| `mdd_over_gap`, `pairs_separated`, `swap_median`, `rank_width_median` | Can it order neighbours in the top 20? |
| `cases_for_tau` | How small a random subset keeps the top-20 ordering (median Kendall τ 0.9)? |
| `solved`, `headroom`, `unsolved`, `headroom_weighted` | How many questions still separate the top 20? |
| `share_reversed(_brier)`, `share_trap`, `share_dead`, `share_dup` | Are its questions sound? |

## Findings beyond the bottom line

- Splitting by question and by case gives the same reliability to the third decimal on every
  benchmark. The earlier notes' split-half figures aren't inflated by clustering. They are
  high because they span all 184 models.
- Weakest at the top: GPQA Diamond, BFCL, WinoGrande, BRIGHT and API-Bank (detectable ÷ gap 7
  to 12, rank intervals 4 to 9 places). BFCL's top 20 span 1.2 skill points.
- HLE is the only benchmark whose skill falls with capability (ρ −0.38). 37% of its questions
  have Brier scores that rise with θ, consistent with the answer audit's finding that its questions
  were chosen to defeat strong models.
- MMLU-Pro, GSM8K and BBH are the best of both: they track capability (ρ 0.90 to 0.93) and tell
  apart 32% to 42% of the neighbouring pairs.

## Limits

- Neighbouring gaps come from each benchmark's own ordering, so they are inflated, and "told
  apart" is generous.
- Question flags are judged against index θ, which includes the benchmark. The earlier notes
  judged them against two capabilities fitted without it, so their shares of reversed questions
  differ.
- The four custom benchmarks have no binary correctness, so no headroom, trap or duplicate counts.
