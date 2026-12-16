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

## Headroom from the index model (added 2026-12-16)

`model_headroom` reads headroom from the index model itself: each benchmark's Fisher information
about θ under its curve and benchmark noise, per posterior draw, at the strongest models' θ and
one SD beyond. The reference is the benchmark's information at its median model, since on most
benchmarks the information peaks below chance, where no model sits. `model_headroom_sd` is how
far θ can rise past the strongest model before the information falls under a tenth of the median
model's (capped at θ = 10, where it is a lower bound).

- It reproduces the research branch's saturation finding independently. The five benchmarks with
  the least information left at the top, already under a quarter of their median model's, are
  the home appliance simulator, ACOS, HellaSwag, BPoMP and BFCL: the same five the question-level
  3PL fits flagged. HellaSwag, BPoMP and BFCL stop informing within about one SD of capability
  past today's strongest model; the home appliance simulator and ACOS already have.
- Long headroom has two causes, and it must be read with the information level. GPQA Diamond,
  BRIGHT, ToolRet and MuSR are hard and informative at the top (information 1 to 3). HLE,
  BANKING77, Habermas Machine, ChessBench and cfcolor have flat curves (information under 0.35),
  so they never saturate because they never inform much.
- Model headroom measures room to learn about index capability, not room to separate models on
  the benchmark's own scale. Information at the top tracks `r_theta` (Spearman 0.90), runs against
  the share of neighbouring pairs told apart (−0.51), and barely tracks the counted headroom
  (0.19). They diverge where validity is low: PhishNChips and SATA-Bench separate the top models
  consistently, but on a dimension the index curve doesn't describe.
- The predicted skill of the strongest model matches the observed top skill in rank (Spearman
  0.93), but the observed top is well above the curve on PhishNChips, cfcolor, MuSR, BRIGHT and
  GPQA Diamond: the best model on each beats what its capability predicts, by selection, a real
  specialty, or (on PhishNChips) the contamination the validity check found.

## Limits

- Neighbouring gaps come from each benchmark's own ordering, so they are inflated, and "told
  apart" is generous.
- Question flags are judged against index θ, which includes the benchmark. The earlier notes
  judged them against two capabilities fitted without it, so their shares of reversed questions
  differ.
- The four custom benchmarks have no binary correctness, so no headroom, trap or duplicate counts.
