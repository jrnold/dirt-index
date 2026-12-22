# The index under the board's metrics and under log scores (JRN-719, JRN-720)

Two experimental versions of the index, each scoring every benchmark with a different rule. The
model, priors and fit settings are unchanged. Code: `src/dirt_experimental/board_metrics.py` and
`src/dirt_experimental/log_scores.py`. Stages: `board-*` and `log-*` in `experimental/dvc.yaml`.
Outputs: `data/experimental/board_metrics/` and `data/experimental/log_scores/`. Summaries, with
every check and the tables below: `experimental/summaries/board_metrics/summary.md` and
`experimental/summaries/log_scores/summary.md` (the tables here are generated from them). The
results are on index 0.4 as released (after #11), against its Brier fit.

**Recommendation: keep the Brier score.** The ranking is steady under every rule: the top 10 is
unchanged (nine of ten under the board's metrics), and capability correlates at 0.96 to 0.99 with
the Brier index. What changes is how much a rule punishes a model that states near-certainty and
is wrong:

- the board's metrics ignore it;
- Brier caps it at 2;
- log charges up to −log(floor), so the floor, an arbitrary constant, decides where those models
  rank.

Brier is the only one of the three that is proper and bounded. If we ever want a log index, use a
floor of 10⁻² or the mixture, never the 10⁻⁶ floor.

## The three rules side by side

<!-- generated:log_scores/compare -->
|  | Brier (index) | Board metrics | Log, floor 10⁻⁶ | Log, floor 10⁻⁴ | Log, floor 10⁻² | Log, mixture | Log, own labels |
|---|---|---|---|---|---|---|---|
| Capability r with Brier | 1 | 0.981 | 0.964 | 0.976 | 0.994 | 0.989 | 0.963 |
| Rank correlation | 1 | 0.990 | 0.986 | 0.987 | 0.995 | 0.992 | 0.985 |
| Median / max rank move | 0 / 0 | 4 / 39 | 3 / 69 | 3 / 65 | 2 / 29 | 2 / 49 | 3 / 69 |
| Top 10 kept | 10 | 9 | 10 | 10 | 10 | 10 | 10 |
| Held-out 90% coverage | 0.915 | 0.899 | 0.908 | 0.896 | 0.907 | 0.908 | 0.907 |
| Max R-hat / divergences | 1.006 / 0 | 1.008 / 0 | 1.007 / 0 | 1.009 / 0 | 1.010 / 1 | 1.005 / 0 | 1.008 / 0 |
<!-- /generated -->

The mixture is log((1 − δ) p + δ/K) with δ = 0.01. The 10⁻⁴ floor sits between the 10⁻⁶ and
10⁻² floors. Using the four new benchmarks' own log_oh labels changes nothing (r 0.99999 with plain
log).

The models whose rank spreads most across the rules all move the same way: up under the board's
metrics and down under log, the first three furthest at the 10⁻⁶ floor:

<!-- generated:log_scores/movers -->
| Model | Board metrics | Brier (index) | Log, floor 10⁻² | Log, floor 10⁻⁶ | Accuracy | Miscalibration |
|---|---|---|---|---|---|---|
| anyjevl0gemma431b | 76 | 115 | 144 | 184 | 75% | 23.9 |
| jegue02 | 97 | 132 | 151 | 183 | 74% | 12.6 |
| senova4bv4 | 57 | 84 | 103 | 112 | 79% | 10.6 |
| aleriajudge111 | 56 | 73 | 93 | 92 | 77% | 5.8 |
<!-- /generated -->

These models are about as accurate as the median model (74–79% mean accuracy over benchmarks,
against 74%) but more miscalibrated (miscalibration 5.8 to 23.9 skill points, against a median of
4.4). The top two often state near-certainty when wrong: at least 9% of anyjevl0gemma431b's
answers, and 7% of jegue02's, put 10⁻⁶ or less on the right answer; the median model does so on
0.007%. So these models rank well when only top picks count (board metrics), lower
when a confident miss costs a bounded amount (Brier), and lowest when it costs up to 13.8 nats
(log). Across all models, rank gains under the board's metrics correlate with miscalibration
(Spearman 0.33).

## JRN-719: the board's metrics

Each benchmark is scored with the Decision Index's own code, imported from the kit checkout, so it
gets exactly the metric on its board: accuracy, case exact accuracy, macro-F1, F1 on one class
(iSarcasmEval's sarcastic class on track A in English; RAGTruth's hallucinated class), per-review F1
(ACOS) or nDCG@10 (BRIGHT, ToolRet). PhishNChips enters once, on its verdict, so the variant has 37
benchmarks rather than 38.

- **Check against the board.** For 180 of the 183 models on the board (jev1140 isn't on it) every
  benchmark matches the pinned board, with r ≥ 0.999997 per benchmark and a largest difference of
  0.004 (rounding). The other three are runs whose response files differ from the ones the board
  scored: our two local Perplexity reruns, and d1-omni-600M, whose pinned file is a partial run (up
  to 0.27 apart on ChessBench).
- **Cells.** y = 1 − metric. The reference is the 0.3 recipe's chance value (`chance` in
  `index-0.3.json`), so C_b = 2(1 − chance). The SE is a delete-a-block jackknife over 20 blocks of
  cases. There is no calibration decomposition: these metrics don't use the probabilities.
- **SE floor.** The model's noise shrinks to 0 at the bounds. A cell at exactly 0 or 1 with a
  jackknife SE of 0 (52 of them on Home appliance, all cases right or all wrong) makes the
  likelihood unbounded, and the first fit diverged on every draw. Each SE is floored at the
  binomial SE of a cell at the bound, with a continuity correction (about 0.7/N over N requests).
  It binds on 64 cells, almost all on Home appliance.
- **Seed.** With the floor, seed 1 left one of four chains on a ridge where Home appliance's noise
  grows without bound (τ ≈ 10⁶, R-hat 1.59; summary in `data/experimental/board_metrics/seed1/`).
  The other three chains, the held-out fit (seed 0) and a refit with seed 2 all agree. The results
  are from seed 2.

**What changes.** Benchmarks whose metric throws away most of the probabilities get noisier. Those
where top picks separate models more than the probabilities do gain influence:

<!-- generated:board_metrics/influence -->
| Benchmark | Influence, Brier | Influence, board metric | α Brier | α board |
|---|---|---|---|---|
| Home appliance simulator | 0.32% | 0.013% | 2.32 | 8.86 |
| POP909-CL | 0.55% | 0.15% | 0.55 | 4.14 |
| ChessBench | 0.27% | 1.6% | 0.05 | 0.44 |
| iSarcasmEval | 0.45% | 2.3% | 0.29 | 0.61 |
| ACOS | 0.019% | 0.67% | 1.53 | 0.69 |
| WinoGrande | 9.2% | 6.3% | 0.69 | 0.82 |
<!-- /generated -->

Why: Home appliance is all-or-nothing over 88 cases, so its noise grows (τ_rel 6.2, against 0.93
under Brier); POP909-CL's metric is the top pick among about 100 options (τ_rel 1.8, against 0.39);
on ChessBench accuracy separates models where the probabilities hardly do; iSarcasmEval is scored by
F1 on the sarcastic class; and ACOS by per-review F1 rather than 91,000 near-certain yes/no answers.

Domain shares move by up to 2.5 points: Language understanding 39.6% → 41.6%, Knowledge &
reasoning 34.3% → 31.7%; Arts, Tools and Retrieval within 0.6 points.

The board's own index, an average of the metrics, still ranks models a little differently from an
IRT fit on the same metrics (Spearman 0.957 between them, against 0.944 between the board and the
Brier index). So most of the gap between our ranking and the board's comes from how the scores are
combined, not from which metric is used.

## JRN-720: log scores

Every benchmark scored with the log score of the stated probability on the right answer. The 34
regular benchmarks all have one-hot labels, so this is −log p. The four new benchmarks keep their
custom.py `log` family under every floor (their losses aren't a single probability each), and
`log_oh` in that variant.

- **Cells.** y = 1 − exp(−mean loss), one minus the geometric mean probability on the right answer.
  The reference is the uniform guess's y under the same variant. The SE is the case-clustered SE
  of the mean loss, through the delta method. dscn and mcbn come from score.py's out-of-fold
  recalibration map (fitted by log likelihood), so ss = dscn − mcbn as for Brier.
- **Fits.** No SE floor is needed. Every fit has R-hat ≤ 1.010, bulk ESS ≥ 730 and held-out
  coverage 0.90–0.91; all have no divergences except the log_f2 index fit, which has one in 4,000
  draws (the one check its summary fails).

**HLE.** Its influence is near 0 under every rule (about 0.002% at most). Models are close to the
uniform guess on it, and its confident misses go into the benchmark's noise term rather than into
capability, so HLE does not dominate the index under the log score. The log score gives it more
discrimination (α 0.005 → 0.014) but not enough to matter.

**Many-option benchmarks.** The log score raises discrimination where near-equivalent wrong answers
spread the probability:

<!-- generated:log_scores/many_options -->
| Benchmark | α Brier | α log | α log 10⁻² | Influence, Brier | Influence, log |
|---|---|---|---|---|---|
| ChessBench | 0.05 | 0.24 | 0.23 | 0.27% | 0.62% |
| BANKING77 | 0.13 | 0.21 | 0.15 | 0.046% | 0.11% |
| CLINC150+OOS | 0.36 | 0.44 | 0.41 | 0.78% | 1.2% |
| POP909-CL | 0.55 | 2.61 | 2.33 | 0.55% | 0.41% |
| API-Bank | 0.61 | 0.67 | 0.65 | 2.7% | 1.3% |
<!-- /generated -->

POP909-CL is also noisier under log, and API-Bank keeps 2.4% at the 10⁻² floor.

Under the log score, influence moves toward Knowledge & reasoning (34.3% → 38.8%) and Retrieval
(5.9% → 8.3%), and away from Language understanding (39.6% → 33.6%). NLI4CT falls from 14.1% to
8.0% and HellaSwag from 7.6% to 5.0%; BBH rises from 6.4% to 9.1%.

**Calibration.** Each model's mean miscalibration under the log score ranks models much as Brier's
does (Spearman 0.81 at the 10⁻⁶ floor, 0.89 at 10⁻²). The median calibration cost is about the same
(4.3 skill points under log, 4.4 under Brier).

## Why stay on Brier

- **The log score's extra moves come from one behaviour,** answers stated with near-total
  confidence. How far it moves those models is set by the floor, not by the data: anyjevl0gemma431b
  is 144th at a floor of 10⁻², 184th at 10⁻⁶. An index whose ranks depend on an arbitrary constant
  is hard to defend. Brier's bounded penalty doesn't have the problem.
- **What locality buys is small in practice.** It shows up as higher discrimination on ChessBench
  and the intent benchmarks, but together those carry under 2% of the influence even under the log
  score.
- **The board's metrics aren't an alternative.** They reward the very behaviour a proper score
  penalizes, they make Home appliance almost uninformative, and they need an SE floor to fit at all.
- **What would change this:**
  - many more benchmarks with near-equivalent wrong answers (where Brier's dependence on the spread
    over wrong answers matters);
  - or a reason to treat near-certain misses as worse than Brier does: for example, a use where
    stated probabilities multiply across steps.

Either case points to the log score with a 10⁻² floor or the mixture, not the 10⁻⁶ floor.
