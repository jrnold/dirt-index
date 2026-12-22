# Adding BRIGHT, ToolRet, ChessBench and Habermas (JRN-700)

**Decision:** the four enter the index as Brier scores built for their labels, from the
probabilities the models stated. Six ways of scoring them give the same capability (correlation
at least 0.9996 with the index without them); the Brier family is the one that is proper and
keeps one scoring rule across the index. Index 0.4 has 38 benchmarks.

Why proper scores and not the benchmarks' own metrics, in general and for these four:
`2026-12-14-proper-scores-vs-task-losses.md`.

Code: `src/dirt/scoring/custom.py` (units, labels, losses), stage `score-custom`, and each
benchmark's scoring method in `scoring.toml` (`src/dirt/scoring/methods.py`; this note predates it
and calls the method the loss family, which was one `custom.loss` for all four). Comparison: `src/dirt_experimental/custom_benchmarks.py`, stages `custom-*` in
`experimental/dvc.yaml`, outputs in `data/experimental/custom_benchmarks/`.

## What each benchmark asks and what the models return

| Benchmark | Unit | Model returns | Label | Kit's score |
|---|---|---|---|---|
| BRIGHT | query, 32 candidates | P(relevant) per candidate, each a separate yes/no question | positives only: in the qrels or unjudged | nDCG@10 |
| ToolRet | query, 27 to 128 candidates (chunks combined) | same | same | nDCG@10 |
| ChessBench | position, all legal moves (median 32) | distribution over moves | tied best moves (one in 94%) | accuracy, ties accepted |
| Habermas Machine | group, 2 to 5 statements | distribution over statements | 5 people's rankings; lowest summed rank wins | accuracy, ties accepted |

Units and exclusions match the kit's: 220 BRIGHT and 685 ToolRet queries are left, the board's
request counts. The kit drops 87 BRIGHT and 328 ToolRet rows as longer than almost every context
window, and drops the sibling chunks of a dropped ToolRet query. That settles the count gap the
issue left open (250 and 888 answerable queries in the suite).

Coverage: every model's run file has these benchmarks except one partial ChessBench run
(`di__d1omni600m`, 560 positions, a thin cell that is dropped). The issue's "34 models" was wrong.

## The losses

Each is a mean loss per cell with the uniform guess's value alongside, put on a y in [0, 1]
(lower better) so the index model fits it unchanged.

- **brier.** Retrieval: candidates are taken as independent with the stated odds; given that k are
  relevant, candidate j's implied probability of being one of them is
  pi_j = o_j e_{k-1}(o without j) / e_k(o) (sums to k). Loss sum_j (pi_j - r_j)^2 / k, on [0, 2];
  for k = 1 it is the categorical Brier score. ChessBench: Brier against an even share of the
  tied best moves. Habermas: Brier against q_boot, the share of 4,000 resampled five-person panels
  in which each statement has the lowest summed rank. y = loss / 2.
- **log.** Retrieval: -log P(the relevant set is exactly R | k) under the same odds (conditional
  Bernoulli). ChessBench: -log of the probability on the best moves. Habermas: cross-entropy
  against q_boot. y = 1 - exp(-mean loss), one minus the geometric mean probability on the
  outcome.
- **kit.** 1 - the kit's metric. Reproduces the board: median absolute difference 0.0002
  (BRIGHT, ToolRet), 0.00004 (Habermas), 0 (ChessBench).
- **kit_c.** Retrieval nDCG@10 with the ideal ranking over the relevant candidates only.
- **brier_oh, log_oh.** Habermas against the kit's one winner (ties split) instead of q_boot.

The retrieval brier and log score one forecast, the one the stated P(relevant) imply given k,
with two scoring rules. A first retrieval Brier normalized the raw P(relevant) over the query
instead; it disagreed with the log loss (Spearman 0.73 across models on ToolRet) and tracked
capability worse (0.54 against 0.80). It has no derivation from the stated probabilities and was
dropped.

## Results

Cell level (Spearman across models):

<!-- generated:custom_benchmarks/cells -->
|  | BRIGHT | ToolRet | ChessBench | Habermas Machine |
|---|---|---|---|---|
| brier with capability (index without the four) | 0.82 | 0.82 | 0.45 | 0.44 |
| log with capability | 0.81 | 0.80 | 0.49 | 0.42 |
| kit with capability | 0.83 | 0.82 | 0.68 | 0.60 |
| brier with log | 0.96 | 0.98 | 0.94 | 1.00 |
| brier with kit | 0.95 | 0.95 | 0.74 | 0.87 |
| split-half reliability, brier | 0.98 | 0.99 | 1.00 | 1.00 |
<!-- /generated -->

Fits (stages `custom-fit@*`; 4 chains x 1,000 draws; every index fit has 0 divergences and R-hat
at most 1.007). Information shares are the four's and their area's; coverage is of 90% predictive
intervals on the held-out cells of the four (the other 652 cells are covered 0.91 in every
variant). The brier variant is the one chosen. Every check is in
`experimental/summaries/custom_benchmarks/summary.md`, which these tables are generated from
(rerun on the 0.4 cells as released, after #11):

<!-- generated:custom_benchmarks/variants -->
| Variant | Capability r with none | Largest rank move | Top 10 kept | BRIGHT | ToolRet | ChessBench | Habermas Machine | Retrieval & classification | Coverage, the four (87 cells) |
|---|---|---|---|---|---|---|---|---|---|
| brier | 0.9996 | 7 | 10 | 2.9% | 1.8% | 0.27% | 0.21% | 5.9% | 0.90 |
| log | 0.9996 | 7 | 10 | 2.6% | 1.6% | 0.43% | 0.17% | 5.7% | 0.90 |
| brier_oh | 0.9996 | 7 | 10 | 2.9% | 1.8% | 0.27% | 0.28% | 5.9% | 0.90 |
| log_oh | 0.9996 | 7 | 10 | 2.6% | 1.6% | 0.43% | 0.27% | 5.7% | 0.90 |
| kit | 0.9992 | 9 | 10 | 2.7% | 1.9% | 1.7% | 0.53% | 5.8% | 0.91 |
| kit_c | 0.9992 | 9 | 10 | 3.2% | 1.8% | 1.7% | 0.52% | 6.2% | 0.90 |
<!-- /generated -->

Every variant keeps the same top 10. The main build with brier (`dvc repro`, index 0.4) passes the
issue's checks: 0 divergences, R-hat 1.007, min bulk ESS 1,030, every PSIS-LOO Pareto k below
0.5, 90% predictive coverage 0.912 on 739 held-out cells, and in 20 simulated data sets 90%
intervals cover the true capability 0.900, the index 0.914 and the rank 0.919 of the time. Against
0.3 the index correlates 0.9997, no model moves more than 2.0 index points or 7 ranks, and the top
10 is unchanged.

The index without the four has Retrieval & classification at 3.1% (BRIGHT is the only one of the
four there; the board puts ToolRet under Tools & automation); the board weights it 20%.

## What the families measure

- **ChessBench.** Models pick an accepted best move 21% of the time (median; chance 8%) but
  spread their probability thinly: the median top probability is 0.24. Brier and log track
  accuracy (Spearman 0.75 and 0.78) and not sharpness (0.15 and 0.03), so they still measure
  knowing the best move, and also charge for spreading probability over wrong moves. Accuracy
  tracks capability better (0.68 against 0.45): models good elsewhere tend to name the right move
  without putting much probability on it. The kit's metric gives ChessBench six times the
  information because it ignores that; it is improper, so it isn't used.
- **Habermas.** The five-person panel is a noisy label. Against q_boot, perfect knowledge of the
  panel's population scores Brier skill 0.52 at most; the median model scores 0.06. The kit's
  one-winner label treats the panel as certain. The two give the same model order (Spearman
  0.99) and the same index; q_boot is the label that doesn't count panel noise as model error.
- **Retrieval.** Models differ a lot in their overall P(relevant): the mean on unjudged
  candidates runs 0.07 to 0.34 (10th to 90th percentile), and is weakly against capability.
  Positive-only labels can't say which level is right, and the set-based losses ignore it.
  The kit's nDCG@10 puts every gold document in its ideal ranking, including those its own
  retriever left out of the candidates, which no model can rank: BRIGHT scores about 0.2 lower
  for it. kit_c drops that, with the same model order (0.996).

## Calibration

Each model's out-of-fold recalibrated score uses score.py's five folds and proper.py's prior. For
ChessBench and Habermas the map is proper.py's temperature, p~ ∝ p^b, fitted against q. For
retrieval it is a slope on logit P(relevant), fitted by the conditional likelihood given k; a
shift multiplies every odds by one factor and cancels given k, so it is not identified, and an
ordinary logistic fit would read unjudged candidates as irrelevant. The proper losses are rescored
with the recalibrated probabilities, and per cell dscn = (y_u - y_r) / y_u and mcbn = (y - y_r) / y_u,
so ss = dscn - mcbn and the page's calibration cost (s - mcbn c) uses y_r exactly. No floor for the
label's spread is subtracted, as ss has none; the kit losses get no terms (a map doesn't change a
ranking or a top pick).

| | BRIGHT | ToolRet | ChessBench | Habermas |
|---|---|---|---|---|
| median fitted map (b; below 1 overconfident) | 0.99 | 1.07 | 0.64 | 0.63 |
| median skill | 0.22 | 0.40 | 0.011 | 0.062 |
| median discrimination | 0.23 | 0.42 | 0.034 | 0.103 |
| median miscalibration (90th percentile) | 0.009 (0.06) | 0.007 (0.05) | 0.010 (0.10) | 0.019 (0.19) |

The other benchmarks: median miscalibration 0.012 (90th percentile 0.17). ChessBench's low skill
is low discrimination, not miscalibration: even recalibrated, the median model is barely better
than a uniform guess over the legal moves. A quarter of the retrieval cells have slightly negative
miscalibration, the cross-fitting noise of a model already close to calibrated. The index fit
reads none of this; its draws are identical with and without these terms.

## Limits

- Unjudged retrieval candidates count as not relevant in every family, as they do in nDCG. A
  model that finds a relevant but unlabelled document is charged for it.
- The retrieval losses ignore the overall level of P(relevant); a positive-unlabelled score with
  a label rate fitted per benchmark could score it relative to other models, under the
  assumption that labels are a random sample of relevant candidates. Not done.
