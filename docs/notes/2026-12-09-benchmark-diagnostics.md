# Finding benchmark problems with question-level models: research note and plans

2026-12-09. For Jeff and anyone continuing this work. Exploratory; nothing here changes the
pipeline or the page.

The goal is to find problems in the index's benchmarks: wrong answer keys, trap questions, dead
questions, saturation, duplicates, mixed tasks, and contamination. A question-level item response
theory (IRT) model can now be fitted to each benchmark by variational inference (VI). It needed
two fixes: a guessing floor of 1/k, and model capability standardized within each draw. With them, VI
matches the No-U-Turn Sampler (NUTS) on the fitted probabilities of correct answers for all four
calibration benchmarks (correlation 0.992 to 0.9998). The first diagnostic is the share of
questions that weak models get wrong more often than chance. Among the 34 benchmarks the
analyses keep, it is highest for HLE (48%) and PhishNChips (36%). For the next step I recommend judging each question against model
capability estimated from the *other* benchmarks, not fitting more per-benchmark IRT models. That
removes the circularity of judging a benchmark by itself. It also turns each question into a
two-parameter logistic regression, which is fast and exact.

The note covers the data, the models tried and why each one changed, the results so far, the
lessons, and the plan.

## The data: 34 benchmarks, nearly complete binary responses

The analyses leave out the five scored benchmarks that the kit's own index leaves out
(`data/raw/kit/index-0.3.json`, `not_in_index`): SGD/SGD-X, SimpleBench, MMLU, ARC-Easy, and
ARC-Challenge (`scripts/explore_common.py`). `2026-12-09-kit-exclusions.md` covers how the index
handled them. ARC-Challenge is still one of the four benchmarks used to calibrate VI against NUTS
below, as a test of the fitting method.

The responses are `correct` in `data/scores/item_scores.parquet`: 1 if the option with the
highest stated probability is the gold option. The analysis keeps the questions `build_cells`
keeps (answered by at least 95% of the 184 models). These facts shaped the design:

- The scores hold 40 benchmark ids, PhishNChips phishing decisions twice (once as `:noul`).
  ForecastBench has no kept questions, so 39 benchmarks have fits, and the analyses use 34.
- The model by question matrices are nearly full. Before the 95% filter, every benchmark except
  ACOS, GSM8K, and the home appliance simulator is over 99% filled. ACOS samples questions per
  model; its 91,092 kept questions are the ones nearly every model answered. GSM8K is exempt from
  the filter, so its 5,276 questions are about 55% filled.
- Sizes range from GPQA Diamond (196 questions) to ACOS (91,092 questions, 16.8 million
  responses). SATA-Bench is next (15,517 questions, 2.85 million responses).
- Every kept question has a one-hot gold label, so `correct` is defined everywhere. A soft-label
  question would have `correct` null and would be dropped without notice (see plan item 6).

Question-level outputs identify questions, so they stay in `data/explore/irt/` (gitignored) and
are never committed. Per-benchmark summaries can be.

## Models tried, and why each one changed

Each step below fixed a problem that the previous one exposed.

| Step | Model and method | Outcome |
|---|---|---|
| 1 | 2PL, alpha (theta - beta), PyMC and nutpie, SATA-Bench | 48 min for 100 warmup and 100 draws per chain, R-hat 3.9; a usable run would take about 8 h |
| 2 | Same model, NumPyro on a dense masked matrix, GPQA Diamond | VI and NUTS disagreed on scale (mu_b 1.0 against 2.1) |
| 3 | 2PL in slope-intercept form, alpha theta + d | NUTS on GPQA in 16 s, R-hat 1.006; VI close on theta and fitted probabilities |
| 4 | Step 3 with NumPyro NUTS on SATA-Bench | Ran 2 h 40 min without finishing, so I stopped it; NUTS is out for the large benchmarks |
| 5 | Step 3 calibrated on HLE, ARC-Challenge, and BANKING77 | Two posterior modes on HLE; a scale ridge on BANKING77 (theta SD 0.47 under NUTS, 0.94 under VI) |
| 6 | 3PL with floor c = 1/k, theta standardized within each draw | Modes and ridge gone; VI matches NUTS (next section) |

Step 2's disagreement came from questions with alpha near 0, which leave only the product of
alpha and beta determined. The current model, in `scripts/explore_item_irt.py`, is

    P(correct) = c_i + (1 - c_i) sigmoid(alpha_i theta_j + d_i).

Here theta_j is model j's capability on this benchmark (mean 0 and SD 1 within each draw), d_i is
question i's intercept, alpha_i > 0 is its discrimination, and c_i = 1/k_i for a question with
k_i options. The intercepts and log discriminations have centered hierarchical priors, because
each question has about 184 responses.

HLE's two modes were the 2PL's way of fitting a guessing floor it lacked. In one mode, a few
questions became step functions with huge alpha and the rest of theta shifted down. In the
other, almost every question was weakly discriminating. BANKING77's ridge came from theta ~ N(0, 1)
pinning theta's location and scale only through the prior. The two fits agreed on every
prediction while disagreeing on the scale.

## Results: VI is reliable for fitted probabilities

The calibration compares VI with NUTS on the 3PL. VI uses a low-rank-plus-diagonal Gaussian and
20,000 Adam steps; NUTS uses 4 chains of 1,000 warmup and 1,000 draws. "Fitted P" is the
posterior mean probability of a correct answer for every model and question. The residual
checks in the plan depend only on it.

| Benchmark | NUTS R-hat | Fitted P corr. | Mean abs. P diff. | theta corr. | d corr. | alpha corr. | VI / NUTS SD of alpha |
|---|---|---|---|---|---|---|---|
| GPQA Diamond | 1.05 | 0.9994 | 0.005 | 0.9993 | 0.9975 | 0.978 | 0.52 |
| HLE | 1.03 | 0.992 | 0.005 | 0.996 | 0.961 | 0.942 | 0.42 |
| ARC-Challenge | 1.006 | 0.9995 | 0.003 | 0.991 | 0.993 | 0.986 | 0.50 |
| BANKING77 | 1.17 | 0.9998 | 0.002 | 0.9991 | 0.9985 | 0.987 | 0.73 |

Under the 2PL of step 5, the same comparisons gave a fitted-P correlation of 0.945 on HLE and an
alpha correlation of 0.44 on BANKING77. VI still understates the spread of question parameters
(the last column). It also shrinks the intercept hierarchy slightly: sigma_d is 3.40 under VI and
3.75 under NUTS on BANKING77. Question-level intervals from VI are therefore too narrow.
BANKING77's NUTS fit mixed slowly on theta for about a third of the models, with all chains
agreeing on means. I read that as slow mixing near the ceiling, not a model problem.

VI took 7 s (SimpleBench) to 13 min (MMLU) per benchmark, and 34 min for ACOS. In six fits the
evidence lower bound (ELBO) was still rising at the end. Over the last tenth of the run it rose by
more than 40 nats: ACOS (383, out of a total of 1.5 million),
PhishNChips (201), SATA-Bench (59), MMLU (51), PhishNChips:noul (50), and HellaSwag (49).
MMLU is now out of the analyses. They should be refitted with more steps before anyone
reads their questions.

The floor itself is the first diagnostic. `below_floor` is the share of a benchmark's questions
that the weakest quarter of models gets right less often than 1/k, by more than two binomial
standard errors. The 34 benchmarks the analyses keep:

| Benchmark | Questions | Below floor |
|---|---|---|
| HLE | 500 | 0.48 |
| PhishNChips phishing decisions | 6,000 | 0.36 |
| CRUXEval | 570 | 0.28 |
| GSM8K | 5,276 | 0.26 |
| PhishNChips phishing decisions:noul | 2,000 | 0.25 |
| ANLI | 3,200 | 0.20 |
| WinoGrande, NLI4CT, HoVer claim verification | | 0.16 |
| GPQA Diamond, CLadder | | 0.15 |
| Humicroedit | 2,628 | 0.14 |
| VAST, cfcolor, SATA-Bench | | 0.11 |
| MuSR | 752 | 0.10 |
| BBH fixed-option tasks, New Yorker caption matching | | 0.09 |
| Amazon ESCI | 5,000 | 0.07 |
| MMLU-Pro, iSarcasmEval, RAGTruth | | 0.06 |
| ContractNLI | 2,091 | 0.05 |
| ACOS | 91,092 | 0.03 |
| BPoMP, When2Call MCQ, HellaSwag | | 0.02 |
| FinEntity, BFCL | | 0.01 |
| Home appliance simulator, API-Bank, BANKING77, CLINC150+OOS, POP909-CL | | 0 |

A question below the floor is either a trap (a distractor that attracts weak models) or a wrong
key; this table can't tell which. On HLE the floor also costs fit: the 3PL's ELBO is about 3,500
nats below the 2PL's. Both are VI bounds, so this is only a rough comparison of the two models'
evidence.

## What we learned

The right target for calibrating VI here is the fitted probability, not the parameters. Whenever
the model has a ridge, VI and NUTS can disagree on parameters while agreeing on every
prediction, and every check in the plan uses predictions. Pareto-smoothed importance sampling
(PSIS) can't check VI at this dimension. Its Pareto k-hat was between 4 and 90 on every fit, with
an importance-sampling effective sample size of 1. Calibration against NUTS on a few benchmarks
is the only check available.

Identification had to be fixed in the model, not left to the prior. The slope-intercept form
and the within-draw standardization of theta mattered more than any sampler setting.

The model as built hides the most useful flag for finding problems. Discrimination is forced
positive. A question that stronger models get wrong more often, the signature of a wrong key,
therefore shows up only as alpha near 0 plus misfit. The fixed floor does the same to trap
questions. Those constraints suit measuring a benchmark; finding its problems needs them relaxed.

Judging a benchmark by its own questions is circular. If many keys are wrong, or the benchmark
measures something other than decision capability, every question agrees with the others and looks
fine. The earlier factor models already showed benchmark-level problems of this kind. HLE loads on neither of the two factors in `nn2p` (`scripts/explore_domain_factors.py`).

## Plans, in order

1. Fit question regressions on external capability. For each benchmark b, take each model's capability
   estimated from the other benchmarks: the index theta in `data/fits/index.nc`, and the two
   `nn2p` factors. Fit each question as a logistic regression, logit P(correct) = a_i theta_j +
   d_i, with a floor where k is small. With no latent variable there is no ridge, no mode, and
   no VI, so each fit is exact and takes milliseconds, even for SATA-Bench and ACOS. The slope
   a_i can take either sign, so P(a_i < 0) flags suspect keys. Adding factor 2 separates a
   question that measures something else from one that measures nothing. Two cautions apply.
   The index theta already includes b, which matters little with 34 benchmarks; a MAP refit
   without b's cells would remove it. And theta has a posterior SD of about 0.1, which averaging
   over theta draws handles.
2. Run classical item analysis and the same-wrong-option check. Per question, record the
   correlation with the rest score, the share correct, weak models below chance, and exact
   duplicate response patterns. The strongest key-error signal is the top models agreeing on the
   same wrong option. That needs each model's chosen option, which the scoring step computes but
   `item_scores.parquet` doesn't store.
3. Run residual checks on the VI fits. Yen's Q3 blocks find near-duplicates and shared passages.
   The first eigenvalue of the residual correlations, against its posterior predictive range,
   finds mixed tasks. Person fit finds contamination: a model doing far better on a benchmark, or
   on its hard questions, than its capability predicts. These checks use fitted probabilities, which
   the calibration supports.
4. Refit flagged benchmarks with the constraints relaxed: alpha of either sign and a fitted
   floor. Use NUTS where the benchmark is small enough, for calibrated uncertainty on the flags.
5. Refit the five unconverged VI fits among the 34 benchmarks with more steps: ACOS,
   PhishNChips (both), SATA-Bench, and HellaSwag.
6. Guard against soft labels. Make `responses()` count or refuse questions whose `correct` is
   null, so a future soft-label benchmark can't drop out without notice. If soft labels appear,
   use the gold probability of the chosen option as a fractional outcome.

Items 1 to 3 produce one row per benchmark, which can be committed. The row holds the counts of
suspect keys, traps, dead questions, and duplicates, plus saturation, a dimensionality verdict,
and the share explained by general capability against factor 2. They also produce a local list of
flagged questions, which can't be committed.

Out of scope: changes to the index model, its benchmark weights, or the page. Any change these
results suggest needs its own proposal.

## Reproduce

The scripts read `data/scores/` and `data/fits/`, so run them from a checkout that has the data.
The `explore` dependency group (JAX 0.12.1, NumPyro 0.22.0) is outside the pipeline's
`requirements.lock`.

    S="uv run --frozen --group explore python scripts/explore_item_irt.py"
    $S fit --bench "di:ARC-Challenge" --model 3pl --method nuts
    $S fit --bench "di:ARC-Challenge" --model 3pl --method vi
    $S calibrate --bench "di:ARC-Challenge" --model 3pl
    $S fit-all --model 3pl --method vi

Fits from the superseded 2PL of step 5 are kept locally as `data/explore/irt/*_2pl-raw_*`.
