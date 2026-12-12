# Is each benchmark a valid test? A per-benchmark check, run on five benchmarks

2026-12-10. For Jeff and anyone continuing this work. Exploratory; nothing here changes the
pipeline or the page.

**Bottom line.** A per-benchmark validity check (`scripts/explore_benchmark_validity.py`) now
asks four questions of a benchmark: are its models behaving, are its questions sound, does it
measure one thing, and does its score track the capability the other 33 benchmarks measure. On
the five benchmarks run so far:

| Benchmark | Measures the index's capability? | Dimensions | Main problems |
|---|---|---|---|
| GPQA Diamond | Yes (r 0.89; 0.92 corrected for noise) | One main, a weak second | Floor: separates nothing below the median model |
| BBH | Mostly (0.79) | Two: the shuffled-objects and web-of-lies tasks form their own capability | 95 reversed questions, 420 traps |
| HellaSwag | Partly (0.65) | One main, a second | Saturated: no information about the top models |
| PhishNChips | Little (0.35) | Two: the second is a bias to call emails phishing | Five valen models score 100%; 16 models call >90% of emails legitimate |
| SATA-Bench | Partly (0.54) | Two: the second is a bias to answer "yes, this option applies" | 742 reversed questions; tiny models far above their general capability |

The check itself was tested by planting known problems in GPQA Diamond. It catches broken and
leaked models and real second dimensions, and passes data with one dimension. It catches only 4
to 5 of 10 planted wrong answer keys, and its item-misfit flag is not usable yet (it flags a
third of all questions).

## What changed first

- **prumo is out** of every exploratory analysis (`explore_common.DROPPED_MODELS`). Its run is a
  rule engine (`decision_index_engine:DecisionEngine`, under a millisecond per question): exactly
  uniform probabilities on 25 of the 34 benchmarks and hand-written rules on the rest (100% on
  CRUXEval). The published index still includes it.
- **A robust question-level IRT model** (`explore_item_irt.py --robust`, outputs in
  `data/explore/irt_robust/`). The old fits standardized model capability θ by its mean and SD, so a
  few models at chance on a benchmark nearly every other model aces set the scale. On HellaSwag
  nirnaya04b (a 0.4B model with nearly flat probabilities and a strong position bias) sat at
  θ = −9.5 and squeezed the other 182 models into an SD of 0.11; the question slopes α grew to
  compensate, and running VI three times longer (60,000 steps) only made it worse (median α 6 →
  35). The robust model gives θ a Student-t(4) prior, centers it on the median and scales it by
  the IQR, and fixes the spread of log α at 1. Against the old fits:

  | Benchmark | ELBO still rising (last 10% of steps), old → new | Median α | Max α | θ rank correlation with old |
  |---|---|---|---|---|
  | HellaSwag | 49 → 32 | 6.1 → 2.6 | 24 → 31 | 0.999 |
  | PhishNChips | 201 → 23 | 23 → 1.2 | 4,206 → 35 | 0.976 |
  | PhishNChips:noul | 50 → 10 | 12.4 → 0.8 | 2,228 → 46 | 0.997 |
  | SATA-Bench | 59 → 55 | 8.3 → 1.2 | 157 → 37 | 0.996 |
  | ACOS | 383 → 281 | 5.4 → 1.3 | 6 → 52 | 0.989 |

  ACOS (91,092 questions) is still far from converged after 20,000 steps; it is not used below.

  Model rankings barely move; the collapsed models now sit far out (nirnaya04b at −20 on
  HellaSwag) without squeezing everyone else. The old 20,000-step fits are restored in
  `data/explore/irt/` (DVC); the 60,000-step refits are kept in `data/explore/irt_refit/fits/`.

## The check

For benchmark b, everything is judged against **general capability**: the one-capability index model
fitted to the cells of the other 33 benchmarks (about 2 minutes with nutpie, no divergences), so
a benchmark is never judged by itself. Question-level responses are `correct` (the top stated
probability is on the gold option).

1. **Models.** Exactly uniform probabilities; accuracy that depends on where the gold answer
   sits (position bias: the spread of accuracy across gold positions); person fit lz from the
   3PL (very negative: a pattern the model can't describe, such as missing easy questions and
   getting hard ones); and the gap between the model's θ on b and what its general capability
   predicts (a cubic fit, scaled by the median absolute deviation of the gaps).
2. **Questions.** Each question regressed on general capability: *reversed* if its slope is
   below −3 SE (stronger models do worse: a wrong key or a trick question); the strongest tenth
   of models scoring 20 points below the weakest tenth; a *trap* (weakest quarter below chance,
   strongest above it); 3PL misfit; *dead* (over 99% or under 1% correct); and duplicate response
   patterns.
3. **Dimensions.** The top eigenvalues of the standardized 3PL residual correlations against 20
   data sets simulated from the fit; the held-out log likelihood of a two-dimension 3PL against
   one dimension, on 10% of responses; the explained common variance (ECV) of the two-dimension
   slopes; and how much of the second dimension the subtasks explain.
4. **Score against capability.** Spearman of the benchmark's skill score (the index's input)
   with its own θ; θ against general capability, beside the ceiling the two reliabilities set
   (√(rel_b × rel_general)), and the correlation corrected for that noise; test information
   where models at the 10th, 50th and 90th percentile of general capability sit; and how far the
   index ranks move when b is dropped.

### Does the check work? Planted problems in GPQA Diamond

Ten wrong answer keys (5% of questions), a model that guesses, and a weak model that saw half the
answers were planted, and the 3PL refitted. Separately, data were simulated from the fitted
one-dimension model and from one with a real second dimension on half the questions.

| Check | Planted caught | Flagged among the real questions |
|---|---|---|
| Reversed slope | 4 of 10 | 5.4% |
| Strongest tenth below weakest tenth | 3 of 10 | 7.5% |
| 3PL misfit | 5 of 10 | 31% |
| Trap | 0 of 10 | 4.8% |

- **Models: both caught.** The guesser by its gap (−4.6), the leaked model by person fit
  (lz −8.9). One real model was flagged (nirnaya04b, for position bias).
- **Dimensions: right both ways.** One-dimension data: no residual eigenvalue above the simulated
  95th percentile, and the two-dimension model loses on held-out data (−12, SE 4). Two-dimension
  data: the first residual eigenvalue is 0.035 against 0.022, and two dimensions win (+33, SE 8).
  ECV barely moves (0.97 against 0.94), so it says little alone.
- **Wrong keys: weak.** GPQA Diamond is hard (43% correct, chance 25%), so a wrong key looks much
  like a very hard question: weak and strong models both land near chance. Easier benchmarks
  should do better; this needs testing.
- **Misfit: not usable as a flag.** It flags 31% of real questions. Part of that is real misfit
  (16% of GPQA questions have weak models below the 1/k floor the 3PL assumes), and part is that
  it tests the fit on the data it was fitted to. Until it is calibrated by refitting simulated
  data, read it as a ranking.
- **lz is a ranking, not a test.** Many models have lz above +4, which shouldn't happen if lz were
  standard normal; it is computed on the data the fit used. Very negative values still single out
  odd models.

## GPQA Diamond: valid, but blind below the median

196 questions, 183 models, 43% correct, split-half reliability 0.94.

- **Capability.** θ correlates 0.89 with general capability; corrected for noise, 0.92. The
  skill score tracks θ (Spearman 0.91). It measures what the index measures.
- **Information.** The test information is 100 at the median model and above, but 9 at the
  10th percentile: below the middle, models are all near chance and GPQA tells them apart poorly.
- **Questions.** 11 reversed, 15 with the strongest tenth below the weakest, 13 traps, none dead
  or duplicated. Planting showed that about 5% of real questions get flagged as reversed, so 11
  (5.6%) is no evidence of wrong keys beyond that.
- **Dimensions.** Two dimensions fit better on held-out responses (+39, SE 8), and the residuals
  have more structure than the one-dimension model implies, but ECV is 0.90: one main dimension
  with a weak second.
- **Models.** None flagged except nirnaya04b (accuracy varies 0.67 across gold positions).
- **Index.** Dropping it moves no model more than 6 ranks.

## BBH: valid overall, with a second capability in four tasks

5,507 questions in 23 tasks, 72% correct, split-half 0.9997.

- **Capability.** θ against general capability: 0.79 (corrected 0.80). The skill score tracks θ
  (0.98).
- **Dimensions: two.** Two dimensions win on held-out responses by a wide margin (+1,807, SE 62),
  ECV 0.82. The tasks explain 45% of the second dimension. At one end are the three *tracking
  shuffled objects* tasks (about 50% correct) and *web of lies*; at the other *ruin names*,
  *penguins in a table*, *reasoning about colored objects* and *navigate*. Tracking a state
  through a sequence of steps is a different capability from the rest of BBH.
- **Questions.** 95 reversed (1.7%), 127 with the strongest tenth below the weakest, 420 traps
  (7.6%), 8 dead, 19 in duplicate patterns. The trap rate is the highest of the five; which tasks
  they sit in is the next thing to look at (`data/explore/validity/BBH_fixed-option_tasks_questions.parquet`).
- **Models.** Far below their general capability: crivo17m (gap −17.7), embeddinggemma2systemone,
  nirnaya04b and crivo32mv2. Above it: wyat1800m, veraspark, amber17m, amber32m, modes (gaps 4 to
  5). Poor person fit: pkukclmeteor08b and pkukclmeteor2b (lz −21 and −18) and glide04b (−19).
  Position spread is not meaningful on BBH, whose tasks mix answer sets (True/False, yes/no, up
  to 18 options).

## HellaSwag: saturated; partly measures something else

10,042 questions, 86% correct, split-half 0.9997.

- **Capability.** θ against general capability only 0.65 (corrected 0.66), though the skill score
  tracks θ (0.99).
- **Information: the top is blind.** The test information is about 1,400 to 1,700 at the 10th and
  50th percentile of general capability, and 42 at the 90th. HellaSwag separates weak models from
  the rest and says almost nothing about strong ones. That ceiling is a large part of why it
  correlates weakly with general capability.
- **Dimensions.** Two dimensions win (+1,785, SE 57), ECV 0.87. The second isn't tied to the gold
  position; HellaSwag has no subtasks to explain it.
- **Questions.** 66 dead, 173 traps (1.7%), 18 reversed, 35 with the strongest tenth below the
  weakest, 15 in duplicate patterns.
- **Models.** nirnaya04b (θ −20, position bias 0.86) and embeddinggemma2systemone (31% correct)
  are far below their general capability; veraspark and decisiontune10 are 4 to 5 MADs above
  it. HellaSwag is old and widely trained on, so these are candidates for contamination. Worst
  person fit: purplemistmini20 (lz −46).

## PhishNChips phishing decisions: measures something other than the index

6,000 questions (2,000 emails, three questions each), 78% correct, split-half 0.9993.

- **Capability.** θ against general capability only 0.35 (corrected 0.36); the skill score
  against general capability 0.57. It is the least related to the index's capability of the five.
- **Dimensions: two, and the second is a bias.** Two dimensions win by the widest margin (+2,846,
  SE 77) and the first residual eigenvalue is 4.7 times the simulated one. The second dimension
  separates phishing emails from legitimate ones (mean slope +0.47 against −1.14), not the three
  question types (0.1% of its variance). It measures how readily a model calls an email phishing.
  16 models call more than 90% of emails legitimate (or "click") and 29 more than 80%; at 50/50
  gold labels that gives them about 50% accuracy.
- **Models.** Five valen models (valen1508b, valen159b, valen1527b, valen152b, valen154b) score
  100% on all 6,000 questions, with general capability from −0.5 to 1.5 (gaps 24 to 34). That is
  the strongest contamination signal in the five benchmarks, and it is what drove the third
  factor in the three-factor index model. At the other end, jevettin400m, embeddinggemma2systemone
  and crivo32mv2 sit at θ −80 to −97 (about 50% correct).
- **Questions.** 634 traps (11%), 2,178 misfit (36%, see the caveat above), 21 reversed, 29 in
  duplicate response patterns.
  36% of questions have weak models below chance, the second highest of the 34 benchmarks.

## SATA-Bench

15,517 questions, 81% correct, split-half 0.9996. Each question is one option of a select-all
question ("does this option apply?", gold "no" for 62%), so the questions come in groups of up to
16 about one stem.

- **Capability.** θ against general capability 0.54 (corrected 0.55); the skill score against
  general capability 0.75.
- **Dimensions: two, and the second is a bias.** The strongest second dimension of the five: the
  first residual eigenvalue is 0.148 against 0.029 simulated, and two dimensions win by +5,708
  (SE 100), ECV 0.84. As on PhishNChips, it splits the questions by gold label (mean slope −0.62
  where the answer is "no", +1.04 where it is "yes"), not by option position (0.9% of its
  variance). It measures how readily a model says an option applies.
- **Questions.** 742 reversed (4.8%, the highest rate of the five), 938 with the strongest tenth
  below the weakest, 689 traps, 289 dead, 1,399 in duplicate response patterns (9%). With binary
  questions grouped by stem, some of the duplicates and reversals may be options of the same
  question; that is the next thing to check.
- **Models.** Far below general capability: crivo17m (gap −41) and the crivo, nirnaya04b,
  embeddinggemma2systemone and pick150mv5 group, most of which give the same answer to nearly
  every option (accuracy spread across gold labels 0.67 to 0.96). Far above it: a group of tiny
  models, wyat1800m (gap 18), d1omni600m, amber17m, amber32m, mola68m, mola150m, vllm-sr d3-edge,
  at 65% to 76% correct with general capability near the bottom. The same amber and wyat models
  are above their general capability on PhishNChips and BBH. They look like small classifiers
  that do well on yes/no decisions and poorly elsewhere, which fits the second, classification
  factor of the two-factor index model rather than a problem with SATA-Bench.

## Limits

- The 3PL's fitted probabilities are posterior means from VI, and the residual and misfit
  simulations don't refit, so those tests are approximate. The held-out two-dimension comparison
  doesn't have that problem and is the one to trust for dimensionality.
- With about 183 models, a weak second dimension can't be detected; "no second dimension found"
  is not the same as one dimension.
- Dropping one benchmark barely moves the one-capability index (no model more than 6 ranks for any of
  the five). That says the index is robust to any single benchmark, not that each one is fine.
- General capability is the one-capability model. The two-factor model (nn2p) found a second,
  retrieval and classification capability; a benchmark that loads on it would look weakly valid
  here.

## Next

1. Calibrate the misfit and lz checks by refitting simulated data, and test wrong-key detection
   on an easier benchmark.
2. Run the remaining 29 benchmarks (each needs a robust IRT fit, minutes to an hour for ACOS, and
   a general fit without it, about 2 minutes).
3. Decide what to do about the valen models on PhishNChips and the label-biased models: they are
   model problems, not benchmark problems, but they shape what PhishNChips measures.
4. Look at the BBH traps and reversed questions by task.

## Reproduce

    S="uv run --frozen --group explore python"
    $S scripts/explore_item_irt.py fit --bench "di:GPQA Diamond" --model 3pl --method vi --robust
    $S scripts/explore_benchmark_validity.py general
    $S scripts/explore_benchmark_validity.py general --bench "di:GPQA Diamond"
    $S scripts/explore_benchmark_validity.py run --bench "di:GPQA Diamond"
    $S scripts/explore_benchmark_validity.py planted --bench "di:GPQA Diamond"

Outputs are in `data/explore/validity/` (local: they identify questions and models).
