# How many capabilities the index measures, and how good each benchmark is as a test

2026-12-09. For Jeff and anyone continuing the benchmark work. Exploratory; nothing here changes
the pipeline or the page. Follows `2026-12-09-benchmark-diagnostics.md`.

The 39 benchmarks measure two robust capabilities. The first is general knowledge and reasoning;
it is mostly model scale (correlation 0.94 with log parameter count within a developer's size
ladder). The second is a classification and retrieval skill that cuts across the five domains;
it has nothing to do with size and is set by the developer (73% of its variance lies between
organizations), which points to post-training. A third factor exists but rests on six models
and tracks calibration on near-chance benchmarks, so it is a trait, not a capability. Beyond the
shared factors, each benchmark carries a large reliable component of its own. As tests, most
benchmarks are reliable and valid, but four are not: in SGD/SGD-X and HLE, stronger models do
worse on 45% and 30% of questions, and neither benchmark tracks either capability (R^2 of 0.04
and 0.07). Answer audits, in `2026-12-09-benchmark-answer-audits.md`, traced SGD/SGD-X to a build
bug in the published questions and HLE to its adversarial selection. Six more benchmarks are
saturated at the top, and eleven have a second dimension inside them.

Part 1 covers the capabilities, part 2 the benchmarks as tests, and the last section the
limits and next steps. Scripts: `scripts/explore_dimensions.py`,
`scripts/explore_benchmark_tests.py`, and `scripts/explore_model_meta.py`.

## Part 1: two capabilities, a calibration trait, and much benchmark-specific skill

### The data and the score

The analysis uses the model by benchmark matrix of Brier skill against the uniform guess
(`ss_pri`, the score the index uses): 184 models, 39 benchmarks, 7,163 of 7,176 cells observed.
Each benchmark is standardized across models. Each cell's standard error comes from the scoring
step, so each benchmark's reliability is known: it is 0.93 or more for every benchmark except
SimpleBench (0.56, ten questions).

### Three factors pass both tests; two survive the checks

Parallel analysis compares the eigenvalues of the benchmark correlations with those of the same
data with each column shuffled. Cross-validation holds out 20% of the cells at a time and asks
which rank of matrix predicts them best. Both point to three factors:

| Rank | Eigenvalue | Shuffled 95th pct. | Share of variance | Held-out MSE (z units) |
|---|---|---|---|---|
| 1 | 21.1 | 2.1 | 54% | 0.49 |
| 2 | 3.6 | 2.0 | 9% | 0.43 |
| 3 | 2.6 | 1.9 | 7% | 0.38 |
| 4 | 1.6 | 1.8 | 4% | 0.41 |
| 5 | 1.3 | 1.7 | 3% | 0.49 |

Three checks then asked whether each factor is a capability:

1. Curvature. A difficulty artifact appears when easy and hard benchmarks bend differently
   against general skill. Removing a cubic in the first principal component instead of a line
   lowers the second residual eigenvalue from 5.0 to 4.0, well above the shuffled 2.0, so
   curvature explains only a little of factor 2.
2. A few models. Dropping the six models with any factor score beyond 3 SD leaves factors 1 and
   2 intact (the refitted loadings correlate 1.00 and 0.92 with the full fit), but factor 3's
   eigenvalue falls to 1.97 against a shuffled 1.96. Factor 3 rests on those six models.
3. Calibration. Each benchmark score is a Brier score, which mixes discrimination (telling right
   answers from wrong) with calibration. Factor 3's model scores correlate -0.86 with
   miscalibration on its six top benchmarks and only 0.49 with discrimination; factor 1's
   correlate 0.96 with discrimination.

Factor 3 is therefore hedging versus overconfidence on benchmarks where nobody knows the answers:
HLE, SimpleBench, Humicroedit, cfcolor, POP909-CL, and PhishNChips load on it, and tiny models that
hedge (Amber 17M, Nirnaya 0.4B) score high. That is a property of the Brier score on near-chance
benchmarks, not a capability.

### What the two capabilities are

The varimax-rotated loadings with two factors name them. Factor 1 is general knowledge and
reasoning: MMLU (0.96), MMLU-Pro (0.96), ANLI (0.93), NLI4CT (0.91), WinoGrande (0.90), GSM8K,
ARC-Challenge, and GPQA Diamond (0.89). Factor 2 is classification and retrieval: BANKING77
(0.85), ContractNLI (0.84), HoVer (0.77), When2Call (0.76), CLINC150+OOS (0.73), ACOS (0.71),
Amazon ESCI (0.70), and VAST (0.69). Factor 2 isn't a count of answer options: neither factor's
loadings track the median number of options (Spearman -0.05 and 0.08).

The domains don't line up with the capabilities. Knowledge & reasoning is almost all factor 1;
Retrieval & classification is mostly factor 2; Language understanding and Tools & automation
split, with ANLI, NLI4CT, and HellaSwag on factor 1 and ContractNLI, ACOS, VAST, and iSarcasmEval on
factor 2. Within each domain, parallel analysis finds one dimension in Arts, Language, and Tools,
and two in Knowledge and Retrieval; the second in each is carried by the benchmarks that fit no
factor (HLE and SimpleBench; SGD/SGD-X and PhishNChips).

### Each benchmark carries reliable skill of its own

The rank-3 fit predicts held-out cells with a mean squared error of 0.38 in standardized units,
while the cells' own sampling noise is 0.019. Nearly all of the error is reliable variance
specific to each benchmark: at rank 2, about a third (34%) of the average benchmark's variance
across models is neither noise nor shared. The largest specific shares at rank 2 are SGD/SGD-X
(0.93), HLE (0.87), cfcolor (0.75), Humicroedit (0.64), and PhishNChips (0.52 and 0.58). The
smallest are MMLU (0.05), ANLI (0.05), MMLU-Pro (0.06), and NLI4CT (0.08). A benchmark with a large specific
share either measures a distinct skill or measures something other than skill; part 2 separates
the two.

### What the models' traits say about the capabilities

The run files and names give a model's size for 146 of the 184 models and a base family by
inference for 150 (`explore_model_meta.py`): Qwen 3.5 from its size ladder of 0.8 to 35 B
parameters, Gemma 4 from 12, 26 and 31 B or "E4B", and encoders or small sequence-to-sequence
models from names such as Ettin, FLAN-T5, and EmbeddingGemma. These are inferences from names, not
documented training facts.

Factor 1 is scale. Across models it correlates 0.92 with log size, and within an organization's
own size ladder 0.94. The inferred Gemma 4 models (median 31 B) have the highest mean factor 1
score (0.77), and encoders the lowest (-1.69).

Factor 2 is the developer's recipe. It is unrelated to size (r = -0.10 overall and -0.09 within
organizations), and 73% of its variance lies between organizations, so a developer's models sit
at about the same factor 2 level whatever their size. The top scorers are small decoders
fine-tuned for decisions (PKU-KCL Meteor 0.8B and 2B, Adjudex 0.8B, GLiDE 2B, CoCo-Decision 4B),
whose general knowledge is well below average. The bottom are encoders and embedding models
(EmbeddingGemma 2, JEV Ettin 400M, FLAN-T5, Nirnaya 0.4B), with scores 3 to 5 SD below the mean.
Inferred Qwen-based models average 0.29 and inferred Gemma models -0.20. The likely reading is
that factor 2 measures how well post-training maps inputs onto a benchmark's label set, which a
small model can learn and an encoder with a fixed setup can miss; the run files can't confirm
this, because they don't record training data or methods.

Mixture-of-experts (7 models) and multimodal (7) flags are too rare to read.

## Part 2: each benchmark as a test

Each benchmark was judged against the two capabilities estimated *without it*, so no benchmark
is judged against itself. Question-level results use the binary `correct` responses: each
question's correctness was regressed on the two capabilities (a ridge logistic regression), and
the 3PL fits from the earlier note supplied the residual checks. `benchmark_tests.parquet` has the
full table; the question-level flags stay local.

### Four benchmarks don't measure the capabilities

| Benchmark | Questions | Stronger models worse | Flat | R^2 on both capabilities | Residual eigenvalue ratio |
|---|---|---|---|---|---|
| SGD/SGD-X | 2,500 | 45% | 35% | 0.04 | 17.8 |
| HLE | 500 | 30% | 43% | 0.07 | 3.9 |
| SimpleBench | 10 | 20% | 20% | 0.02 | 1.1 |
| cfcolor | 5,000 | 22% | 14% | 0.22 | 7.8 |

"Stronger models worse" counts questions whose slope on general knowledge is below -2 SE with no
positive slope on classification skill: the signature of a wrong key, a misleading question, or
a format that strong models misread. "Flat" counts questions with neither slope beyond 2 SE. The
residual eigenvalue ratio compares the first eigenvalue of the 3PL's residual correlations with
the same from data simulated from the fit; well above 1 means a second dimension inside the
benchmark.

The answer audits (`2026-12-09-benchmark-answer-audits.md`) found a different cause for each:

- SGD/SGD-X: a bug in the DecisionIndex kit shows every question the whole dialogue, though the
  key is for one turn. Strong models answer for the end of the dialogue (NONE) and lose. The
  published 0.3 questions, still used by the 0.4 board, carry the bug; six board models were run
  on corrected questions and aren't comparable on SGD.
- HLE: built correctly, but its questions were chosen to defeat strong models. Every quarter of
  models scores at or below chance, and on questions where strong models agree, they agree on a
  wrong option 93% of the time.
- SimpleBench: ten questions are too few to be a test (split-half 0.67).
- cfcolor and Humicroedit (18% stronger-worse, R^2 0.31): correct keys with a low ceiling. Strong
  models converge on the common judgment and lose where the key is one user's taste or a small
  difference between raters.

### Six benchmarks are saturated at the top

Test information shows where on the general-knowledge scale a benchmark's questions discriminate.
The ratio of information at the 90th percentile of models to the 10th is below 0.1 for ARC-Easy
(0.01), ARC-Challenge (0.03), Home appliance simulator (0.04), BFCL (0.05), HellaSwag (0.05), and
ACOS (0.07). Between 55% and 85% of models score above 95% accuracy on ARC-Challenge, ACOS,
ARC-Easy, Home appliance simulator, and BFCL. These benchmarks separate weak models from the rest
but can't rank the top. MMLU-Pro (0.55), GSM8K (0.93), and HLE (1.9) keep their information at
the top. The ratio isn't meaningful for factor 2 benchmarks such as BANKING77, whose questions
barely load on general knowledge.

### Eleven benchmarks have a second dimension inside

The residual eigenvalue ratio is above 5 for SGD/SGD-X (17.8), PhishNChips:noul (9.3),
Humicroedit (9.1), cfcolor (7.8), RAGTruth (6.4), BPoMP (6.2), SATA-Bench (6.2), PhishNChips
(6.0), API-Bank (5.6), VAST (5.2), and MuSR (5.2). For the multi-part benchmarks (SATA-Bench,
BPoMP, MuSR, API-Bank), this probably reflects subtasks; checking the residual structure against
each benchmark's own task labels would confirm it.

### Smaller problems

- Duplicate response patterns, among questions with at least 10 right and 10 wrong answers:
  CLadder 12% of questions, SATA-Bench 9%, BPoMP 8%, ACOS 5%. These suggest templated
  questions whose variants behave identically, which inflates the benchmark's apparent size.
- Traps, where the weakest quarter of models is below chance while the strongest is above:
  CRUXEval 16%, ANLI 13%, WinoGrande 13%, NLI4CT 11%. For ANLI and WinoGrande this is by design
  (adversarial questions).
- Dead questions, answered right or wrong by more than 99% of models: BANKING77 21%, Amazon ESCI
  18%, BFCL 12%.
- Trade-off questions, where general-knowledge models do worse and classification-skilled
  models better: BANKING77 11%, HoVer and iSarcasmEval 6%.

### Models far above their predicted score

A model scoring more than 3 SD above what the two capabilities predict on one benchmark is a
candidate for training on that benchmark, though a real specialty would look the same. There
are 24 such cells. Two patterns stand out: Dinah-1 on CRUXEval (+6.0 SD, and +3.8 on CLadder),
and all three OneJev 1.6 sizes on MuSR (+3.3 to +3.4), where a whole family is high on one
benchmark. Prumo and DecisionTune 10 are each high on three benchmarks.

### The strongest tests

MMLU, MMLU-Pro, ANLI, BBH, New Yorker caption matching, and WinoGrande have R^2 of 0.84 or more on
the two capabilities, split-half reliability of 0.99 or more, and 5% or fewer questions where
stronger models do worse. NLI4CT fits as well (R^2 0.90) but has 8% such questions and 11%
traps. Among factor 2 benchmarks, ContractNLI (R^2 0.76) and When2Call (0.72) are the cleanest.

## Limits and next steps

These limits apply to every result above:

- The capabilities come from the same cells the benchmarks contribute to. Refitting without each
  benchmark removes its own influence, but the other 38 still define what counts as skill.
- Question-level results use binary correctness; the index uses Brier scores, which add
  calibration. HLE's hedging effect appears only in the Brier score.
- GSM8K's questions are 55% filled (it is exempt from the 95% filter), so its 46% flat questions
  partly reflect sparse data.
- Base family and size come from names; the run files don't record training data or methods.

I recommend these next steps, in this order:

1. Follow the answer audits' next steps: the SGD/SGD-X and HLE decision, a comment on kit issue
   #274, and a Humicroedit grade-gap filter.
2. Check the internal dimensions against each benchmark's task labels (SATA-Bench, BPoMP,
   PhishNChips, RAGTruth).
3. Ask the developers of the flagged models (Dinah-1, OneJev 1.6) whether CRUXEval or MuSR data
   was in training, or test with held-out paraphrases.
4. Collect training metadata from model cards for the 184 models, to test the post-training
   reading of factor 2 directly.
5. Decide whether the index should keep SimpleBench, and whether the saturated benchmarks need
   harder replacements. Those are changes to
   the index and need their own proposal.

## Reproduce

Run from a checkout with `data/` (the research worktree links it):

    uv run --frozen python scripts/explore_model_meta.py
    uv run --frozen python scripts/explore_dimensions.py
    uv run --frozen python scripts/explore_benchmark_tests.py

The last needs the 3PL VI fits in `data/explore/irt/` (`explore_item_irt.py fit-all`). Outputs go
to `data/explore/dims/` and `data/explore/tests/`; the question flags and model outliers stay
local.
