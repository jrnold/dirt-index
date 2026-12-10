# How many capabilities the index measures, and how good each benchmark is as a test

2026-12-09. For Jeff and anyone continuing the benchmark work. Exploratory; nothing here changes
the pipeline or the page. Follows `2026-12-09-benchmark-diagnostics.md`.

The analyses use 34 benchmarks: the index's 39 without the five that the kit's own index leaves
out (SGD/SGD-X, SimpleBench, MMLU, ARC-Easy, and ARC-Challenge; see
`2026-12-09-kit-exclusions.md`). They measure two robust capabilities. The first is general
knowledge and reasoning; it is mostly model scale (correlation 0.95 with log parameter count
within a developer's size ladder). The second is a classification and retrieval skill that cuts
across the five domains; it is unrelated to size, and 71% of its variance lies between
developers, which points to post-training. A weaker third factor is calibration on the
benchmarks whose keys are noisy, and is also set by the developer. Beyond the shared factors,
each benchmark carries a large reliable component of its own. As tests, most benchmarks are
reliable and valid. Three fit poorly: HLE, where stronger models do worse on 27% of questions and
neither capability predicts the score (R^2 0.05), and cfcolor and Humicroedit, whose keys are
noisy. The answer audits (`2026-12-09-benchmark-answer-audits.md`) trace each cause. Five more
benchmarks are saturated at the top, and eleven have a second dimension inside them.

Part 1 covers the capabilities, part 2 the benchmarks as tests, and the last section the limits
and next steps. Scripts: `scripts/explore_dimensions.py`, `scripts/explore_benchmark_tests.py`,
and `scripts/explore_model_meta.py`; the benchmark list is in `scripts/explore_common.py`.

## Part 1: two capabilities, a calibration trait, and much benchmark-specific skill

### The data and the score

The analysis uses the model by benchmark matrix of Brier skill against the uniform guess
(`ss_pri`, the score the index uses): 184 models, 34 benchmarks, 6,243 cells. Each benchmark is
standardized across models. Each cell's standard error comes from the scoring step, so each
benchmark's reliability is known: it is 0.93 or more for every benchmark.

### Three factors pass parallel analysis; two are clearly capabilities

Parallel analysis compares the eigenvalues of the benchmark correlations with those of the same
data with each column shuffled. Cross-validation holds out 20% of the cells at a time and asks
which rank of matrix predicts them best.

| Rank | Eigenvalue | Shuffled 95th pct. | Share of variance | Held-out MSE (z units) |
|---|---|---|---|---|
| 1 | 18.9 | 2.0 | 56% | 0.47 |
| 2 | 3.3 | 1.9 | 10% | 0.41 |
| 3 | 2.2 | 1.8 | 7% | 0.38 |
| 4 | 1.3 | 1.7 | 4% | 0.37 |
| 5 | 0.9 | 1.6 | 3% | 0.43 |

Parallel analysis keeps three factors. Cross-validation is lowest at rank 4, but rank 3 is
within one standard error (0.013), so the data support three.

Three checks then asked whether each factor is a capability:

1. Curvature. A difficulty artifact appears when easy and hard benchmarks bend differently
   against general skill. Removing a cubic in the first principal component instead of a line
   lowers the second residual eigenvalue from 4.0 to 3.8, still well above the shuffled 1.9, so
   curvature explains little of factor 2.
2. A few models. Dropping the seven models with any factor score beyond 3 SD leaves all three
   factors (the refitted loadings correlate 0.99, 0.91, and 0.90 with the full fit), but factor
   3's eigenvalue falls to 1.87 against a shuffled 1.78, just above the line.
3. Calibration. Each benchmark score is a Brier score, which mixes discrimination (telling right
   answers from wrong) with calibration. Factor 3's model scores correlate -0.76 with
   miscalibration on its six top benchmarks and only 0.49 with discrimination; factors 1 and 2
   correlate 0.94 and 0.90 with discrimination.

Factor 3 loads on the benchmarks whose keys are noisy or adversarial: cfcolor (0.73), Humicroedit
(0.67), HLE (0.67), POP909-CL (0.52), and PhishNChips (0.46 and 0.44). On these, a model gains by
hedging, and factor 3 is that calibration. It is a developer trait: all five sizes of
Valen-Decision 1.5 (0.8 B to 27 B parameters) have the highest scores (2.3 to 2.7 SD), 80% of its
variance lies between organizations, and it is unrelated to size. It is a property of how models
state probabilities on these benchmarks, not a capability.

### What the two capabilities are

The varimax-rotated loadings with two factors name them. Factor 1 is general knowledge and
reasoning: MMLU-Pro (0.93), ANLI (0.93), GPQA Diamond (0.90), GSM8K, WinoGrande, and NLI4CT
(0.89), New Yorker caption matching (0.86), and BBH (0.85). Factor 2 is classification and
retrieval: BANKING77 (0.86), ContractNLI (0.85), CLINC150+OOS (0.77), HoVer and When2Call (0.75),
ACOS (0.73), BFCL (0.70), Amazon ESCI (0.69), and VAST (0.67).

The domains don't line up with the capabilities. Knowledge & reasoning is almost all factor 1;
Retrieval & classification is mostly factor 2; Language understanding and Tools & automation
split, with ANLI, NLI4CT, and HellaSwag on factor 1 and ContractNLI, ACOS, VAST, and iSarcasmEval
on factor 2. Within each domain, parallel analysis finds one dimension in Arts, Knowledge,
Language, and Tools, and two in Retrieval.

### Each benchmark carries reliable skill of its own

The rank-3 fit predicts held-out cells with a mean squared error of 0.38 in standardized units,
while the cells' own sampling noise is 0.008. Nearly all of the error is reliable variance
specific to each benchmark: at rank 2, about a third (33%) of the average benchmark's variance
across models is neither noise nor shared. The largest specific shares at rank 2 are HLE (0.91),
cfcolor (0.74), Humicroedit (0.63), PhishNChips (0.55 and 0.49), and POP909-CL (0.52). The
smallest are ANLI (0.04), MMLU-Pro (0.09), and GPQA Diamond, New Yorker caption matching,
WinoGrande, and NLI4CT (0.10). A benchmark with a large specific share either measures a
distinct skill or measures something other than skill; part 2 separates the two.

### What the models' traits say about the capabilities

The run files and names give a model's size for 146 of the 184 models and a base family by
inference for 150 (`explore_model_meta.py`): Qwen 3.5 from its size ladder of 0.8 to 35 B
parameters, Gemma 4 from 12, 26 and 31 B or "E4B", and encoders or small sequence-to-sequence
models from names such as Ettin, FLAN-T5, and EmbeddingGemma. These are inferences from names, not
documented training facts.

Factor 1 is scale. Across models it correlates 0.91 with log size, and within an organization's
own size ladder 0.95. The inferred Gemma 4 models (median 31 B) have the highest mean factor 1
score (0.77), and encoders the lowest (-1.56).

Factor 2 is the developer's recipe. It is unrelated to size (r = -0.03 overall and -0.01 within
organizations), and 71% of its variance lies between organizations, so a developer's models sit
at about the same factor 2 level whatever their size. The top scorers are small decoders
fine-tuned for decisions (Crivo-1B, PKU-KCL Meteor 2B and 0.8B, CoCo-Decision 4B, Saina Helm 0.8B,
Adjudex 0.8B), whose general knowledge is well below average. The bottom are encoders and
embedding models (EmbeddingGemma 2, Nirnaya 0.4B, JEV Ettin 400M, FLAN-T5), with scores 3 to 5.5
SD below the mean. Inferred Qwen-based models average 0.27 and inferred Gemma models -0.12. The
likely reading is that factor 2 measures how well post-training maps inputs onto a benchmark's
label set, which a small model can learn and an encoder with a fixed setup can miss; the run
files can't confirm this, because they don't record training data or methods.

Mixture-of-experts (7 models) and multimodal (7) flags are too rare to read.

## Part 2: each benchmark as a test

Each benchmark was judged against the two capabilities estimated *without it*, so no benchmark
is judged against itself. Question-level results use the binary `correct` responses: each
question's correctness was regressed on the two capabilities (a ridge logistic regression), and
the 3PL fits from the earlier note supplied the residual checks. `benchmark_tests.parquet` has the
full table; the question-level flags stay local.

### Three benchmarks fit poorly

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

### Five benchmarks are saturated at the top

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

### Eleven benchmarks have a second dimension inside

The residual eigenvalue ratio is above 5 for PhishNChips:noul (9.4), Humicroedit (9.0), cfcolor
(7.8), SATA-Bench (6.3), RAGTruth (6.3), BPoMP (6.2), PhishNChips (6.0), API-Bank (5.6), MuSR
(5.2), VAST (5.1), and CLadder (5.1). For the multi-part benchmarks (SATA-Bench, BPoMP, MuSR,
API-Bank, CLadder), this probably reflects subtasks; checking the residual structure against each
benchmark's own task labels would confirm it.

### Smaller problems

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

### Models far above their predicted score

A model scoring more than 3 SD above what the two capabilities predict on one benchmark is a
candidate for training on that benchmark, though a real specialty would look the same. There
are 21 such cells. Two patterns stand out: Dinah-1 on CRUXEval (+6.2 SD, and +3.8 on CLadder),
and all three OneJev 1.6 sizes on MuSR (+3.3 to +3.5), where a whole family is high on one
benchmark. Dinah-1, Prumo, and DecisionTune 10 are each high on three benchmarks.

### The strongest tests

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
- Base family and size come from names; the run files don't record training data or methods.

I recommend these next steps, in this order:

1. Follow the answer audits' next steps: the HLE decision, a comment on kit issue #274 about SGD,
   and a Humicroedit grade-gap filter.
2. Check the internal dimensions against each benchmark's task labels (SATA-Bench, BPoMP,
   PhishNChips, RAGTruth, CLadder).
3. Ask the developers of the flagged models (Dinah-1, OneJev 1.6) whether CRUXEval or MuSR data
   was in training, or test with held-out paraphrases.
4. Collect training metadata from model cards for the 184 models, to test the post-training
   reading of factor 2 and the developer reading of factor 3 directly.
5. Decide whether the saturated benchmarks need harder replacements. That is a change to the
   index and needs its own proposal.

## Reproduce

Run from the research worktree, with `data/` linked from the main checkout:

    uv run --frozen python scripts/explore_model_meta.py
    uv run --frozen python scripts/explore_dimensions.py
    uv run --frozen python scripts/explore_benchmark_tests.py

The last needs the 3PL VI fits in `data/explore/irt/` (`explore_item_irt.py fit-all`). Outputs go
to `data/explore/dims/` and `data/explore/tests/`; the question flags and model outliers stay
local.
