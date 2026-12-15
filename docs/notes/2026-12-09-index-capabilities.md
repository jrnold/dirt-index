# How many capabilities the index measures

2026-12-09. For Jeff and anyone continuing the index research. Exploratory; nothing here changes
the pipeline or the page. Split from the earlier capabilities-and-benchmark-tests note; the
benchmark-as-test half is `2026-12-09-benchmark-tests.md` on `research/benchmark-checks`.

The analyses use 34 benchmarks: the index's 39 without the five that the kit's own index leaves
out (SGD/SGD-X, SimpleBench, MMLU, ARC-Easy, and ARC-Challenge; see
`2026-12-09-kit-exclusions.md`). They measure two robust capabilities. The first is general
knowledge and reasoning; it is mostly model scale (correlation 0.95 with log parameter count
within a developer's size ladder). The second is a classification and retrieval capability that cuts
across the five domains; it is unrelated to size, and 71% of its variance lies between
developers, which points to post-training. A weaker third factor is calibration on the
benchmarks whose keys are noisy, and is also set by the developer. Beyond the shared factors,
each benchmark carries a large reliable component of its own.

Code: `dirt_experimental.dimensions` and `.model_meta`; the index models with
domain-specific capability or K factors are in `.domain_factors`. The benchmark list is in `.cells`.

## The data and the score

The analysis uses the model by benchmark matrix of Brier skill against the uniform guess
(`ss_pri`, the score the index uses): 184 models, 34 benchmarks, 6,243 cells. Each benchmark is
standardized across models. Each cell's standard error comes from the scoring step, so each
benchmark's reliability is known: it is 0.93 or more for every benchmark.

## Three factors pass parallel analysis; two are clearly capabilities

Parallel analysis compares the eigenvalues of the benchmark correlations with those of the same
data with each column shuffled. Cross-validation holds out 20% of the cells at a time and asks
which rank of matrix predicts them best.

<!-- generated:dimensions/ranks -->
| Rank | Eigenvalue | Shuffled 95th pct. | Share of variance | Held-out MSE (z units) |
|---|---|---|---|---|
| 1 | 18.9 | 2.1 | 55% | 0.48 |
| 2 | 3.3 | 1.9 | 10% | 0.42 |
| 3 | 2.2 | 1.8 | 6% | 0.38 |
| 4 | 1.3 | 1.7 | 4% | 0.39 |
| 5 | 1.0 | 1.6 | 3% | 0.54 |
<!-- /generated -->

Parallel analysis keeps three factors, and cross-validation is lowest at rank 3 (rank 4 is within
one standard error, 0.014), so the data support three. The table is generated from
`experimental/summaries/dimensions/summary.md`; the stage outputs it reads were rebuilt after this
note was first written (the earlier run had cross-validation lowest at rank 4) and are from the
34-benchmark cells of index 0.3.

Three checks then asked whether each factor is a capability:

1. Curvature. A difficulty artifact appears when easy and hard benchmarks bend differently
   against general capability. Removing a cubic in the first principal component instead of a line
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

## What the two capabilities are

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

## Each benchmark measures a reliable capability of its own

The rank-3 fit predicts held-out cells with a mean squared error of 0.38 in standardized units,
while the cells' own sampling noise is 0.008. Nearly all of the error is reliable variance
specific to each benchmark: at rank 2, about a third (33%) of the average benchmark's variance
across models is neither noise nor shared. The largest specific shares at rank 2 are HLE (0.91),
cfcolor (0.74), Humicroedit (0.63), PhishNChips (0.55 and 0.49), and POP909-CL (0.52). The
smallest are ANLI (0.04), MMLU-Pro (0.09), and GPQA Diamond, New Yorker caption matching,
WinoGrande, and NLI4CT (0.10). A benchmark with a large specific share either measures a
distinct capability or measures something other than capability; part 2 separates the two.

## What the models' traits say about the capabilities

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

## Limits and next steps

- The factors come from the model by benchmark matrix of skill scores, which the index itself
  is fit to; they say what the benchmarks share, not what the benchmarks should measure.
- Base family and size come from names; the run files don't record training data or methods.

Next: collect training metadata from model cards for the 184 models, to test the post-training
reading of factor 2 and the developer reading of factor 3 directly.

## Reproduce

These are experimental stages (`experimental/dvc.yaml`, code in `src/dirt_experimental`):

    cd experimental
    dvc repro -s model-meta && dvc repro -s dimensions

Outputs go to `data/experimental/dimensions/` and `data/experimental/model_meta/` (DVC).
