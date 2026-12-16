# A ceiling for each benchmark: the index model as a benchmark-level 4PL

2026-12-16. Exploratory; nothing here changes the index or the page. Code:
`src/dirt_experimental/ceiling.py`, stages `ceiling-fit@{index,holdout}` and `ceiling-compare`
in `experimental/dvc.yaml`; outputs in `data/experimental/ceiling/`.

**Bottom line.** Letting each benchmark's curve level off before a perfect score predicts held-out
cells clearly better than the index model (+28.7 elpd on 739 held-out cells, SE 8.6) and leaves
the capability ranking unchanged (Spearman 1.00; 19 of the top 20 shared). But the level it finds
is not the most a model can score. On 11 of the 24 benchmarks where the data pin it down, the
best observed model is above it. It is better read as a **capability plateau**: the score beyond
which general capability stops buying more on that benchmark. Where the curve is flat (cfcolor,
Humicroedit, Habermas Machine, HLE, ChessBench, GPQA Diamond), the data can't tell a low plateau
from a flat curve, and the chains disagree.

## The model

The index curve with a floor on the scaled Brier score:

    mu_jb = F_b + (1 - F_b) sigmoid(c_b - alpha_b theta_j),   F_b = (C_b / W_MAX) phi_b,

so a benchmark's plateau in Brier skill is 100 (1 - phi_b). logit phi_b is pooled across
benchmarks (m ~ N(logit 0.08, 1.5), s ~ HalfNormal(1.5)). Everything else is the index model. The
holdout fit uses the main holdout's mask, so the comparison is against `data/fits/holdout.nc`
directly.

## Results

- **Fit.** +28.7 elpd (SE 8.6), about 3.4 SE. The largest gains are on WinoGrande (+4.6), ANLI
  (+4.4), RAGTruth (+3.6), CRUXEval (+3.4), NLI4CT (+3.4) and API-Bank (+3.1); the largest loss is
  Humicroedit (−1.6).
- **Slopes were bent by the missing plateau.** With a plateau, slopes are 2 to 6 times steeper
  on the benchmarks that have one: ToolRet 0.19 to 1.14, RAGTruth 0.29 to 1.60, SATA-Bench 0.37 to
  1.49, When2Call 0.40 to 2.19, BFCL 0.80 to 2.43. The index model read curves that rise and then
  level off as shallow curves.
- **Plateaus the data pin down** (the posterior is at least 80% narrower than the prior): near 100
  for GSM8K, CRUXEval, CLadder, BPoMP, ACOS and the home appliance simulator; 87 to 97 for
  FinEntity, BBH, WinoGrande, HellaSwag, CLINC150+OOS and BFCL; and 34 to 80 for BRIGHT, ToolRet,
  Amazon ESCI, ANLI, SATA-Bench, RAGTruth, NLI4CT, MMLU-Pro, ContractNLI, When2Call, API-Bank and
  New Yorker caption matching.
- **Best models above the plateau.** On BRIGHT (plateau 34, best 66), ToolRet (48, 68), SATA-Bench
  (64, 83), When2Call (77, 87) and seven others, the best model scores beyond what capability
  predicts for any model. Those benchmarks reward something besides general capability at the
  top, as the scorecard's "tracks capability" column and the validity check suggested for
  SATA-Bench.
- **Not identified.** cfcolor, Humicroedit, Habermas Machine, HLE and ChessBench have nearly
  flat curves, so the plateau trades off against the slope: on cfcolor one chain puts the plateau
  at 21 with a steeper slope, another at 94 with a flat one. GPQA Diamond's plateau lies beyond
  all the data. The cells can't settle the question that motivated the model for cfcolor and
  Humicroedit; an estimate of key noise (option 2: hand review, turned into a fixed plateau) can.

## Sampling

The full fit didn't converge for the unidentified benchmarks: R-hat up to 1.34 and bulk ESS
about 9 on cfcolor, GPQA Diamond, ChessBench and HLE, and 27 divergences, all in one chain.
Their plateau and slope estimates above should not be read. The holdout fit's capabilities
mixed well (R-hat at most 1.005), with benchmark parameters up to 1.18, so the elpd comparison
rests on predictions that are stable even where single parameters aren't. Before relying on
this model, fix the plateau for the unidentified benchmarks (from key noise, or at 0) or give
logit phi a tighter prior, and refit.
