# How index v0.1 handled the benchmarks Decision Index leaves out

2026-12-09. For Jeff and anyone deciding which benchmarks the index should keep. Exploratory;
nothing here changes the pipeline or the page. Follows
`2026-12-09-benchmark-answer-audits.md`.

The kit's 0.3 recipe leaves six benchmarks out of Decision Index's own index, and our v0.1 index
scored five of them: SGD/SGD-X, SimpleBench, MMLU, ARC-Easy, and ARC-Challenge. The IRT model
handled them well without being told. It gave SGD/SGD-X and SimpleBench almost no weight, so
dropping SGD moves no model more than one rank. It used ARC-Easy and ARC-Challenge, which are
saturated at the top, mainly to separate the weaker models, and MMLU evenly across the range.
Dropping all five changes the ranking modestly (Spearman 0.988, mean move 6.7 ranks), and the
change comes from MMLU and ARC, which carried a third of the information about capability. Whether to
keep those three is a choice about matching the kit, not about data quality: none of them has a
problem in the earlier diagnostics.

## The kit's list

`data/raw/kit/index-0.3.json` (`not_in_index`) lists six benchmarks. Its board still shows their
scores.

| Kit entry | Kit's reason | In index v0.1? |
|---|---|---|
| RouterBench | "the prompt reveals that GPT-4 is the best route, so the top models all pick GPT-4" | No: our scoring skips its custom scorer |
| SGD | "build bug, pending re-run": every row has the whole dialogue | Yes; the `fix/remove-sgd` branch removes it |
| MMLU | None given | Yes |
| ARC-Easy | None given | Yes |
| ARC-Challenge | None given | Yes |
| SimpleBench | None given | Yes |

## How the model weighted them

A benchmark's influence on capability estimates is its share of the Fisher information about capability:
the sum over its cells of the squared slope of the expected score with respect to capability, divided
by the cell's variance (sampling error plus benchmark noise τ_b). The shares below come from the
fitted index (`data/fits/index.nc`) at the posterior means, overall and within the weakest,
middle, and strongest thirds of models. The last column is the capability at which a benchmark's
expected score is halfway from the uniform guess to perfect; capability is standardized, so 0 is the
average model.

| Benchmark | Overall | Weakest third | Middle third | Strongest third | Slope α_b | Halfway capability |
|---|---|---|---|---|---|---|
| ARC-Challenge | 11.5% | 15.4% | 8.4% | 4.2% | 1.30 | -0.42 |
| ARC-Easy | 11.0% | 17.2% | 4.8% | 1.7% | 1.66 | -0.99 |
| MMLU | 10.3% | 9.5% | 11.6% | 11.0% | 0.70 | 0.96 |
| SimpleBench | 0.0% | 0.0% | 0.0% | 0.0% | 0.07 | 34 |
| SGD/SGD-X | 0.0% | 0.0% | 0.0% | 0.0% | 0.04 | 55 |
| All five | 32.8% | 42.1% | 24.7% | 17.0% | | |

For comparison, HLE, which the kit keeps, also gets 0.0% (α_b of 0.005).

**SGD/SGD-X and SimpleBench were ignored.** Their slopes are near zero, so their scores carry no
information about capability, and SGD's benchmark noise is among the largest (0.71 of the
uniform-guess score). The model in effect dropped them. The SGD build bug, and the six models run
on corrected SGD questions, therefore had no effect on v0.1 capability estimates.
The two were flat for different reasons: SGD's questions were broken by the build bug, while
SimpleBench's scores were out of range for most models.

**ARC-Easy and ARC-Challenge measured the weak models.** Most models are near their ceiling, but
their steep slopes and low halfway points make them informative where models still fail: they
carry 33% of the information among the weakest third of models and 6% among the strongest third.
A plain average of chance-corrected scores, as the kit uses, can't do this; it gives a saturated
benchmark the same weight everywhere, where it mostly compresses the top.

**MMLU measured across the range,** with about 10% of the information in each third.

## What dropping them changes

Posterior-mode refits on all 184 models, compared with a posterior-mode fit of the full data
(which matches the posterior means at r = 0.999):

| Refit | Spearman with full | Mean rank move | Largest rank move | Top-20 overlap | Largest capability change (SD) |
|---|---|---|---|---|---|
| Drop SGD/SGD-X | 1.000 | 0.04 | 1 | 20 of 20 | 0.003 |
| Drop all five | 0.988 | 6.7 | 22 | 17 of 20 | 0.54 |

Dropping all five moves models about equally in each third (mean moves 6.7, 7.5, and 6.0 ranks
from weakest to strongest); 14 models move 15 ranks or more. Because SGD and SimpleBench carry no
weight, the whole change comes from MMLU and the two ARC benchmarks.

## Limits

- Information shares are at the posterior means and ignore posterior uncertainty in α_b and τ_b.
- The refits use the posterior mode, not full sampling. The full-data mode and the posterior
  means agree at r = 0.999, so the comparison is between like fits, but small changes such as
  the SGD refit's are within optimizer tolerance.
- The kit gives no reason for leaving out MMLU, ARC-Easy, ARC-Challenge, or SimpleBench.
  Saturation, contamination of widely used benchmarks, or overlap with MMLU-Pro and other
  knowledge benchmarks are plausible, but none is documented.

## Next steps

1. Decide whether the index follows the kit's list. Dropping SGD/SGD-X and SimpleBench costs
   nothing. Dropping MMLU and the ARC pair loses a third of the information, most of it about
   the weaker models, and needs its own proposal.
2. If the ARC pair goes, check what replaces their information among weak models. The next most
   informative there are NLI4CT (9.5%), MMLU-Pro (7.4%), ANLI (7.3%), and HellaSwag (6.3%).

## Reproduce

This needs the v0.1 index (39 benchmarks), which the cells and fit no longer have, so it can't be
rerun on the current data. The code is `dirt_experimental.kit_exclusions`: it reads
`data/fits/index.nc` and `data/cells/`, runs three posterior-mode refits (a few minutes), and
writes per-benchmark and per-refit aggregates and the refit capability estimates. The outputs it made
are archived in DVC at `data/experimental/archive/kit_exclusions/`.
