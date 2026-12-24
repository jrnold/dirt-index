# Experimental investigations

Generated from `experimental/experiments.yaml` and `experimental/summaries/` by
`python -m dirt_experimental.summary register` (stage `summaries-readme`); do not edit.
None of this is part of the index or the page. How the summaries work:
`src/dirt_experimental/summary.py`.

| Investigation | Issue | Status | Checks | Verdict | Summary | Note |
|---|---|---|---|---|---|---|
| **log_scores**: Should the index use the log score, and with which floor? | JRN-720 | done | 40 of 41 pass | No: keep Brier. The ranking holds (r 0.96 to 0.99), but how far near-certain misses move a model depends on the floor; if log is ever used, take a 10⁻² floor or the mixture. | [summary](summaries/log_scores/summary.md) | [2026-12-14-board-metrics-and-log-scores](../docs/notes/2026-12-14-board-metrics-and-log-scores.md) |
| **board_metrics**: How does the index change when each benchmark is scored with the Decision Index's own metric? | JRN-719 | done | 9 of 9 pass | Little (r 0.98, top 10 keeps 9), but the metrics reward confident wrong answers, make Home appliance almost uninformative and need an SE floor to fit; not an alternative to Brier. | [summary](summaries/board_metrics/summary.md) | [2026-12-14-board-metrics-and-log-scores](../docs/notes/2026-12-14-board-metrics-and-log-scores.md) |
| **custom_benchmarks**: How should BRIGHT, ToolRet, ChessBench and Habermas Machine be scored in the index? | JRN-700 | done | 50 of 50 pass | As Brier scores built for their labels (index 0.4); six ways of scoring them give the same capability (r ≥ 0.9992 with the index without them). | [summary](summaries/custom_benchmarks/summary.md) | [2026-12-13-custom-benchmarks](../docs/notes/2026-12-13-custom-benchmarks.md) |
| **dimensions**: How many capabilities do the benchmarks measure? |  | done | 0 of 1 pass | Two robust capabilities (general knowledge and reasoning; classification and retrieval), a weaker third that is calibration, and a large reliable component specific to each benchmark. | [summary](summaries/dimensions/summary.md) | [2026-12-09-index-capabilities](../docs/notes/2026-12-09-index-capabilities.md) |
| **domain_factors**: Does an index model with domain-specific capability or K factors predict held-out cells better? |  | done | 19 of 43 pass | Provisional: every richer model beats one capability on held-out elpd, bifactor_r and nn3p most, but most of these fits fail the convergence checks (the bifactors worst), and they predate the 38-benchmark cells. No decision recorded on changing the index. | [summary](summaries/domain_factors/summary.md) | [2026-12-09-index-capabilities](../docs/notes/2026-12-09-index-capabilities.md) |
| **kit_exclusions**: How did index v0.1 weight the benchmarks the Decision Index leaves out of its index? |  | archived | none | The IRT model gave SGD and SimpleBench almost no weight; dropping all five moves ranks modestly (Spearman 0.988), through MMLU and ARC. Index 0.2 dropped them to match the kit. | [summary](summaries/kit_exclusions/summary.md) | [2026-12-09-kit-exclusions](../docs/notes/2026-12-09-kit-exclusions.md) |
| **scorecard**: Can each benchmark rank the strongest models, and are its questions sound? |  | done | 5 of 5 pass | Mostly not: on 37 of 38 benchmarks the smallest detectable difference between neighbours in the top 20 exceeds the median gap, and the benchmarks that order the top best track capability least. Read precision and validity together. | [summary](summaries/scorecard/summary.md) | [2026-12-15-benchmark-scorecard](../docs/notes/2026-12-15-benchmark-scorecard.md) |
| **ceiling**: Does letting each benchmark's curve level off before a perfect score predict better? |  | done | 2 of 8 pass | Yes on held-out cells (+28.7 elpd, SE 8.6), with the capability ranking unchanged, but the full fit did not converge where the data can't pin the plateau down. Fix those plateaus or tighten their prior and refit before relying on it. | [summary](summaries/ceiling/summary.md) | [2026-12-16-benchmark-ceiling](../docs/notes/2026-12-16-benchmark-ceiling.md) |
| **coverage_bands**: Do the index's prediction intervals undercover at very low and very high scores? | JRN-692 | done | 2 of 6 pass | Mostly an artifact of banding cells by their outcome: a correct model would show nearly the same. The real failure is by capability: 90% intervals cover 86% for the bottom third of models and 96% for the top third. That supports a noise multiplier per model (JRN-693). | [summary](summaries/coverage_bands/summary.md) | [2026-12-23-coverage-by-band](../docs/notes/2026-12-23-coverage-by-band.md) |

Code, stages and outputs:

- **log_scores**: `src/dirt_experimental/log_scores.py`; stages `log-*`; outputs `data/experimental/log_scores/`.
- **board_metrics**: `src/dirt_experimental/board_metrics.py`; stages `board-*`; outputs `data/experimental/board_metrics/`.
- **custom_benchmarks**: `src/dirt_experimental/custom_benchmarks.py`; stages `custom-*`; outputs `data/experimental/custom_benchmarks/`.
- **dimensions**: `src/dirt_experimental/dimensions.py, src/dirt_experimental/model_meta.py`; stages `model-meta`, `dimensions`; outputs `data/experimental/dimensions/, data/experimental/model_meta/`.
- **domain_factors**: `src/dirt_experimental/domain_factors.py`; stages `fit-holdout@*`, `fit-index@*`, `compare-*`; outputs `data/experimental/domain_factors/`.
- **kit_exclusions**: `src/dirt_experimental/kit_exclusions.py`; stages none (archived outputs); outputs `data/experimental/archive/kit_exclusions/`.
- **scorecard**: `src/dirt_experimental/scorecard.py`; stages `scorecard`; outputs `data/experimental/scorecard/`.
- **ceiling**: `src/dirt_experimental/ceiling.py`; stages `ceiling-fit@*`, `ceiling-compare`; outputs `data/experimental/ceiling/`.
- **coverage_bands**: `src/dirt_experimental/coverage_bands.py`; stages `coverage-bands`; outputs `data/experimental/coverage_bands/`.
