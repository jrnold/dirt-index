# Changelog

Changes to the DIRT Index: the benchmarks, the method, and so the scores and ranks. Versions are
alpha (0.x): any version may change scores and ranks.

## 0.3 (2026-12-11)

Scores and ranks are unchanged from 0.2: the fits are the same, and only names change.

### Dataset (breaking)

- The latent trait is called capability, not skill:
  - In `models`: `skill` is now `capability`, and `skill_sd` is now `capability_sd`.
  - The `skill_draws` table is now `capability_draws`, and its `skill` column is `capability`.
  - Brier skill keeps its name: `brier_skill`, `brier_skill_se`, `median_brier_skill` and
    `base_rate_skill` are unchanged.

### Code

- The package `skill_index` is now `dirt`, and `skill_index_experimental` is now
  `dirt_experimental`. The project is `dirt-index`, matching the repository.

## 0.2 (2026-12-09)

### Benchmarks

- The index now uses 34 of the 39 benchmarks in the Jev Decision Index 0.3 public suite (was 39):
  the ones the Decision Index's own index uses. Left out, as the kit's `index-0.3.json` leaves
  them out (`not_in_index`):
  - **SGD/SGD-X.** The kit's SGD builder gave every question one shared, growing dialogue list,
    so each question showed the whole dialogue, including the turns after the one asked about.
    The kit fixed it on 2026-10-13 (commit `2d7791c`, PR #165), but the published 0.3 questions
    were frozen with the bug, and our suite rebuild deliberately keeps it to match the published
    hashes. The run files confirm it: for 177 of the 183 models whose records carry an input
    hash, every question from the same dialogue had the same hash.
    - The bug doesn't make SGD easier for every model. Strong models answer about the end of the
      dialogue, mostly NONE, and score 0.21 to 0.32 on questions that aren't about the last turn;
      weak models score about 0.5.
    - Six board models were run on the corrected questions (AInvest Decision 27B, EmbeddingGemma
      2 System-One, Model, ModeM, ModeS and NTele Hybrid 27B). Their SGD scores, 0.60 to 0.82
      against a field mean of 0.44, can't be compared with everyone else's.
    - 166 dialogues give identical inputs with different answer keys.
  - **MMLU, ARC-Easy, ARC-Challenge and SimpleBench.** Not in the kit's index; the kit gives no
    reason.
  - RouterBench, also listed there, was never scored here (it has a custom scorer).
- Benchmark families: 33 (was 36). Only the two PhishNChips benchmarks share a source now.
- Cells: 6,243 (was 7,163). Models: 184 (unchanged).
- The excluded benchmarks are still scored (`data/scores/`); `EXCLUDED_BENCHMARKS` in
  `src/dirt/board.py` keeps them out of the cells and so out of the fit.

### Effect on scores and ranks

- **Ranks barely move.** Spearman correlation with the 0.1 ranks is 0.99; the median model moves
  5 places, and none moves more than 17 (PKU-KCL-Meteor-2B, up from 129 to 112). The top seven are
  unchanged, in the same order.
- **Scores rise.** The median index is 2.2 points higher, because the scale is re-anchored (0 at a
  uniform guess, 50 at Jev 1.14) on a different set of benchmarks. Compare scores within a
  version, not across versions.
- **Intervals widen a little**: the median 90% interval is 1.6 points wider, with fewer benchmarks.
- **Influence shifts from knowledge to language.** The most influential benchmarks are now NLI4CT
  (15%), ANLI (14%) and WinoGrande (10%); in 0.1, ARC-Easy and ARC-Challenge were two of the top
  three. By domain: language understanding 42%, knowledge and reasoning 36% (was 60%), arts and
  human taste 11%, tools and automation 8%, retrieval and classification 3%. The effective number
  of equally informative benchmarks is unchanged at 12.5 (was 12.6).
- **Validation.**
  - Spearman correlation with the board's private Full score falls to 0.946 (90% interval 0.925
    to 0.959), from 0.968. A plain average of accuracy on the knowledge and reasoning benchmarks
    still agrees more (0.970, from 0.982). The kit's own recipe on the same runs is unchanged at
    0.911.
  - On held-out benchmark families, the index's ranking improves to 0.708, from 0.663. It still
    trails the plain average of Brier skill (0.723), but by less: −0.015 (−0.028 to −0.000), from
    −0.033. On held-out domains it improves to 0.705, from 0.630, level with the averages.
  - Simulated coverage of the 90% intervals: 90% of true index values (was 91%) and 91% of true
    ranks (was 93%).
- **Page:** the low-influence list now has HLE, ACOS and BANKING77 (influence 0.05% or less), and
  the front-page chart's default benchmarks are NLI4CT, ANLI, WinoGrande, MMLU-Pro and GPQA
  Diamond.

## 0.1 (2026-12-01)

First alpha: 39 benchmarks, 184 models, a two-parameter logistic IRT model on Brier scores, with
the index anchored at 0 for a uniform guess and 50 for Jev 1.14.
