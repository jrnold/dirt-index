# Changelog

Changes to the DIRT Index: the benchmarks, the method, and so the scores and ranks. Versions are
alpha (0.x): any version may change scores and ranks.

## 0.5 (2026-12-25)

### Models

- The index lists 295 models (was 184). 105 joined the Decision Index board after 0.4 and have a
  public run file that matches the board's scores (`data/raw/runs_new.csv`), and we ran six more
  through OpenRouter: Jev 1.16, GPT-6 Luna Decisions, Gemini Decision 2, Microsoft Decision 1.1,
  Liquid D1.3 Ultra and Solar Decide. The page marks them all
  "new". All but Jev 1.16 are missing from the board, so they have no Full score. Questions a provider
  rejected or a model refused are left out. Gemini has 35 of the 38 benchmarks: Google's API
  rejects Humicroedit, GPQA Diamond and ACOS. Solar Decide has 33: its API takes at most 26 options
  per question, which rules out BANKING77, API-Bank, CLINC150+OOS, POP909-CL and ChessBench.
- 16 of 0.4's models have left the board; they stay listed, with the details the board last had
  for them (`data/raw/left_board.csv`). The board snapshot is now revision `c6b3e4ab` (2026-12-21).
- LP-Decision-4B is left out: its public file scores 88% on GSM8K and the board has 73%, so it
  isn't the run the board graded.
- Several new models score far better on the public suite, which the index uses, than on the
  board's private tests. lg-decision-4B is 2nd on the index and 181st of the 290 with a private
  Full score, and five Starlord models answer 63% to 84% of HLE correctly, where the best fitted
  model answers 43%. The index can't tell capability from training on public questions.
- The page marks a model "rank gap" when it ranks at least 50 places higher here than by Full
  score, among the listed models. 13 models have the mark, 3 of them from the fit. It changes no
  score or rank, and it can't flag a model near the top of both lists.

### Method

- The benchmark curves are frozen at the 0.4 fit (184 models, the 16 that left included). A new
  model gets a capability from its own scores on those curves, one draw per posterior draw, with
  the fit's likelihood and a N(0, 1) prior (`scripts/fit_new.py`). So no fitted model's index
  changed; only ranks did. Jev 1.14 is still the reference at 50.
- The Methodology tab explains the frozen curves: what is frozen, how a new model is placed and what
  freezing costs.
- The Methodology tab now says which questions count and how missing answers are handled, and that
  the 90% intervals cover too little for weak models and too much for strong ones.
- New models are scored on exactly the questions the 0.4 cells use, whatever they answered.
- Spearman with the board's private Full score is 93.4% over the 290 models with one (94.4% over 0.4's 184).

### Method checks

- Fitted models put through the new scoring path reproduce their 0.4 cells to 2e-14, and placed on
  the frozen curves they land within 0.0075 of their fitted capability (median posterior SD 0.10),
  with a median ratio of posterior SDs of 1.01.
- About 0.14% of 0.4's resampling refits sit in a worse local mode for some model. The new models'
  resampling intervals use the best mode.

- 90% intervals for single scores cover 86% for the bottom third of models by capability and 96%
  for the top third (leave-one-out, on the 0.4 fit), because each benchmark has one noise term for
  all models. Undercoverage at very low and very high scores is mostly an effect of grouping scores
  by their outcome (JRN-692, `docs/notes/2026-12-23-coverage-by-band.md`).

### Dataset

- `models` gains `in_fit`, whether the model helped set the curves; `on_board`, whether the board
  still lists it; and `full_score_rank` and `rank_gap`, its rank by Full score and how many places
  higher the index ranks it. `cells` has 11,182 rows, `index_draws` 1,485,000 and
  `capability_draws` 1,188,000. The benchmark tables' curve columns are
  unchanged; `n_models` and `median_brier_skill` cover the listed models.

### Code

- Stages `runs-new`, `cells-new` and `fit-new`; the `fit` stage is frozen. `scripts/listing.py`
  decides which models are listed.
- `scripts/run_new_local_models.py` runs hosted models on OpenRouter under a spending cap.

## 0.4 (2026-12-15)

### Benchmarks

- The index now uses 38 benchmarks (was 34): BRIGHT, ToolRet, ChessBench and Habermas Machine are
  added, so it covers every benchmark in the Decision Index's own 0.3 index. The kit scores these
  four with its own scorers (nDCG@10 and accuracy), which a Brier score against one label would
  misread, so they were left out before. Each now gets a Brier score built for its labels, from
  the probabilities the model stated (`src/dirt/scoring/custom.py`):
  - **BRIGHT and ToolRet.** A question is a query (the kit's chunks combined; the queries the kit
    drops as too long for most context windows are dropped too: 220 and 685 queries remain, the
    board's request counts). Labels mark known-relevant candidates only. Taking the stated
    P(relevant) as independent, and given how many candidates are relevant, each candidate has an
    implied probability of being one of them; the Brier score compares these with the relevant
    ones, divided by their number. This scores how the probabilities separate relevant
    candidates from the rest, not their overall level, which positive-only labels can't check.
  - **ChessBench.** Brier score against an even share of the tied best moves (one move in 94% of
    positions).
  - **Habermas Machine.** Brier score against the share of resampled five-person panels in which
    each statement has the lowest summed rank, rather than the one panel's winner.
- Retrieval & classification carries 5.9% of the information about capability (was 3.1%), all
  of the gain from BRIGHT, against the board's 20% weight. Tools & automation, with
  ToolRet, carries 9.9% (was 8.1%). ChessBench (0.3%) and Habermas Machine (0.2%) add little:
  models spread their probabilities thinly over 30-odd chess moves, and five-person panels are a
  noisy label.
- Scores barely move: the index correlates 0.9997 with 0.3, no model's index moves more than 2.0
  points, the median model moves one rank and the largest move is seven, and the top 10 are
  unchanged.
- The four benchmarks have recalibrated scores, so they count toward the calibration cost and
  resolution index: a temperature map for ChessBench and Habermas Machine, as for the other choice
  benchmarks, and for BRIGHT and ToolRet a slope on logit P(relevant), fitted by the same
  conditional likelihood the score uses (a shift is not identified from positive-only labels).
  Median fitted maps: temperature 0.64 (ChessBench) and 0.63 (Habermas), so most models are
  overconfident there; slope 0.99 (BRIGHT) and 1.07 (ToolRet). Miscalibration costs the median
  model 1 to 2% of the uniform guess's score on the four, about as on the other benchmarks; on
  ChessBench the problem is discrimination (median 0.03), not calibration. The median calibration
  cost rises from 2.0 to 2.3 index points. The fit is unchanged (identical draws).

### Dataset

- `cells` has 6,975 rows (was 6,243), `benchmarks` 38 and `benchmark_draws` 152,000, with the
  four new benchmarks; `index_draws` has 930,000 (was 818,400). The columns are unchanged.
- `accuracy` in `cells` is empty for BRIGHT and ToolRet, which have no single correct answer.

### Method checks

- Six ways of scoring the four benchmarks were fitted and compared
  (`src/dirt_experimental/custom_benchmarks.py`, stages `custom-*` in `experimental/dvc.yaml`):
  Brier, log loss, and the kit's metrics, with variants. All give the same capability within
  0.9996. The kit's metrics give ChessBench about six times the information because accuracy
  ignores how thinly models spread their probability over 30-odd legal moves; they are improper,
  so they aren't used. The log loss gives the same results as the Brier score, which keeps one
  scoring rule across the index.
- The kit-style scores reproduce the board's to a median difference under 0.0003 on all four. The
  kit's nDCG@10 counts every gold document in its ideal ranking, including those its own
  retriever left out of the candidates, which no model can rank; this lowers BRIGHT by about 0.2.

### Code

- New stage `score-custom` writes `data/scores_custom/` (answer keys: never distributed).
- Each benchmark chooses its scoring method in `scoring.toml`: a default (`brier`) and overrides by
  benchmark id. `src/dirt/scoring/methods.py` lists the methods (brier and log for every
  benchmark; brier_oh, log_oh, kit and kit_c for the four above) and the kinds of benchmark each
  can score, and `cells` refuses a method a benchmark can't take. It replaces the parameter
  `custom.loss`. `data/scores/item_scores.parquet` now holds every method's scores per question
  (`s_brier`, `s_log`, ...). With the default the cells, and so the index, are unchanged.
- Cells scored with the kit method no longer fail on a duplicate column (it hit the experimental
  kit variants only).
- `scripts/fit.py` and `scripts/holdout_check.py` take `--cells` for a cells directory, and
  `dirt.model.load` takes the uniform-guess table's path.
- Tests: `uv run pytest` (`tests/test_custom.py`).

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
