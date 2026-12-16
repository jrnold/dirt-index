# Answer audits of four benchmarks where stronger models do worse

2026-12-09. For Jeff and anyone deciding which benchmarks the index should keep. Exploratory;
nothing here changes the pipeline or the page. Follows
`2026-12-09-benchmark-tests.md`, which flagged these four benchmarks. SGD/SGD-X is
one of the five benchmarks the kit's own index leaves out, so the other analyses now exclude it
(`2026-12-09-kit-exclusions.md`); its audit stays here as the record of why.

Each of the four has a different cause, and only one is a bug. SGD/SGD-X can't be answered as
posed: a bug in the DecisionIndex kit shows every question the whole dialogue, though the key
is for one turn, and the published 0.3 questions, still used by the live 0.4 board, carry it.
Six board models were run on corrected questions, so their SGD scores aren't comparable with
the rest. HLE is built correctly, but its questions were chosen to defeat strong models, and
every group of models here scores at or below chance. cfcolor and Humicroedit are correct but
noisy: their keys are one person's taste and small differences between a few raters, so strong
models lose on the questions where the key departs from common judgment. I recommend dropping
SGD/SGD-X, as the kit already does, and HLE from the index, keeping cfcolor, and keeping
Humicroedit, perhaps only its pairs with larger grade gaps.

| Benchmark | Questions | Cause | Keys | Recommendation |
|---|---|---|---|---|
| SGD/SGD-X | 2,500 | Build bug: the whole dialogue is shown | Right, for a turn the question doesn't name | Drop (the kit already does), or wait for a corrected edition |
| HLE | 500 | Questions selected to defeat strong models | Not checkable here | Drop |
| cfcolor | 5,000 | One user's taste | Right, noisy | Keep |
| Humicroedit | 2,628 | Small rating differences | Right, noisy | Keep, perhaps with a gap filter |

## How the checks work

The scoring step computes each model's chosen option but doesn't store it, so
`scripts/explore_choices.py` reads it back from the run files: for every model and question, the
option with the highest stated probability. Models are split into quarters by general knowledge
(factor 1 in the index-capabilities note, from the 34 benchmarks it analyzes). Each check reads the kit's code that builds the questions,
then compares the keys with what the strongest and weakest quarters choose. The question text,
keys, and choices stay local in `data/explore/`.

## SGD/SGD-X: a build bug makes the questions unanswerable

### What the questions ask

Each question shows a service dialogue and its schema, and asks for the intent active for that
service, or NONE: "Using the dialogue history and service schema in state, choose the active
intent for this service. ... Do not use future turns or hidden labels." The key is SGD's label
for one user turn. Despite the name, the suite has no SGD-X questions: the kit's catalog says
"SGD-X and freeform slot extraction are not yet evaluated", and all 2,500 questions come from the
original SGD test dialogues.

### Every question shows the whole dialogue

The kit's builder appended each turn to one history list and stored a reference to that list in
every row, so when the dialogue finished, every row held all of it. In 2,296 of the 2,500
questions the dialogue runs past the labeled turn, and nothing tells the model which turn is
meant. In 166 dialogues, two or more questions have identical inputs and different keys, so at
most one of each set can be answered right.

### Strong models answer for the end of the dialogue

Most dialogues end with the user saying goodbye, when no intent is active. Strong models choose
NONE on 71% of questions; the key is NONE on 7%. Weak models seldom choose NONE.

| Labeled turn | Questions | Key is NONE | Strongest quarter chooses NONE | Strongest quarter accuracy | Weakest quarter accuracy |
|---|---|---|---|---|---|
| First user turn | 233 | 0% | 83% | 0.25 | 0.42 |
| A middle turn | 2,063 | 3% | 71% | 0.37 | 0.52 |
| Last user turn | 204 | 50% | 59% | 0.57 | 0.52 |

That is why, when the capabilities analysis still included SGD, stronger models did worse on 45%
of its questions and it had the largest benchmark-specific share (0.93).

### The board runs it this way

The kit fixed the builder on 2026-10-13 (commit 2d7791c, "SGD builder: copy the dialogue history
per row", PR #165). The published 0.3 questions had already been frozen, and the 0.4 board, live
since 2026-10-20, kept them: its README says "In the public suite (what this kit runs): nothing
changed. The 0.4 board takes the public 0.3 suite." Our `scripts/rebuild_suite.sh` reverts the
fix so the rebuild matches the published hashes. Issue #274, opened 2026-10-22 by another user,
reports the mismatch and proposes rebuilding SGD in the next edition; as of today it has no
replies and the kit has no later commits. The issue says the extra turns make SGD easier for
every model; the data above shows the reverse for strong models.

The run files confirm what the models saw. Each record carries a hash of the input sent to the
model. For 177 of the 183 models whose records have one, every question from the same dialogue
and service has the same hash, and token counts agree (`scripts/explore_sgd_payload.py`).

### Six models were run on corrected questions

Six models have a different hash for each turn: AInvest Decision 27B, EmbeddingGemma 2
System-One, MoDe-L, MoDe-M, MoDe-S, and NTele Hybrid 27B, run between 2026-10-29 and 2026-11-05.
They rarely choose NONE and score 0.60 to 0.82 on SGD, against a field mean of 0.44. They were
most likely run on questions rebuilt from the kit's `main` without the revert. Their SGD scores
can't be compared with the other 178 models', and SGD feeds their index scores.

## HLE: questions chosen to defeat strong models

### The questions are built correctly

The kit keeps HLE's text-only multiple-choice questions, parses the options after "Answer
Choices:", and uses the source's answer letter as the key, dropping questions whose key isn't
among the options. The keys are spread across letters as expected (15% to 18% each for A to E).

### No group of models beats chance

| Quarter by general knowledge | Accuracy | Chance | Probability on chosen option |
|---|---|---|---|
| Weakest | 0.146 | 0.165 | 0.42 |
| Second | 0.129 | 0.165 | 0.44 |
| Third | 0.128 | 0.165 | 0.49 |
| Strongest | 0.147 | 0.165 | 0.57 |

The pattern holds in every subject category. On the 180 questions where at least 80% of the
strongest models choose the same option, that option is the key 7% of the time, well below
chance.

### Why

HLE's authors kept only questions that the frontier models of the time answered wrongly, so the
answer a capable model finds most plausible is, by selection, usually not the key. Published
audits also report wrong keys in some HLE subjects; this data can't separate those from the
selection effect. For models of 0.4 B to 57 B parameters, HLE carries no knowledge signal. Under
the Brier score it rewards hedging and penalizes confidence, which is why it loads on the
calibration factor in the index-capabilities note.

## cfcolor and Humicroedit: correct keys with a low ceiling

### What the questions ask

cfcolor asks which of two five-color palettes one MTurk user rated higher, given 4 to 8 of that
user's earlier ratings; the two ratings differ by at least 2 points on a 1 to 5 scale.
Humicroedit uses SemEval-2020 Task 7, subtask 2: which of two edited headlines is funnier. Its key
is the headline with the higher mean of about five grades on a 0 to 3 scale; ties are dropped,
and the kit checks each key against the mean grades.

### Both work as tests

Neither has a position bias: the key is the first option for 50% of cfcolor questions and 49% of
Humicroedit's, and both quarters of models choose the first option 47% to 52% of the time.
Accuracy rises with model strength and with the gap between the human ratings:

| | Weakest quarter | Strongest quarter |
|---|---|---|
| cfcolor, all questions | 0.58 | 0.67 |
| cfcolor, rating gap 3 or 4 | 0.61 | 0.73 |
| Humicroedit, all questions | 0.57 | 0.66 |
| Humicroedit, grade gap under 0.4 | 0.53 | 0.57 |
| Humicroedit, grade gap over 1.0 | 0.62 | 0.76 |

### Why stronger models look worse on some questions

Strong models converge on the common judgment. On 709 cfcolor and 300 Humicroedit questions, at
least 90% of the strongest models choose the option that isn't the key, and 97% to 98% of those
questions are the ones the benchmark-tests note flagged as "stronger models worse." Weak models
answer closer to randomly and sometimes land on the key there. In cfcolor the key is one user's
taste; in Humicroedit, half the pairs differ by 0.6 grade points or less. This noise also
explains why the two benchmarks track the shared capabilities weakly (R^2 of 0.23 and 0.33).

## Limits

- The choice is the option with the highest stated probability. For the few records without
  probabilities, it is the model's stated choice.
- Model quarters come from factor 1, which these benchmarks help define. They load weakly on it,
  so the effect on the quarters is small.
- The HLE explanation rests on its published construction; this data can't check individual keys
  against the literature.
- The six SGD models' inputs are identified by hash and behavior; their run files don't say
  which kit commit built their questions.

## Next steps

1. Decide whether to drop HLE from the index, and confirm dropping SGD/SGD-X (the
   `fix/remove-sgd` branch). Dropping SGD also removes the six models' incomparable SGD scores.
   Each is a change to the index and needs its own proposal.
2. Comment on issue #274 with the evidence above: the strong-model pattern, the 166 dialogues
   with identical inputs, and the six models run on corrected questions. Posting is public, so
   it needs Jeff's go-ahead.
3. Test a Humicroedit filter on grade gap, checking how much of the benchmark's
   stronger-models-worse share it removes.

## Reproduce

From the research worktree, with `data/suite` and `data/runs` linked from the main checkout:

    uv run --frozen python scripts/explore_sgd.py
    uv run --frozen python scripts/explore_sgd_payload.py
    uv run --frozen python scripts/explore_choices.py HLE-text-MC
    uv run --frozen python scripts/explore_choices.py CFColor-preference
    uv run --frozen python scripts/explore_choices.py Humicroedit
    uv run --frozen python scripts/explore_hle.py
    uv run --frozen python scripts/explore_pairwise.py

They need `data/experimental/dimensions/model_scores_k3.parquet` (`dirt_experimental.dimensions`) and, for the
stronger-models-worse join, `data/explore/tests/question_flags.parquet`
(`explore_benchmark_tests.py`). Outputs go to `data/explore/sgd/` and `data/explore/choices/`
and stay local: they identify questions.
