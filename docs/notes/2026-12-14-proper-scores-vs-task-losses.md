# Proper scores and task losses: how DIRT scores a benchmark

**Rule:** a benchmark enters the index through a proper score of the model's responses: the
probabilities it stated for the question it was asked. The benchmark's own task metric (accuracy,
nDCG, regret) is reported beside it as a diagnostic, not fitted. Properness is asked of the score
of the responses, not of the tasks that use them: a downstream loss need not be proper, and the
model shouldn't be rewarded for compensating for how a pipeline uses its output.

This note records why, and the choices made for BRIGHT, ToolRet, ChessBench and Habermas Machine
(JRN-700). Their numbers are in `2026-12-13-custom-benchmarks.md`.

## What the index needs from a score

1. **Observable from capability.** Any loss on [0, 1], lower better, with a uniform-guess
   reference fits the index model unchanged (y = loss on the unit scale, C_b = the uniform guess's
   y). This is a weak constraint: task metrics meet it too.
2. **A standard error.** The mean loss over scoring units, with each unit (or case) as a cluster.
   Any per-unit loss gives one; smooth losses give smaller ones per unit than 0/1 losses.
3. **Rewards stating what the model believes.** Only a proper score does this. It is the point of
   an index of decision models: their stated probabilities are what a user acts on.
4. **Separates discrimination from calibration.** Needs a score that changes under
   recalibration. Ranking and top-pick metrics don't, so they have no calibration cost.

Points 3 and 4 decide it; 1 and 2 don't separate the options.

## Proper scores against task metrics

For the task metric:

- It measures what the task is for (a ranked list read from the top; how bad a chess move is).
- It needs no probability model when the output is a ranking or an action.
- It claims only what weak labels support (retrieval labels mark some relevant documents only).
- It can track capability better: ChessBench accuracy correlates 0.69 with capability, its Brier
  score 0.45, because accuracy ignores how thinly models spread probability over moves.
- It reproduces published leaderboards (our kit metric matches the board to r ≥ 0.9999).

Against it:

- **Gaming.** An improper score rewards a report other than the belief. Accuracy rewards putting
  everything on the argmax; expected regret, sum p (v_best - v), is linear in p and rewards the
  same.
- **Lost information.** Ties and confidence are ignored, so per-unit variance is higher.
- **No calibration decomposition** (point 4).
- **It can measure something else.** The kit's nDCG puts gold documents its own retriever never
  offered into the ideal ranking: BRIGHT scores about 0.2 lower for something no model controls.
- **No common structure.** Proper scores share a uniform reference, a floor and a decomposition
  across benchmarks; each task metric needs its own mapping.
- **A hidden utility.** nDCG's discounts and top-1 accuracy each imply a decision weighting that
  nobody chose.

A better fit with capability is not by itself a reason to use a metric: the ChessBench gap says
models often name the right move and spread their probability badly, which is worth reporting and
should not be rewarded.

## Score the responses, not the downstream task

A proper score asks one thing of the model: report what it believes about the question it was
asked. The model states p; the score compares p with the outcome; the expected score is best when
p is the model's belief. That is all the index can fairly ask.

What a user then does with p is a decision, with its own loss L(a, y) over actions and outcomes.
That loss is not a scoring rule and need not be proper. Two cases:

- **The user acts optimally on p.** The action a*(p) minimizes expected loss under p. Then
  S(p, y) = L(a*(p), y) is a proper score of p (weakly; Schervish: every proper score is a mixture
  of such threshold decisions). Any downstream loss is compatible with rewarding belief, and a
  score weighted toward one use is still proper.
- **The pipeline uses p in a fixed way.** It takes the argmax whatever the costs, or keeps the top
  10. Scoring the model through that pipeline is improper: the model gains by distorting p to make
  up for the pipeline. Accuracy and nDCG@10 are this case. That is a fault of the pipeline, and
  rewarding the model for working around it mixes up the two.

So the index scores the responses with a proper rule, and a task metric evaluates the model
together with one way of using its output. "Score the decision" holds only when the decision is
made optimally from p; otherwise it brings the pipeline's improperness back in. For ChessBench, the
realized regret of the move with the best expected value under p is proper; the linear expected
regret is not.

## Brier or log: locality

Both the Brier score and the log score are proper. They differ in what they look at.

**The locality theorem** (Shuford, Albert and Massengill 1966; Bernardo 1979). A score is local
if it depends only on the probability given to what happened, S(p, y) = f(p_y). With three or more
outcomes, the only proper local score is the log score. Sketch: properness needs
r_k f'(r_k) = λ for every k at p = r, for every belief r. With three outcomes, x f'(x) = y f'(y)
for any x, y with x + y < 1, so x f'(x) is constant, f'(x) = c / x and f = c log x + d.

With two outcomes the other probability is fixed by the first, so the condition is only
r f'(r) = (1 − r) f'(1 − r), which the quadratic also meets. That is why a yes/no Brier score
depends only on P(yes) and is still proper.

So "score only the probability on the right answer" means the log score. The categorical Brier
score is proper but not local: it also charges for how probability is spread over the wrong
options, more for concentrated than for spread-out wrong probability. That spread usually means
nothing; it doesn't measure being close to the answer either (the ranked probability score does
that, for ordered labels).

Two tempting shortcuts are improper:

- **Collapse to correct against the rest, and Brier that.** With m the probability on the correct
  set, the outcome is always "correct" (the answer key defines the set), and the score is
  2(1 − m)^2, a local quadratic. With three or more options it rewards overconfidence. A belief of
  (0.5, 0.3, 0.2) expects −0.67 reported honestly and −0.64 sharpened to (0.61, 0.36, 0.03); the
  log score expects −1.03 and −1.25, so it isn't fooled.
- **Score the top pick's probability as confidence** ("I pick A, 45% sure") with a binary Brier on
  whether A is right. Picking a move believed unlikely, with low confidence, can beat picking the
  favorite.

The trade-off between the two proper scores:

| | Brier | Log |
|---|---|---|
| Depends on | the whole distribution | only the probability on what happened |
| Worst case per question | 2 | unbounded (13.8 nats at the 10⁻⁶ floor) |
| A confident miss | costs at most 2 | can dominate a benchmark's mean |
| Unit scale in the index | y = BS / 2 | y = 1 − geometric mean probability on the outcome |
| Recalibration fit | by log likelihood either way | by log likelihood |

## ChessBench: what is asked

Each question is a position: the position as FEN and as a text diagram, the side to move, and
every legal move as an option (32 in the median position, in coordinate and standard notation).
The model is asked for the strongest legal move and returns a probability for each. It is a
multiple-choice question.

The answer key is graded underneath: DeepMind's ChessBench action values give every legal move
the engine's win chance for the side to move. The kit accepts any move tied for the top value.
The top is often a near-tie:

| | |
|---|---|
| exact ties for best | 6% of positions |
| another move within 0.01 of the best win chance | 44% |
| within 0.02 / within 0.05 | 60% / 79% |
| median gap, best to second best | 0.013 |
| median probability on the model's top move | 0.20 |
| median number of moves given over 1% | 25 |

In half the positions "the strongest move" is decided by a hundredth of a win chance. Spreading
probability over near-equal moves is partly sensible, and it explains ChessBench's low
discrimination (median 0.03): the scored event is close to arbitrary between near-equal moves.
Any faithful score (Brier or log of the event "strongest move") inherits this.

Options considered:

- **Log score of the probability on the best moves.** Faithful, local, and tied best moves count
  in full however the model splits them. Rank correlation with capability 0.49, information share
  0.43%.
- **Categorical Brier (current).** Faithful, but depends on how wrong-move probability is spread,
  and splits exact ties evenly. 0.45 and 0.27%.
- **Using the move values.** Expected regret is linear in p and improper. A tolerance ("within
  0.02 of best") or a value-weighted soft label changes the question the model was asked, and the
  tolerance is arbitrary. The values are better as a diagnostic (regret of the top move).

Leaning to the log score for ChessBench, but the same argument covers other benchmarks, below.

## How this applies to the other 34

By number of options (median per benchmark):

- **Two options (15):** ACOS, BFCL, BPoMP, CLadder, cfcolor, Home appliance simulator, HoVer,
  Humicroedit, iSarcasmEval, NLI4CT, SATA-Bench, WinoGrande, both PhishNChips, RAGTruth. Locality
  is moot; Brier and log differ only in how hard confident misses are hit.
- **Three to ten (15):** ANLI, ContractNLI, CRUXEval, FinEntity, MuSR, VAST (3); Amazon ESCI, BBH,
  GPQA Diamond, HellaSwag, When2Call (4); HLE, New Yorker (5); GSM8K (7); MMLU-Pro (10). The
  locality difference is real but mild. The unbounded tail matters more: on HLE, built from
  questions where strong models confidently pick a plausible wrong answer, the log score would
  sharpen the existing pattern (stronger models score worse) and let a few near-zero probabilities
  drive the mean. The Student-t errors limit how far such cells pull the curves, not the cell
  scores.
- **Many options (4):** CLINC150+OOS (151), POP909-CL (129), BANKING77 (77), API-Bank (53). The
  Brier reference 1 − 1/K is near 1, compressing its range, and the spread term grows relative to
  the right-answer term. BANKING77 and CLINC150 have near-synonymous intents, the same situation as
  ChessBench's near-tied moves.

So switching ChessBench alone would need a per-benchmark rule; one rule for the index is easier to
defend. The choice is Brier everywhere (bounded, robust, not local with many options) or log
everywhere (local, unbounded). JRN-720 fitted the full index under the log score (next section):
it differs from the Brier index mainly in how it treats near-certain misses, and only by an amount
the floor sets. Locality raised ChessBench's discrimination (α 0.05 → 0.24) but left its influence
under 1%. So Brier stays everywhere, ChessBench included.

## Experiments: the board's metrics and log scores

Results are in [2026-12-14-board-metrics-and-log-scores.md](2026-12-14-board-metrics-and-log-scores.md).

- **JRN-719:** the whole index scored with the Decision Index's own metrics (accuracy, case exact
  accuracy, F1, nDCG@10).
- **JRN-720:** the whole index under the log score, with probability floors of 10⁻⁶, 10⁻⁴ and
  10⁻², and the mixture log((1 − δ) p + δ / K).

The ranking holds under every rule: the top 10 is kept, and capability correlates at 0.96–0.99
with the Brier index. The models that move are the ones that often state near-certainty and are
wrong. They rank higher under the board's metrics, which ignore confidence, and lower under the log
score, by an amount the floor decides (one falls from 115th to 184th at a floor of 10⁻⁶, and to
144th at 10⁻²). The recommendation is to stay on Brier, the only one of the three that is both
proper and bounded.

## Choices for the four

| Benchmark | Label used | Index score | Not used, and why |
|---|---|---|---|
| BRIGHT, ToolRet | relevant documents only (k per query) | Brier of the implied inclusion probabilities given k, under independent stated odds | nDCG@10: improper, counts candidates the kit's retriever missed; a Brier of normalized raw P(relevant): no derivation from the stated probabilities, agreed poorly with log loss |
| ChessBench | tied best moves, an even share each | Brier | accuracy and linear regret: improper |
| Habermas Machine | share of 4,000 resampled five-person panels won by each statement | Brier | the one winner: treats a noisy panel as certain (same index in practice) |

How close each score is to a proper score of the responses themselves:

- **ChessBench and Habermas: exact.** The response is a distribution over moves or statements, and
  the Brier score compares that distribution with the label. Habermas changes the label (resampled
  panels instead of one winner), not what is scored.
- **BRIGHT and ToolRet: approximate.** The responses are separate P(relevant), one per candidate.
  A proper score of them would be a per-candidate Brier against relevance, but unjudged candidates
  have no observed outcome. The score used is of a derived forecast: the inclusion probabilities
  given k, assuming the candidates are independent. It is proper for that forecast; if a model's
  beliefs about candidates are correlated, reporting its true marginals isn't guaranteed to be
  optimal. The labels force this.

The log loss on the same forecasts gives the same index (capability r 0.9996 with the baseline in
every proper variant), so the Brier score was chosen to keep one scoring rule across the index.
JRN-720 confirmed this for ChessBench too (see "Experiments" above).

Choices forced by the labels:

- **Retrieval level is not identified.** Positive-only labels can't say whether P(relevant) is too
  high or too low overall: scaling every odds by one factor cancels given k. The score and the
  recalibration map (a slope on logit P, no shift) both ignore it. A positive-unlabelled model with
  a label rate per benchmark could score it, under the assumption that labels are a random sample
  of relevant documents. Not done.
- **Unjudged = not relevant**, as in nDCG. A model that finds a relevant but unlabelled document
  is charged for it.
- **No floor for label spread** in the four's skill or decomposition; Habermas's ceiling (best
  possible skill 0.52) is documented instead.

## When adding a benchmark

1. Write down what the model states (probabilities over what) and what the labels can identify.
2. Pick a proper score of those responses against that label: the Brier score, as for the rest of
   the index (JRN-720 found no case for switching). If only the probability on the right answer
   should count, the log score is the only proper choice; use it for the whole index or not at all,
   with a floor of 10⁻² or the mixture. Never score a function of that probability other than the
   log. If the labels force scoring a derived forecast, say which, under what assumption, and what
   is left unscored.
3. If the benchmark stands for a decision, weight the proper score by the loss of acting optimally
   on p, never by a fixed rule for using p.
4. Report the benchmark's own metric as a diagnostic and check it against the published board.
5. Give it a recalibration map that matches what the labels identify, so it counts toward the
   calibration cost.
