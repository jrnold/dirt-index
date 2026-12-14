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
2. Pick a proper score of those responses against that label. If the labels force scoring a
   derived forecast, say which, under what assumption, and what is left unscored.
3. If the benchmark stands for a decision, weight the proper score by the loss of acting optimally
   on p, never by a fixed rule for using p.
4. Report the benchmark's own metric as a diagnostic and check it against the published board.
5. Give it a recalibration map that matches what the labels identify, so it counts toward the
   calibration cost.
