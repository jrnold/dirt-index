"""Proper scores and their decomposition for every question shape and label source.

Every label is a probability vector q over the question's options: one-hot for a single answer,
vote fractions for annotators, or a reference distribution (teacher, synthetic soft label, MACE).
A forecast p is scored by its expected score when the outcome is a draw from q,
S(p, q) = sum_k q_k S(p, k). For votes this is the score against a randomly chosen annotator, and
the vote average is an unbiased estimate of it. For a reference it is the score against an outcome
drawn from the reference. In neither case is the label treated as the true answer.

Scores (lower is better):

    brier  sum_k (p_k - q_k)^2 + 1 - sum_k q_k^2              yes/no and choice (range 0 to 2)
    rps    sum_{l<L} (F_l - Q_l)^2 + Q_l (1 - Q_l), / (L - 1)  score questions, ordered levels
    log    -sum_k q_k log p_k                                 all shapes, p clipped at EPS

The decomposition for a model on a set of questions is

    S = MCB - DSC + UNC,   MCB = S - R,   DSC = C - R,   UNC = C

where R is the score after recalibration (a calibration map fitted on other folds) and C is the
score of the climatology (benchmark base rates, also from other folds). Cross-fitting makes MCB and
DSC out-of-sample estimates, so MCB can come out slightly negative. The floor F is the expected
score of a forecast equal to the label distribution, the part no model can remove: zero for a
single answer, the label's own spread for a reference, and the unbiased within-question
disagreement for annotator votes. The skill score SS = (C - S) / (C - F) is 0 for climatology and 1
for a perfect forecast, and SS = DSC* - MCB* with both scaled by C - F.

Calibration maps, by shape:

    yes/no  logit p~ = a + b logit p                  (shift and slope on P(yes))
    choice  p~ ∝ p^b                                  (temperature; options are anonymous)
    score   logit F~_l = a + exp(c) logit F_l         (shift and slope on cumulative probabilities)

A slope or b below 1 means overconfident. Maps are fitted by penalized maximum likelihood against
the soft labels, with weak normal priors centered on the identity map.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_softmax, logit

EPS = 1e-6  # probability floor for the log score and for logits
PRIOR_SD = 2.0  # prior SD of the map's shift and slope around the identity map
SHAPES = ("noul", "choice", "score")


# ---------------------------------------------------------------- scores


def brier(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Expected Brier score of each row of P when the outcome is drawn from Q."""
    return ((P - Q) ** 2).sum(axis=1) + 1.0 - (Q**2).sum(axis=1)


def rps(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Expected ranked probability score, divided by L - 1, with columns in level order."""
    F = np.cumsum(P, axis=1)[:, :-1]
    G = np.cumsum(Q, axis=1)[:, :-1]
    return ((F - G) ** 2 + G * (1.0 - G)).sum(axis=1) / F.shape[1]


def log_score(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Expected log score (cross-entropy) of each row of P under Q."""
    return -(Q * np.log(np.clip(P, EPS, 1.0))).sum(axis=1)


def primary(shape: str) -> str:
    """Name of the primary score for a question shape."""
    return "rps" if shape == "score" else "brier"


def score(name: str, P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Score rows of P against rows of Q with the named score."""
    return {"brier": brier, "rps": rps, "log": log_score}[name](P, Q)


def floor(name: str, Q: np.ndarray, n_labels: np.ndarray | None = None) -> np.ndarray:
    """Expected score of a forecast equal to the label distribution.

    For annotator votes (n_labels > 1) the Brier floor is the unbiased estimate of the annotators'
    disagreement, n / (n - 1) times the plug-in value. Elsewhere the plug-in value is exact.
    """
    if name == "log":
        with np.errstate(divide="ignore", invalid="ignore"):
            return -np.where(Q > 0, Q * np.log(Q), 0.0).sum(axis=1)
    if name == "rps":
        G = np.cumsum(Q, axis=1)[:, :-1]
        return (G * (1.0 - G)).sum(axis=1) / G.shape[1]
    out = 1.0 - (Q**2).sum(axis=1)
    if n_labels is not None:
        n = np.asarray(n_labels, dtype=float)
        ok = np.isfinite(n) & (n > 1)
        out = np.where(ok, out * n / np.where(ok, n - 1, 1.0), out)
    return out


# ---------------------------------------------------------- calibration maps


def apply_map(shape: str, theta: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Recalibrate the rows of P with the map for this shape."""
    if shape == "noul":
        x = logit(np.clip(P[:, 1], EPS, 1 - EPS))
        p1 = expit(theta[0] + theta[1] * x)
        return np.column_stack([1.0 - p1, p1])
    if shape == "choice":
        return np.exp(log_softmax(theta[0] * np.log(np.clip(P, EPS, 1.0)), axis=1))
    F = np.clip(np.cumsum(P, axis=1)[:, :-1], EPS, 1 - EPS)
    Ft = expit(theta[0] + np.exp(theta[1]) * logit(F))
    Ft = np.column_stack([np.zeros(len(P)), Ft, np.ones(len(P))])
    return np.diff(Ft, axis=1)


IDENTITY = {"noul": np.array([0.0, 1.0]), "choice": np.array([1.0]), "score": np.array([0.0, 0.0])}


def _penalty(shape: str, theta: np.ndarray) -> float:
    return 0.5 * float(((theta - IDENTITY[shape]) ** 2).sum()) / PRIOR_SD**2


def fit_map(
    shape: str,
    blocks: Sequence[tuple[np.ndarray, np.ndarray]],
    weights: Sequence[float] | None = None,
) -> np.ndarray:
    """Fit the calibration map by penalized maximum likelihood against soft labels.

    `blocks` holds (P, Q) pairs with one option count each, so questions with different numbers of
    options can share one map. `weights` gives each block's questions a weight in the likelihood
    (default 1); the prior is not reweighted.
    """
    w = [1.0] * len(blocks) if weights is None else list(weights)
    if shape == "noul":
        return _fit_binary(
            np.concatenate([P[:, 1] for P, _ in blocks]),
            np.concatenate([Q[:, 1] for _, Q in blocks]),
            np.concatenate([np.full(len(P), wb) for (P, _), wb in zip(blocks, w, strict=True)]),
        )
    if shape == "choice":
        return _fit_temperature(blocks, w)

    def loss(theta: np.ndarray) -> float:
        total = sum(
            wb * log_score(apply_map(shape, theta, P), Q).sum()
            for (P, Q), wb in zip(blocks, w, strict=True)
        )
        return float(total) + _penalty(shape, theta)

    return minimize(loss, IDENTITY[shape], method="L-BFGS-B").x


def _newton(
    loss: Callable[[np.ndarray], float],
    grad_hess: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
    theta: np.ndarray,
    iters: int = 100,
) -> np.ndarray:
    """Newton's method with step halving, for the convex map losses."""
    f = loss(theta)
    for _ in range(iters):
        g, H = grad_hess(theta)
        step = np.linalg.solve(H, g)
        t = 1.0
        while True:
            cand = theta - t * step
            fc = loss(cand)
            if fc <= f or t < 1e-10:
                break
            t /= 2
        if f - fc < 1e-10 * (1 + abs(f)):
            return cand if fc <= f else theta
        theta, f = cand, fc
    return theta


def _fit_binary(p: np.ndarray, q: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Logistic shift and slope with soft targets q and question weights w (convex)."""
    x = logit(np.clip(p, EPS, 1 - EPS))
    X = np.column_stack([np.ones_like(x), x])
    center = IDENTITY["noul"]
    prec = np.eye(2) / PRIOR_SD**2

    def loss(theta: np.ndarray) -> float:
        eta = X @ theta
        nll = (w * (np.logaddexp(0, eta) - q * eta)).sum()
        return float(nll) + _penalty("noul", theta)

    def grad_hess(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mu = expit(X @ theta)
        g = X.T @ (w * (mu - q)) + prec @ (theta - center)
        return g, (X * (w * mu * (1 - mu))[:, None]).T @ X + prec

    return _newton(loss, grad_hess, center.copy())


def _fit_temperature(
    blocks: Sequence[tuple[np.ndarray, np.ndarray]], weights: Sequence[float]
) -> np.ndarray:
    """Exponent b in p~ ∝ p^b (the loss is convex in b)."""
    logs = [
        (np.log(np.clip(P, EPS, 1.0)), Q, wb) for (P, Q), wb in zip(blocks, weights, strict=True)
    ]

    def loss(theta: np.ndarray) -> float:
        total = sum(-wb * (Q * log_softmax(theta[0] * L, axis=1)).sum() for L, Q, wb in logs)
        return float(total) + _penalty("choice", theta)

    def grad_hess(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        g = (theta[0] - 1.0) / PRIOR_SD**2
        h = 1.0 / PRIOR_SD**2
        for L, Q, wb in logs:
            W = np.exp(log_softmax(theta[0] * L, axis=1))
            m = (W * L).sum(axis=1)
            g -= wb * float((Q * (L - m[:, None])).sum())
            h += wb * float((W * L**2).sum() - (m**2).sum())
        return np.array([g]), np.array([[h]])

    return _newton(loss, grad_hess, IDENTITY["choice"].copy())


# ---------------------------------------------------------------- one cell


@dataclass
class Block:
    """Questions of one benchmark that share an option count, in canonical option order."""

    P: np.ndarray  # (n, K) one model's forecasts
    Q: np.ndarray  # (n, K) labels
    fold: np.ndarray  # (n,) cross-fitting fold of each question
    clim: np.ndarray  # (n, K) out-of-fold climatology forecast for each question


def climatology(Q: np.ndarray, fold: np.ndarray, n_folds: int, prior: float = 1.0) -> np.ndarray:
    """Out-of-fold base rates per option position, with `prior` pseudo-counts per option."""
    out = np.empty_like(Q)
    total = Q.sum(axis=0)
    for f in range(n_folds):
        test = fold == f
        if not test.any():
            continue
        counts = total - Q[test].sum(axis=0) + prior
        out[test] = counts / counts.sum()
    return out


def crossfit(
    shape: str, blocks: Sequence[Block], n_folds: int
) -> tuple[list[np.ndarray], np.ndarray]:
    """Out-of-fold recalibrated forecasts for each block, and the map fitted on all questions."""
    recalibrated = [np.empty_like(b.P) for b in blocks]
    for f in range(n_folds):
        train = [(b.P[b.fold != f], b.Q[b.fold != f]) for b in blocks]
        train = [(P, Q) for P, Q in train if len(P)]
        if not any((b.fold == f).any() for b in blocks):
            continue
        theta = fit_map(shape, train) if train else IDENTITY[shape]
        for b, out in zip(blocks, recalibrated, strict=True):
            test = b.fold == f
            if test.any():
                out[test] = apply_map(shape, theta, b.P[test])
    full = fit_map(shape, [(b.P, b.Q) for b in blocks])
    return recalibrated, full
