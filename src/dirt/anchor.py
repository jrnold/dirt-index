"""The index scale: 0 at the uniform guess, 50 at the anchor model, on one reference curve.

A fixed forecaster (the uniform guess: 1/K on every option) has an exact score y_b on every
benchmark. Its capability is located against each posterior draw's curves the way a new model
would be scored against fixed benchmark parameters: the model's likelihood (truncated t3, noise
shrinking near the bounds, no sampling SE) on a grid of theta, a flat prior, and the likelihood's
mode.

The index reads capability through a reference benchmark, an imaginary balanced yes/no benchmark
(uniform-guess Brier score C = 0.5), whose curve is placed per draw so the uniform guess scores
Brier skill 0 and the anchor model 50:

    I(theta) = 100 * (1 - (2 / C) * sigmoid(c_d - alpha_d * theta)).
"""

from __future__ import annotations

import numpy as np
from scipy.special import expit, logit

from dirt.model import W_MAX

C_REF = 0.5
GRID = np.linspace(-12.0, 6.0, 1801)


def t3_trunc_logp(y: np.ndarray, mu: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Log density of a t3(mu, s) truncated to [0, 1] (numpy twin of model.t3_trunc_logp)."""

    def cdf(x: np.ndarray) -> np.ndarray:
        u = x / np.sqrt(3.0)
        return 0.5 + (np.arctan(u) + u / (1 + u**2)) / np.pi

    z = (y - mu) / s
    logpdf = np.log(2 / (np.pi * np.sqrt(3.0))) - np.log(s) - 2 * np.log1p(z**2 / 3)
    return logpdf - np.log(cdf((1 - mu) / s) - cdf(-mu / s))


def pseudo_loglik(
    c_bs: np.ndarray,
    alpha: np.ndarray,
    tau: np.ndarray,
    C: np.ndarray,
    *,
    w: np.ndarray | None = None,
    y: np.ndarray | None = None,
) -> np.ndarray:
    """A fixed forecaster's log likelihood on GRID for one parameter set, (grid,).

    y is its exact score on each benchmark as a share of the worst Brier score; the default,
    C / W_MAX, scores Brier skill 0 everywhere (the uniform guess, since C is its Brier score).
    w weights each benchmark's term, as the resampling refits weight the fit.
    """
    mu = expit(c_bs[None] - alpha[None] * GRID[:, None])  # (grid, B)
    m0 = C / (2 * W_MAX)
    h = mu * (1 - mu) / (m0 * (1 - m0))[None]
    s = np.sqrt(tau[None] ** 2 * h / 3)  # se = 0: the score is exact
    y = (C / W_MAX if y is None else y)[None]
    lp = t3_trunc_logp(y, mu, s)
    return (lp if w is None else lp * w[None]).sum(axis=1)


def theta0_mode(
    c_bs: np.ndarray,
    alpha: np.ndarray,
    tau: np.ndarray,
    C: np.ndarray,
    *,
    w: np.ndarray | None = None,
    y: np.ndarray | None = None,
) -> np.ndarray:
    """A fixed forecaster's capability per parameter set (rows are draws or resamples), (n,)."""
    out = np.empty(len(c_bs))
    for d in range(len(c_bs)):
        Cd = C if C.ndim == 1 else C[d]
        wd = None if w is None else w[d]
        out[d] = GRID[np.argmax(pseudo_loglik(c_bs[d], alpha[d], tau[d], Cd, w=wd, y=y))]
    return out


def anchored(theta: np.ndarray, t0: np.ndarray, tref: np.ndarray) -> np.ndarray:
    """Index with Brier skill 0 at t0 and 50 at tref; t0 and tref broadcast against theta."""
    alpha = (logit(C_REF / 2) - logit(C_REF / 4)) / (tref - t0)
    c = logit(C_REF / 4) + alpha * tref
    return 100 * (1 - (2 / C_REF) * expit(c - alpha * theta))
