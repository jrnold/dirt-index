"""One summarizer per experimental investigation; see dirt_experimental.summary.

Each module's `build()` reads only saved outputs (no fitting) and returns a Summary. Shared here:
the side-by-side comparison of index variants that several investigations report.
"""

from pathlib import Path
from typing import Any

import polars as pl

from dirt_experimental.summary import Summary, covered, fit_diagnostics, num, rank_moves

BRIER_FIT = Path("data/fits/index.nc")
BRIER_SUMMARY = Path("data/fits/index_summary.parquet")
BRIER_HOLDOUT = Path("data/checks/holdout.parquet")


def brier_index(s: Summary) -> tuple[dict[str, Any], float]:
    """The main index's fit diagnostics and held-out coverage, recorded as inputs, not checks."""
    d = fit_diagnostics(BRIER_FIT, BRIER_SUMMARY)
    cov = num(covered(pl.read_parquet(BRIER_HOLDOUT)).mean())
    s.inputs += [BRIER_FIT, BRIER_SUMMARY, BRIER_HOLDOUT]
    return d, cov


def side_by_side(
    models: pl.DataFrame,
    *,
    base: str,
    labels: dict[str, str],
    fits: dict[str, dict[str, Any]],
    coverage: dict[str, float],
    base_label: str,
) -> pl.DataFrame:
    """Index variants against a base: one column per variant, one row per statistic.

    `models` is long (variant, model_id, theta, rank) and holds the base; `labels` orders the
    variants and names their columns.
    """
    mv = {r["variant"]: r for r in rank_moves(models, base, labels).iter_rows(named=True)}
    cols: dict[str, list[str]] = {"": []}
    stats = [
        f"Capability r with {base_label}",
        "Rank correlation",
        "Median / max rank move",
        "Top 10 kept",
        "Held-out 90% coverage",
        "Max R-hat / divergences",
    ]
    cols[""] = stats
    for v, label in labels.items():
        m, f = mv[v], fits[v]
        own = v == base
        cols[label] = [
            "1" if own else f"{m['r']:.3f}",
            "1" if own else f"{m['rank_r']:.3f}",
            f"{m['median_move']:.0f} / {m['max_move']:.0f}",
            f"{m['top10_kept']}",
            f"{coverage[v]:.3f}",
            f"{f['rhat']:.3f} / {f['divergences']:.0f}",
        ]
    return pl.DataFrame(cols)


__all__ = ["num"]
