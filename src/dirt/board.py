"""The pinned Jev Decision Index board snapshot, benchmark areas and families."""

from __future__ import annotations

from functools import cache

import numpy as np
import polars as pl
from huggingface_hub import hf_hub_download

LEADERBOARD = "multimodalart/decision-index-leaderboard"
# The board is republished often, so every read is pinned. This commit (2026-11-12) is Decision
# Index 0.4.1: 301 entries, a Full score from private tests only, and the public 0.3 suite.
LEADERBOARD_REVISION = "095e7a3db409ef4466080e403e97a9fb91c1eef9"
LEADERBOARD_DATE = "2026-11-12"  # the revision's commit date, shown on the page

# Benchmarks whose board name differs from ours.
AREA_NAME = {
    "BBH fixed-option tasks": "BBH",
    "HoVer claim verification": "HoVer",
    "New Yorker caption matching": "New Yorker",
    "PhishNChips phishing decisions:noul": "PhishNChips phishing decisions",
    "RAGTruth response-level hallucination": "RAGTruth",
    "When2Call MCQ": "When2Call",
}
AREA_EXTRA: dict[str, str] = {}  # benchmarks the board doesn't list, with their area
AREA_LABEL = {
    "knowledge": "Knowledge & reasoning",
    "language": "Language understanding",
    "retrieval": "Retrieval & classification",
    "tools": "Tools & automation",
    "arts": "Arts & human taste",
}
# Benchmarks scored but left out of the index (scripts/build_cells.py), with the reason: those
# the kit's 0.3 index leaves out (not_in_index in data/raw/kit/index-0.3.json). RouterBench, also
# listed there, has a custom scorer and is never scored here.
NOT_IN_KIT_INDEX = "not in the kit's 0.3 index (not_in_index)"
EXCLUDED_BENCHMARKS = {
    # The kit's SGD builder gave every question one shared, growing dialogue list, so each
    # question showed the whole dialogue, including the turns after the one asked about. The kit
    # fixed it on 2026-10-13 (commit 2d7791c, PR #165), but the published 0.3 questions were
    # frozen with the bug, and a few board models were run on rebuilt, corrected questions: their
    # scores can't be compared with the rest. 166 dialogues also give identical inputs with
    # different answer keys. The kit's index-0.3.json lists SGD under not_in_index too.
    "di:SGD/SGD-X": "kit build bug: questions show the whole dialogue (kit commit 2d7791c)",
    "di:MMLU": NOT_IN_KIT_INDEX,
    "di:ARC-Easy": NOT_IN_KIT_INDEX,
    "di:ARC-Challenge": NOT_IN_KIT_INDEX,
    "di:SimpleBench": NOT_IN_KIT_INDEX,
}
# Benchmarks that share a source; every other benchmark is its own family.
FAMILIES = {
    "di:PhishNChips phishing decisions": "PhishNChips",
    "di:PhishNChips phishing decisions:noul": "PhishNChips",
}


def board_file(name: str) -> pl.DataFrame:
    """A parquet file of the pinned board snapshot."""
    return pl.read_parquet(
        hf_hub_download(LEADERBOARD, name, repo_type="dataset", revision=LEADERBOARD_REVISION)
    )


@cache
def board() -> tuple[pl.DataFrame, dict[str, str]]:
    """The pinned board's model table, and each board benchmark's area."""
    lb = board_file("leaderboard.parquet")
    bm = board_file("benchmarks.parquet")
    return lb, dict(bm.select("benchmark", "area").unique().iter_rows())


def bench_areas(benches: list[str]) -> list[str]:
    """Each benchmark's board capability area, as the page labels it."""
    _, area_of = board()
    out = []
    for b in benches:
        nm = b.split(":", 1)[-1]
        area = AREA_EXTRA.get(nm) or area_of.get(AREA_NAME.get(nm, nm))
        out.append(AREA_LABEL.get(area, "Other"))
    return out


def family_of(benchmark_id: str) -> str:
    """A benchmark's family name: the FAMILIES entry, or the benchmark without its prefix."""
    return FAMILIES.get(benchmark_id, benchmark_id.removeprefix("di:"))


def family_counts(n_fam: int, n: int, rng: np.random.Generator) -> np.ndarray:
    """How often each unit is drawn in each of n resamples, (n, units)."""
    out = np.empty((n, n_fam))
    for s in range(n):
        out[s] = np.bincount(rng.integers(0, n_fam, n_fam), minlength=n_fam)
    return out
