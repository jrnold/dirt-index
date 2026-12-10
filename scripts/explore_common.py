"""Shared pieces of the exploratory scripts: which benchmarks they analyze.

The exploratory analyses leave out the benchmarks the kit's own index leaves out
(data/raw/kit/index-0.3.json, `not_in_index`): SGD/SGD-X, SimpleBench, MMLU, ARC-Easy and
ARC-Challenge. RouterBench, also on that list, isn't scored. Not part of the pipeline.
"""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl

from skill_index import model

RECIPE = Path("data/raw/kit/index-0.3.json")
ALIAS = {"SGD": "SGD/SGD-X"}


def kit_excluded() -> set[str]:
    """Benchmark ids (di:...) the kit's index leaves out."""
    r = json.loads(RECIPE.read_text())
    return {"di:" + ALIAS.get(x["name"], x["name"]) for x in r["not_in_index"]}


def load_cells() -> pl.DataFrame:
    """The index cells without the kit's excluded benchmarks, benchmarks renumbered 0..B-1."""
    c = model.load()
    c = c.filter(~pl.col("benchmark_id").is_in(list(kit_excluded())))
    return c.with_columns(b=(pl.col("b").rank("dense") - 1).cast(c["b"].dtype))
