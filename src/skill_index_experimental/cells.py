"""The cells the experimental and exploratory analyses use: which benchmarks they analyze.

These analyses leave out the benchmarks the kit's own index leaves out
(data/raw/kit/index-0.3.json, `not_in_index`): SGD/SGD-X, SimpleBench, MMLU, ARC-Easy and
ARC-Challenge. RouterBench, also on that list, isn't scored. They also leave out the models in
DROPPED_MODELS. Not part of the index.
"""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl

from skill_index import model

RECIPE = Path("data/raw/kit/index-0.3.json")
ALIAS = {"SGD": "SGD/SGD-X"}
# prumo is a rule engine, not a language model: exactly uniform probabilities on 25 of the 34
# benchmarks and hand-written rules on the rest.
DROPPED_MODELS = frozenset({"di__prumo"})


def kit_excluded() -> set[str]:
    """Benchmark ids (di:...) the kit's index leaves out."""
    r = json.loads(RECIPE.read_text())
    return {"di:" + ALIAS.get(x["name"], x["name"]) for x in r["not_in_index"]}


def load_cells() -> pl.DataFrame:
    """The index cells without the excluded benchmarks and dropped models, renumbered from 0."""
    c = model.load()
    c = c.filter(
        ~pl.col("benchmark_id").is_in(list(kit_excluded()))
        & ~pl.col("model_id").is_in(list(DROPPED_MODELS))
    )
    return c.with_columns(
        b=(pl.col("b").rank("dense") - 1).cast(c["b"].dtype),
        j=(pl.col("j").rank("dense") - 1).cast(c["j"].dtype),
    )
