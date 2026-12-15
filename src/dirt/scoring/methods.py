"""Scoring methods, and which one each benchmark uses.

A scoring method is the loss a cell's responses are scored with. Every method gives a cell's mean
loss as y on [0, 1], lower better (`to_unit`), so the index model fits any of them unchanged
(y = s_pri / 2). The reference a cell's skill is measured against doesn't depend on the method:
score.py's benchmarks are scored against out-of-fold base rates and re-referenced to the uniform
guess by model.to_uniform; custom.py's are scored against the uniform guess directly.

Each benchmark is one of these kinds, by how score.py or custom.py scores it:

    standard   a choice or yes/no question with one label (score.py, proper.py)
    retrieval  BRIGHT, ToolRet: a query over its candidates (custom.py)
    chess      ChessBench: a position, labelled by its tied best moves (custom.py)
    habermas   Habermas Machine: a group's statements, labelled by the panel's ranks (custom.py)

Methods, the kinds each can score, and how its mean loss m becomes y:

    brier     all kinds      Brier score; y = m / 2
    log       all kinds      log loss in nats; y = 1 - exp(-m), one less the geometric mean
                             probability on the outcome
    brier_oh  custom kinds   Brier score against the kit's one-hot label (differs from brier
                             only for Habermas); y = m / 2
    log_oh    custom kinds   log loss of the probability on the kit's accepted options (differs
                             from log only for Habermas); y = 1 - exp(-m)
    kit       custom kinds   1 - the kit's metric (nDCG@10, or the share of top picks accepted);
                             y = m. Not proper: no recalibration, so no decomposition
    kit_c     custom kinds   kit, with the retrieval ideal over the relevant candidates only

custom.py's docstring defines the custom kinds' losses, and proper.py the standard ones. Which
method each benchmark uses is set in scoring.toml at the repo root: a default, and overrides by
benchmark id. `Scoring.check` refuses an override for a benchmark the build doesn't have, or a
method its kind can't score.
"""

from __future__ import annotations

import math
import tomllib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import polars as pl

SCORING = Path("scoring.toml")
CUSTOM_KINDS = {
    "di:BRIGHT": "retrieval",
    "di:ToolRet": "retrieval",
    "di:ChessBench": "chess",
    "di:Habermas Machine": "habermas",
}
KINDS = ("standard", "retrieval", "chess", "habermas")
_CUSTOM = frozenset(("retrieval", "chess", "habermas"))
_ALL = frozenset(KINDS)


@dataclass(frozen=True)
class Method:
    """A scoring method: the kinds of benchmark it can score and how its mean maps to y."""

    name: str
    kinds: frozenset[str]
    unit: str  # "brier" (y = m / 2), "log" (y = 1 - exp(-m)) or "metric" (y = m)
    proper: bool  # a proper score: recalibrated values, so a resolution/miscalibration split


METHODS: dict[str, Method] = {
    m.name: m
    for m in (
        Method("brier", _ALL, "brier", proper=True),
        Method("log", _ALL, "log", proper=True),
        Method("brier_oh", _CUSTOM, "brier", proper=True),
        Method("log_oh", _CUSTOM, "log", proper=True),
        Method("kit", _CUSTOM, "metric", proper=False),
        Method("kit_c", _CUSTOM, "metric", proper=False),
    )
}
# the methods score.py computes for every standard question
STANDARD = tuple(m for m in METHODS.values() if "standard" in m.kinds)


def kind_of(benchmark_id: str) -> str:
    """The kind of a benchmark: one of custom.py's, or standard."""
    return CUSTOM_KINDS.get(benchmark_id, "standard")


def method(name: str) -> Method:
    """A method by name."""
    try:
        return METHODS[name]
    except KeyError:
        raise ValueError(f"unknown scoring method {name!r}; known: {', '.join(METHODS)}") from None


def to_unit(name: str, mean: pl.Expr) -> pl.Expr:
    """A cell's mean loss under a method as y on [0, 1], lower better."""
    unit = method(name).unit
    if unit == "log":
        return 1 - (-mean).exp()
    if unit == "brier":
        return mean / 2
    return mean


def unit_slope(name: str, mean: float) -> float:
    """dy/dm at a cell's mean loss m: carries a standard error of m to y (delta method)."""
    unit = method(name).unit
    if unit == "log":
        return math.exp(-mean)
    return 0.5 if unit == "brier" else 1.0


@dataclass(frozen=True)
class Scoring:
    """Which method each benchmark uses: a default, and overrides by benchmark id."""

    default: str = "brier"
    benchmarks: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Refuse an unknown method."""
        for name in (self.default, *self.benchmarks.values()):
            method(name)

    def method_for(self, benchmark_id: str) -> Method:
        """The method a benchmark uses; the default must suit its kind (check reports it)."""
        return method(self.benchmarks.get(benchmark_id, self.default))

    def check(self, benchmark_ids: Iterable[str]) -> dict[str, str]:
        """Every benchmark's method, by id; raises on a bad override or a method its kind lacks."""
        ids = sorted(set(benchmark_ids))
        unknown = sorted(set(self.benchmarks) - set(ids))
        if unknown:
            raise ValueError(f"scoring overrides for benchmarks the build lacks: {unknown}")
        out: dict[str, str] = {}
        bad: list[str] = []
        for b in ids:
            m = self.method_for(b)
            if kind_of(b) not in m.kinds:
                bad.append(f"{b} ({kind_of(b)}): {m.name}")
            out[b] = m.name
        if bad:
            raise ValueError("methods that can't score these benchmarks: " + "; ".join(bad))
        return out


def load(path: Path = SCORING) -> Scoring:
    """The scoring choices in a TOML file: `default`, and a `[benchmarks]` table of overrides."""
    d = tomllib.loads(path.read_text())
    extra = set(d) - {"default", "benchmarks"}
    if extra:
        raise ValueError(f"{path}: unknown keys {sorted(extra)}")
    return Scoring(d.get("default", "brier"), dict(d.get("benchmarks", {})))
