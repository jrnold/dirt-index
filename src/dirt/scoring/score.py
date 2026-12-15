"""Score each run's answers against the suite's labels, and summarize them per cell.

Questions scored: choice questions whose label is one of their options, and yes/no ("noul")
questions, canonical [false, true]. Skipped: questions with no label, fields the row's scoring lists
as unscored, questions in the kit's exclusion list, and benchmarks with a custom scorer (CUSTOM:
retrieval ranking with unjudged documents, routing outcomes, chess positions with tied best moves,
human group ranks), which a proper score against one label would misread. custom.py scores
BRIGHT, ToolRet, ChessBench and Habermas with their own units; RouterBench stays out. A benchmark
is `di:<dataset>`, with `:noul` appended for its yes/no questions when it also has choice
questions.
Requests a model didn't answer are left out.

Per question and model, for each scoring method these questions can take (methods.STANDARD: brier
and log): the score of the stated probabilities (s_<method>), of the probabilities after a
calibration map fitted on the other folds of cases (r_<method>), of the out-of-fold base rates
(c_<method>), and the label's own spread (f_<method>; 0 for a single answer).

Per cell, under the benchmark's method (scoring.toml): the means as y on [0, 1] (methods.to_unit),
in s_pri, r_pri, c_pri and f_pri as 2 y; skill ss = (c - s) / (c - f), discrimination
dscn = (c - r) / (c - f) and miscalibration mcbn = (s - r) / (c - f); and the case-clustered
standard error of ss. For brier, 2 y is the mean Brier score itself. See proper.py for the scores
and the decomposition.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import duckdb
import numpy as np
import polars as pl

from dirt.scoring import proper as sc
from dirt.scoring.methods import STANDARD, to_unit, unit_slope
from dirt.scoring.suite import run_id

CUSTOM = {"retrieval_ranking", "routing_outcome", "chess_reference_value", "human_group_rank"}
YES = {"yes", "true", "1"}
NO = {"no", "false", "0"}
N_FOLDS = 5
# Common questions: a question is kept when at least MIN_SHARE of the models answered it. GSM8K is
# kept whole: it was reissued under new ids, so each model has one copy of the same questions.
MIN_SHARE = 0.95
KEEP_WHOLE = ("di:GSM8K",)
QUESTIONS_PER_MODEL = {"di:GSM8K": 2638}  # two ids for each of 2,638 questions
# A cell covering under MIN_COVERAGE of its benchmark's kept questions is dropped, since which
# questions a model failed to answer isn't random.
MIN_COVERAGE = 0.5


def _hash(s: str, salt: str) -> int:
    return int(hashlib.md5((salt + s).encode(), usedforsecurity=False).hexdigest()[:8], 16)


def yes_probability(expected: object) -> float | None:
    """A yes/no label as P(yes), or None when it can't be read."""
    if isinstance(expected, bool):
        return float(expected)
    if isinstance(expected, int | float) and 0 <= expected <= 1:
        return float(expected)
    if isinstance(expected, str):
        e = expected.strip().lower()
        if e in YES:
            return 1.0
        if e in NO:
            return 0.0
    return None


def exclusions(suite: Path) -> set[tuple[str, str]]:
    """(run id, question key) pairs the kit excludes from scoring."""
    d = json.loads((suite / "excluded-questions.json").read_text())
    return {(rid, q) for rid, row in d["rows"].items() for q in row.get("questions", {})}


def items_from_suite(
    rows: Iterator[dict[str, Any]], excluded: set[tuple[str, str]]
) -> pl.DataFrame:
    """One row per scorable question."""
    out = []
    for r in rows:
        ev = r["_evaluation"]
        scoring = r.get("scoring") or {}
        if scoring.get("type") in CUSTOM:
            continue
        unscored = set(scoring.get("unscored_fields") or [])
        rid = run_id(r)
        for key, q in (r.get("questions") or {}).items():
            exp = (r.get("expected") or {}).get(key)
            if exp is None or key in unscored or (rid, key) in excluded:
                continue
            if q.get("type") == "noul":
                p = yes_probability(exp)
                if p is None:
                    continue
                ids, gold = ["false", "true"], [1 - p, p]
            else:
                ids = list((q.get("criteria") or {}).keys())
                if not isinstance(exp, str) or exp not in ids:
                    continue
                gold = [float(o == exp) for o in ids]
            out.append(
                {
                    "item_id": f"{rid}|{key}",
                    "run_id": rid,
                    "qkey": key,
                    "dataset": ev.get("dataset") or r.get("family"),
                    "case_id": ev.get("group_id") or rid,
                    "question_type": "noul" if q.get("type") == "noul" else "choice",
                    "option_ids": ids,
                    "gold_probs": gold,
                }
            )
    items = pl.DataFrame(out)
    mixed = items.group_by("dataset").agg(pl.col("question_type").n_unique().alias("k"))
    items = items.join(mixed, on="dataset").with_columns(
        benchmark_id=pl.when((pl.col("k") > 1) & (pl.col("question_type") == "noul"))
        .then(pl.lit("di:") + pl.col("dataset") + pl.lit(":noul"))
        .otherwise(pl.lit("di:") + pl.col("dataset"))
    )
    cases = items["case_id"].to_list()
    return items.drop("k").with_columns(
        n_options=pl.col("option_ids").list.len(),
        # option ids are as listed; yes/no is already [false, true]
        perm=pl.col("option_ids").list.eval(pl.int_range(pl.len())),
        fold=pl.Series([_hash(c, "fold") % N_FOLDS for c in cases]),
    )


def responses(path: Path, model_id: str, items: pl.DataFrame) -> pl.DataFrame:
    """One model's probability vectors for the scorable questions."""
    opts = dict(zip(items["item_id"].to_list(), items["option_ids"].to_list(), strict=True))
    rows = []
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as h:
        for line in h:
            r = json.loads(line)
            if r.get("status") != "ok":
                continue
            for key, a in ((r.get("response") or {}).get("answers") or {}).items():
                iid = f"{r['run_id']}|{key}"
                ids = opts.get(iid)
                if ids is None:
                    continue
                if a.get("type") == "noul":
                    p = a.get("noul")
                    if p is None:
                        continue
                    probs = [1 - float(p), float(p)]
                else:
                    pr = a.get("probabilities") or {}
                    probs = [float(pr.get(o, 0.0)) for o in ids]
                total = sum(probs)
                if not total > 0:
                    continue
                rows.append({"item_id": iid, "probs": [x / total for x in probs]})
    df = pl.DataFrame(rows, schema={"item_id": pl.String, "probs": pl.List(pl.Float64)})
    return df.with_columns(model_id=pl.lit(model_id))


def _canon(lists: pl.Series, perm: np.ndarray, k: int) -> np.ndarray:
    A = lists.list.to_array(k).to_numpy().astype(float)
    A = np.take_along_axis(A, perm, axis=1)
    return A / A.sum(axis=1, keepdims=True)


def score_benchmark(items: pl.DataFrame, resp: pl.DataFrame) -> pl.DataFrame:
    """Per-question scores (stated, recalibrated, base rate, floor) for every model on a benchmark.

    One set of columns for each method in methods.STANDARD. Each model is scored on its own; the
    base rates come from the labels alone. The calibration map doesn't depend on the method.
    """
    shape = items["question_type"][0]
    if shape not in ("noul", "choice"):
        raise ValueError(f"no scoring method for {shape} questions")
    resp = resp.join(items.select("item_id", "n_options").with_row_index("i"), on="item_id").sort(
        "model_id", "i"
    )
    models = resp["model_id"].unique(maintain_order=True).to_list()
    groups: list[dict[str, Any]] = []
    for k in sorted(items["n_options"].unique().to_list()):
        it = items.filter(pl.col("n_options") == k)
        perm = np.array(it["perm"].to_list())
        Q = _canon(it["gold_probs"], perm, k)
        fold = it["fold"].to_numpy()
        pos = {iid: j for j, iid in enumerate(it["item_id"].to_list())}
        r = resp.filter(pl.col("n_options") == k)
        row_item = np.array([pos[x] for x in r["item_id"].to_list()])
        groups.append(
            {
                "Q": Q,
                "fold": fold,
                "clim": sc.climatology(Q, fold, N_FOLDS),
                "P": _canon(r["probs"], perm[row_item], k),
                "item": row_item,
                "item_id": r["item_id"].to_numpy(),
                "model": r["model_id"].to_numpy(),
            }
        )
    out = []
    for m in models:
        blocks, sel = [], []
        for g in groups:
            idx = np.flatnonzero(g["model"] == m)
            sel.append(idx)
            j = g["item"][idx]
            blocks.append(
                sc.Block(P=g["P"][idx], Q=g["Q"][j], fold=g["fold"][j], clim=g["clim"][j])
            )
        used = [(b, s, g) for b, s, g in zip(blocks, sel, groups, strict=True) if len(s)]
        recalibrated, _ = sc.crossfit(shape, [b for b, _, _ in used], N_FOLDS)
        for (b, s, g), R in zip(used, recalibrated, strict=True):
            onehot = b.Q.max(axis=1) == 1.0
            out.append(
                pl.DataFrame(
                    {
                        "model_id": np.full(len(s), m),
                        "item_id": g["item_id"][s],
                        "correct": np.where(
                            onehot,
                            (b.P.argmax(axis=1) == b.Q.argmax(axis=1)).astype(float),
                            np.nan,
                        ),
                        **{
                            f"{part}_{m.name}": v
                            for m in STANDARD
                            for part, v in (
                                ("s", sc.score(m.name, b.P, b.Q)),
                                ("r", sc.score(m.name, R, b.Q)),
                                ("c", sc.score(m.name, b.clim, b.Q)),
                                # the label's own spread: 0 for one answer, above 0 for soft labels
                                ("f", sc.floor(m.name, b.Q, np.full(len(s), np.nan))),
                            )
                        },
                    }
                ).with_columns(pl.col("correct").fill_nan(None))
            )
    scored = pl.concat(out)
    return scored.with_columns(benchmark_id=pl.lit(items["benchmark_id"][0]))


def kept_questions(counts: pl.DataFrame, n_models: int) -> pl.DataFrame:
    """The questions enough models answered; `counts` has benchmark_id, item_id and m."""
    return counts.filter(
        (pl.col("m") >= MIN_SHARE * n_models) | pl.col("benchmark_id").is_in(list(KEEP_WHOLE))
    )


def thin_cells(n: pl.DataFrame, kept: pl.DataFrame) -> pl.DataFrame:
    """Cells below MIN_COVERAGE of their benchmark; `n` has model_id, benchmark_id and n."""
    size = kept.group_by("benchmark_id").agg(nq=pl.len())
    size = size.with_columns(
        nq=pl.col("benchmark_id").replace_strict(
            QUESTIONS_PER_MODEL, default=pl.col("nq"), return_dtype=pl.Int64
        )
    )
    return (
        n.join(size, on="benchmark_id")
        .filter(pl.col("n") < MIN_COVERAGE * pl.col("nq"))
        .select("model_id", "benchmark_id", "n", "nq")
    )


def cells(
    con: duckdb.DuckDBPyConnection, where: str = "true", method: str = "brier"
) -> pl.DataFrame:
    """Per (model, benchmark) means, decomposition and case-clustered standard errors.

    Reads the views item_scores and items from con, and scores with `method` (one of
    methods.STANDARD). For brier the cell columns are the mean Brier scores; for another method
    they are 2 y (methods.to_unit) of its means, and the standard error of c - s is carried to
    that scale by the delta method.
    """
    if method not in {m.name for m in STANDARD}:
        raise ValueError(f"{method} can't score score.py's benchmarks")
    s_, r_, c_, f_ = (f"{p}_{method}" for p in "srcf")
    if method == "brier":
        # kept exactly as before: the y scale is the mean itself (2 y = m)
        q = f"""
        with x as (select x.*, i.case_id from item_scores x
                   join items i using (benchmark_id, item_id) where {where}),
        m as (select model_id, benchmark_id, count(*) n, count(distinct case_id) n_cases,
                     avg(correct) accuracy, avg({s_}) s_pri, avg({r_}) r_pri, avg({c_}) c_pri,
                     avg({f_}) f_pri, avg({c_} - {s_}) d_pri
              from x group by all),
        c as (select model_id, benchmark_id, any_value(m.n) n,
                     sum((x.{c_} - x.{s_}) - m.d_pri) dc
              from x join m using (model_id, benchmark_id)
              group by model_id, benchmark_id, case_id),
        s as (select model_id, benchmark_id,
                     sqrt(sum(dc^2) * count(*) / greatest(count(*) - 1, 1)) / any_value(n) se_d
              from c group by all)
        select * from m join s using (model_id, benchmark_id)
        """  # noqa: S608
        df = cast("pl.DataFrame", con.sql(q).pl())
    else:
        q = f"""
        with x as (select x.*, i.case_id from item_scores x
                   join items i using (benchmark_id, item_id) where {where}),
        m as (select model_id, benchmark_id, count(*) n, count(distinct case_id) n_cases,
                     avg(correct) accuracy, avg({s_}) ms, avg({r_}) mr, avg({c_}) mc,
                     avg({f_}) mf
              from x group by all),
        e as (select model_id, benchmark_id, case_id, any_value(m.n) n, any_value(ms) ms,
                     any_value(mc) mc, sum(x.{c_} - m.mc) ec, sum(x.{s_} - m.ms) es
              from x join m using (model_id, benchmark_id)
              group by model_id, benchmark_id, case_id)
        select * from m join (select model_id, benchmark_id, list(ec) ec, list(es) es,
                                     any_value(n) n_e
                              from e group by all) using (model_id, benchmark_id)
        """  # noqa: S608
        raw = cast("pl.DataFrame", con.sql(q).pl())
        rows = []
        for r in raw.iter_rows(named=True):
            # residual of 2 y_c - 2 y_s per case, to first order (delta method)
            gc, gs = 2 * unit_slope(method, r["mc"]), 2 * unit_slope(method, r["ms"])
            dc = gc * np.asarray(r["ec"]) - gs * np.asarray(r["es"])
            k = len(dc)
            rows.append(float(np.sqrt((dc**2).sum() * k / max(k - 1, 1)) / r["n_e"]))
        y = {p: 2 * to_unit(method, pl.col(f"m{p}")) for p in "srcf"}
        df = raw.with_columns(
            s_pri=y["s"], r_pri=y["r"], c_pri=y["c"], f_pri=y["f"], se_d=pl.Series(rows)
        ).drop("ms", "mr", "mc", "mf", "ec", "es", "n_e")
        df = df.with_columns(d_pri=pl.col("c_pri") - pl.col("s_pri"))
    c, res = pl.col("c_pri"), pl.col("c_pri") - pl.col("f_pri")
    return df.with_columns(
        ss_pri=(c - pl.col("s_pri")) / res,
        dscn_pri=(c - pl.col("r_pri")) / res,
        mcbn_pri=(pl.col("s_pri") - pl.col("r_pri")) / res,
        se_ss_pri=pl.col("se_d") / res,
    ).drop("d_pri", "se_d")
