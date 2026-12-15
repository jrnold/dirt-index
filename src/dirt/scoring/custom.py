"""Scores for the four benchmarks the kit scores with its own scorers.

BRIGHT, ToolRet, ChessBench and Habermas.

score.py skips these, because a proper score against one label would misread them. The loss
families below are the scoring methods these benchmarks can take (dirt.scoring.methods), chosen per
benchmark in scoring.toml. Here each gets a
scoring unit and labels that fit what it asks, and is scored from the models' stated probabilities
with three families of losses. Every loss is reported per item together with the same loss for a
uniform guess.

Scoring units and labels:

    BRIGHT, ToolRet  one query (metadata.group_id, its chunks combined) over its scorable
                     candidates. The model gives each candidate P(relevant) as a separate yes/no
                     question. Labels are positive only: a candidate is in the query's qrels
                     ("yes") or unjudged (null). Queries with no relevant candidate are dropped.
    ChessBench       one position; options are the legal moves, the label is the set of tied best
                     moves (`accepted`: one move in 94% of positions).
    Habermas         one group; options are 2 to 5 statements, the label is the 5 participants'
                     rankings (0 = best). The group's choice is the lowest summed rank.

Loss families (lower is better):

    brier   Brier score. Retrieval: sum_j (pi_j - r_j)^2 / k, where pi_j = P(j is relevant | k
            are) when the candidates are independent with the stated odds and r_j marks the k
            relevant candidates (for k = 1 the categorical Brier score; range 0 to 2). ChessBench:
            against q uniform over the tied best moves. Habermas: against q_boot, the share of
            resampled 5-person panels whose lowest summed rank is each statement.
    log     log loss in nats: for retrieval, -log P(the relevant set is exactly R | |R| = k) under
            the same independent odds; for ChessBench, -log of the probability on the best moves;
            for Habermas, the cross-entropy against q_boot.

The retrieval brier and log losses score the same forecast, the one the stated P(relevant)
implies given how many candidates are relevant, with two scoring rules. It ignores the overall
level of the probabilities (scaling every odds by one factor changes nothing), which positive-only
labels cannot check.
    kit     1 - the kit's metric, which reproduces the board: nDCG@10 for retrieval (unjudged = 0,
            ties broken at random in expectation, the ideal ranking over every gold document in
            the qrels), and for ChessBench and Habermas the share of the top-probability options
            that are accepted. kit_c is the same with the retrieval ideal over the relevant
            candidates only, so that a perfect ranking scores 1.

Two Habermas variants use the kit's one-hot label instead of q_boot (brier_oh: Brier against
uniform over the accepted statements; log_oh: -log of the probability on them). For the other
three benchmarks they equal brier and log.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit

from dirt.scoring.methods import METHODS, to_unit
from dirt.scoring.proper import IDENTITY, PRIOR_SD, apply_map, fit_map
from dirt.scoring.score import N_FOLDS, _hash, kept_questions, thin_cells
from dirt.scoring.suite import run_id

EPS = 1e-6  # probability floor for log losses (as in proper.py)
N_BOOT = 4000  # panel resamples for the Habermas label
NDCG_K = 10
CATALOG = {"36": "BRIGHT", "2": "ToolRet", "31": "ChessBench", "50": "Habermas Machine"}
TYPES = {"retrieval_ranking", "chess_reference_value", "human_group_rank"}
# the scoring methods (dirt.scoring.methods) for these benchmarks; RECAL: the proper ones, which
# get a value after recalibration
LOSSES = tuple(m.name for m in METHODS.values() if "retrieval" in m.kinds)
RECAL = tuple(x for x in LOSSES if METHODS[x].proper)
RETRIEVAL = ("di:BRIGHT", "di:ToolRet")


def bench_id(dataset: str) -> str:
    """Benchmark id, as score.py names them."""
    return f"di:{dataset}"


# ---------------------------------------------------------------- items


def _habermas_q(
    ranks: Sequence[Mapping[str, float]], options: list[str], seed_key: str
) -> np.ndarray:
    """Share of resampled panels in which each option has the lowest summed rank (ties split)."""
    R = np.array([[float(r[o]) for o in options] for r in ranks])
    rng = np.random.default_rng(
        int(hashlib.md5(seed_key.encode(), usedforsecurity=False).hexdigest()[:8], 16)
    )
    idx = rng.integers(0, len(R), (N_BOOT, len(R)))
    S = R[idx].sum(axis=1)
    win = np.isclose(S, S.min(axis=1, keepdims=True))
    return (win / win.sum(axis=1, keepdims=True)).mean(axis=0)


def _dataset(r: dict[str, Any]) -> str:
    return str(r["_evaluation"].get("dataset") or r.get("family"))


def _add_chunk(
    queries: dict[str, dict[str, Any]], r: dict[str, Any], rid: str, *, dropped: bool
) -> None:
    """Add one retrieval row's scorable candidates to its query."""
    sc, ds, gid = r["scoring"], _dataset(r), r["metadata"]["group_id"]
    q = queries.setdefault(
        f"{ds}|{gid}",
        {"ds": ds, "gid": gid, "keys": [], "gold": [], "qrels": set(), "dropped": False},
    )
    if dropped:  # the kit drops the whole query: over-long rows and their sibling chunks
        q["dropped"] = True
        return
    scorable = set(sc.get("scorable_ids") or [])
    f2d = sc.get("field_to_document") or {}
    q["qrels"] |= set((sc.get("qrels") or {}).keys())
    for key in sorted(r.get("questions") or {}, key=lambda k: int(k.split("_")[-1])):
        if f2d.get(key) in scorable:
            q["keys"].append(f"{rid}|{key}")
            q["gold"].append(float((r.get("expected") or {}).get(key) == "yes"))


def _query_item(q: dict[str, Any]) -> dict[str, Any] | None:
    """A retrieval query as an item, or None when dropped or with no relevant candidate."""
    gold = np.array(q["gold"])
    if q["dropped"] or gold.sum() == 0:
        return None
    return {
        "benchmark_id": bench_id(q["ds"]),
        "item_id": f"{q['ds']}|{q['gid']}",
        "case_id": q["gid"],
        "kind": "retrieval",
        "keys": q["keys"],
        "options": None,
        "gold": gold.tolist(),
        "q": (gold / gold.sum()).tolist(),
        "values": None,
        "n_qrels": len(q["qrels"]),
    }


def _choice_item(r: dict[str, Any], rid: str) -> dict[str, Any] | None:
    """A ChessBench or Habermas row as an item, or None when no option is accepted."""
    sc = r["scoring"]
    ((key, qn),) = (r.get("questions") or {}).items()
    options = list((qn.get("criteria") or {}).keys())
    acc = set(sc.get("accepted") or [])
    gold = np.array([float(o in acc) for o in options])
    if gold.sum() == 0:
        return None
    values = None
    if sc["type"] == "chess_reference_value":
        q_lab = gold / gold.sum()
        values = [float(sc["values"][o]) for o in options]
    else:
        q_lab = _habermas_q(sc["human_ranks"], options, rid)
    return {
        "benchmark_id": bench_id(_dataset(r)),
        "item_id": f"{rid}|{key}",
        "case_id": r["_evaluation"].get("group_id") or rid,
        "kind": "choice",
        "keys": [f"{rid}|{key}"],
        "options": options,
        "gold": gold.tolist(),
        "q": q_lab.tolist(),
        "values": values,
        "n_qrels": None,
    }


def items_from_suite(
    rows: Iterable[dict[str, Any]], excluded: set[tuple[str, str]]
) -> pl.DataFrame:
    """One row per scoring unit of the four benchmarks.

    Columns: benchmark_id, item_id, case_id, kind (retrieval or choice), keys (response keys:
    "run id|question" per candidate for retrieval; one "run id|question" for choice), options
    (choice option ids), gold (0/1 per candidate or option: relevant, or accepted), q (label
    distribution for the brier and log losses), values (ChessBench reference values) and n_qrels
    (retrieval: gold documents in the qrels, inside the candidates or not).
    """
    queries: dict[str, dict[str, Any]] = {}
    out: list[dict[str, Any]] = []
    for r in rows:
        sc = r.get("scoring") or {}
        if sc.get("type") not in TYPES:
            continue
        rid = run_id(r)
        dropped = any((rid, k) in excluded for k in r.get("questions") or {})
        if sc["type"] == "retrieval_ranking":
            _add_chunk(queries, r, rid, dropped=dropped)
        elif not dropped and (it := _choice_item(r, rid)) is not None:
            out.append(it)
    out += [it for q in queries.values() if (it := _query_item(q)) is not None]
    return pl.DataFrame(out, infer_schema_length=None)


# ---------------------------------------------------------------- responses


def _lines(path: Path, prefixes: tuple[str, ...]) -> Iterator[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as h:
        for line in h:
            if any(p in line for p in prefixes):
                r = json.loads(line)
                if str(r.get("run_id", "")).split(":")[0] in CATALOG:
                    yield r


def responses(path: Path, model_id: str, items: pl.DataFrame) -> pl.DataFrame:
    """One model's probabilities per item.

    P(relevant) per candidate, or a distribution over the options. Items with any candidate or
    option unanswered are left out.
    """
    prefixes = tuple(f'"run_id": "{c}:' for c in CATALOG) + tuple(
        f'"run_id":"{c}:' for c in CATALOG
    )
    ans: dict[str, dict[str, Any]] = {}
    for r in _lines(path, prefixes):
        if r.get("status") != "ok":
            continue
        for key, a in ((r.get("response") or {}).get("answers") or {}).items():
            ans[f"{r['run_id']}|{key}"] = a.get("probabilities") or {}
    rows = []
    for iid, kind, keys, options in items.select("item_id", "kind", "keys", "options").iter_rows():
        if kind == "retrieval":
            p = []
            for k in keys:
                pr = ans.get(k)
                if pr is None:
                    break
                y, n = float(pr.get("yes", 0.0)), float(pr.get("no", 0.0))
                if not y + n > 0:
                    break
                p.append(y / (y + n))
            if len(p) != len(keys):
                continue
        else:
            pr = ans.get(keys[0])
            if pr is None:
                continue
            p = [float(pr.get(o, 0.0)) for o in options]
            t = sum(p)
            if not t > 0:
                continue
            p = [x / t for x in p]
        rows.append({"item_id": iid, "p": p})
    df = pl.DataFrame(rows, schema={"item_id": pl.String, "p": pl.List(pl.Float64)})
    return df.with_columns(model_id=pl.lit(model_id))


# ---------------------------------------------------------------- losses


def brier(p: np.ndarray, q: np.ndarray) -> float:
    """Expected Brier score of p when the outcome is drawn from q."""
    return float(((p - q) ** 2).sum() + 1.0 - (q**2).sum())


def log_esp(x: np.ndarray, k: int) -> float:
    """Log e_k(exp(x)): the elementary symmetric polynomial of degree k, in log space."""
    e = np.full(k + 1, -np.inf)
    e[0] = 0.0
    for xi in x:
        e[1:] = np.logaddexp(e[1:], e[:-1] + xi)
    return float(e[k])


def inclusion(lo: np.ndarray, k: int) -> np.ndarray:
    """P(candidate j is in the relevant set | the set has k members).

    For independent candidates with log odds lo: o_j e_{k-1}(o without j) / e_k(o). Sums to k.
    """
    n = len(lo)
    E = np.full((n, k), -np.inf)  # log e_0 .. e_{k-1} of the odds without candidate j (row j)
    E[:, 0] = 0.0
    rows = np.arange(n)
    for i in range(n):
        o = rows != i
        E[o, 1:] = np.logaddexp(E[o, 1:], E[o, :-1] + lo[i])
    return np.exp(lo + E[:, k - 1] - log_esp(lo, k))


def ndcg(p: np.ndarray, rel: np.ndarray, n_ideal: int | None = None, k: int = NDCG_K) -> float:
    """nDCG@k of the ranking by p, in expectation over random orders within ties; unjudged = 0.

    The ideal ranking has n_ideal relevant documents (default: the relevant candidates). The kit
    uses every gold document in the qrels, including those its retriever left out of the
    candidates, so a query's best possible nDCG is below 1 when candidate recall is. The ideal
    never counts fewer than the relevant candidates, so the result is on [0, 1] even when the
    qrels are incomplete; with no relevant document nDCG is undefined, and it raises.
    """
    n, n_rel = len(p), int(rel.sum())
    n_ideal = n_rel if n_ideal is None else max(n_ideal, n_rel)
    if n_ideal == 0:
        raise ValueError("nDCG is undefined for a query with no relevant document")
    m = max(n, n_ideal)
    disc = np.where(np.arange(m) < k, 1.0 / np.log2(np.arange(m) + 2.0), 0.0)
    order = np.argsort(-p, kind="stable")
    ps = p[order]
    gain = np.empty(n)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and ps[j + 1] == ps[i]:
            j += 1
        gain[order[i : j + 1]] = disc[i : j + 1].mean()
        i = j + 1
    ideal = disc[:n_ideal].sum()
    # clip the rounding of a perfect ranking (1 + 4e-16) back onto [0, 1]
    return float(np.clip((gain * rel).sum() / ideal, 0.0, 1.0))


def retrieval_losses(
    p: np.ndarray, rel: np.ndarray, n_qrels: int | None = None
) -> dict[str, float]:
    """Losses for one query, with their uniform-guess values (suffix _u).

    kit is 1 - the kit's nDCG@10 (ideal ranking over all n_qrels gold documents; this reproduces
    the board), kit_c the same with the ideal over the relevant candidates only.
    """
    n, k = len(p), int(rel.sum())
    if k == 0:
        raise ValueError("a retrieval query needs at least one relevant candidate")
    pc = np.clip(p, EPS, 1 - EPS)
    lo = np.log(pc) - np.log1p(-pc)
    b = float(((inclusion(lo, k) - rel) ** 2).sum() / k)
    bu = 1 - k / n
    ll = log_esp(lo, k) - float(lo[rel > 0].sum())
    llu = math.log(math.comb(n, k))
    nd, ndu = ndcg(p, rel, n_qrels), ndcg(np.zeros(n), rel, n_qrels)
    ndc, ndcu = ndcg(p, rel), ndcg(np.zeros(n), rel)
    return {
        "brier": b, "brier_u": bu, "log": ll, "log_u": llu, "kit": 1 - nd, "kit_u": 1 - ndu,
        "brier_oh": b, "brier_oh_u": bu, "log_oh": ll, "log_oh_u": llu,
        "kit_c": 1 - ndc, "kit_c_u": 1 - ndcu,
    }  # fmt: skip


def choice_losses(
    p: np.ndarray, gold: np.ndarray, q: np.ndarray, values: np.ndarray | None
) -> dict[str, float]:
    """Losses for one ChessBench or Habermas question, with their uniform-guess values."""
    n = len(p)
    u = np.full(n, 1.0 / n)
    q1 = gold / gold.sum()
    pc = np.clip(p, EPS, 1.0)
    top = p >= p.max() - 1e-12
    out = {
        "brier": brier(p, q), "brier_u": brier(u, q),
        "log_oh": -math.log(max(float(p[gold > 0].sum()), EPS)),
        "log_oh_u": -math.log(float(gold.sum()) / n),
        "brier_oh": brier(p, q1), "brier_oh_u": brier(u, q1),
        "kit": 1 - float((top & (gold > 0)).sum() / top.sum()),
        "kit_u": 1 - float(gold.sum()) / n,
    }  # fmt: skip
    if values is None:  # Habermas: cross-entropy against the resampled-panel label
        out["log"] = float(-(q * np.log(pc)).sum())
        out["log_u"] = math.log(n)
        out["regret"] = out["regret_u"] = float("nan")
    else:  # ChessBench: the soft label is uniform over the best moves; log is the set's mass
        out["log"], out["log_u"] = out["log_oh"], out["log_oh_u"]
        best = values.max()
        out["regret"] = float((p * (best - values)).sum())
        out["regret_u"] = float((best - values).mean())
    return out


def score(items: pl.DataFrame, resp: pl.DataFrame) -> pl.DataFrame:
    """Per (model, item) losses for every family."""
    lab = {
        r["item_id"]: r
        for r in items.select("item_id", "kind", "gold", "q", "values", "n_qrels").iter_rows(
            named=True
        )
    }
    out = []
    for m, iid, p in resp.select("model_id", "item_id", "p").iter_rows():
        it = lab[iid]
        pv, gold = np.asarray(p), np.asarray(it["gold"])
        if it["kind"] == "retrieval":
            d = retrieval_losses(pv, gold, it["n_qrels"])
            d["regret"] = d["regret_u"] = float("nan")
        else:
            v = None if it["values"] is None else np.asarray(it["values"])
            d = choice_losses(pv, gold, np.asarray(it["q"]), v)
            d["kit_c"], d["kit_c_u"] = d["kit"], d["kit_u"]
        out.append({"model_id": m, "item_id": iid, **d})
    df = pl.DataFrame(out)
    return df.join(items.select("item_id", "benchmark_id", "case_id"), on="item_id")


# ---------------------------------------------------------------- recalibration


def fold_of(case_id: str) -> int:
    """Cross-fitting fold of a case, as score.py assigns them."""
    return _hash(case_id, "fold") % N_FOLDS


def fit_retrieval_slope(lo: Sequence[np.ndarray], rel: Sequence[np.ndarray]) -> float:
    """Slope b of the map logit p~ = b logit p, by penalized conditional maximum likelihood.

    The likelihood is P(the relevant set is R | |R| = k) for independent candidates with odds
    exp(b lo), the forecast the brier and log losses score. A shift a in a + b logit p multiplies
    every odds by exp(a) and cancels given k, so only the slope is identified; positive-only labels
    cannot fit the shift (an ordinary logistic fit would read unjudged candidates as irrelevant).
    The prior is proper.py's: normal around the identity map, SD PRIOR_SD.
    """
    n = max(len(x) for x in lo)
    k = np.array([int(r.sum()) for r in rel])
    L = np.full((len(lo), n), -np.inf)
    for i, x in enumerate(lo):
        L[i, : len(x)] = x
    pad = ~np.isfinite(L)
    gold = np.array([float(x[r > 0].sum()) for x, r in zip(lo, rel, strict=True)])
    rows = np.arange(len(lo))

    def nll(b: float) -> float:
        X = np.where(pad, -np.inf, b * np.where(pad, 0.0, L))
        E = np.full((len(lo), k.max() + 1), -np.inf)
        E[:, 0] = 0.0
        for j in range(n):
            E[:, 1:] = np.logaddexp(E[:, 1:], E[:, :-1] + X[:, j : j + 1])
        return float((E[rows, k] - b * gold).sum()) + 0.5 * (b - 1.0) ** 2 / PRIOR_SD**2

    # convex in b (a log-sum-exp of functions linear in b)
    return float(minimize_scalar(nll, bounds=(1e-3, 20.0), method="bounded").x)


Maps = list[tuple[int, float]]


def _recal_retrieval(
    P: list[np.ndarray], R: list[np.ndarray], fold: np.ndarray
) -> tuple[list[np.ndarray], Maps]:
    lo = [logit(np.clip(p, EPS, 1 - EPS)) for p in P]
    out: list[np.ndarray] = [np.empty(0)] * len(P)
    maps = []
    for f in range(N_FOLDS):
        test = np.flatnonzero(fold == f)
        train = np.flatnonzero(fold != f)
        if not len(test):
            continue
        b = (
            fit_retrieval_slope([lo[i] for i in train], [R[i] for i in train])
            if len(train)
            else 1.0
        )
        maps.append((f, b))
        for i in test:
            out[i] = expit(b * lo[i])
    return out, maps


def _recal_choice(
    P: list[np.ndarray], Q: list[np.ndarray], fold: np.ndarray
) -> tuple[list[np.ndarray], Maps]:
    """Temperature map p~ ∝ p^b, fitted and applied as for the index's other choice questions."""
    sizes = np.array([len(p) for p in P])
    out: list[np.ndarray] = [np.empty(0)] * len(P)
    maps = []
    for f in range(N_FOLDS):
        test = np.flatnonzero(fold == f)
        if not len(test):
            continue
        blocks = []
        for m in np.unique(sizes):
            idx = np.flatnonzero((fold != f) & (sizes == m))
            if len(idx):
                blocks.append((np.stack([P[i] for i in idx]), np.stack([Q[i] for i in idx])))
        theta = fit_map("choice", blocks) if blocks else IDENTITY["choice"]
        maps.append((f, float(theta[0])))
        for i in test:
            out[i] = apply_map("choice", theta, P[i][None, :])[0]
    return out, maps


def recalibrate(items: pl.DataFrame, resp: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Out-of-fold recalibrated probabilities for every model, and the maps fitted.

    Each model gets its own map per benchmark, fitted on the other folds of units (score.py's five
    folds, by case) and applied to the held-out fold. Retrieval: a slope on logit P(relevant)
    (fit_retrieval_slope). ChessBench and Habermas: proper.py's temperature map, fitted against q
    (an even share of the tied best moves; q_boot). Returns responses with p recalibrated, and one
    row per (model, benchmark, fold) with the map's b (below 1: overconfident).
    """
    lab = items.select(
        "item_id",
        "benchmark_id",
        "kind",
        "gold",
        "q",
        fold=pl.col("case_id").map_elements(fold_of, return_dtype=pl.Int64),
    )
    d = resp.join(lab, on="item_id")
    out, maps = [], []
    for (m, b), g in d.group_by("model_id", "benchmark_id", maintain_order=True):
        P = [np.asarray(x) for x in g["p"].to_list()]
        fold = g["fold"].to_numpy()
        if g["kind"][0] == "retrieval":
            R, fit = [np.asarray(x) for x in g["gold"].to_list()], _recal_retrieval
        else:
            R, fit = [np.asarray(x) for x in g["q"].to_list()], _recal_choice
        Pr, mp = fit(P, R, fold)
        out.append(
            pl.DataFrame(
                {"model_id": m, "item_id": g["item_id"], "p": [x.tolist() for x in Pr]},
                schema={"model_id": pl.String, "item_id": pl.String, "p": pl.List(pl.Float64)},
            )
        )
        maps += [{"model_id": m, "benchmark_id": b, "fold": f, "b": v} for f, v in mp]
    return pl.concat(out), pl.DataFrame(maps)


def with_recalibrated(scores: pl.DataFrame, scores_r: pl.DataFrame) -> pl.DataFrame:
    """Add each proper loss after recalibration as <loss>_r."""
    r = scores_r.select("model_id", "item_id", *[pl.col(x).alias(f"{x}_r") for x in RECAL])
    return scores.join(r, on=["model_id", "item_id"], how="left")


# ---------------------------------------------------------------- cells


def cells(scores: pl.DataFrame, loss: str, u: pl.DataFrame | None = None) -> pl.DataFrame:
    """Per (model, benchmark) cells for one loss family, in the index's cell columns.

    y on [0, 1] goes in s_pri as 2 y (the index model reads y = s_pri / 2), the benchmark's
    uniform guess U = 2 y_uniform (from `uniform`, over all its kept units; computed from scores
    when u is None) in c_pri, ss_pri = 1 - y / y_uniform, and se_ss_pri = se(y) / y_uniform, where
    se(y) is the case-clustered SE of the mean loss, as in score.py, carried through to_unit.

    For the proper losses, with y_r the cell's y after out-of-fold recalibration (`<loss>_r`):
    discrimination dscn = (y_uniform - y_r) / y_uniform and miscalibration
    mcbn = (y - y_r) / y_uniform, so ss = dscn - mcbn and s_pri - mcbn c_pri = 2 y_r exactly. Unlike
    score.py these are scaled by the uniform guess alone, as ss is, with no floor for the label's
    spread. The kit losses have neither: a recalibration map doesn't change a ranking or a top pick.

    The reference is the benchmark's U, not the uniform guess over the units the model answered,
    so model.to_uniform leaves these cells unchanged (k = 1) and their base rate is U: these
    benchmarks have no base rate apart from the uniform guess.
    """
    if u is None:
        u = uniform(scores, loss)
    key = ["model_id", "benchmark_id"]
    g = (
        cell_stats(scores, loss, key)
        .join(u.select("benchmark_id", "U"), on="benchmark_id", how="left", validate="m:1")
        .with_columns(
            # share of top picks accepted; for retrieval kit is nDCG, not an accuracy
            accuracy=pl.when(pl.col("benchmark_id").is_in(list(RETRIEVAL)))
            .then(None)
            .otherwise(pl.col("accuracy"))
        )
    )
    y, yu = to_unit(loss, pl.col("m")), pl.col("U") / 2
    yr = to_unit(loss, pl.col("mr").cast(pl.Float64))
    unit = METHODS[loss].unit
    if unit == "log":
        se_y = (-pl.col("m")).exp() * pl.col("se_m")
    elif unit == "brier":
        se_y = pl.col("se_m") / 2
    else:
        se_y = pl.col("se_m")
    return g.with_columns(
        s_pri=2 * y,
        c_pri=2 * yu,
        ss_pri=1 - y / yu,
        se_ss_pri=se_y / yu,
        dscn_pri=(yu - yr) / yu,
        mcbn_pri=(y - yr) / yu,
        metric=pl.lit(loss),
    ).drop("m", "U", "se_m", "mr")


def cell_stats(scores: pl.DataFrame, loss: str, key: list[str]) -> pl.DataFrame:
    """Each cell's n, n_cases, mean loss m, mean recalibrated loss mr, accuracy and SE of m.

    se_m is case-clustered, as score.py computes it: sqrt(sum_c d_c^2 C / (C - 1)) / n, with d_c
    the sum over case c of the loss less the cell mean; accuracy is 1 - the mean kit loss. Every
    sum runs over the units sorted by case and item, so the cells are the same to the last bit
    whatever the order of the rows and on every run: the fit follows those bits, and polars'
    parallel group sums don't keep them.
    """
    lr = f"{loss}_r"
    # dict.fromkeys: the kit method's loss is also the accuracy's column
    cols = list(dict.fromkeys([loss, "kit", *([lr] if lr in scores.columns else [])]))
    s = scores.select(*key, "case_id", "item_id", *cols).sort(*key, "case_id", "item_id")
    rows = []
    for k, g in s.group_by(key, maintain_order=True):
        x = g[loss].to_numpy()
        case = g["case_id"].to_numpy()
        starts = np.flatnonzero(np.r_[True, case[1:] != case[:-1]])
        m = x.sum() / len(x)
        dc = np.add.reduceat(x - m, starts)
        c = len(dc)
        mr = g[lr].to_numpy().sum() / len(x) if lr in g.columns else None
        rows.append(
            (
                *k,
                len(x),
                c,
                float(m),
                None if mr is None else float(mr),
                float(1 - g["kit"].to_numpy().sum() / len(x)),
                float(np.sqrt((dc**2).sum() * c / max(c - 1, 1)) / len(x)),
            )
        )
    schema = [
        *((c, scores.schema[c]) for c in key),
        ("n", pl.UInt32),
        ("n_cases", pl.UInt32),
        ("m", pl.Float64),
        ("mr", pl.Float64),
        ("accuracy", pl.Float64),
        ("se_m", pl.Float64),
    ]
    return pl.DataFrame(rows, schema=schema, orient="row")


def uniform(scores: pl.DataFrame, loss: str) -> pl.DataFrame:
    """Each benchmark's uniform-guess y over its kept items, on the s_pri scale (2 y), as U."""
    lu = f"{loss}_u"
    items = (
        scores.group_by("benchmark_id", "item_id")
        .agg(pl.col(lu).first())
        .sort("benchmark_id", "item_id")
    )
    rows = [
        (b, g.height, float(g[lu].to_numpy().sum() / g.height))
        for (b,), g in items.group_by("benchmark_id", maintain_order=True)
    ]
    mu = pl.DataFrame(
        rows,
        schema=[("benchmark_id", pl.String), ("n_items", pl.UInt32), ("mu", pl.Float64)],
        orient="row",
    )
    return mu.with_columns(U=2 * to_unit(loss, pl.col("mu"))).drop("mu")


def build_cells(
    scores: pl.DataFrame, loss: str | Mapping[str, str], n_models: int
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Cells and uniform-guess references, with the index's coverage rules.

    loss is one method for every benchmark in scores, or a method per benchmark id (each benchmark
    in scores needs one). Units kept: those at least MIN_SHARE of the models answered; cells under
    MIN_COVERAGE of their benchmark's kept units are dropped (score.py's rules for the other
    benchmarks).
    """
    bids = sorted(scores["benchmark_id"].unique().to_list())
    by = dict.fromkeys(bids, loss) if isinstance(loss, str) else dict(loss)
    missing = [b for b in bids if b not in by]
    if missing:
        raise ValueError(f"no scoring method for {missing}")
    counts = scores.group_by("benchmark_id", "item_id").agg(m=pl.len())
    kept = kept_questions(counts, n_models)
    s = scores.join(kept.select("item_id"), on="item_id", how="semi")
    n = s.group_by("model_id", "benchmark_id").agg(n=pl.len())
    thin = thin_cells(n, kept)
    cs: list[pl.DataFrame] = []
    us: list[pl.DataFrame] = []
    for name in sorted({by[b] for b in bids}):
        sb = s.filter(pl.col("benchmark_id").is_in([b for b in bids if by[b] == name]))
        u = uniform(sb, name)
        cs.append(cells(sb, name, u))
        us.append(u)
    c = pl.concat(cs).join(
        thin.select("model_id", "benchmark_id"), on=["model_id", "benchmark_id"], how="anti"
    )
    return c.sort("benchmark_id", "model_id"), pl.concat(us).sort("benchmark_id")
