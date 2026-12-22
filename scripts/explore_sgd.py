"""Exploratory: check SGD/SGD-X answer keys against what models chose.

    uv run --frozen python scripts/explore_sgd.py   (from a checkout with data/suite and data/runs)

Writes data/explore/sgd/choices.parquet (every model's choice per question) and items.parquet
(gold, strong and weak quartile modal choices, labeled turn, dialogue length). Local only:
both identify questions. Not part of the pipeline.
"""

# ruff: noqa
import sys, gzip, json, csv, duckdb
from pathlib import Path

sys.path.insert(0, "scripts")
sys.path.insert(0, str(Path(__file__).parent))

import polars as pl
from score import results_file

rows = list(csv.DictReader(open("data/raw/runs.csv")))
out = []
for r in rows:
    p = results_file(r)
    op = gzip.open if open(p, "rb").read(2) == b"\x1f\x8b" else open
    with op(p, "rt") as f:
        for line in f:
            if "SGD-service-given-intent" not in line:
                continue
            d = json.loads(line)
            a = (d.get("response") or {}).get("answers", {}).get("intent", {}) or {}
            pr = a.get("probabilities") or {}
            ch = max(pr, key=lambda k: pr[k]) if pr else a.get("choice")
            out.append(
                {
                    "model_id": r["model_id"],
                    "group_id": d.get("group_id") or d.get("run_id") or d.get("id"),
                    "choice": ch,
                    "p_choice": pr.get(ch) if pr else None,
                    "p_none": pr.get("NONE"),
                }
            )
df = pl.DataFrame(out)
df.write_parquet("data/explore/sgd/choices.parquet")
print(df.height, df["model_id"].n_unique())

W = "data/explore"
rows = [
    json.loads(l)
    for l in gzip.open("data/suite/selected-rows.jsonl.gz", "rt")
    if '"SGD-service-given-intent' in l
]
meta = pl.DataFrame(
    [
        {
            "cid": r["id"].split("SGD-service-given-intent:")[-1],
            "turn": r["metadata"]["provenance"]["turn_index"],
            "hist": len(r["state"]["history"]),
            "dlg": r["metadata"]["provenance"]["dialogue_id"] + "|" + r["state"]["service"],
            "gold": r["expected"]["intent"],
            "k": len(r["questions"]["intent"]["criteria"]),
        }
        for r in rows
    ]
)
ch = pl.read_parquet(f"{W}/sgd/choices.parquet").with_columns(
    cid=pl.col("group_id").str.split("SGD-service-given-intent:").list.last()
)
th = pl.read_parquet("data/experimental/dimensions/model_scores_k3.parquet").select(
    "model_id", "f1"
)
con = duckdb.connect()
[con.register(n, v) for n, v in [("meta", meta), ("ch", ch), ("th", th)]]
con.sql(
    "create table d as select ch.*, meta.*, th.f1, ntile(4) over (order by th.f1) q, (choice=gold)::int ok from ch join meta using(cid) join th using(model_id)"
)
print(con.sql("select count(*), count(distinct cid) from d"))
print("gold distribution:")
print(con.sql("select gold='NONE' none, count(distinct cid) n from d group by 1"))
print("relative position of labeled turn (turn/hist):")
print(
    con.sql("""select case when turn<2 then 'first user turn' when turn+2>=hist then 'last user turn' else 'middle' end pos,
 count(distinct cid) items, round(avg(ok) filter (q=1),2) acc_weak, round(avg(ok) filter (q=4),2) acc_strong from d group by 1 order by 1""")
)
print("same dialogue+service shown twice with different gold (identical input):")
print(
    con.sql(
        """with g as (select dlg, count(distinct cid) n, count(distinct gold) ng from d group by 1) select n, ng, count(*) from g where n>1 group by all order by all"""
    )
)
print("strong models' modal choice vs gold:")
print(
    con.sql("""with m as (select cid, gold, mode(choice) filter (q=4) strong, mode(choice) filter (q=1) weak, any_value(turn) turn, any_value(hist) hist from d group by cid, gold)
 select gold='NONE' gold_none, strong='NONE' strong_none, (strong=gold) strong_ok, count(*) from m group by all order by all""")
)
con.sql(
    """copy (select cid, gold, mode(choice) filter (q=4) strong, mode(choice) filter (q=1) weak, avg(ok) filter (q=4) acc_strong, avg(ok) filter (q=1) acc_weak, any_value(turn) turn, any_value(hist) hist, any_value(dlg) dlg from d group by cid, gold) to '"""
    + W
    + """/sgd/items.parquet'"""
)
