"""Exploratory: cfcolor and Humicroedit keys against strong and weak models' choices.

    uv run --frozen python scripts/explore_choices.py CFColor-preference
    uv run --frozen python scripts/explore_choices.py Humicroedit
    uv run --frozen python scripts/explore_pairwise.py

Both are two-option benchmarks whose keys come from human ratings. For each, prints position
bias, accuracy by how far apart the human ratings were, and how often the strongest models agree
on an answer and whether that answer is the key. Writes data/explore/choices/{family}_items.parquet
(local only: identifies questions). Not part of the pipeline.
"""

# ruff: noqa
from __future__ import annotations

import ast
import gzip
import json
from pathlib import Path
from typing import Any

import duckdb
import polars as pl

SUITE = Path("data/suite/selected-rows.jsonl.gz")
CH = Path("data/explore/choices")


def field(r: dict[str, Any], k: str) -> dict[str, Any]:
    v = r.get(k)
    return ast.literal_eval(v) if isinstance(v, str) and v else (v or {})


def meta() -> dict[str, pl.DataFrame]:
    """Per question: key, the human rating gap, and the first option's label."""
    out: dict[str, list[dict[str, Any]]] = {"CFColor-preference": [], "Humicroedit": []}
    with gzip.open(SUITE, "rt") as f:
        for line in f:
            if '"CFColor-preference' not in line and '"Humicroedit:test' not in line:
                continue
            r = json.loads(line)
            fam = r["family"]
            m, e = field(r, "metadata"), field(r, "expected")
            if fam == "CFColor-preference":
                out[fam].append(
                    {
                        "cid": r["id"],
                        "gold": e["preference"],
                        "gap": float(m["rating_gap"]),
                        "user": str(m["user_id"]),
                        "first": "A",
                    }
                )
            elif fam == "Humicroedit":
                g = m["human_mean_grades"]
                out[fam].append(
                    {
                        "cid": r["id"].removeprefix("Humicroedit:"),
                        "gold": e["answer"],
                        "gap": abs(g[0] - g[1]),
                        "user": "",
                        "first": "headline_1",
                    }
                )
    return {k: pl.DataFrame(v) for k, v in out.items()}


def analyze(fam: str, m: pl.DataFrame, bench: str) -> None:
    con = duckdb.connect()
    con.register("m", m)
    con.register("ch", pl.read_parquet(CH / f"{fam}.parquet"))
    con.register(
        "th",
        pl.read_parquet("data/experimental/dimensions/model_scores_k3.parquet").select(
            "model_id", "f1"
        ),
    )
    scored = f"select split_part(item_id, '|', 1) from 'data/scores/items.parquet' where benchmark_id='{bench}'"
    con.sql(f"""create table d as select ch.*, m.*, ntile(4) over (order by th.f1) q4, (choice=gold)::int ok
      from (select distinct on (model_id, cid) * from ch) ch join m using(cid) join th using(model_id)
      where exists (select 1 from ({scored}) s(x) where x like '%' || ch.cid)""")
    print(f"\n=== {fam}: {con.sql('select count(distinct cid) from d').fetchall()[0][0]} questions")
    print(
        con.sql(f"""select round(avg((gold=first)::int),3) key_is_first,
      round(avg((choice=first)::int) filter (q4=4),3) strong_pick_first,
      round(avg((choice=first)::int) filter (q4=1),3) weak_pick_first from d""")
    )
    print(
        con.sql(
            """select q4, round(avg(ok),3) acc, round(avg(p_choice),2) conf from d group by 1 order by 1"""
        )
    )
    print("accuracy by human rating gap (quartiles of gap):")
    print(
        con.sql("""with g as (select cid, any_value(gap) gap from d group by cid),
      b as (select cid, gap, ntile(4) over (order by gap) gq from g)
      select gq, round(min(b.gap),2) lo, round(max(b.gap),2) hi, count(distinct cid) n,
       round(avg(ok) filter (q4=1),3) weak, round(avg(ok) filter (q4=4),3) strong
      from d join b using(cid) group by gq order by gq""")
    )
    con.sql("""create table it as
      with s as (select cid, mode(choice) sm from d where q4=4 group by cid)
      select cid, any_value(gold) gold, any_value(gap) gap, any_value(sm) sm,
       avg((choice=sm)::int) filter (q4=4) agree, avg(ok) filter (q4=4) acc_s, avg(ok) filter (q4=1) acc_w,
       avg(ok) acc_all from d join s using(cid) group by cid""")
    print("strong-model agreement, and whether the agreed option is the key:")
    print(
        con.sql("""select case when agree>=0.9 then 'a >=90%' when agree>=0.7 then 'b 70-90%' else 'c <70%' end agree,
      count(*) n, round(avg((sm=gold)::int),2) modal_is_key, round(avg(gap),2) mean_gap from it group by 1 order by 1""")
    )
    if fam == "CFColor-preference":
        print("how much is user-specific: per-user accuracy spread (strong models):")
        print(
            con.sql("""with u as (select user, avg(ok) a, count(distinct cid) n from d where q4=4 group by user)
          select count(*) users, round(avg(n),1) q_per_user, round(stddev(a),3) sd_user_acc,
           round(sqrt(avg(a*(1-a)/n)),3) sd_expected_by_chance from u""")
        )
    con.sql(f"copy it to '{CH / (fam + '_items.parquet')}'")


def main() -> None:
    ms = meta()
    analyze("CFColor-preference", ms["CFColor-preference"], "di:cfcolor")
    analyze("Humicroedit", ms["Humicroedit"], "di:Humicroedit")


if __name__ == "__main__":
    main()
