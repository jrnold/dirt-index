"""Exploratory: HLE keys against strong and weak models' choices. Run explore_choices.py HLE-text-MC first. Local only."""

# ruff: noqa
import gzip, json, duckdb, polars as pl

SUITE = "data/suite/selected-rows.jsonl.gz"
rows = [json.loads(l) for l in gzip.open(SUITE, "rt") if '"HLE-text-MC' in l]


def rec(r):
    c = r["questions"]["q1"]["criteria"]
    g = r["expected"]["q1"]
    by_len = sorted(c, key=lambda x: len(c[x]), reverse=True)
    return {
        "cid": r["id"].split("HLE-text-MC:")[-1],
        "gold": g,
        "k": len(c),
        "cat": r["provenance"].get("category"),
        "subj": r["provenance"].get("raw_subject"),
        "gold_longest": by_len[0] == g,
    }


meta = pl.DataFrame([rec(r) for r in rows])
con = duckdb.connect()
con.register("meta", meta)
con.register("ch", pl.read_parquet("data/explore/choices/HLE-text-MC.parquet"))
con.register(
    "th",
    pl.read_parquet("data/experimental/dimensions/model_scores_k3.parquet").select(
        "model_id", "f1"
    ),
)
con.sql("""create table d as
 select ch.*, meta.*, th.f1, ntile(4) over (order by th.f1) q4, (choice=gold)::int ok
 from (select distinct on (model_id, cid) * from ch) ch join meta using(cid) join th using(model_id)
 where cid in (select split_part(case_id, 'HLE-text-MC:', -1) from 'data/scores/items.parquet' where benchmark_id='di:HLE')""")
print(con.sql("select count(*), count(distinct cid), count(distinct model_id) from d"))

print("letter: share of keys, of strong choices, of weak choices")
print(
    con.sql("""with g as (select gold l, count(*)/sum(count(*)) over () g from meta where cid in (select cid from d) group by 1),
 s as (select choice l, count(*)/sum(count(*)) over () s from d where q4=4 group by 1),
 w as (select choice l, count(*)/sum(count(*)) over () w from d where q4=1 group by 1)
 select l, round(g,3) g, round(s,3) s, round(w,3) w from g full join s using(l) full join w using(l) order by l limit 8""")
)

print(
    con.sql("""select q4, round(avg(ok),3) acc, round(avg(1.0/k),3) chance, round(avg(p_choice),2) conf,
 round(avg(ok) filter (gold_longest), 2) acc_gold_longest from d group by 1 order by 1""")
)

print("by category:")
print(
    con.sql("""select cat, count(distinct cid) n, round(avg(ok) filter (q4=1),2) weak, round(avg(ok) filter (q4=4),2) strong,
 round(avg(1.0/k),2) chance from d group by 1 order by n desc""")
)

con.sql("""create table it as
 with m as (select cid, mode(choice) sm from d where q4=4 group by cid)
 select cid, any_value(gold) gold, any_value(k) k, any_value(cat) cat, any_value(gold_longest) gl, any_value(m.sm) sm,
  avg((choice=m.sm)::int) filter (q4=4) agree, avg(ok) filter (q4=4) acc_s, avg(ok) filter (q4=1) acc_w
 from d join m using(cid) group by cid""")
print("strong-model agreement on one option, and whether that option is the key:")
print(
    con.sql("""select case when agree>=0.8 then 'a >=80%' when agree>=0.5 then 'b 50-80%' else 'c <50%' end agree, count(*) n,
 round(avg((sm=gold)::int),2) modal_is_key, round(avg(acc_s),2) acc_s, round(avg(acc_w),2) acc_w from it group by 1 order by 1""")
)
print(
    "key is the longest option:",
    con.sql("select round(avg(gl::int),2), round(avg(1.0/k),2) from it").fetchall(),
)
con.sql("copy it to 'data/explore/choices/hle_items.parquet'")
