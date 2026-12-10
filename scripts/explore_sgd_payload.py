"""Exploratory: did each model get identical SGD inputs across turns of one dialogue? Local only."""
# ruff: noqa

import sys, gzip, json, csv, collections

sys.path.insert(0, "scripts")
from score import results_file

rows = list(csv.DictReader(open("data/raw/runs.csv")))
svc = {}
for l in gzip.open("data/suite/selected-rows.jsonl.gz", "rt"):
    if '"SGD-service-given-intent' in l:
        x = json.loads(l)
        svc[x["id"].split("SGD-service-given-intent:")[-1]] = x["state"]["service"]
# per model: do questions from the same dialogue+service share one payload hash / token count?
tot = collections.Counter()
srcs = collections.Counter()
for r in rows:
    p = results_file(r)
    op = gzip.open if open(p, "rb").read(2) == b"\x1f\x8b" else open
    g = collections.defaultdict(set)
    t = collections.defaultdict(set)
    has = False
    with op(p, "rt") as f:
        for line in f:
            if "SGD-service-given-intent" not in line:
                continue
            d = json.loads(line)
            gid = d.get("group_id") or d.get("run_id") or d.get("id")
            cid = gid.split("SGD-service-given-intent:")[-1]
            dlg = ":".join(cid.split(":")[:2]) + "|" + svc.get(cid, "?")
            h = d.get("payload_sha256")
            tok = ((d.get("response") or {}).get("usage") or {}).get("input_tokens")
            if h:
                g[dlg].add((gid, h))
                has = True
            if tok:
                t[dlg].add((gid, tok))
    multi = [v for v in g.values() if len({x for x, _ in v}) > 1]
    same_hash = sum(len({h for _, h in v}) == 1 for v in multi)
    tmulti = [v for v in t.values() if len({x for x, _ in v}) > 1]
    same_tok = sum(len({k for _, k in v}) == 1 for v in tmulti)
    tot["models"] += 1
    tot["with_hash"] += has
    tot["with_tokens"] += bool(tmulti)
    tot["dlg_multi"] += len(multi)
    tot["dlg_same_hash"] += same_hash
    tot["tok_multi"] += len(tmulti)
    tot["tok_same"] += same_tok
    srcs[r["source"]] += 1
    if len(multi) - same_hash:
        print(r["model_id"], len(multi), len(multi) - same_hash)
print(dict(tot), dict(srcs))
