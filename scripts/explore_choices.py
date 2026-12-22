"""Exploratory: every model's chosen option and probabilities for one task family.

    uv run --frozen python scripts/explore_choices.py HLE-text-MC   (needs data/runs, data/suite)

Writes data/explore/choices/{family}.parquet: model_id, cid (case id without the family prefix),
question key, chosen option, its probability, and the full probability vector as JSON. Local only:
it identifies questions. Not part of the pipeline.
"""

from __future__ import annotations

import csv
import gzip
import json
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from score import results_file

from dirt.paths import persistent


def main() -> None:
    """Extract the choices for the family named on the command line."""
    fam = sys.argv[1]
    out = []
    runs = list(csv.DictReader(Path("data/raw/runs.csv").read_text().splitlines()))
    for r in runs:
        p = results_file(r)
        with p.open("rb") as fh:
            op = gzip.open if fh.read(2) == b"\x1f\x8b" else open
        with op(p, "rt") as f:
            for line in f:
                if f'"{fam}' not in line and f":{fam}:" not in line:
                    continue
                d = json.loads(line)
                ids = [d.get(k) or "" for k in ("run_id", "group_id", "id")]
                gid = next((x for x in ids if fam in x), "")
                if not gid:
                    continue
                for q, a in ((d.get("response") or {}).get("answers") or {}).items():
                    pr = (a or {}).get("probabilities") or {}
                    ch = max(pr, key=lambda k: pr[k]) if pr else (a or {}).get("choice")
                    out.append(
                        {
                            "model_id": r["model_id"],
                            "cid": gid.split(f"{fam}:")[-1],
                            "q": q,
                            "choice": ch,
                            "p_choice": pr.get(ch) if pr else None,
                            "probs": json.dumps(pr),
                        }
                    )
    o = persistent(Path("data/explore/choices"))
    o.mkdir(parents=True, exist_ok=True)
    df = pl.DataFrame(out)
    df.write_parquet(o / f"{fam}.parquet", compression="zstd")
    print(fam, df.height, "answers from", df["model_id"].n_unique(), "models")


if __name__ == "__main__":
    main()
