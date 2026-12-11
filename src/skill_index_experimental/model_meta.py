"""Experimental: what each index model's run file says about the model behind it.

    cd experimental && dvc repro -s model-meta
    uv run --frozen --group experimental python -m skill_index_experimental.model_meta

Reads the first records of each model's results file (data/runs/, data/local_runs/) and writes
data/experimental/model_meta/model_meta.parquet: the model name the server reported, the
inference engine, the median time per call, the run date, and a size parsed from the names. Not
part of the index: a stage of experimental/dvc.yaml.
"""

from __future__ import annotations

import gzip
import json
import re
import sys
from collections import Counter
from pathlib import Path
from statistics import median

import polars as pl

from skill_index.paths import LOCAL_RUNS, RUNS, RUNS_DIR, persistent

OUT = Path("data/experimental/model_meta/model_meta.parquet")
N_RECORDS = 400
SERVED = re.compile(r"""['"]model['"]\s*:\s*['"]([^'"]+)['"]""")
SIZE = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)\s*[bB](?![a-zA-Z])")


def results_file(row: dict[str, str]) -> Path:
    """A model's results file, as scripts/score.py finds it (scripts/fetch_runs.py's layout)."""
    if row["source"] == "local":
        return LOCAL_RUNS / row["local_name"] / "results.jsonl.gz"
    return (
        RUNS_DIR
        / row["repo"].replace("/", "__")
        / row["run"].split("/", 1)[-1]
        / Path(row["results_file"]).name
    )


def opener(path: Path):  # noqa: ANN201
    """Open a results file, gzipped or not."""
    return gzip.open(path, "rt") if path.suffix == ".gz" else path.open()


def size_b(*names: str) -> float | None:
    """Parameter count in billions from the first name that states one, such as '27B' or '0.8b'."""
    for n in names:
        m = SIZE.search(n or "")
        if m:
            return float(m.group(1))
    return None


def meta(row: dict[str, str]) -> dict[str, object]:
    """Summary of the first N_RECORDS records of one model's results file."""
    path = results_file(row)
    served: Counter[str] = Counter()
    engines: Counter[str] = Counter()
    wall, started = [], []
    with opener(path) as f:
        for k, line in enumerate(f):
            if k >= N_RECORDS:
                break
            r = json.loads(line)
            m = SERVED.search(str(r.get("response", "")))
            if m:
                served[m.group(1)] += 1
            engines[str(r.get("engine"))] += 1
            if r.get("model_request_wall_ms") is not None:
                wall.append(float(r["model_request_wall_ms"]))
            if r.get("started_utc"):
                started.append(r["started_utc"])
    top = served.most_common(1)[0][0] if served else None
    return {
        "model_id": row["model_id"],
        "di_model": row["di_model"],
        "repo": row["repo"],
        "source": row["source"],
        "served_model": top,
        "n_served_names": len(served),
        "engine": engines.most_common(1)[0][0] if engines else None,
        "median_call_ms": median(wall) if wall else None,
        "first_started": min(started) if started else None,
        "size_b": size_b(top or "", row["di_model"], row["model_id"]),
    }


def main() -> None:
    """Write one row per index model."""
    rows = pl.read_csv(RUNS, infer_schema=False).to_dicts()
    out = []
    for row in rows:
        try:
            out.append(meta(row))
        except (OSError, ValueError) as e:
            print(f"{row['model_id']}: {e}", file=sys.stderr)
    df = pl.DataFrame(out)
    out_path = persistent(OUT)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out_path, compression="zstd")
    print(f"wrote {OUT}: {df.height} models")
    with pl.Config(tbl_rows=12, fmt_str_lengths=50):
        print(df.select("model_id", "served_model", "engine", "median_call_ms", "size_b"))
        print(df.group_by("engine").len().sort("len", descending=True))


if __name__ == "__main__":
    main()
