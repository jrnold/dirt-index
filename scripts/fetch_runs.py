"""Download the index models' public run files, pinned by commit.

    uv run python scripts/fetch_runs.py

Reads data/raw/runs.csv: one row per index model. Rows with source "hf" are downloaded from the
submitter's Hugging Face dataset at the pinned commit into data/runs/<repo>/<run>/. Gated datasets
need access granted on the Hub and a token (`hf auth login`). Rows with source "local" are our
own runs, which are not published; scripts/run_local_models.py makes them (data/local_runs/).
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import polars as pl
from huggingface_hub import hf_hub_download

from skill_index.paths import RUNS, RUNS_DIR, persistent


def run_dir(row: dict[str, str]) -> Path:
    """Where a public run's results file goes."""
    return RUNS_DIR / row["repo"].replace("/", "__") / row["run"].split("/", 1)[-1]


def main() -> None:
    """Download every public run that isn't already there."""
    ap = argparse.ArgumentParser()
    ap.parse_args()
    persistent(RUNS_DIR).mkdir(parents=True, exist_ok=True)
    runs = pl.read_csv(RUNS).filter(source="hf")
    for r in runs.iter_rows(named=True):
        dest = run_dir(r)
        dest.mkdir(parents=True, exist_ok=True)
        name = Path(r["results_file"]).name
        if (dest / name).exists():
            continue
        path = hf_hub_download(r["repo"], r["results_file"], repo_type="dataset", revision=r["sha"])
        shutil.copyfile(path, dest / name)
        print(f"{r['model_id']}: {r['repo']}@{r['sha'][:8]}", flush=True)
    print(f"{runs.height} public runs in {RUNS_DIR}")


if __name__ == "__main__":
    main()
