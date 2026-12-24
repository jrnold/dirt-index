"""Download the run files of the models scored on the frozen curves, pinned by commit.

    uv run python scripts/fetch_new_runs.py

Reads data/raw/runs_new.csv (the columns of runs.csv) and writes data/runs_new/<model_id>/. These
models are not in the fit: scripts/score_new.py scores them and scripts/fit_new.py places them on
the fitted benchmark curves. Rows with source "local" are our own paid runs, already in
data/local_runs_new/ (scripts/run_new_local_models.py), and aren't downloaded. Never distributed.
"""

from __future__ import annotations

import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import polars as pl
from huggingface_hub import hf_hub_download

from dirt.paths import persistent

RUNS_NEW = Path("data/raw/runs_new.csv")
RUNS_NEW_DIR = Path("data/runs_new")
LOCAL_RUNS_NEW = Path("data/local_runs_new")


def new_results_file(row: dict[str, str]) -> Path:
    """Where a new model's results file goes."""
    if row["source"] == "local":
        return LOCAL_RUNS_NEW / row["local_name"] / "results.jsonl.gz"
    return RUNS_NEW_DIR / row["model_id"] / Path(row["results_file"]).name


def fetch(row: dict[str, str]) -> str:
    """Download one run unless it is already there; returns a line to print."""
    dest = new_results_file(row)
    if not dest.exists():
        path = hf_hub_download(
            row["repo"], row["results_file"], repo_type="dataset", revision=row["sha"]
        )
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        shutil.copyfile(path, part)
        part.rename(dest)
    return f"{row['model_id']}: {row['repo']}@{row['sha'][:8]}"


def main() -> None:
    """Download every run in the list."""
    persistent(RUNS_NEW_DIR).mkdir(parents=True, exist_ok=True)
    rows = list(pl.read_csv(RUNS_NEW).filter(source="hf").iter_rows(named=True))
    with ThreadPoolExecutor(6) as ex:
        for line in ex.map(fetch, rows):
            print(line, flush=True)
    print(f"{len(rows)} new runs in {RUNS_NEW_DIR}")


if __name__ == "__main__":
    main()
