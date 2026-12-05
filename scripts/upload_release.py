"""Upload the public dataset (data/release/ and the card in release/README.md) to the Hub.

    uv run python scripts/upload_release.py [--repo jrnold/dirt-index] [--public]

Not a pipeline stage: run it by hand after reviewing the tables. Creates the dataset repo if it
doesn't exist, private unless --public, and uploads exactly the seven tables and the card in one
commit whose message names this repo's git commit; any other parquet on the Hub is removed.
Refuses to run with uncommitted changes, so every upload can be traced to the code and dvc.lock
that built it. Needs `hf auth login` with write access.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

from skill_index.paths import RELEASE

TABLES = (
    "models",
    "cells",
    "benchmarks",
    "domains",
    "index_draws",
    "skill_draws",
    "benchmark_draws",
)
CARD = Path("release/README.md")


def git(*args: str) -> str:
    """A git command's output in this repo."""
    return subprocess.run(  # noqa: S603
        ["git", *args],  # noqa: S607
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def main() -> None:
    """Check, stage and upload."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="jrnold/dirt-index")
    ap.add_argument(
        "--public", action="store_true", help="create the repo public (default private)"
    )
    a = ap.parse_args()
    if git("status", "--porcelain"):
        raise SystemExit(
            "uncommitted changes: commit first so the upload names the code that built it"
        )
    files = [RELEASE / f"{t}.parquet" for t in TABLES]
    missing = [str(f) for f in [*files, CARD] if not f.exists()]
    if missing:
        raise SystemExit(f"missing {missing}: run dvc repro site")
    sha = git("rev-parse", "HEAD")
    api = HfApi()
    api.create_repo(a.repo, repo_type="dataset", private=not a.public, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for f in [*files, CARD]:
            shutil.copyfile(f, Path(tmp) / f.name)
        info = api.upload_folder(
            repo_id=a.repo,
            repo_type="dataset",
            folder_path=tmp,
            delete_patterns=["*.parquet"],  # drop tables no longer released
            commit_message=f"Release from dirt-index {sha[:8]}",
            commit_description=f"Built by jrnold/dirt-index at commit {sha}.",
        )
    print(f"uploaded to {a.repo}: {info.commit_url}")


if __name__ == "__main__":
    main()
