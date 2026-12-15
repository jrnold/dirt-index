"""Input and output paths, and a guard against writing results where a reboot deletes them."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

RUNS = Path("data/raw/runs.csv")  # one row per index model: name and pinned run file
KIT_SPEC = Path("data/raw/kit/index-0.3.json")  # the Jev Decision Index 0.3 public recipe
REFERENCE = Path("data/reference")  # the cells as first built in system1-bench, for comparison
RUNS_DIR = Path("data/runs")  # public run files (never distributed)
LOCAL_RUNS = Path("data/local_runs")  # our own runs (never distributed)
SCORES = Path("data/scores")  # per-question scores (never distributed)
# per-unit scores of BRIGHT, ToolRet, ChessBench and Habermas (never distributed)
SCORES_CUSTOM = Path("data/scores_custom")
CELL_DIR = Path("data/cells")
CELLS = CELL_DIR / "cells.parquet"  # one row per (model, benchmark): scores and their SEs
UNIFORM = CELL_DIR / "uniform_brier.parquet"  # each benchmark's uniform-guess Brier score
BASE_ACCURACY = CELL_DIR / "base_accuracy.parquet"  # % correct picking the most common answer
FITS = Path("data/fits")
BOOT = Path("data/boot")
CHECKS = Path("data/checks")
SITE = Path("site")
RELEASE = Path("data/release")  # the public dataset tables (scripts/upload_release.py)

# macOS clears /private/tmp at boot, and a Claude Code session scratchpad lives under it.
_EPHEMERAL = ("/tmp", "/private/tmp", "/var/folders", "/private/var/folders")  # noqa: S108


def persistent(path: Path | str) -> Path:
    """Return `path` resolved, or raise ValueError if it sits in a temporary directory."""
    p = Path(path).expanduser().resolve()
    roots = {*_EPHEMERAL, tempfile.gettempdir(), os.environ.get("TMPDIR", "/tmp")}  # noqa: S108
    for root in roots:
        r = Path(root).resolve()
        if p == r or r in p.parents:
            raise ValueError(
                f"{path} is under {root}, which a reboot clears; write results to data/ instead"
            )
    return p
