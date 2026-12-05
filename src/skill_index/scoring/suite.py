"""The rebuilt Jev Decision Index 0.3 public suite (questions and answers).

The suite is not redistributed: the kit rebuilds it from its public sources
(`scripts/rebuild_suite.sh`), and `scripts/import_suite.py` copies the three row files and the
kit's question exclusions into data/suite/, checking each against the hash the kit publishes for
edition 0.3. data/suite/ is a stage output that is never distributed.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

SUITE = Path("data/suite")
# Row files, relative to the kit's rebuild work directory.
FILES = {
    "selected-rows.jsonl.gz": "artifacts/benchmark-suite/release-v2-rebuilt/selected-rows.jsonl.gz",
    "added-rows.jsonl.gz": "artifacts/benchmark-suite/release-v2-rebuilt/added-rows.jsonl.gz",
    "gsm8k-rows.jsonl.gz": "artifacts/benchmark-suite/release-v3-rebuilt/gsm8k-rows.jsonl.gz",
}
EXCLUSIONS = "hub/excluded-questions.json"  # relative to the kit checkout
# Published by the kit (decision_index/editions.py, edition 0.3), of the gzip or its content.
HASHES = {
    "selected-rows.jsonl.gz": {
        "25aac5e890a54a3172c7a0c184b4cc8b9a43f10b6ee89bbad8da923be423c656",
        "b2b56d6fb636837ca469e689087bdbf373dda8de7638aa2da6793e6eda0792d5",
    },
    "added-rows.jsonl.gz": {"7429f3c9cdddb772c1cfc42bb2a45e8516b0032152b746e6929f1c8b52f4ce89"},
    "gsm8k-rows.jsonl.gz": {"759334894858a37d6bd7bd07298eac8e55da236e31dad327ccd06a9979f4738a"},
    "excluded-questions.json": {"331df32d4b719c7db43214d0e5d85859d39c3b2eb7d0b3812214cce150155e81"},
}


def sha256_both(path: Path) -> set[str]:
    """SHA-256 of the file and, for gzip files, of its uncompressed content."""
    out = {hashlib.sha256(path.read_bytes()).hexdigest()}
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as f:
            out.add(hashlib.sha256(f.read()).hexdigest())
    return out


def suite_rows(suite: Path = SUITE) -> Iterator[dict[str, Any]]:
    """Every suite row, from the three row files, in file order."""
    for name in FILES:
        with gzip.open(suite / name, "rt") as f:
            for line in f:
                yield json.loads(line)


def run_id(row: dict[str, Any]) -> str:
    """The row's run id, which results rows carry."""
    return str(row["_evaluation"]["run_id"])
