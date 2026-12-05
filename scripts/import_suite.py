"""Copy the rebuilt suite into data/suite/, verified against the kit's published hashes.

    uv run python scripts/import_suite.py --kit KIT_DIR --work WORK_DIR

Run scripts/rebuild_suite.sh first. Stops if a file is missing or its hash doesn't match edition
0.3, so a scoring run can never use a suite that differs from the published one.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from skill_index.paths import persistent
from skill_index.scoring.suite import EXCLUSIONS, FILES, HASHES, SUITE, sha256_both


def main() -> None:
    """Verify and copy."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", type=Path, required=True, help="the kit checkout")
    ap.add_argument("--work", type=Path, required=True, help="the kit's rebuild work directory")
    ap.add_argument("--out", type=Path, default=SUITE)
    a = ap.parse_args()
    out = persistent(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sources = {name: a.work.expanduser() / rel for name, rel in FILES.items()}
    sources["excluded-questions.json"] = a.kit.expanduser() / EXCLUSIONS
    for name, src in sources.items():
        if not src.exists():
            raise SystemExit(f"missing {src}: run scripts/rebuild_suite.sh first")
        if not sha256_both(src) & HASHES[name]:
            raise SystemExit(f"{name}: hash doesn't match the kit's edition 0.3 value")
        shutil.copyfile(src, out / name)
        print(f"{name}: verified, copied")


if __name__ == "__main__":
    main()
