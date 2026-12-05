#!/usr/bin/env bash
# Rebuild the Jev Decision Index 0.3 public suite with the kit, at the commit this index used.
#
#   bash scripts/rebuild_suite.sh [DIR]      # DIR defaults to ~/data/decision-index
#
# Clones the kit (github.com/apolinario/decision-index) into DIR/kit at commit 25c6ec7b, makes a
# worktree DIR/kit-sgdold with one line reverted (below), and rebuilds the suite into DIR/work.
# About 7 GB of downloads, 17 GB of working space and 30 to 90 minutes. Needs uv, git, and a
# Hugging Face login (`hf auth login`) with access granted to the gated dataset cais/hle. Safe to
# rerun: the kit reuses finished downloads.
#
# Why the revert: the kit's SGD builder was fixed on 2026-10-13 (copy the dialogue history per row),
# but the published 0.3 suite was frozen with the old behavior, so a stock rebuild fails the
# edition's hash. With the line reverted the rebuild matches all four published hashes, which
# scripts/import_suite.py checks.
#
# The suite holds the questions and answers. The kit asks that rebuilt copies stay private: never
# commit or publish DIR/work or data/suite/.
set -euo pipefail
KIT_COMMIT=25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d
dir="${1:-$HOME/data/decision-index}"
mkdir -p "$dir"
kit="$dir/kit"
old="$dir/kit-sgdold"
if [ ! -d "$kit/.git" ]; then
  git clone https://github.com/apolinario/decision-index "$kit"
fi
git -C "$kit" fetch --quiet origin "$KIT_COMMIT" 2>/dev/null || true
git -C "$kit" checkout --quiet --detach "$KIT_COMMIT"
if [ ! -d "$old" ]; then
  git -C "$kit" worktree add --detach "$old" "$KIT_COMMIT"
  f="$old/decision_index/suite/build/adapters_mechanical.py"
  python3 - "$f" <<'PY'
import sys
p = sys.argv[1]
t = open(p).read()
a, b = '"history": list(history)', '"history": history'
if t.count(a) != 1:
    sys.exit(f"{p}: expected one {a!r}; is the kit at the right commit?")
open(p, "w").write(t.replace(a, b))
PY
fi
if [ ! -x "$kit/.venv/bin/python" ]; then
  (cd "$kit" && uv venv --quiet && uv pip install --quiet -e .)
fi
hf auth whoami >/dev/null || { echo "not logged in to Hugging Face: run hf auth login"; exit 1; }
cd "$old"
export HF_HUB_DISABLE_XET=1
echo "start $(date -u +%FT%TZ) kit ${KIT_COMMIT:0:7} + SGD history revert"
"$kit/.venv/bin/python" -m decision_index suite rebuild --edition 0.3 --work "$dir/work"
echo "end $(date -u +%FT%TZ); next: dvc repro suite (reads params.yaml local.kit and local.kit_work)"
