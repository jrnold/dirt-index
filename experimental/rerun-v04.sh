#!/bin/zsh
# Rerun the domain-factor models and the dimensions analysis on the v0.4 cells (38 benchmarks).
set -e
cd "${0:A:h}"
M=(one testlet bifactor bifactor_r lkj nn2p nn3p)
for m in $M; do dvc repro -s fit-holdout@$m; done
for m in $M; do dvc repro -s fit-index@$m; done
dvc repro -s compare-elpd
for m in testlet bifactor bifactor_r; do dvc repro -s compare-bifactor@$m; done
dvc repro -s compare-lkj
for m in nn2p nn3p; do dvc repro -s compare-nn@$m; done
dvc repro -s dimensions
echo ALL DONE
