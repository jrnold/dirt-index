"""Run the three models without public run files through the kit, with your API keys.

    TYPESAFE_API_KEY=... OPENROUTER_API_KEY=... uv run python scripts/run_local_models.py \
        --kit ~/data/decision-index/kit [--models jev pplx13 pplxflash13]

Paid and slow: Jev 1.14 cost about $8 to $11 and 2.5 hours (TypeSafe API); the two Perplexity
Deciders ran on OpenRouter's free tier in a few hours each. API outputs aren't deterministic, so a
rerun gives cells close to, not equal to, the published ones. This is the `local-runs` stage, which
is frozen: `dvc repro` doesn't run it. To rerun: `dvc unfreeze local-runs && dvc repro local-runs
&& dvc freeze local-runs`.

Recipe (as first run, 2026-11-21). The requests are the suite rows of an official edition 0.3 run
(the 140,620 rows that the public `wyat-1-800m-public03` run answered), in suite order, split
round-robin into 8 shards. Each model's shards run in parallel through the kit's http engine, each
up to 3 passes (a pass resumes the shard's results file). The shard results are merged into
data/local_runs/<name>/results.jsonl.gz, keeping a row's ok attempt over its earlier errors.
Run files are never published.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import polars as pl
from huggingface_hub import hf_hub_download

from skill_index.paths import LOCAL_RUNS, RUNS, persistent
from skill_index.scoring.suite import FILES, SUITE

N_BASE = 8
OFFICIAL_RUN = "di__wyat1800m"  # its public run fixes which suite rows an official run asks
MODELS = {
    "jev": ("https://api.typesafe.ai", "jev-1.14.0", "TYPESAFE_API_KEY", 8),
    "pplx13": (
        "https://openrouter.ai/api",
        "perplexity/pplx-decider-v1.3:free",
        "OPENROUTER_API_KEY",
        4,
    ),
    "pplxflash13": (
        "https://openrouter.ai/api",
        "perplexity/pplx-decider-flash-v1.3:free",
        "OPENROUTER_API_KEY",
        4,
    ),
}


def official_ids() -> set[str]:
    """The run ids an official edition 0.3 run asks, from a public run pinned in runs.csv."""
    r = pl.read_csv(RUNS).filter(model_id=OFFICIAL_RUN).row(0, named=True)
    path = hf_hub_download(r["repo"], r["results_file"], repo_type="dataset", revision=r["sha"])
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        return {json.loads(line)["run_id"] for line in f}


def base_shards(work: Path) -> list[Path]:
    """The official run's suite rows in suite order, split round-robin into N_BASE shards."""
    paths = [work / f"shard{k}.jsonl.gz" for k in range(N_BASE)]
    if all(p.exists() for p in paths):
        return paths
    ids = official_ids()
    rows = []
    for name in FILES:
        with gzip.open(SUITE / name, "rt") as f:
            rows += [line for line in f if json.loads(line)["_evaluation"]["run_id"] in ids]
    print(f"{len(rows):,} request rows")
    for k, p in enumerate(paths):
        with gzip.open(p, "wt") as o:
            o.writelines(rows[k::N_BASE])
    return paths


def run_shard(kit: Path, spec: tuple[str, str, str, int], rows: Path, out: Path, log: Path) -> str:
    """Run one shard through the kit's http engine, up to 3 passes; returns the last status."""
    base, model, keyvar, _ = spec
    env = {**os.environ, "DECISION_INDEX_API_KEY": os.environ[keyvar]}
    cmd = [
        str(kit / ".venv/bin/python"),
        "-m",
        "decision_index",
        "run",
        "--engine",
        "http",
        "--option",
        f"base_url={base}",
        "--option",
        f"model={model}",
        "--edition",
        "0.3",
        "--rows",
        str(rows),
        "--out",
        str(out),
    ]
    status = ""
    for _ in range(3):
        with log.open("a") as h:
            subprocess.run(cmd, cwd=kit, env=env, stdout=h, stderr=subprocess.STDOUT, check=False)  # noqa: S603
        lines = (
            (out / "status.json").read_text().splitlines() if (out / "status.json").exists() else []
        )
        status = lines[-1] if lines else ""
        try:
            d = json.loads(status)
        except json.JSONDecodeError:
            d = {}
        if d.get("event") == "complete" and d.get("counts", {}).get("error", 0) == 0:
            break
        time.sleep(30)
    return status


def merge(run_dir: Path, out: Path) -> int:
    """Merge a sharded run into one gzipped results file; returns the number of ok rows."""
    out.parent.mkdir(parents=True, exist_ok=True)
    # A resumed shard appends retries, so keep a row's ok attempt over its earlier errors.
    rows: dict[str, tuple[str, str]] = {}
    for shard in sorted(run_dir.glob("s*")):
        for line in (shard / "results.jsonl").open():
            r = json.loads(line)
            if r["run_id"] not in rows or r["status"] == "ok":
                rows[r["run_id"]] = (r["status"], line)
    with gzip.open(out, "wt") as o:
        for _, line in rows.values():
            o.write(line)
    return sum(s == "ok" for s, _ in rows.values())


def main() -> None:
    """Run the requested models and merge their results."""
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--kit", type=Path, required=True, help="kit checkout (scripts/rebuild_suite.sh)"
    )
    ap.add_argument("--work", type=Path, default=Path.home() / "data/decision-index/local-runs")
    ap.add_argument("--models", nargs="*", default=list(MODELS), choices=list(MODELS))
    a = ap.parse_args()
    kit, work = a.kit.expanduser(), persistent(a.work.expanduser())
    work.mkdir(parents=True, exist_ok=True)
    for name in a.models:
        if MODELS[name][2] not in os.environ:
            raise SystemExit(f"{name}: set {MODELS[name][2]}")
    shards = base_shards(work)
    for name in a.models:
        spec = MODELS[name]
        n = spec[3]
        jobs = []
        for s in range(n):
            rows = work / f"{name}-rows{s}.jsonl.gz"
            if not rows.exists():
                with gzip.open(rows, "wt") as o:
                    for k in range(N_BASE):
                        if k % n == s:
                            with gzip.open(shards[k], "rt") as f:
                                o.writelines(f)
            jobs.append((rows, work / f"run-{name}" / f"s{s}", work / f"run-{name}-s{s}.log"))
        with ThreadPoolExecutor(n) as ex:
            for st in ex.map(lambda j, spec=spec: run_shard(kit, spec, *j), jobs):
                print(f"{name}: {st}", flush=True)
        ok = merge(work / f"run-{name}", persistent(LOCAL_RUNS / name / "results.jsonl.gz"))
        print(f"{name}: {ok:,} ok rows merged", flush=True)


if __name__ == "__main__":
    main()
