"""Run hosted decision models through the kit on OpenRouter, under a hard spending cap.

    uv run python scripts/run_new_local_models.py --plan            # costs only, calls nothing
    uv run python scripts/run_new_local_models.py --smoke           # 5 requests per model
    uv run python scripts/run_new_local_models.py --budget 58       # the full runs

PAID. Never run by `dvc repro`. The recipe is run_local_models.py's: the 140,620 rows of an
official edition 0.3 run, through the kit's http engine, in resumable shards under --work, merged
into data/local_runs_new/<name>/results.jsonl.gz (never published). These models are scored on the
frozen curves like the public ones in data/raw/runs_new.csv.

The key is OPENROUTER_API_KEY, from the environment or ~/.config/dirt-index/keys.env. Spending is
the input tokens every response reports times the model's listed price, or the cost OpenRouter
reports if that is more (a discount can end mid-run), over everything in --work, so it carries
across restarts. A model starts only if its remaining worst-case cost fits under the budget with
what is spent and what is running, and every shard is stopped if spending reaches it, if the key's
own limit runs out, or if the API keeps refusing requests. Only a complete run is merged.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import subprocess
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from run_local_models import N_BASE, base_shards, merge

from dirt.paths import persistent

OUT = Path("data/local_runs_new")
KEYS = Path.home() / ".config/dirt-index/keys.env"
BASE = "https://openrouter.ai/api"
ROWS = 140_620
EARLIER = Path("data/local_runs/jev/results.jsonl.gz")  # Jev 1.14's, the most tokens of ours
# name: (OpenRouter id, listed $ per million input tokens on 2026-12-23), in the order they run.
MODELS = {
    "jev116": ("typesafe/jev-1.16", 0.021),
    "nemotron35d8b": ("nvidia/nemotron-3.5-decision-8b:free", 0.0),
    "gpt6lunadec": ("openai/gpt-6-luna-decisions", 0.10),
    "geminidec2": ("google/gemini-decision-2", 0.10),
    "msdecision11": ("microsoft/microsoft-decision-1.1", 0.042),
    "liquidd13ultra": ("liquid/d1.3-ultra", 0.042),
    "solardecide": ("upstage/solar-decide", 0.05),
}
PASSES = 3
REFUSED = ("401 Unauthorized", "402 Payment", "403 Forbidden")
# Failures that sending the row again won't change: an answer the kit can't read, which is what a
# model's refusal looks like, or a request the provider rejects.
FINAL = ("Type mismatch", "400 Bad Request", "413 Payload Too Large")
MAX_REFUSED = 100  # refusals in one session before everything stops
MAX_FAILED = 0.05  # share of the rows a provider can take that may end without an answer
MAX_OPTIONS = {"upstage/solar-decide": 26}  # most options per question, from its API's error
SHARDS = {"solardecide": 24}  # slow to answer, and the kit sends one request at a time per shard


def rejected(model: str, row: dict[str, Any]) -> bool:
    """Whether the provider can't take a row as the suite has it.

    Google's API needs a state that isn't "" (all of Humicroedit and GPQA Diamond and part of
    iSarcasmEval have none) and question names of 1 to 64 plain characters (ACOS's contain "#").
    Rows are never altered to fit, only left out. Only what the API was seen to reject belongs here.
    """
    most = MAX_OPTIONS.get(model)
    if most is not None and any(
        len(q.get("criteria") or {}) > most for q in row["questions"].values()
    ):
        return True
    return model.startswith("google/") and (
        str(row["state"]) == ""
        or not all(re.fullmatch(r"[\w-]{1,64}", k) for k in row["questions"])
    )


@dataclass
class Meter:
    """Input tokens reported in a growing results file, read incrementally."""

    path: Path
    at: int = 0
    tokens: int = 0
    cost: float = 0.0  # dollars, as OpenRouter reports them
    done: set[str] = field(default_factory=set)
    refused: int = 0
    final: set[str] = field(default_factory=set)

    def read(self) -> int:
        """Tokens so far."""
        if self.path.exists():
            with self.path.open("rb") as f:
                f.seek(self.at)
                for line in f:
                    if not line.endswith(b"\n"):
                        break
                    self.at += len(line)
                    r = json.loads(line)
                    u = (r.get("response") or {}).get("usage") or {}
                    self.tokens += int(u.get("input_tokens") or u.get("prompt_tokens") or 0)
                    self.cost += float(u.get("cost") or 0)
                    if r["status"] == "error":
                        self.refused += any(x in str(r.get("error")) for x in REFUSED)
                        if any(x in str(r.get("error")) for x in FINAL):
                            self.final.add(r["run_id"])
                    else:
                        self.done.add(r["run_id"])
        return self.tokens


def key() -> str | None:
    """The OpenRouter key, from the environment or the keys file."""
    if (k := os.environ.get("OPENROUTER_API_KEY", "")) != "":
        return k
    if KEYS.exists():
        for line in KEYS.read_text().splitlines():
            name, _, v = line.partition("=")
            if name.replace("export", "").strip() == "OPENROUTER_API_KEY" and v.strip():
                return v.strip().strip("\"'")
    return None


def row_tokens(work: Path) -> dict[str, int]:
    """Input tokens each row took in Jev 1.14's run, kept in work once read."""
    out = work / "row_tokens.json"
    if not out.exists():
        got = {}
        with gzip.open(EARLIER, "rt") as f:
            for line in f:
                r = json.loads(line)
                u = (r.get("response") or {}).get("usage") or {}
                got[r["run_id"]] = int(u.get("input_tokens") or u.get("prompt_tokens") or 0)
        if len(got) != ROWS:
            raise ValueError(f"{EARLIER} has {len(got)} rows, not {ROWS}")
        work.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(got))
    return {str(k): int(v) for k, v in json.loads(out.read_text()).items()}


def key_left(token: str) -> float | None:
    """Dollars left under the key's own limit, None if it has none."""
    q = urllib.request.Request(  # noqa: S310
        f"{BASE}/v1/key", headers={"Authorization": f"Bearer {token}"}
    )
    with urllib.request.urlopen(q, timeout=60) as r:  # noqa: S310
        left = json.load(r)["data"].get("limit_remaining")
    return None if left is None else float(left)


def check_prices(names: list[str]) -> None:
    """Stop if a listed price is above the one the budget was planned with, or output is billed."""
    with urllib.request.urlopen(
        "https://openrouter.ai/api/v1/models?output_modalities=decisions", timeout=60
    ) as r:
        listed = {m["id"]: m["pricing"] for m in json.load(r)["data"]}
    for n in names:
        mid, price = MODELS[n]
        now = listed.get(mid)
        if now is None:
            raise SystemExit(f"{mid} is no longer listed")
        extra = [k for k in ("completion", "request") if float(now.get(k) or 0)]
        if 1e6 * float(now.get("prompt") or 0) > price + 1e-9 or extra:
            raise SystemExit(f"{mid}: listed price {now} differs from the plan's {price}")


class Run:
    """One model's sharded run."""

    def __init__(self, name: str, work: Path, shards: int, per_row: dict[str, int]) -> None:
        """Its files under work."""
        self.name, self.work, self.per_row = name, work, per_row
        self.model, self.price = MODELS[name]
        self.n = shards
        self.dir = work / f"run-{name}"
        self.meters = [Meter(self.dir / f"s{s}" / "results.jsonl") for s in range(shards)]
        self.procs: list[subprocess.Popen[bytes]] = []
        self.passes = 0
        self.rejected: set[str] = set()  # rows the provider can't take, found on starting

    def spent(self) -> float:
        """Dollars so far, from reported tokens."""
        listed = sum(m.read() for m in self.meters) * self.price / 1e6
        return max(listed, sum(m.cost for m in self.meters))

    def answered(self) -> int:
        """Rows with a final status."""
        return len(self.done())

    def done(self) -> set[str]:
        """The rows answered, in any shard."""
        return {i for m in self.meters for i in m.done}

    def open_rows(self) -> int:
        """Rows without an answer or a failure that would only repeat."""
        return ROWS - len(self.done().union(self.rejected, *(m.final for m in self.meters)))

    def refused(self) -> int:
        """Requests the API turned away for the key or its credit."""
        return sum(m.refused for m in self.meters)

    def complete(self) -> bool:
        """Whether no row is open and nearly all the provider can take were answered."""
        takes = ROWS - len(self.rejected)
        return self.open_rows() == 0 and self.answered() >= (1 - MAX_FAILED) * takes

    def worst_left(self) -> float:
        """Worst-case dollars still to spend: the rows left, at Jev 1.14's tokens for each.

        Scaled by this model's own tokens on the rows it has done, once those are a tenth.
        """
        done = self.done()
        tokens, cost = sum(m.tokens for m in self.meters), sum(m.cost for m in self.meters)
        ahead = sum(t for r, t in self.per_row.items() if r not in done)
        behind = sum(self.per_row.values()) - ahead
        scale = tokens / behind if len(done) >= ROWS / 10 else 1.0
        return ahead * scale * 1.05 * max(self.price / 1e6, cost / tokens if tokens else 0)

    def start(self, kit: Path, base: list[Path], token: str, limit: int | None = None) -> None:
        """Start one pass over every shard; the kit skips rows already answered."""
        self.dir.mkdir(parents=True, exist_ok=True)
        self.passes += 1
        self.procs = []
        for m in self.meters:
            m.read()
        # Only the rows still open: the kit gives up when the first five it tries fail, which is
        # what happens when it starts with a model's refusals.
        settled = self.done().union(*(m.final for m in self.meters))
        # A shard takes whole base files, or with more shards than files, an equal part of one.
        parts = max(1, self.n // N_BASE)
        for s in range(self.n):
            rows = self.work / f"{self.name}-rows{s}.jsonl.gz"
            left = 0
            part = rows.with_name(rows.name + ".part")
            with gzip.open(part, "wt", compresslevel=1) as o:
                for k in range(s % N_BASE, N_BASE, self.n):
                    with gzip.open(base[k], "rt") as f:
                        for at, line in enumerate(f):
                            if at % parts != s // N_BASE:
                                continue
                            row = json.loads(line)
                            if (i := row["_evaluation"]["run_id"]) in settled:
                                continue
                            if rejected(self.model, row):
                                self.rejected.add(i)
                                continue
                            o.write(line)
                            left += 1
            part.rename(rows)
            if left == 0:
                continue
            cmd = [str(kit / ".venv/bin/python"), "-m", "decision_index", "run"]
            cmd += ["--engine", "http", "--option", f"base_url={BASE}"]
            cmd += ["--option", f"model={self.model}", "--edition", "0.3"]
            cmd += ["--rows", str(rows), "--out", str(self.dir / f"s{s}")]
            if limit is not None:
                cmd += ["--limit", str(limit)]
            env = {**os.environ, "DECISION_INDEX_API_KEY": token}
            with (self.work / f"run-{self.name}-s{s}.log").open("ab") as h:
                self.procs.append(
                    subprocess.Popen(cmd, cwd=kit, env=env, stdout=h, stderr=h)  # noqa: S603
                )
            if limit is not None:
                break

    def running(self) -> bool:
        """Whether any shard is going."""
        return any(p.poll() is None for p in self.procs)

    def stop(self) -> None:
        """Stop this run's own shards."""
        for p in self.procs:
            if p.poll() is None:
                p.terminate()
        for p in self.procs:
            p.wait()


def drive(
    runs: list[Run], budget: float, *, at_once: int, kit: Path, base: list[Path], tok: str
) -> list[str]:
    """Run the models in order, at most at_once together, inside the budget; name the failures."""
    for r in runs:
        r.spent()
    todo, going = [r for r in runs if not (OUT / r.name / "results.jsonl.gz").exists()], []
    failed: list[str] = []
    shown, before = 0.0, sum(r.refused() for r in runs)
    try:
        while todo or going:
            spent = sum(r.spent() for r in runs)
            if spent >= budget:
                print(f"budget reached: ${spent:.2f}; stopping every shard", flush=True)
                return failed
            if sum(r.refused() for r in runs) - before > MAX_REFUSED:
                raise SystemExit(f"the API is refusing requests; key has {key_left(tok)} left")
            for r in [r for r in going if not r.running()]:
                if r.open_rows() and r.passes < PASSES:
                    r.start(kit, base, tok)
                    continue
                going.remove(r)
                if not r.complete():
                    failed.append(f"{r.name}: stopped at {r.answered():,} answers, not merged")
                    print(failed[-1], flush=True)
                    continue
                ok = merge(r.dir, persistent(OUT / r.name / "results.jsonl.gz"))
                print(f"{r.name}: done, {ok:,} ok rows, ${r.spent():.2f}", flush=True)
            while todo and len(going) < at_once:
                r = todo.pop(0)
                r.spent()
                ahead = spent + sum(g.worst_left() for g in going) + r.worst_left()
                if ahead > budget:
                    print(f"{r.name}: skipped, could reach ${ahead:.2f}", flush=True)
                    continue
                r.start(kit, base, tok)
                going.append(r)
                print(f"{r.name}: started ({r.model})", flush=True)
            if time.time() - shown > 600:
                shown = time.time()
                at = ", ".join(f"{r.name} {r.answered():,}" for r in going)
                print(f"{time.strftime('%H:%M')} ${spent:.2f} spent; {at}", flush=True)
            time.sleep(10)
    finally:
        for r in going:
            r.stop()
    return failed


def main() -> None:
    """Plan, smoke-test or run."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", type=Path, default=Path.home() / "data/decision-index/kit")
    ap.add_argument("--work", type=Path, default=Path.home() / "data/decision-index/runs-2026-12")
    ap.add_argument("--models", nargs="*", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--budget", type=float, default=58.0, help="most to spend in all, dollars")
    ap.add_argument("--at-once", type=int, default=2, help="models running together")
    ap.add_argument("--shards", type=int, default=8, choices=(1, 2, 4, 8))
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    check_prices(a.models)
    work = persistent(a.work)
    per_row = row_tokens(work)
    runs = [Run(n, work, SHARDS.get(n, a.shards), per_row) for n in a.models]
    if a.plan:
        total = 0.0
        for r in runs:
            r.spent()
            cost = r.spent() + r.worst_left()
            fits = total + cost <= a.budget
            total += cost if fits else 0
            print(f"{r.name:15s} {r.model:40s} ${cost:6.2f} {'' if fits else 'over budget'}")
        found = "MISSING" if key() is None else "found"
        print(f"worst case ${total:.2f} of ${a.budget:.2f}; key {found}")
        return
    if (tok := key()) is None:
        raise SystemExit(f"set OPENROUTER_API_KEY, or put it in {KEYS}")
    for r in runs:
        r.spent()
    need, left = a.budget - sum(r.spent() for r in runs), key_left(tok)
    if left is not None:
        print(f"the key has ${left:.2f} left; the budget allows ${need:.2f} more", flush=True)
        if left <= 0:
            raise SystemExit("the key's own limit is used up: raise it at openrouter.ai")
    work.mkdir(parents=True, exist_ok=True)
    base = base_shards(work)
    if a.smoke:
        for r in runs:
            r.start(a.kit, base, tok, limit=5)
        for r in runs:
            for p in r.procs:
                p.wait()
            print(f"{r.name}: {r.spent():.5f} dollars, {r.answered()} answered")
        return
    if failed := drive(runs, a.budget, at_once=a.at_once, kit=a.kit, base=base, tok=tok):
        raise SystemExit("; ".join(failed))


if __name__ == "__main__":
    main()
