"""Saved summaries of the experimental investigations, and the register that lists them.

Each investigation has a summarizer, `dirt_experimental.summaries.<name>.build()`, that reads the
investigation's saved outputs and returns a Summary: its checks (each a value against a rule, so
whether the issue's "done when" criteria hold is computed, not claimed), its headline numbers and
its tables. `write()` saves two small files in git, under experimental/summaries/<name>/:

    summary.json  the checks (value, rule, pass), the numbers and the inputs' DVC hashes
    metrics.json  a DVC metrics file: checks passed and failed, and the headline numbers
                  (`dvc metrics show` lists every investigation; `dvc metrics diff main` what a
                  branch changed)
    summary.md    the same as a page, with each table between `<!-- table:<key> -->` markers

The notes in docs/notes interpret the results in prose. A table in a note can be generated: put it
between `<!-- generated:<name>/<key> -->` and `<!-- /generated -->`, and `notes` copies the table
in from the summary. tests/test_summaries.py fails when a note's tables and the summaries differ.

    python -m dirt_experimental.summary run board_metrics   # build and write one summary
    python -m dirt_experimental.summary notes [--check]      # copy (or check) the notes' tables
    python -m dirt_experimental.summary register             # experimental/README.md

The register, experimental/experiments.yaml, is written by hand: each investigation's issue,
question, status, verdict and note. `register` joins it with the summaries' checks.
"""

import argparse
import importlib
import json
import operator
import re
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, SupportsFloat, cast

import numpy as np
import polars as pl
import xarray as xr
import yaml
from arviz_stats.summary import summary as az_summary

ROOT = Path("experimental/summaries")
REGISTER = Path("experimental/experiments.yaml")
README = Path("experimental/README.md")
NOTES = Path("docs/notes")
LOCKS = (Path("experimental/dvc.lock"), Path("dvc.lock"))
ARCHIVE = Path("data/experimental/archive")

# convergence and coverage rules for every fit of the index model (as in the main build's checks)
RHAT_MAX = 1.01
ESS_MIN = 400.0
COVERAGE = (0.87, 0.93)  # 90% intervals; about 3 binomial SEs either way on ~700 held-out cells

OPS: dict[str, Callable[[Any, Any], bool]] = {
    "<=": operator.le,
    ">=": operator.ge,
    "==": operator.eq,
    "between": lambda v, t: t[0] <= v <= t[1],
}
TABLE = re.compile(r"<!-- table:(?P<key>[\w-]+) -->\n(?P<body>.*?)\n<!-- /table -->", re.DOTALL)
GENERATED = re.compile(
    r"(?P<open><!-- generated:(?P<name>[\w-]+)/(?P<key>[\w-]+) -->\n)(?P<body>.*?)"
    r"(?P<close>\n<!-- /generated -->)",
    re.DOTALL,
)


@dataclass
class Check:
    """One criterion: a value against a rule."""

    label: str
    value: float
    op: str
    threshold: float | tuple[float, float]

    @property
    def passed(self) -> bool:
        """Whether the value meets the rule."""
        return bool(OPS[self.op](self.value, self.threshold))

    @property
    def rule(self) -> str:
        """The rule as text."""
        if isinstance(self.threshold, tuple):
            lo, hi = self.threshold
            return f"between {_fmt(lo)} and {_fmt(hi)}"
        return f"{self.op} {_fmt(self.threshold)}"


def num(x: object) -> float:
    """A polars or numpy scalar as a float."""
    return float(cast(SupportsFloat, x))


def _fmt(x: object, spec: str | None = None) -> str:
    """A cell of a markdown table."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    if spec is not None:
        return spec.format(x)
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, float):
        s = f"{x:.4g}"
        return f"{x:.7g}" if s in ("1", "-1") and x not in (1.0, -1.0) else s
    return str(x)


def markdown(df: pl.DataFrame, formats: dict[str, str] | None = None) -> str:
    """A data frame as a markdown table; `formats` maps columns to format strings."""
    formats = formats or {}
    head = "| " + " | ".join(df.columns) + " |"
    rule = "|" + "---|" * df.width
    rows = [
        "| "
        + " | ".join(_fmt(v, formats.get(c)) for c, v in zip(df.columns, r, strict=True))
        + " |"
        for r in df.iter_rows()
    ]
    return "\n".join([head, rule, *rows])


def _lock_hashes() -> dict[str, str]:
    """Every DVC output's hash: the pipelines' locks and the archive's .dvc files."""
    out: dict[str, str] = {}
    for lock in LOCKS:
        if not lock.exists():
            continue
        # every stage runs from the repository root (experimental/dvc.yaml sets wdir: ..), so
        # the paths in both locks are relative to it
        for st in yaml.safe_load(lock.read_text())["stages"].values():
            for o in st.get("outs", []):
                out[o["path"]] = o.get("md5", "")
    for f in ARCHIVE.glob("*.dvc"):
        for o in yaml.safe_load(f.read_text())["outs"]:
            out[str(ARCHIVE / o["path"])] = o.get("md5", "")
    return out


def input_hash(path: Path, hashes: dict[str, str]) -> str:
    """The DVC hash of a path, or of the DVC output directory that holds it."""
    p = str(path)
    if p in hashes:
        return hashes[p]
    parents = [k for k in hashes if p.startswith(k.rstrip("/") + "/")]
    if parents:
        top = max(parents, key=len)
        return f"{hashes[top]} ({top})"
    return "not a DVC output"


def stale_inputs(stages: Iterable[str]) -> list[str]:
    """The data inputs that changed since these stages last ran.

    For each stage of experimental/dvc.lock named in `stages` (a name ending in `@` takes every
    item of a foreach stage), each dependency that is itself a DVC output is compared with that
    output's hash now. Code dependencies aren't compared; `dvc status` covers those.
    """
    now = _lock_hashes()
    lock = yaml.safe_load(LOCKS[0].read_text())["stages"]
    out = []
    for want in stages:
        names = [n for n in lock if n == want or (want.endswith("@") and n.startswith(want))]
        if not names:
            out.append(f"{want}: not in experimental/dvc.lock")
        for n in names:
            for dep in lock[n].get("deps", []):
                cur = now.get(dep["path"])
                if cur is not None and cur != dep.get("md5"):
                    out.append(f"{n}: {dep['path']}")
    return out


@dataclass
class Summary:
    """One investigation's saved summary."""

    name: str
    title: str
    issue: str | None = None
    checks: list[Check] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    tables: dict[str, tuple[str, str]] = field(default_factory=dict)
    inputs: list[Path] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def check(
        self, label: str, value: float, op: str, threshold: float | tuple[float, float]
    ) -> Check:
        """Record a criterion."""
        c = Check(label, float(value), op, threshold)
        self.checks.append(c)
        return c

    def metric(self, key: str, value: float | int | str) -> None:
        """Record a headline number (`a.b` nests in the json)."""
        d = self.metrics
        *path, last = key.split(".")
        for k in path:
            d = d.setdefault(k, {})
        d[last] = value.item() if isinstance(value, np.generic) else value

    def table(
        self, key: str, caption: str, df: pl.DataFrame, formats: dict[str, str] | None = None
    ) -> None:
        """Record a table."""
        self.tables[key] = (caption, markdown(df, formats))

    def fit(self, label: str, nc: Path, summary: Path | None = None) -> dict[str, Any]:
        """Record a fit's convergence checks: max R-hat, min bulk ESS and divergences."""
        d = fit_diagnostics(nc, summary)
        c = self.check(f"{label}: max R-hat", d["rhat"], "<=", RHAT_MAX)
        if not c.passed:
            self.notes.append(f"{label}: the largest R-hat is {d['worst']}'s.")
        self.check(f"{label}: min bulk ESS", d["ess"], ">=", ESS_MIN)
        self.check(f"{label}: divergences", d["divergences"], "==", 0)
        self.inputs += [nc] + ([summary] if summary else [])
        return d

    def upstream(self, *stages: str) -> None:
        """Check that the stages behind the outputs ran on today's data inputs."""
        stale = stale_inputs(stages)
        self.check("data inputs changed since the outputs were made", len(stale), "==", 0)
        by_path: dict[str, list[str]] = {}
        for entry in stale:
            stage, _, path = entry.partition(": ")
            name = stage.split("@")[0] + "@*" if "@" in stage else stage
            by_path.setdefault(path, [])
            if name not in by_path[path]:
                by_path[path].append(name)
        if stale:
            self.notes.append(
                "Stale: these inputs changed after the stages that use them last ran (rerun them): "
                + "; ".join(f"{p} ({', '.join(n)})" for p, n in by_path.items())
                + "."
            )

    def coverage(self, label: str, covered: pl.Series) -> float:
        """Record the 90% predictive coverage of held-out cells."""
        cov = num(covered.cast(pl.Float64).mean())
        self.check(
            f"{label}: held-out 90% coverage ({covered.len()} cells)", cov, "between", COVERAGE
        )
        return cov

    @property
    def passed(self) -> bool:
        """Whether every check passes."""
        return all(c.passed for c in self.checks)

    def to_json(self) -> dict[str, Any]:
        """The metrics file."""
        hashes = _lock_hashes()
        return {
            "name": self.name,
            "title": self.title,
            "issue": self.issue,
            "passed": self.passed,
            "checks": {
                c.label: {
                    "value": c.value,
                    "rule": c.rule,
                    "passed": c.passed,
                }
                for c in self.checks
            },
            "metrics": self.metrics,
            "inputs": {str(p): input_hash(p, hashes) for p in dict.fromkeys(self.inputs)},
        }

    def to_markdown(self) -> str:
        """The page."""
        j = self.to_json()
        issue = "" if self.issue is None else f" ({self.issue})"
        out = [
            f"# {self.title}{issue}",
            "",
            f"Generated by `python -m dirt_experimental.summary run {self.name}` (stage "
            f"`summarize-{self.name}` in experimental/dvc.yaml) from the saved outputs; do not "
            "edit. The interpretation is in the note that experimental/README.md links.",
            "",
        ]
        out += [f"- {n}" for n in self.notes] + ([""] if self.notes else [])
        if self.checks:
            n_pass = sum(c.passed for c in self.checks)
            out += [f"## Checks: {n_pass} of {len(self.checks)} pass", ""]
            df = pl.DataFrame(
                {
                    "Check": [c.label for c in self.checks],
                    "Value": [_fmt(c.value) for c in self.checks],
                    "Rule": [c.rule for c in self.checks],
                    "Pass": ["yes" if c.passed else "**no**" for c in self.checks],
                }
            )
            out += [markdown(df), ""]
        else:
            out += ["## Checks", "", "None: this investigation has no pass/fail criteria.", ""]
        for key, (caption, body) in self.tables.items():
            out += [f"## {caption}", "", f"<!-- table:{key} -->", body, "<!-- /table -->", ""]
        out += ["## Inputs", ""]
        out += [
            markdown(
                pl.DataFrame({"Path": list(j["inputs"]), "DVC hash": list(j["inputs"].values())})
            )
        ]
        return "\n".join(out) + "\n"

    def write(self) -> Path:
        """Save summary.json and summary.md."""
        d = ROOT / self.name
        d.mkdir(parents=True, exist_ok=True)
        (d / "summary.json").write_text(json.dumps(self.to_json(), indent=2) + "\n")
        n_pass = sum(c.passed for c in self.checks)
        numbers = {"checks_passed": n_pass, "checks_failed": len(self.checks) - n_pass}
        (d / "metrics.json").write_text(json.dumps(numbers | self.metrics, indent=2) + "\n")
        (d / "summary.md").write_text(self.to_markdown())
        return d


def fit_diagnostics(nc: Path, summary: Path | None = None) -> dict[str, Any]:
    """Max R-hat, min bulk ESS and divergences of a fit.

    From the fit's `_summary.parquet` (scripts/fit.py) when there is one; otherwise computed from
    the posterior, over the same variables fit.py summarizes (all but the `_z` raw parameters).
    """
    div = xr.open_dataset(nc, group="sample_stats")["diverging"]
    if summary is not None:
        s = pl.read_parquet(summary)
    else:
        post = xr.open_datatree(nc)
        keep = [v for v in post.posterior.data_vars if not str(v).endswith("_z")]
        df = pl.from_pandas(az_summary(post, var_names=keep).reset_index())
        if not isinstance(df, pl.DataFrame):
            raise TypeError("expected a DataFrame")
        s = df
    s = s.filter(pl.col("r_hat").is_not_nan())
    worst = s.sort("r_hat", descending=True).row(0, named=True)
    return {
        "divergences": float(div.sum()),
        "rhat": num(s["r_hat"].max()),
        "ess": num(s["ess_bulk"].min()),
        "worst": str(worst["index"]),
    }


def covered(df: pl.DataFrame) -> pl.Series:
    """Whether each held-out cell's skill is inside its 90% predictive interval."""
    return df.select(
        (pl.col("ss") >= pl.col("pred_lo90")) & (pl.col("ss") <= pl.col("pred_hi90"))
    ).to_series()


def rank_moves(models: pl.DataFrame, base: str, variants: Iterable[str]) -> pl.DataFrame:
    """Capability and rank against a base variant: one row per variant.

    `models` is long: variant, model_id, theta, rank.
    """
    b = models.filter(variant=base).select("model_id", theta0="theta", rank0="rank")
    j = models.filter(pl.col("variant").is_in(list(variants))).join(b, on="model_id")
    move = (pl.col("rank") - pl.col("rank0")).abs()
    return j.group_by("variant", maintain_order=True).agg(
        r=pl.corr("theta", "theta0"),
        rank_r=pl.corr("rank", "rank0", method="spearman"),
        median_move=move.median(),
        max_move=move.max(),
        top10_kept=((pl.col("rank") <= 10) & (pl.col("rank0") <= 10)).sum(),
    )


def run(name: str) -> Summary:
    """Build and write one investigation's summary."""
    mod = importlib.import_module(f"dirt_experimental.summaries.{name}")
    s = mod.build()
    if not isinstance(s, Summary):
        raise TypeError(f"{name}.build() must return a Summary")
    d = s.write()
    fails = [c for c in s.checks if not c.passed]
    print(f"{name}: {len(s.checks) - len(fails)} of {len(s.checks)} checks pass -> {d}")
    for c in fails:
        print(f"  FAIL {c.label}: {_fmt(c.value)} (rule {c.rule})")
    return s


def summary_tables(name: str) -> dict[str, str]:
    """The tables of a saved summary, by key."""
    md = (ROOT / name / "summary.md").read_text()
    return {m["key"]: m["body"] for m in TABLE.finditer(md)}


def sync_notes(check: bool = False, notes: Path = NOTES) -> list[str]:
    """Copy the summaries' tables into the notes' generated blocks.

    With `check`, change nothing and return the blocks that differ (or whose table is missing).
    """
    stale: list[str] = []
    cache: dict[str, dict[str, str]] = {}
    for f in sorted(notes.glob("*.md")):
        text = f.read_text()

        def sub(m: re.Match[str], f: Path = f) -> str:
            name, key = m["name"], m["key"]
            if name not in cache:
                p = ROOT / name / "summary.md"
                cache[name] = summary_tables(name) if p.exists() else {}
            body = cache[name].get(key)
            if body is None:
                stale.append(f"{f.name}: {name}/{key} (no such table)")
                return m.group(0)
            if body != m["body"]:
                stale.append(f"{f.name}: {name}/{key}")
            return str(m["open"]) + body + str(m["close"])

        new = GENERATED.sub(sub, text)
        if not check and new != text:
            f.write_text(new)
    return stale


def register() -> str:
    """experimental/README.md: every investigation, its status, verdict, checks and links."""
    reg = yaml.safe_load(REGISTER.read_text())
    out = [
        "# Experimental investigations",
        "",
        "Generated from `experimental/experiments.yaml` and `experimental/summaries/` by",
        "`python -m dirt_experimental.summary register` (stage `summaries-readme`); do not edit.",
        "None of this is part of the index or the page. How the summaries work:",
        "`src/dirt_experimental/summary.py`.",
        "",
        "| Investigation | Issue | Status | Checks | Verdict | Summary | Note |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, e in reg["investigations"].items():
        j = ROOT / name / "summary.json"
        if j.exists():
            s = json.loads(j.read_text())
            n = len(s["checks"])
            ok = sum(c["passed"] for c in s["checks"].values())
            checks = f"{ok} of {n} pass" if n else "none"
            link = f"[summary](summaries/{name}/summary.md)"
        else:
            checks, link = "", "none"
        note = e.get("note")
        note_link = f"[{Path(note).stem}](../{note})" if note else ""
        out.append(
            f"| **{name}**: {e['question']} | {e.get('issue') or ''} | {e['status']} | {checks} | "
            f"{e['verdict']} | {link} | {note_link} |"
        )
    out += ["", "Code, stages and outputs:", ""]
    for name, e in reg["investigations"].items():
        out.append(f"- **{name}**: `{e['code']}`; stages {e['stages']}; outputs `{e['outputs']}`.")
    return "\n".join(out) + "\n"


def main() -> None:
    """Command line."""
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("names", nargs="+")
    n = sub.add_parser("notes")
    n.add_argument("--check", action="store_true")
    sub.add_parser("register")
    a = ap.parse_args()
    if a.cmd == "run":
        for name in a.names:
            run(name)
    elif a.cmd == "notes":
        stale = sync_notes(check=a.check)
        for s in stale:
            print(("stale: " if a.check else "updated: ") + s)
        if a.check and stale:
            sys.exit(1)
    else:
        README.write_text(register())
        print(f"wrote {README}")


if __name__ == "__main__":
    # run the imported module, not __main__, so the summarizers' Summary is this one
    importlib.import_module("dirt_experimental.summary").main()
