"""Show, check, start and release the project's version.

    uv run python scripts/version.py show
    uv run python scripts/version.py check
    uv run python scripts/version.py bump 0.5         # start 0.5: "## 0.5 (unreleased)"
    uv run python scripts/version.py release [--date YYYY-MM-DD]   # date the unreleased version

`pyproject.toml` holds the version (0.4.0). Readers see it as major.minor (0.4) in four places,
which `check` keeps in step with it: the README, the dataset card, the page template, and the
newest `CHANGELOG.md` heading. `bump` rewrites all of them and `uv.lock`, and opens an
"(unreleased)" heading; `release` gives that heading a date. Neither commits, tags or uploads:
the steps around them are in the README's "Versions and releases".
"""

from __future__ import annotations

import argparse
import datetime as dt
import re
import subprocess
import sys
import tomllib
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYPROJECT = ROOT / "pyproject.toml"
CHANGELOG = ROOT / "CHANGELOG.md"
HEADING = re.compile(r"^## (\d+\.\d+(?:\.\d+)?) \((unreleased|\d{4}-\d{2}-\d{2})\)$", re.MULTILINE)

# Each place readers see the version: (file, pattern whose group 1 is the version, replacement).
SHOWN: tuple[tuple[str, str, Callable[[str], str]], ...] = (
    ("README.md", r"\*\*Alpha version (\d+\.\d+(?:\.\d+)?),", lambda v: f"**Alpha version {v},"),
    (
        "release/README.md",
        r"\*\*Alpha version (\d+\.\d+(?:\.\d+)?),",
        lambda v: f"**Alpha version {v},",
    ),
    (
        "site/index.template.html",
        r'textContent = "Alpha version (\d+\.\d+(?:\.\d+)?)"',
        lambda v: f'textContent = "Alpha version {v}"',
    ),
)


def project_version() -> str:
    """The version in pyproject.toml, e.g. 0.4.0."""
    return str(tomllib.loads(PYPROJECT.read_text())["project"]["version"])


def shown(version: str) -> str:
    """The version as readers see it: 0.4.0 -> 0.4, 0.4.1 -> 0.4.1."""
    parts = version.split(".")
    if len(parts) == 3 and parts[2] == "0":
        parts = parts[:2]
    return ".".join(parts)


def full(version: str) -> str:
    """A version as pyproject.toml writes it: 0.5 -> 0.5.0."""
    if not re.fullmatch(r"\d+\.\d+(\.\d+)?", version):
        raise SystemExit(f"not a version: {version!r} (want MAJOR.MINOR or MAJOR.MINOR.PATCH)")
    return version if version.count(".") == 2 else f"{version}.0"


def newest_heading() -> tuple[str, str]:
    """The newest CHANGELOG heading's version and its date (or "unreleased")."""
    m = HEADING.search(CHANGELOG.read_text())
    if m is None:
        raise SystemExit("CHANGELOG.md has no '## X.Y (date)' heading")
    return str(m.group(1)), str(m.group(2))


def problems() -> list[str]:
    """Every place whose version differs from pyproject.toml's, as messages."""
    want = shown(project_version())
    out = []
    for name, pattern, _ in SHOWN:
        found = re.findall(pattern, (ROOT / name).read_text())
        if found != [want]:
            out.append(f"{name}: {found or 'no version found'}, want {want}")
    head, _ = newest_heading()
    if head != want:
        out.append(f"CHANGELOG.md: newest heading is {head}, want {want}")
    return out


def check() -> None:
    """Exit non-zero if any place is out of step with pyproject.toml."""
    if errs := problems():
        raise SystemExit("version out of step:\n  " + "\n  ".join(errs))
    v, date = newest_heading()
    print(f"{project_version()} (shown as {v}, {date}): every place agrees")


def bump(new: str) -> None:
    """Set the version everywhere and open an unreleased CHANGELOG heading."""
    new = full(new)
    old = project_version()
    if tuple(map(int, new.split("."))) <= tuple(map(int, old.split("."))):
        raise SystemExit(f"{new} is not after {old}")
    if errs := problems():
        raise SystemExit("fix these first (scripts/version.py check):\n  " + "\n  ".join(errs))
    head, date = newest_heading()
    if date == "unreleased":
        raise SystemExit(f"{head} is unreleased: run `release` first, or edit its heading by hand")
    text = PYPROJECT.read_text()
    text, n = re.subn(
        r'^version = "[^"]+"$', f'version = "{new}"', text, count=1, flags=re.MULTILINE
    )
    assert n == 1  # noqa: S101
    PYPROJECT.write_text(text)
    for name, pattern, repl in SHOWN:
        path = ROOT / name
        path.write_text(re.sub(pattern, lambda _m, r=repl: r(shown(new)), path.read_text()))
    log = CHANGELOG.read_text()
    m = HEADING.search(log)
    assert m is not None  # noqa: S101
    CHANGELOG.write_text(f"{log[: m.start()]}## {shown(new)} (unreleased)\n\n{log[m.start() :]}")
    subprocess.run(["uv", "lock"], cwd=ROOT, check=True)  # noqa: S607
    print(f"{old} -> {new}; write CHANGELOG.md's {shown(new)} section as the work lands")


def release(date: str) -> None:
    """Date the newest CHANGELOG heading, which must be the unreleased current version."""
    dt.date.fromisoformat(date)
    check()
    head, when = newest_heading()
    if when != "unreleased":
        raise SystemExit(f"{head} was already released on {when}")
    log = CHANGELOG.read_text()
    CHANGELOG.write_text(log.replace(f"## {head} (unreleased)", f"## {head} ({date})", 1))
    print(f"{head} released {date}")


def main() -> None:
    """Parse the command and run it."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("show", help="print the version")
    sub.add_parser("check", help="fail if any place disagrees with pyproject.toml")
    b = sub.add_parser("bump", help="start a new version")
    b.add_argument("version", help="e.g. 0.5 or 0.5.1")
    r = sub.add_parser("release", help="date the unreleased version in CHANGELOG.md")
    r.add_argument("--date", default=dt.date.today().isoformat())  # noqa: DTZ011
    a = ap.parse_args()
    if a.cmd == "show":
        print(project_version())
    elif a.cmd == "check":
        check()
    elif a.cmd == "bump":
        bump(a.version)
    else:
        release(a.date)


if __name__ == "__main__":
    sys.exit(main())
