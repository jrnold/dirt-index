"""The version in pyproject.toml, the README, the dataset card, the page and the changelog agree."""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent


def load(root: Path) -> Any:  # noqa: ANN401
    """scripts/version.py, pointed at `root`."""
    spec = importlib.util.spec_from_file_location("version", ROOT / "scripts" / "version.py")
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    paths = {"ROOT": root, "PYPROJECT": root / "pyproject.toml", "CHANGELOG": root / "CHANGELOG.md"}
    for k, v in paths.items():
        setattr(mod, k, v)
    return mod


def test_every_place_agrees_with_pyproject() -> None:
    assert load(ROOT).problems() == []


def test_shown_drops_a_zero_patch() -> None:
    v = load(ROOT)
    assert (v.shown("0.4.0"), v.shown("0.4.1"), v.full("0.5")) == ("0.4", "0.4.1", "0.5.0")


@pytest.fixture
def copy(tmp_path: Path) -> Path:
    for name in [
        "pyproject.toml",
        "CHANGELOG.md",
        "README.md",
        "release/README.md",
        "site/index.template.html",
    ]:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, tmp_path / name)
    return tmp_path


def test_bump_then_release(copy: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    v = load(copy)
    monkeypatch.setattr(v.subprocess, "run", lambda *_a, **_k: None)  # no uv lock on a copy
    # the repo may be between versions: start from a released one
    if v.newest_heading()[1] == "unreleased":
        v.release("2027-01-01")
    major, minor, _ = v.project_version().split(".")
    new, later = f"{major}.{int(minor) + 1}", f"{major}.{int(minor) + 2}"
    v.bump(new)
    assert v.project_version() == f"{new}.0"
    assert v.problems() == []
    assert v.newest_heading() == (new, "unreleased")
    with pytest.raises(SystemExit, match="unreleased"):
        v.bump(later)
    v.release("2027-01-02")
    assert v.newest_heading() == (new, "2027-01-02")
    with pytest.raises(SystemExit, match="already released"):
        v.release("2027-01-03")


def test_drift_is_caught(copy: Path) -> None:
    v = load(copy)
    now = v.shown(v.project_version())
    card = copy / "release/README.md"
    card.write_text(card.read_text().replace(f"Alpha version {now},", "Alpha version 0.1,"))
    assert any("release/README.md" in p for p in v.problems())
    with pytest.raises(SystemExit, match="not after"):
        v.bump(now)
