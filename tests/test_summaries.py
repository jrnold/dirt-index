"""Checks of the investigations' saved summaries (src/dirt_experimental/summary.py)."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pytest
import yaml

from dirt_experimental import summary as sm


def test_check_rules() -> None:
    assert sm.Check("r", 1.004, "<=", 1.01).passed
    assert not sm.Check("r", 1.02, "<=", 1.01).passed
    assert sm.Check("c", 0.9, "between", (0.87, 0.93)).passed
    assert not sm.Check("c", 0.95, "between", (0.87, 0.93)).passed
    assert sm.Check("c", 0.9, "between", (0.87, 0.93)).rule == "between 0.87 and 0.93"
    assert sm.Check("d", 0, "==", 0).passed


def test_markdown_formats() -> None:
    df = pl.DataFrame({"a": ["x", "y"], "b": [0.9999968, 1.0], "c": [0.123456, None]})
    out = sm.markdown(df, {"c": "{:.2f}"})
    assert out.splitlines() == [
        "| a | b | c |",
        "|---|---|---|",
        # a value next to 1 keeps the digits that show it isn't 1
        "| x | 0.9999968 | 0.12 |",
        "| y | 1 |  |",
    ]


def test_sync_notes_copies_and_checks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, notes = tmp_path / "summaries", tmp_path / "notes"
    monkeypatch.setattr(sm, "ROOT", root)
    s = sm.Summary("demo", "Demo")
    s.table("t", "A table", pl.DataFrame({"k": [1, 2]}))
    s.write()
    notes.mkdir()
    note = notes / "n.md"
    note.write_text("Before.\n\n<!-- generated:demo/t -->\nold\n<!-- /generated -->\n\nAfter.\n")
    assert sm.sync_notes(check=True, notes=notes) == ["n.md: demo/t"]
    assert note.read_text().count("old") == 1  # check changes nothing
    sm.sync_notes(notes=notes)
    assert "| k |\n|---|\n| 1 |\n| 2 |" in note.read_text()
    assert note.read_text().startswith("Before.")
    assert note.read_text().endswith("After.\n")
    assert sm.sync_notes(check=True, notes=notes) == []
    note.write_text("<!-- generated:demo/missing -->\nx\n<!-- /generated -->\n")
    assert sm.sync_notes(check=True, notes=notes) == ["n.md: demo/missing (no such table)"]


def test_summary_json_records_checks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sm, "ROOT", tmp_path)
    s = sm.Summary("demo", "Demo", "JRN-1")
    s.check("passes", 1.0, "<=", 2.0)
    s.check("fails", 3.0, "<=", 2.0)
    s.metric("a.b", 5)
    d = s.write()
    j = json.loads((d / "summary.json").read_text())
    assert j["passed"] is False
    assert j["checks"]["fails"] == {"value": 3.0, "rule": "<= 2", "passed": False}
    assert j["metrics"] == {"a": {"b": 5}}
    # the DVC metrics file holds numbers only, so `dvc metrics show` stays readable
    assert json.loads((d / "metrics.json").read_text()) == {
        "checks_passed": 1,
        "checks_failed": 1,
        "a": {"b": 5},
    }
    assert "Checks: 1 of 2 pass" in (tmp_path / "demo" / "summary.md").read_text()


def test_notes_match_saved_summaries() -> None:
    """Every generated table in docs/notes is the one in its summary: run `summary notes`."""
    assert sm.sync_notes(check=True) == []


def test_register_is_current() -> None:
    """Every registered investigation has a summary, and README.md is the register's output."""
    reg = yaml.safe_load(sm.REGISTER.read_text())["investigations"]
    for name in reg:
        assert (sm.ROOT / name / "summary.json").exists(), name
    assert {p.parent.name for p in sm.ROOT.glob("*/summary.json")} <= set(reg)
    assert sm.README.read_text() == sm.register()
