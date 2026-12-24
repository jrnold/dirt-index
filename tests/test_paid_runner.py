"""The paid runner counts refusals and answers, and never calls a partial run complete."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import run_new_local_models as runner  # ty: ignore[import-not-found]


def row(i: int, error: str | None = None) -> str:
    """One line of a results file."""
    r: dict[str, object] = {"run_id": str(i), "status": "ok" if error is None else "error"}
    if error is not None:
        r["error"] = error
    else:
        r["response"] = {"usage": {"input_tokens": 1000, "cost": 0.002}}
    return json.dumps(r) + "\n"


def test_refusals_leave_a_run_incomplete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner, "ROWS", 4)
    run = runner.Run("jev116", tmp_path, 1, {str(i): 1000 for i in range(4)})
    f = tmp_path / "run-jev116/s0/results.jsonl"
    f.parent.mkdir(parents=True)
    f.write_text(row(0) + row(1) + row(2, "Client error '403 Forbidden'") + row(3)[:-5])
    # the reported cost is above the listed price, so it counts
    assert run.spent() == pytest.approx(0.004)
    assert (run.answered(), run.refused(), run.complete()) == (2, 1, False)
    assert run.worst_left() == pytest.approx(2 * 0.002 * 1.05)
    f.write_text(row(0) + row(1) + row(2, "Client error '403 Forbidden'") + row(3) + row(2))
    run.spent()
    assert run.complete()


def test_a_refused_answer_is_final_and_too_many_block_the_merge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner, "ROWS", 40)
    run = runner.Run("jev116", tmp_path, 1, {str(i): 1000 for i in range(40)})
    f = tmp_path / "run-jev116/s0/results.jsonl"
    f.parent.mkdir(parents=True)
    f.write_text("".join(row(i, "Type mismatch" if i < 2 else None) for i in range(40)))
    run.spent()
    assert (run.open_rows(), run.complete()) == (0, True)
    with f.open("a") as h:
        h.write(row(40, "Type mismatch"))
    monkeypatch.setattr(runner, "ROWS", 41)
    run.spent()
    assert (run.open_rows(), run.complete()) == (0, False)


def test_google_rejects_empty_text_and_long_names_only() -> None:
    ok, long = {"answer": {}}, {"a" * 65: {}}
    assert runner.rejected("google/gemini-decision-2", {"state": "", "questions": ok})
    assert runner.rejected("google/gemini-decision-2", {"state": "x", "questions": long})
    assert not runner.rejected("google/gemini-decision-2", {"state": {}, "questions": ok})
    assert not runner.rejected("google/gemini-decision-2", {"state": "x", "questions": {"A#B": {}}})
    assert not runner.rejected("typesafe/jev-1.16", {"state": "", "questions": long})
