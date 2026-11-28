"""`regrade` brings recorded correctness in line with the current graders."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from conftest import events_of, read_jsonl, write_jsonl

from router_lab.cli import main


def test_rewrites_only_stale_grades(tmp_path: Path, capsys: Any) -> None:
    write_jsonl(tmp_path / "candidates.jsonl", [{"id": "w:1", "source": "w", "subject": "s", "question": "q?", "answer": "7.08", "answer_type": "numeric", "rel_tol": 0.01, "license": "mit"}])
    base = {"id": "w:1", "provider": "deepseek", "model": "deepseek-flash", "usage": {}, "cost_cny": 0.001, "latency_ms": 1, "finish_reason": "stop"}
    write_jsonl(
        tmp_path / "answers.jsonl",
        [
            {**base, "mode": "low", "sample": 0, "final_answer": "10^{17/20}", "correct": False},
            {**base, "mode": "low", "sample": 1, "final_answer": "9", "correct": True},
            {**base, "mode": "high", "sample": 0, "final_answer": "7.08", "correct": True},
        ],
    )
    assert main(["regrade", "--run", str(tmp_path)]) == 0
    final = events_of(capsys.readouterr().out)[-1]
    assert (final["changed_to_correct"], final["changed_to_wrong"]) == (1, 1)
    assert [r["correct"] for r in read_jsonl(tmp_path / "answers.jsonl")] == [True, False, True]
