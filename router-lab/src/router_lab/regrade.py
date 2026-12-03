"""`regrade`: rewrite `correct` in answers.jsonl with the current graders; no model is called."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .answer import run_lock
from .events import CommandError, Events
from .files import read_jsonl, write_jsonl
from .grade import grade


def regrade(run: Path, events: Events) -> dict[str, Any]:
    candidates = {c["id"]: c for c in read_jsonl(run / "candidates.jsonl")}
    path = run / "answers.jsonl"
    if not path.exists():
        raise CommandError("no answers.jsonl in the run directory; run answer first", run=str(run))
    with run_lock(run):
        rows = read_jsonl(path)
        to_right = to_wrong = 0
        for r in rows:
            c = candidates.get(r["id"])
            if c is None or r.get("finish_reason") == "error":
                continue
            correct = grade(c, r.get("final_answer")).correct
            if correct != r["correct"]:
                to_right += correct
                to_wrong += not correct
                r["correct"] = correct
        if to_right or to_wrong:
            write_jsonl(path, rows)
    return {"calls": len(rows), "changed_to_correct": to_right, "changed_to_wrong": to_wrong}
