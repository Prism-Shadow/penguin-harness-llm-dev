"""`baseline`: trivial predictors that sanity-check `evaluate`, written in the predictions format.

- zero: every score 0, so routed equals all-flash;
- one: every score 1, so routed equals all-hy4;
- labels: the recorded difficulty label (wrong hy4-flash samples / 3), a near-oracle ceiling.
Scores cover the val and test ids.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .events import CommandError, Events
from .files import read_jsonl, write_jsonl

KINDS = ("zero", "one", "labels")


def baseline(run: Path, kind: str, out: Path, events: Events) -> dict[str, Any]:
    if kind not in KINDS:
        raise CommandError(f"--kind must be one of {list(KINDS)}")
    labeled = read_jsonl(run / "labeled.jsonl")
    if not labeled:
        raise CommandError("no labeled.jsonl in the run directory; run label first", run=str(run))
    rows = []
    for r in labeled:
        if r.get("split") not in ("val", "test"):
            continue
        score = {"zero": 0.0, "one": 1.0}.get(kind, r.get("difficulty"))
        rows.append({"id": r["id"], "score": float(score)})
    n = write_jsonl(out, rows)
    return {"out": str(out), "kind": kind, "rows": n}
