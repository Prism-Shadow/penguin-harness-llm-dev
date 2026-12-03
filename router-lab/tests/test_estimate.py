"""`answer --dry-run` counts the plan's calls and prices them, without a key or a request."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx

from router_lab.cli import main


def test_a_dry_run_prices_the_plan_and_sends_nothing(tmp_path: Path, monkeypatch: Any, capsys: Any) -> None:
    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a dry run must not send a request")

    monkeypatch.setattr(httpx.AsyncClient, "send", refuse)
    monkeypatch.setattr(httpx.Client, "send", refuse)
    cands = [{"id": f"q{i}", "source": "math500", "question": "What is 2 + 2?", "answer": "4", "answer_type": "numeric"} for i in range(2)]
    (tmp_path / "candidates.jsonl").write_text("".join(json.dumps(c) + "\n" for c in cands))
    ref = tmp_path / "ref.jsonl"
    ref.write_text(
        "".join(json.dumps(r) + "\n" for r in [
            {"model": "hy4-flash", "mode": "none", "cost_cny": 0.0002},
            {"model": "hy4-flash", "mode": "none", "cost_cny": 0.0004},
            {"model": "hy4", "mode": "default", "cost_cny": 0.02},
        ])
    )  # fmt: skip
    code = main(["answer", "--run", str(tmp_path), "--budget-cny", "1", "--dry-run", "--price-reference", str(ref)])
    done = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert code == 0 and done["event"] == "done" and done["dry_run"] is True
    assert done["calls"] == 2 * 3 + 2 * 1
    assert [t["calls"] for t in done["tiers"]] == [6, 2]
    assert done["expected_cny"] == round(6 * 0.0003 + 2 * 0.02, 2)
    assert done["worst_case_cny"] > done["expected_cny"]
