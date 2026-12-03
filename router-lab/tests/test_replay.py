"""A live replay (tools/replay.py) skips a question the gateway does not answer, says who failed, and goes on."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
from pathlib import Path
from typing import Any

TOOLS = Path(__file__).resolve().parents[1] / "tools"
_spec = importlib.util.spec_from_file_location("router_lab_replay", TOOLS / "replay.py")
assert _spec and _spec.loader
replay = importlib.util.module_from_spec(_spec)
sys.modules["router_lab_replay"] = replay
_spec.loader.exec_module(replay)


def make_run(tmp_path: Path, n: int = 3) -> Path:
    candidates, outcomes = [], []
    for i in range(n):
        candidates.append({"id": f"q{i}", "source": "supergpqa", "subject": "t", "question": f"Q{i}?", "choices": ["one", "two", "three", "four"], "answer": "B", "answer_type": "mc", "license": "t"})
        outcomes.append({"id": f"q{i}", "source": "supergpqa", "cheap": {"correct": True, "cost_cny": 0.0001}, "strong": {"correct": True, "cost_cny": 0.01}})
    (tmp_path / "candidates.jsonl").write_text("".join(json.dumps(c) + "\n" for c in candidates))
    (tmp_path / "outcomes_test.jsonl").write_text("".join(json.dumps(o) + "\n" for o in outcomes))
    return tmp_path


def test_a_replay_logs_who_failed_and_goes_on(tmp_path: Path, fake_http: Any, monkeypatch: Any) -> None:
    calls: list[str] = []

    def handler(path: str, body: Any, headers: dict[str, str]) -> Any:
        calls.append(headers.get("x-request-id", ""))
        if len(calls) == 1:
            return 502, {"error": {"message": "upstream unreachable: ReadTimeout", "type": "router_lab_error"}}, {"x-router-tier": "strong"}
        if len(calls) == 2:
            return 429, {"error": {"message": "rate limited", "type": "rate_limit_error", "code": "rate_limit"}}, {"x-router-tier": "strong"}
        return 200, {"choices": [{"message": {"content": "Answer: B"}}], "usage": {"prompt_tokens": 5, "completion_tokens": 2}, "router": {"score": 0.2, "tier": "cheap", "cost_cny": 0.0001, "cost_if_strong_cny": 0.001}}, {}

    gateway = fake_http(handler)
    out = io.StringIO()
    monkeypatch.setattr(sys, "stdout", out)
    code = replay.main(["--run", str(make_run(tmp_path)), "--gateway", gateway.url, "--n", "3", "--budget-cny", "1", "--price-in", "3", "--price-out", "9"])
    events = [json.loads(line) for line in out.getvalue().splitlines() if line.startswith("{")]
    done = next(e for e in events if e["event"] == "done")
    assert code == 0
    assert done["n"] == 1 and done["failed"] == 2 and done["stopped"] is None
    first, second = done["failures"]
    assert first["request_id"] == calls[0] and first["request_id"].startswith("replay-")
    assert first["gateway_status"] == 502 and first["upstream_status"] == "no response (ReadTimeout)" and first["fault"] == "upstream" and first["tier"] == "strong"
    assert second["gateway_status"] == 429 and second["upstream_status"] == 429 and second["fault"] == "upstream" and second["code"] == "rate_limit"
