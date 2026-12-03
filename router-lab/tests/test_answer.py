"""`answer` against a fake OpenAI-compatible provider on a real local port."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from typing import Any

import pytest
from conftest import events_of, read_jsonl, write_jsonl

from router_lab.answer import answer
from router_lab.cli import main
from router_lab.events import CommandError, Events
from router_lab.prices import cost_cny

KEY = "sk-test-key-0123456789abcdef"
CANDIDATES = [
    {"id": "t:1", "source": "t", "subject": "s", "question": "What is 2+2?", "answer": "4", "answer_type": "numeric", "license": "mit"},
    {"id": "t:2", "source": "t", "subject": "s", "question": "Pick the vowel.", "choices": ["b", "a", "c"], "answer": "B", "answer_type": "mc", "license": "mit"},
    {"id": "t:3", "source": "t", "subject": "s", "question": "What is 3*5?", "answer": "15", "answer_type": "numeric", "license": "mit"},
]
USAGE = {"prompt_tokens": 120, "completion_tokens": 900, "prompt_tokens_details": {"cached_tokens": 20}, "completion_tokens_details": {"reasoning_tokens": 700}}
SATURDAY = datetime(2026, 11, 28, 12, 0, tzinfo=timezone.utc)  # 20:00 in Beijing, a weekend: off-peak
MONDAY_PEAK = datetime(2026, 11, 30, 2, 30, tzinfo=timezone.utc)  # 10:30 in Beijing on a weekday


def completion(content: str, finish: str = "stop") -> dict[str, Any]:
    return {
        "id": "x",
        "object": "chat.completion",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content, "reasoning_content": "thinking..."}, "finish_reason": finish}],
        "usage": USAGE,
    }


def sse(data: dict[str, Any], cut: bool = False) -> bytes:
    """The same completion as a chat-completions stream: reasoning, content in pieces, then usage."""
    choice = data["choices"][0]
    msg = choice["message"]
    content = msg["content"]
    events = [
        {"id": "x", "model": "m", "choices": [{"index": 0, "delta": {"role": "assistant", "reasoning_content": msg["reasoning_content"]}}]},
        {"choices": [{"index": 0, "delta": {"content": content[: len(content) // 2]}}]},
        {"choices": [{"index": 0, "delta": {"content": content[len(content) // 2 :]}, "finish_reason": choice["finish_reason"]}]},
        {"choices": [], "usage": data["usage"]},
    ]
    if cut:
        events = events[:2]
    body = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + ("" if cut else "data: [DONE]\n\n")
    return body.encode()


def ok(body: dict[str, Any], content: str, finish: str = "stop") -> Any:
    data = completion(content, finish)
    return (200, sse(data), {}) if body.get("stream") else (200, data, {})


def right_answer(body: dict[str, Any]) -> str:
    q = body["messages"][-1]["content"]
    return "4" if "2+2" in q else ("B" if "vowel" in q else "15")


@pytest.fixture
def run(tmp_path: Path) -> Path:
    write_jsonl(tmp_path / "candidates.jsonl", CANDIDATES)
    return tmp_path


@pytest.fixture
def key_file(tmp_path: Path) -> Path:
    p = tmp_path.parent / f"{tmp_path.name}-key"
    p.write_text(KEY + "\n")
    p.chmod(0o600)
    return p


def answer_cli(run: Path, key_file: Path, url: str, *extra: str) -> list[str]:
    return ["answer", "--run", str(run), "--key-file", str(key_file), "--base-url", url, "--concurrency", "4", *extra]


def run_answer(run: Path, key_file: Path, url: str, now: datetime, **kw: Any) -> list[dict[str, Any]]:
    out = StringIO()
    events = Events("answer", out=out, err=StringIO())
    try:
        events.done(**answer(run, [str(key_file)], kw.pop("budget", 10.0), kw.pop("plan", "deepseek-flash@low:3,deepseek-flash@high:1"),
                             4, kw.pop("limit", None), events, [url], now=lambda: now, **kw))  # fmt: skip
    except CommandError as e:
        events.error(e.message, **e.fields)
    return events_of(out.getvalue())


def test_records_every_call_with_its_tier_tariff_and_costs_and_keeps_the_key_out(run: Path, key_file: Path, fake_http: Any, capsys: Any) -> None:
    gw = fake_http(lambda path, body, h: ok(body, f"Let me think.\nAnswer: {right_answer(body)}"))
    code = main(answer_cli(run, key_file, gw.url, "--budget-cny", "10"))
    out, err = capsys.readouterr()
    assert code == 0
    final = events_of(out)[-1]
    assert final["event"] == "done" and final["calls_new"] == 12 and final["items_complete"] == 3

    rows = read_jsonl(run / "answers.jsonl")
    assert sorted((r["id"], r["model"], r["mode"], r["sample"]) for r in rows) == sorted(
        (c["id"], m, mode, s) for c in CANDIDATES for m, mode, n in (("hy4-flash", "none", 3), ("hy4", "default", 1)) for s in range(n)
    )
    assert all(r["correct"] and r["provider"] == "tokendance" and r["tariff"] == "flat" for r in rows)
    strong = next(r for r in rows if r["model"] == "hy4")
    assert strong["usage"] == {"prompt_tokens": 120, "completion_tokens": 900, "cached_tokens": 20, "reasoning_tokens": 700}
    assert strong["cost_cny"] == strong["cost_paid_cny"] == pytest.approx(cost_cny("hy4", 120, 900, 20))
    cheap = next(r for r in rows if r["model"] == "hy4-flash")
    assert cheap["cost_cny"] == pytest.approx(cost_cny("hy4-flash", 120, 900, 20))
    assert final["spend_cny"] == pytest.approx(sum(r["cost_paid_cny"] for r in rows), abs=1e-6)

    sent = gw.requests[0]
    assert sent["headers"]["authorization"] == f"Bearer {KEY}"
    assert sent["body"]["temperature"] == 0.7 and sent["body"]["max_tokens"] == 16384
    assert sent["body"]["stream"] is True and sent["body"]["stream_options"] == {"include_usage": True}
    # The default tiers: hy4-flash with thinking off, hy4 in its default (thinking) mode.
    cheap_bodies = [r["body"] for r in gw.requests if r["body"]["model"] == "hy4-flash"]
    strong_bodies = [r["body"] for r in gw.requests if r["body"]["model"] == "hy4"]
    assert len(cheap_bodies) == 9 and all(b["reasoning_effort"] == "none" for b in cheap_bodies)
    assert len(strong_bodies) == 3 and all("reasoning_effort" not in b and "thinking" not in b for b in strong_bodies)
    assert len(list((run / "raw" / "hy4-flash@none").glob("*.json"))) == 9
    raw_files = list((run / "raw").rglob("*.json"))
    assert len(raw_files) == 12
    on_disk = "".join(p.read_text() for p in [run / "answers.jsonl", *raw_files])
    assert KEY not in out + err + on_disk


def test_the_tariff_in_force_sets_the_paid_cost_and_list_prices_stay_peak(run: Path, key_file: Path, fake_http: Any) -> None:
    gw = fake_http(lambda path, body, h: ok(body, f"Answer: {right_answer(body)}"))
    run_answer(run, key_file, gw.url, SATURDAY, limit=1)
    weekend = read_jsonl(run / "answers.jsonl")
    assert {r["tariff"] for r in weekend} == {"offpeak"}
    assert all(r["cost_paid_cny"] == pytest.approx(r["cost_cny"] / 2) for r in weekend)
    events = run_answer(run, key_file, gw.url, MONDAY_PEAK, limit=2)
    weekday = read_jsonl(run / "answers.jsonl")[len(weekend) :]
    assert {r["tariff"] for r in weekday} == {"peak"} and all(r["cost_paid_cny"] == r["cost_cny"] for r in weekday)
    assert events[-1]["spend_cny"] == pytest.approx(sum(r["cost_paid_cny"] for r in weekend + weekday), abs=1e-6)


def test_rerun_skips_recorded_calls(run: Path, key_file: Path, fake_http: Any, capsys: Any) -> None:
    gw = fake_http(lambda path, body, h: ok(body, f"Answer: {right_answer(body)}"))
    assert main(answer_cli(run, key_file, gw.url, "--budget-cny", "10", "--limit", "1")) == 0
    assert len(gw.requests) == 4
    assert main(answer_cli(run, key_file, gw.url, "--budget-cny", "10")) == 0
    assert len(gw.requests) == 12
    assert main(answer_cli(run, key_file, gw.url, "--budget-cny", "10")) == 0
    assert len(gw.requests) == 12
    final = events_of(capsys.readouterr().out)[-1]
    assert final["event"] == "done" and final["calls_new"] == 0 and final["items_complete"] == 3


def test_stops_before_a_call_that_could_cross_the_budget(run: Path, key_file: Path, fake_http: Any, capsys: Any) -> None:
    gw = fake_http(lambda path, body, h: ok(body, "Answer: 4"))
    # TokenDance is flat-priced: a hy4-flash worst case at max_tokens 1000 is about CNY 0.001; allow about five.
    code = main(answer_cli(run, key_file, gw.url, "--budget-cny", "0.0052", "--max-tokens", "1000", "--plan", "hy4-flash:3", "--concurrency", "1"))
    final = events_of(capsys.readouterr().out)[-1]
    assert code == 1 and final["event"] == "error" and final["message"] == "budget"
    rows = read_jsonl(run / "answers.jsonl")
    assert 0 < len(rows) == len(gw.requests) < 9
    assert final["spend_cny"] <= 0.0052


def test_a_stream_cut_short_is_retried(run: Path, key_file: Path, fake_http: Any, capsys: Any) -> None:
    calls = {"n": 0}

    def handler(path: str, body: Any, h: dict[str, str]) -> Any:
        calls["n"] += 1
        data = completion(f"Answer: {right_answer(body)}")
        return 200, sse(data, cut=calls["n"] == 1), {}

    gw = fake_http(handler)
    assert main(answer_cli(run, key_file, gw.url, "--budget-cny", "10", "--limit", "1", "--concurrency", "1")) == 0
    rows = read_jsonl(run / "answers.jsonl")
    assert len(rows) == 4 and len(gw.requests) == 5 and all(r["correct"] for r in rows)
    raw = json.loads(next((run / "raw" / "hy4-flash@none").glob("*.s0.json")).read_text())
    assert raw["response"]["choices"][0]["message"]["reasoning_content"] == "thinking..."
    assert raw["response"]["usage"]["completion_tokens"] == 900


def test_a_plain_json_reply_is_accepted(run: Path, key_file: Path, fake_http: Any, capsys: Any) -> None:
    gw = fake_http(lambda path, body, h: (200, completion(f"Answer: {right_answer(body)}"), {}))
    assert main(answer_cli(run, key_file, gw.url, "--budget-cny", "10", "--limit", "1")) == 0
    assert all(r["correct"] for r in read_jsonl(run / "answers.jsonl"))


def test_retries_rate_limits_and_records_one_line(run: Path, key_file: Path, fake_http: Any, capsys: Any) -> None:
    calls = {"n": 0}

    def handler(path: str, body: Any, h: dict[str, str]) -> Any:
        calls["n"] += 1
        if calls["n"] <= 2:
            return 429, {"error": {"message": "slow down"}}, {"retry-after": "0"}
        return ok(body, f"Answer: {right_answer(body)}")

    gw = fake_http(handler)
    assert main(answer_cli(run, key_file, gw.url, "--budget-cny", "10", "--limit", "1", "--concurrency", "1")) == 0
    rows = read_jsonl(run / "answers.jsonl")
    assert len(rows) == 4 and len(gw.requests) == 6
    assert rows[0]["attempts"] == 3
    logs = [e for e in events_of(capsys.readouterr().out) if e["event"] == "log" and "retries" in e]
    assert logs and logs[-1]["retries_total"] == 2 and logs[-1]["retries"] == {"HTTP 429": 2}


def test_a_refused_request_is_recorded_and_not_retried(run: Path, key_file: Path, fake_http: Any, capsys: Any) -> None:
    def handler(path: str, body: Any, h: dict[str, str]) -> Any:
        if "vowel" in body["messages"][-1]["content"]:
            return 400, {"error": {"message": "content rejected"}}, {}
        return ok(body, f"Answer: {right_answer(body)}")

    gw = fake_http(handler)
    assert main(answer_cli(run, key_file, gw.url, "--budget-cny", "10")) == 0
    errors = [r for r in read_jsonl(run / "answers.jsonl") if r["finish_reason"] == "error"]
    assert len(errors) == 4 and all(r["id"] == "t:2" and r["error"]["status"] == 400 for r in errors)
    before = len(gw.requests)
    assert main(answer_cli(run, key_file, gw.url, "--budget-cny", "10")) == 0
    assert len(gw.requests) == before


def test_bad_key_stops_the_run_without_recording(run: Path, key_file: Path, fake_http: Any, capsys: Any) -> None:
    gw = fake_http(lambda path, body, h: (401, {"error": {"message": "invalid api key"}}, {}))
    code = main(answer_cli(run, key_file, gw.url, "--budget-cny", "10", "--concurrency", "1"))
    out, err = capsys.readouterr()
    final = events_of(out)[-1]
    assert code == 1 and final["event"] == "error" and final["status"] == 401
    assert not (run / "answers.jsonl").exists() or read_jsonl(run / "answers.jsonl") == []
    assert len(gw.requests) == 1
    assert KEY not in out + err


def test_truncated_and_answerless_replies_are_wrong(run: Path, key_file: Path, fake_http: Any, capsys: Any) -> None:
    gw = fake_http(lambda path, body, h: ok(body, "I keep thinking and", finish="length"))
    assert main(answer_cli(run, key_file, gw.url, "--budget-cny", "10", "--limit", "1")) == 0
    rows = read_jsonl(run / "answers.jsonl")
    assert all(r["final_answer"] is None and r["correct"] is False and r["finish_reason"] == "length" for r in rows)


def test_a_torn_last_line_is_dropped_and_redone(run: Path, key_file: Path, fake_http: Any, capsys: Any) -> None:
    gw = fake_http(lambda path, body, h: ok(body, f"Answer: {right_answer(body)}"))
    assert main(answer_cli(run, key_file, gw.url, "--budget-cny", "10", "--limit", "1")) == 0
    path = run / "answers.jsonl"
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:-1]) + "\n" + lines[-1][:25])  # a crash mid-append
    assert main(answer_cli(run, key_file, gw.url, "--budget-cny", "10", "--limit", "1")) == 0
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 4 and len(gw.requests) == 5


def test_redo_truncated_reasks_only_capped_calls_and_keeps_their_spend(run: Path, key_file: Path, fake_http: Any, capsys: Any) -> None:
    def handler(path: str, body: Any, h: dict[str, str]) -> Any:
        # The strong tier needs more than 1000 tokens; the cheap tier finishes under any cap.
        if body["model"] == "hy4" and body["max_tokens"] < 2000:
            return ok(body, "still thinking", finish="length")
        return ok(body, f"Answer: {right_answer(body)}")

    gw = fake_http(handler)
    assert main(answer_cli(run, key_file, gw.url, "--budget-cny", "10", "--max-tokens", "1000")) == 0
    first_spend = sum(r["cost_paid_cny"] for r in read_jsonl(run / "answers.jsonl"))
    assert main(answer_cli(run, key_file, gw.url, "--budget-cny", "10", "--max-tokens", "1000", "--redo-truncated")) == 0
    assert len(gw.requests) == 12  # same cap: nothing to redo
    assert main(answer_cli(run, key_file, gw.url, "--budget-cny", "10", "--max-tokens", "4000", "--redo-truncated")) == 0
    final = events_of(capsys.readouterr().out)[-1]
    assert len(gw.requests) == 15
    rows = read_jsonl(run / "answers.jsonl")
    old = read_jsonl(run / "answers.superseded.jsonl")
    assert len(rows) == 12 and all(r["correct"] for r in rows)
    assert {(r["model"], r["finish_reason"], r["max_tokens"]) for r in old} == {("hy4", "length", 1000)} and len(old) == 3
    assert {r["max_tokens"] for r in rows if r["model"] == "hy4"} == {4000}
    assert final["spend_cny"] == pytest.approx(first_spend + sum(r["cost_paid_cny"] for r in rows if r["model"] == "hy4"), abs=1e-6)
    assert final["calls_superseded"] == 3


def test_tiers_switch_by_archiving_and_restoring_with_spend_per_provider(run: Path, key_file: Path, fake_http: Any, capsys: Any) -> None:
    gw = fake_http(lambda path, body, h: ok(body, f"Answer: {right_answer(body)}"))
    # 1. The TokenDance pair with both models thinking.
    assert main(answer_cli(run, key_file, gw.url, "--budget-cny", "10", "--plan", "hy4-flash:3,hy4:1")) == 0
    assert len(gw.requests) == 12
    thinking_hy4 = {r["id"]: r for r in read_jsonl(run / "answers.jsonl") if r["model"] == "hy4"}
    # 2. DeepSeek effort tiers: every TokenDance row is archived, every DeepSeek call is new.
    assert main(answer_cli(run, key_file, gw.url, "--budget-cny", "10", "--plan", "deepseek-flash@low:3,deepseek-flash@high:1")) == 0
    assert len(gw.requests) == 24
    assert {r["provider"] for r in read_jsonl(run / "answers.jsonl")} == {"deepseek"}
    # 3. The default plan: the hy4 (thinking) answers come back; only hy4-flash@none is asked.
    capsys.readouterr()
    assert main(answer_cli(run, key_file, gw.url, "--budget-cny", "10")) == 0
    final = events_of(capsys.readouterr().out)[-1]
    assert len(gw.requests) == 33
    assert all(r["body"]["model"] == "hy4-flash" and r["body"]["reasoning_effort"] == "none" for r in gw.requests[24:])
    rows = read_jsonl(run / "answers.jsonl")
    archived = read_jsonl(run / "answers.archived.jsonl")
    assert {(r["model"], r["mode"]) for r in rows} == {("hy4-flash", "none"), ("hy4", "default")} and len(rows) == 12
    restored = [r for r in rows if r.get("restored_from")]
    assert len(restored) == 3 and all(r["restored_from"] == "answers.archived.jsonl" for r in restored)
    assert {r["id"]: r["cost_cny"] for r in restored} == {i: r["cost_cny"] for i, r in thinking_hy4.items()}
    assert sorted({"/".join((r["provider"], r["model"], r["mode"])) for r in archived}) == [
        "deepseek/deepseek-flash/high", "deepseek/deepseek-flash/low", "tokendance/hy4-flash/default",
    ]  # fmt: skip
    assert len(archived) == 21
    # The budget counts TokenDance only: the thinking pair, then the new no-think calls.
    tokendance = [r for r in [*rows, *archived] if r["provider"] == "tokendance"]
    assert final["spend_cny"] == pytest.approx(sum(r["cost_paid_cny"] for r in tokendance), abs=1e-6)
    settings = json.loads((run / "answer.json").read_text())
    assert settings["plan"] == "tokendance/hy4-flash@none:3,tokendance/hy4:1"
    assert [(t["tier"], t["model"], t["mode"]) for t in settings["tiers"]] == [("cheap", "hy4-flash", "none"), ("strong", "hy4", "default")]


def test_an_archived_call_cut_off_at_another_cap_is_not_restored(run: Path, key_file: Path, fake_http: Any, capsys: Any) -> None:
    gw = fake_http(lambda path, body, h: ok(body, "still thinking", finish="length") if body["model"] == "hy4" else ok(body, f"Answer: {right_answer(body)}"))
    assert main(answer_cli(run, key_file, gw.url, "--budget-cny", "10", "--max-tokens", "1000")) == 0
    assert main(answer_cli(run, key_file, gw.url, "--budget-cny", "10", "--plan", "hy4-flash:3")) == 0  # archives everything
    before = len(gw.requests)
    assert main(answer_cli(run, key_file, gw.url, "--budget-cny", "10", "--max-tokens", "4000")) == 0
    # The truncated hy4 calls ran at 1000 tokens: they are not what a 4000-token call records.
    assert sum(1 for r in gw.requests[before:] if r["body"]["model"] == "hy4") == 3
    assert sum(1 for r in read_jsonl(run / "answers.jsonl") if r.get("restored_from")) == 9  # the no-think flash calls
