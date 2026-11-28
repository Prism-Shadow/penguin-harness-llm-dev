"""`label` on a tiny run directory with scripted answers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from conftest import events_of, read_jsonl, write_jsonl

from router_lab.cli import main
from router_lab.prompts import ROUTER_INSTRUCTION, render_question

# (flash samples right, hy4 right) per item, cycled per source.
PATTERNS = [(3, True), (2, True), (1, True), (0, True), (0, False), (3, True), (3, False), (1, True), (2, False), (3, True)]


def make_run(tmp_path: Path, per_source: int = 20, unanswered: int = 0) -> Path:
    candidates, answers = [], []
    for src in ("alpha", "beta"):
        for i in range(per_source):
            cid = f"{src}:{i}"
            candidates.append(
                {"id": cid, "source": src, "subject": "s", "question": f"Q {cid}?", "choices": ["x", "y"], "answer": "A", "answer_type": "mc", "license": "mit"}
            )
            if i >= per_source - unanswered:
                continue
            k, strong = PATTERNS[i % len(PATTERNS)]
            for s in range(3):
                answers.append(_ans(cid, "hy4-flash", s, "A" if s < k else "B", 0.001))
            answers.append(_ans(cid, "hy4", 0, "A" if strong else "B", 0.01))
    write_jsonl(tmp_path / "candidates.jsonl", candidates)
    write_jsonl(tmp_path / "answers.jsonl", answers)
    return tmp_path


def _ans(cid: str, model: str, sample: int, final: str, cost: float) -> dict[str, Any]:
    return {
        "id": cid,
        "model": model,
        "sample": sample,
        "final_answer": final,
        "correct": final == "A",
        "usage": {"prompt_tokens": 50, "completion_tokens": 500, "cached_tokens": 0, "reasoning_tokens": 300},
        "cost_cny": cost,
        "latency_ms": 1000,
        "finish_reason": "stop",
    }


def run_label(run: Path, capsys: Any, *extra: str) -> dict[str, Any]:
    assert main(["label", "--run", str(run), "--test-size", "8", "--val-frac", "0.25", *extra]) == 0
    return events_of(capsys.readouterr().out)[-1]


def test_difficulty_is_the_share_of_wrong_flash_samples(tmp_path: Path, capsys: Any) -> None:
    run = make_run(tmp_path)
    run_label(run, capsys)
    rows = {r["id"]: r for r in read_jsonl(run / "labeled.jsonl")}
    expected = {3: 0.0, 2: 0.33, 1: 0.67, 0: 1.0}
    for i, (k, strong) in enumerate(PATTERNS):
        r = rows[f"alpha:{i}"]
        assert (r["flash_correct"], r["hy4_correct"], r["difficulty"]) == (k, strong, expected[k])


def test_both_wrong_items_stay_out_of_train_and_val_but_can_be_tested(tmp_path: Path, capsys: Any) -> None:
    run = make_run(tmp_path, per_source=40)
    assert main(["label", "--run", str(run), "--test-size", "40", "--val-frac", "0.2"]) == 0
    rows = read_jsonl(run / "labeled.jsonl")
    both = [r for r in rows if r["flash_correct"] == 0 and r["hy4_correct"] is False]
    assert both and all(r["excluded_reason"] == "both_wrong" for r in both)
    assert all(r["split"] in ("test", None) for r in both)
    assert any(r["split"] == "test" for r in both)
    trained = {e["id"] for split in ("train", "val") for e in json.loads((run / "llamafactory" / f"router_{split}.json").read_text())}
    assert trained.isdisjoint(r["id"] for r in both)


def test_splits_are_disjoint_sized_and_stratified(tmp_path: Path, capsys: Any) -> None:
    run = make_run(tmp_path)
    final = run_label(run, capsys)
    rows = read_jsonl(run / "labeled.jsonl")
    test = [r for r in rows if r["split"] == "test"]
    assert final["splits"]["test"] == len(test) == 8
    assert {r["source"] for r in test} == {"alpha", "beta"}
    eligible = [r for r in rows if r["split"] != "test" and "excluded_reason" not in r]
    assert final["splits"]["val"] == round(0.25 * len(eligible))
    assert final["splits"]["train"] == len(eligible) - final["splits"]["val"]


def test_llamafactory_files_hold_the_router_prompt_and_two_decimal_labels(tmp_path: Path, capsys: Any) -> None:
    run = make_run(tmp_path)
    run_label(run, capsys)
    lf = run / "llamafactory"
    info = json.loads((lf / "dataset_info.json").read_text())
    assert set(info) == {"router_train", "router_val", "router_test"}
    assert info["router_train"]["file_name"] == "router_train.json"
    train = json.loads((lf / "router_train.json").read_text())
    cands = {c["id"]: c for c in read_jsonl(run / "candidates.jsonl")}
    for row in train:
        assert row["instruction"] == ROUTER_INSTRUCTION
        assert row["input"] == render_question(cands[row["id"]])
        assert row["output"] in {"0.00", "0.33", "0.67", "1.00"}
    assert "A. x\nB. y" in train[0]["input"]


def test_outcomes_use_the_first_flash_sample(tmp_path: Path, capsys: Any) -> None:
    run = make_run(tmp_path)
    run_label(run, capsys)
    labeled = {r["id"]: r for r in read_jsonl(run / "labeled.jsonl")}
    for o in read_jsonl(run / "outcomes_test.jsonl"):
        k = labeled[o["id"]]["flash_correct"]
        assert o["flash"]["correct"] == (k >= 1)  # scripted samples are right first
        assert o["flash"]["cost_cny"] == 0.001 and o["hy4"]["cost_cny"] == 0.01
        assert o["hy4"]["correct"] == labeled[o["id"]]["hy4_correct"]
    assert len(read_jsonl(run / "outcomes_val.jsonl")) == sum(1 for r in labeled.values() if r["split"] == "val")


def test_correctness_is_regraded_from_the_final_answer(tmp_path: Path, capsys: Any) -> None:
    run = make_run(tmp_path)
    answers = read_jsonl(run / "answers.jsonl")
    for a in answers:
        a["correct"] = True  # a stale grade the current grader disagrees with
    write_jsonl(run / "answers.jsonl", answers)
    run_label(run, capsys)
    r = next(r for r in read_jsonl(run / "labeled.jsonl") if r["id"] == "alpha:3")
    assert r["flash_correct"] == 0


def test_stats_report_gates_spend_and_projection(tmp_path: Path, capsys: Any) -> None:
    run = make_run(tmp_path, unanswered=5)
    final = run_label(run, capsys)
    stats = json.loads((run / "stats.json").read_text())
    complete = 2 * 15
    assert stats["overall"]["complete"] == complete
    assert stats["spend_cny"] == pytest.approx(complete * (3 * 0.001 + 0.01))
    routing = sum(1 for k, s in PATTERNS[:10] + PATTERNS[:5] if k < 3 and s) * 2
    always = sum(1 for k, s in PATTERNS[:10] + PATTERNS[:5] if k == 3) * 2
    assert stats["gates"]["flash_wrong_hy4_right_share"] == pytest.approx(routing / complete, abs=1e-4)
    assert stats["gates"]["flash_always_right_share"] == pytest.approx(always / complete, abs=1e-4)
    assert stats["projection"]["pending_items"] == 10
    assert stats["projection"]["projected_total_cny"] == pytest.approx(40 * 0.013, abs=1e-4)
    assert final["excluded"]["unanswered"] == 10
    assert sum(stats["label_hist"].values()) == complete
    alpha = stats["by_source"]["alpha"]["models"]["hy4-flash"]
    assert alpha["calls"] == 45 and alpha["mean_completion_tokens"] == 500


def test_relabeling_is_deterministic(tmp_path: Path, capsys: Any) -> None:
    run = make_run(tmp_path)
    run_label(run, capsys)
    first = (run / "labeled.jsonl").read_text()
    run_label(run, capsys)
    assert (run / "labeled.jsonl").read_text() == first
