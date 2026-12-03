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
                answers.append(_ans(cid, "low", s, "A" if s < k else "B", 0.001))
            answers.append(_ans(cid, "high", 0, "A" if strong else "B", 0.01))
    write_jsonl(tmp_path / "candidates.jsonl", candidates)
    write_jsonl(tmp_path / "answers.jsonl", answers)
    return tmp_path


def _ans(cid: str, mode: str, sample: int, final: str, cost: float) -> dict[str, Any]:
    return {
        "id": cid,
        "provider": "deepseek",
        "model": "deepseek-flash",
        "mode": mode,
        "sample": sample,
        "tariff": "offpeak",
        "cost_paid_cny": cost / 2,
        "final_answer": final,
        "correct": final == "A",
        "usage": {"prompt_tokens": 50, "completion_tokens": 500, "cached_tokens": 0, "reasoning_tokens": 300},
        "cost_cny": cost,
        "latency_ms": 1000,
        "finish_reason": "stop",
    }


PLAN = "deepseek-flash@low:3,deepseek-flash@high:1"  # the fixture's tiers; label works for any two


def run_label(run: Path, capsys: Any, *extra: str) -> dict[str, Any]:
    assert main(["label", "--run", str(run), "--test-size", "8", "--val-frac", "0.25", "--plan", PLAN, *extra]) == 0
    return events_of(capsys.readouterr().out)[-1]


def test_difficulty_is_the_share_of_wrong_flash_samples(tmp_path: Path, capsys: Any) -> None:
    run = make_run(tmp_path)
    run_label(run, capsys)
    rows = {r["id"]: r for r in read_jsonl(run / "labeled.jsonl")}
    expected = {3: 0.0, 2: 0.33, 1: 0.67, 0: 1.0}
    for i, (k, strong) in enumerate(PATTERNS):
        r = rows[f"alpha:{i}"]
        assert (r["cheap_correct"], r["strong_correct"], r["difficulty"]) == (k, strong, expected[k])


def test_both_wrong_items_stay_out_of_train_and_val_but_can_be_tested(tmp_path: Path, capsys: Any) -> None:
    run = make_run(tmp_path, per_source=40)
    assert main(["label", "--run", str(run), "--test-size", "40", "--val-frac", "0.2", "--plan", PLAN]) == 0
    rows = read_jsonl(run / "labeled.jsonl")
    both = [r for r in rows if r["cheap_correct"] == 0 and r["strong_correct"] is False]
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
        k = labeled[o["id"]]["cheap_correct"]
        assert o["cheap"]["correct"] == (k >= 1)  # scripted samples are right first
        assert o["cheap"]["cost_cny"] == 0.001 and o["strong"]["cost_cny"] == 0.01  # list prices
        assert o["strong"]["correct"] == labeled[o["id"]]["strong_correct"]
    assert len(read_jsonl(run / "outcomes_val.jsonl")) == sum(1 for r in labeled.values() if r["split"] == "val")


def test_correctness_is_regraded_from_the_final_answer(tmp_path: Path, capsys: Any) -> None:
    run = make_run(tmp_path)
    answers = read_jsonl(run / "answers.jsonl")
    for a in answers:
        a["correct"] = True  # a stale grade the current grader disagrees with
    write_jsonl(run / "answers.jsonl", answers)
    run_label(run, capsys)
    r = next(r for r in read_jsonl(run / "labeled.jsonl") if r["id"] == "alpha:3")
    assert r["cheap_correct"] == 0


def test_stats_report_gates_spend_and_projection(tmp_path: Path, capsys: Any) -> None:
    run = make_run(tmp_path, unanswered=5)
    final = run_label(run, capsys)
    stats = json.loads((run / "stats.json").read_text())
    complete = 2 * 15
    assert stats["overall"]["complete"] == complete
    assert stats["spend_cny"] == pytest.approx(complete * (3 * 0.001 + 0.01) / 2)  # paid, off-peak
    assert stats["spend_plan_providers_list_cny"] == pytest.approx(complete * (3 * 0.001 + 0.01))
    routing = sum(1 for k, s in PATTERNS[:10] + PATTERNS[:5] if k < 3 and s) * 2
    always = sum(1 for k, s in PATTERNS[:10] + PATTERNS[:5] if k == 3) * 2
    assert stats["gates"]["cheap_wrong_strong_right_share"] == pytest.approx(routing / complete, abs=1e-4)
    assert stats["gates"]["cheap_always_right_share"] == pytest.approx(always / complete, abs=1e-4)
    assert stats["projection"]["pending_items"] == 10
    assert stats["projection"]["projected_total_cny"] == pytest.approx(40 * 0.013, abs=1e-4)
    assert stats["projection"]["projected_total_paid_cny"] == pytest.approx(40 * 0.013 / 2, abs=1e-4)
    assert stats["strong_to_cheap_cost_ratio"] == pytest.approx(10.0)
    assert final["excluded"]["unanswered"] == 10
    assert sum(stats["label_hist"].values()) == complete
    alpha = stats["by_source"]["alpha"]["tiers"]["cheap"]
    assert alpha["calls"] == 45 and alpha["mean_completion_tokens"] == 500 and alpha["tariffs"] == {"offpeak": 45}


def test_relabeling_is_deterministic(tmp_path: Path, capsys: Any) -> None:
    run = make_run(tmp_path)
    run_label(run, capsys)
    first = (run / "labeled.jsonl").read_text()
    run_label(run, capsys)
    assert (run / "labeled.jsonl").read_text() == first


def test_only_answers_of_the_plan_tiers_are_labeled(tmp_path: Path, capsys: Any) -> None:
    run = make_run(tmp_path)
    answers = read_jsonl(run / "answers.jsonl")
    # The same model at medium effort got everything right; the low/high plan must not see it.
    medium = [{**a, "mode": "medium", "final_answer": "A"} for a in answers if a["mode"] == "low"]
    tokendance = [{**a, "provider": "tokendance", "model": "hy4-flash", "mode": "default", "final_answer": "A"} for a in answers if a["mode"] == "low"]
    write_jsonl(run / "answers.archived.jsonl", tokendance)
    write_jsonl(run / "answers.jsonl", answers + medium)
    run_label(run, capsys)
    r = next(r for r in read_jsonl(run / "labeled.jsonl") if r["id"] == "alpha:3")
    assert r["cheap_correct"] == 0
    stats = json.loads((run / "stats.json").read_text())
    assert {t: (v["spec"], v["mode"]) for t, v in stats["tiers"].items()} == {
        "cheap": ("deepseek/deepseek-flash@low", "low"),
        "strong": ("deepseek/deepseek-flash@high", "high"),
    }
    assert stats["calls_archived"] == len(tokendance)
    assert set(stats["spend_by_provider_cny"]) == {"deepseek", "tokendance"}
    assert stats["spend_plan_providers_cny"] < stats["spend_cny"]


def test_the_tiers_default_to_the_runs_answer_settings(tmp_path: Path, capsys: Any) -> None:
    run = make_run(tmp_path)
    (run / "answer.json").write_text(json.dumps({"plan": "deepseek/deepseek-flash@low:3,deepseek/deepseek-flash@high:1"}))
    assert main(["label", "--run", str(run), "--test-size", "8"]) == 0
    stats = json.loads((run / "stats.json").read_text())
    assert stats["tiers"]["cheap"]["spec"] == "deepseek/deepseek-flash@low" and stats["overall"]["complete"] == 40


def test_a_larger_validation_share_leaves_the_test_split_untouched(tmp_path: Path, capsys: Any) -> None:
    run = make_run(tmp_path, per_source=40)
    assert main(["label", "--run", str(run), "--test-size", "20", "--val-frac", "0.1", "--plan", PLAN]) == 0
    test_before = (run / "outcomes_test.jsonl").read_bytes(), (run / "llamafactory" / "router_test.json").read_bytes()
    assert main(["label", "--run", str(run), "--test-size", "20", "--val-frac", "0.25", "--plan", PLAN]) == 0
    assert ((run / "outcomes_test.jsonl").read_bytes(), (run / "llamafactory" / "router_test.json").read_bytes()) == test_before
    stats = json.loads((run / "stats.json").read_text())
    eligible = stats["splits"]["train"] + stats["splits"]["val"]
    assert stats["splits"]["val"] == round(0.25 * eligible)
    assert sum(stats["label_hist_by_split"]["val"].values()) == stats["splits"]["val"]
