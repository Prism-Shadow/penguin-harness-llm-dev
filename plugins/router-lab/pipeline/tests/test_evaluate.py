"""`evaluate` and `baseline` on hand-made outcomes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from conftest import events_of, write_jsonl

from router_lab.cli import main

# id, cheap correct, strong correct
TEST = [("t1", True, True), ("t2", False, True), ("t3", True, True), ("t4", False, False), ("t5", True, False), ("t6", False, True)]
VAL = [("v1", True, True), ("v2", False, True), ("v3", True, True), ("v4", False, True)]
CHEAP_COST, STRONG_COST = 0.001, 0.02


def outcomes(rows: list[tuple[str, bool, bool]]) -> list[dict[str, Any]]:
    return [
        {"id": i, "source": "alpha" if n % 2 else "beta", "cheap": {"correct": f, "cost_cny": CHEAP_COST}, "strong": {"correct": h, "cost_cny": STRONG_COST}}
        for n, (i, f, h) in enumerate(rows)
    ]


@pytest.fixture
def run(tmp_path: Path) -> Path:
    write_jsonl(tmp_path / "outcomes_test.jsonl", outcomes(TEST))
    write_jsonl(tmp_path / "outcomes_val.jsonl", outcomes(VAL))
    labeled = [{"id": i, "source": "alpha", "cheap_correct": 3 if f else 0, "strong_correct": h, "difficulty": 0.0 if f else 1.0, "split": "test"} for i, f, h in TEST]
    labeled += [{"id": i, "source": "alpha", "cheap_correct": 3 if f else 0, "strong_correct": h, "difficulty": 0.0 if f else 1.0, "split": "val"} for i, f, h in VAL]
    labeled.append({"id": "x", "source": "alpha", "cheap_correct": 3, "strong_correct": True, "difficulty": 0.0, "split": "train"})
    write_jsonl(tmp_path / "labeled.jsonl", labeled)
    return tmp_path


def predict(run: Path, name: str, scores: dict[str, float]) -> Path:
    path = run / "predictions" / f"{name}.jsonl"
    write_jsonl(path, [{"id": k, "score": v} for k, v in scores.items()])
    return path


def evaluate(run: Path, preds: Path, capsys: Any, *extra: str) -> dict[str, Any]:
    out = run / "metrics" / f"{preds.stem}.json"
    assert main(["evaluate", "--run", str(run), "--predictions", str(preds), "--out", str(out), *extra]) == 0
    capsys.readouterr()
    return json.loads(out.read_text())


def test_constant_scores_reproduce_the_single_model_policies(run: Path, capsys: Any) -> None:
    zero = evaluate(run, predict(run, "zero", {i: 0.0 for i, *_ in TEST}), capsys)
    one = evaluate(run, predict(run, "one", {i: 1.0 for i, *_ in TEST}), capsys)
    p = zero["policies"]
    assert p["routed"]["accuracy"] == p["all_cheap"]["accuracy"] == pytest.approx(3 / 6, abs=1e-4)
    assert p["routed"]["cost_cny"] == pytest.approx(6 * CHEAP_COST)
    assert zero["savings_cny"] == pytest.approx(6 * (STRONG_COST - CHEAP_COST))
    assert zero["savings_pct"] == pytest.approx(95.0)
    assert zero["strong_share"] == 0
    assert one["policies"]["routed"]["accuracy"] == one["policies"]["all_strong"]["accuracy"] == pytest.approx(4 / 6, abs=1e-4)
    assert one["savings_cny"] == 0 and one["accuracy_delta_vs_strong"] == 0 and one["strong_share"] == 1


def test_oracle_and_a_perfect_router_agree(run: Path, capsys: Any) -> None:
    perfect = evaluate(run, predict(run, "perfect", {i: 0.0 if f else 1.0 for i, f, _ in TEST}), capsys)
    p = perfect["policies"]
    # Oracle: cheap where its first sample is right (t1 t3 t5), strong elsewhere (t2 t4 t6: right, wrong, right).
    assert p["oracle"]["accuracy"] == pytest.approx(5 / 6, abs=1e-4)
    assert p["oracle"]["cost_cny"] == pytest.approx(3 * CHEAP_COST + 3 * STRONG_COST)
    assert p["routed"] == p["oracle"]
    assert perfect["auc"] == 1.0
    assert perfect["accuracy_delta_vs_strong"] == pytest.approx(5 / 6 - 4 / 6, abs=1e-4)


def test_auc_orders_scores_against_cheap_failures(run: Path, capsys: Any) -> None:
    reverse = evaluate(run, predict(run, "rev", {i: 1.0 if f else 0.0 for i, f, _ in TEST}), capsys)
    flat = evaluate(run, predict(run, "flat", {i: 0.5 for i, *_ in TEST}), capsys)
    assert reverse["auc"] == 0.0 and flat["auc"] == 0.5


def test_random_policy_matches_the_routed_strong_share(run: Path, capsys: Any) -> None:
    m = evaluate(run, predict(run, "half", {"t1": 0.9, "t2": 0.9, "t3": 0.9, "t4": 0.1, "t5": 0.1, "t6": 0.1}), capsys)
    r = m["policies"]["random"]
    assert r["strong_share"] == 0.5 and r["draws"] == 100
    assert r["cost_cny"] == pytest.approx(3 * CHEAP_COST + 3 * STRONG_COST)
    # Each item goes to strong with probability 1/2: expected accuracy (3 cheap + 4 strong right) / 12.
    assert r["accuracy"] == pytest.approx(7 / 12, abs=0.05)


def test_sweep_spans_zero_to_one_in_twentieths(run: Path, capsys: Any) -> None:
    m = evaluate(run, predict(run, "s", {i: n / 6 for n, (i, *_) in enumerate(TEST)}), capsys)
    assert [row["threshold"] for row in m["sweep"]] == [round(0.05 * i, 2) for i in range(21)]
    costs = [row["cost_cny"] for row in m["sweep"]]
    assert costs == sorted(costs, reverse=True)
    assert set(m["per_source"]) == {"alpha", "beta"}


def test_tuning_reads_validation_only(run: Path, capsys: Any) -> None:
    # On val, scores >= 0.6 mark the cheap failures, so any threshold in [0.3, 0.6) keeps strong accuracy.
    scores = {"v1": 0.2, "v2": 0.7, "v3": 0.3, "v4": 0.6}
    scores.update({i: 0.0 if f else 1.0 for i, f, _ in TEST})
    m = evaluate(run, predict(run, "tuned", scores), capsys, "--tune-on", "val")
    assert m["threshold_from"] == "val" and m["tuning"]["on"] == "val"
    assert m["tuning"]["n"] == len(VAL)
    assert 0.3 <= m["threshold"] < 0.6
    assert m["tuning"]["chosen"]["accuracy"] == m["tuning"]["val_all_strong_accuracy"]


def test_missing_predictions_are_an_error(run: Path, capsys: Any) -> None:
    preds = predict(run, "partial", {"t1": 0.2})
    code = main(["evaluate", "--run", str(run), "--predictions", str(preds), "--out", str(run / "m.json")])
    final = events_of(capsys.readouterr().out)[-1]
    assert code == 1 and final["event"] == "error" and final["missing"] == 5


def test_baselines_cover_val_and_test(run: Path, capsys: Any) -> None:
    out = run / "predictions" / "labels.jsonl"
    assert main(["baseline", "--run", str(run), "--kind", "labels", "--out", str(out)]) == 0
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert {r["id"] for r in rows} == {i for i, *_ in TEST + VAL}
    m = evaluate(run, out, capsys, "--tune-on", "val")
    assert m["policies"]["routed"]["accuracy"] >= m["policies"]["all_strong"]["accuracy"]
