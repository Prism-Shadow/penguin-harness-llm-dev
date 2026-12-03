"""Training targets and the derived copies a run trains on.

- The count target answers how many of the cheap tier's three samples were wrong; binary answers 1
  when at least the cut were; the strings target keeps the labeled answer.
- Oversampling repeats each rare label, cycling through its own rows, up to ceil(ratio x the most
  common label's count); nothing is dropped or made up.
- The copies sit beside the splits under their own names; the splits are never written, and the
  copies are never mistaken for splits.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from router_lab.derive import derive, derived_name, map_answer, oversample, parse_header, split_names, target_labels
from router_lab.events import CommandError


def rows(spec: dict[str, int]) -> list[dict[str, str]]:
    return [{"id": f"{label}-{i}", "output": label} for label, n in spec.items() for i in range(n)]


def test_a_target_rewrites_the_labeled_answer() -> None:
    labels = ["0.00", "0.33", "0.67", "1.00"]
    assert [map_answer(a, "count") for a in labels] == ["0", "1", "2", "3"]
    assert [map_answer(a, "binary", 1) for a in labels] == ["0", "1", "1", "1"]
    assert [map_answer(a, "binary", 2) for a in labels] == ["0", "0", "1", "1"]
    assert map_answer("0.67", "strings") == "0.67"
    with pytest.raises(CommandError):
        map_answer("maybe", "count")


def test_each_target_scores_over_its_own_answers() -> None:
    assert target_labels("count") == (["0", "1", "2", "3"], [0.0, 1 / 3, 2 / 3, 1.0], True)
    assert target_labels("binary") == (["0", "1"], [0.0, 1.0], True)
    assert target_labels("strings")[2] is False


def test_oversampling_repeats_rare_labels_up_to_the_target_and_drops_nothing() -> None:
    train = rows({"0.00": 55, "0.33": 9, "0.67": 10, "1.00": 30})
    out, by_label, target = oversample(train, 0.5)
    assert target == 28  # ceil(0.5 x 55)
    counts = {label: sum(1 for r in out if r["output"] == label) for label in ("0.00", "0.33", "0.67", "1.00")}
    assert counts == {"0.00": 55, "0.33": 28, "0.67": 28, "1.00": 30}
    assert out[: len(train)] == train
    assert all(r in train for r in out)
    assert by_label[1] == {"label": "0.33", "rows": 9, "repeated": 19}


def test_oversampling_cycles_through_each_labels_own_rows() -> None:
    out, _, _ = oversample(rows({"0.00": 6, "1.00": 2}), 1)
    assert [r["id"] for r in out[8:]] == ["1.00-0", "1.00-1", "1.00-0", "1.00-1"]
    assert oversample([], 1) == ([], [], 0)


def make_run(tmp_path: Path) -> Path:
    lf = tmp_path / "llamafactory"
    lf.mkdir(parents=True)
    columns = {"prompt": "instruction", "query": "input", "response": "output"}
    info = {n: {"file_name": f"{n}.json", "columns": columns} for n in ("router_train", "router_val", "router_test")}
    (lf / "dataset_info.json").write_text(json.dumps(info))
    for split, outs in (("train", ["0.00", "0.00", "0.00", "0.67", "1.00"]), ("val", ["0.33", "0.00"]), ("test", ["1.00"])):
        (lf / f"router_{split}.json").write_text(json.dumps([{"id": f"q{i}", "instruction": "Rate it.", "input": f"q{i}", "output": o} for i, o in enumerate(outs)]))
    return tmp_path


def test_another_target_trains_and_validates_on_rewritten_copies(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    before = {f: (run / "llamafactory" / f).read_text() for f in ("router_train.json", "router_val.json", "router_test.json")}
    out = derive(run, "count")
    assert out["train"] == "router_train_count" and out["val"] == "router_val_count" and out["rows"] == 5
    assert [r["output"] for r in json.loads((run / "llamafactory" / "router_train_count.json").read_text())] == ["0", "0", "0", "2", "3"]
    assert [r["output"] for r in json.loads((run / "llamafactory" / "router_val_count.json").read_text())] == ["1", "0"]
    assert {f: (run / "llamafactory" / f).read_text() for f in before} == before
    info = json.loads((run / "llamafactory" / "dataset_info.json").read_text())
    assert split_names(info) == {"train": "router_train", "val": "router_val", "test": "router_test"}


def test_balancing_a_target_repeats_that_targets_rare_labels(tmp_path: Path) -> None:
    out = derive(make_run(tmp_path), "binary", 1, "oversample", 1.0)
    assert out["train"] == "router_train_binary1_oversample_r100" and out["rows"] == 6
    assert out["by_label"] == [{"label": "0", "rows": 3, "repeated": 0}, {"label": "1", "rows": 2, "repeated": 1}]


def test_the_strings_target_without_balancing_trains_on_the_split_itself(tmp_path: Path) -> None:
    assert derive(make_run(tmp_path))["train"] == "router_train"


def test_a_configs_header_names_its_target() -> None:
    assert parse_header("# router-lab: target=binary binary_cut=2 balance=oversample balance_ratio=0.5\nstage: sft\n") == {
        "target": "binary", "binary_cut": 2, "balance": "oversample", "balance_ratio": 0.5,
    }  # fmt: skip
    with pytest.raises(CommandError):
        parse_header("stage: sft\n")
    with pytest.raises(CommandError):
        parse_header("# router-lab: target=essay\n")
    assert derived_name("router_train", "strings", 1, None) == "router_train"
