"""L1's preparation: a work directory a config trains and is scored in.

- The run holds the dataset with the derived copies the config's header names, and the job the
  config itself, the scorer, and the scorer's configs for the config's target.
- The scorer's output is joined to the question ids, and a mismatch fails.
- On the smoke set only its 50 questions are scored and evaluated, against the smoke set's
  committed numbers; a work directory prepared for one test set refuses another.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from conftest import read_jsonl, write_jsonl

from router_lab.events import CommandError
from router_lab.repro import collect, prepare, report

PROJECT = Path(__file__).resolve().parents[1]


def test_preparing_the_best_config(tmp_path: Path) -> None:
    out = prepare(PROJECT / "configs" / "train" / "sweep" / "b1-l64-lr5e5-e5.yaml", PROJECT / "data", PROJECT / "tools", tmp_path / "w")
    assert out["target"] == "binary" and out["dataset"] == "router_train_binary1" and out["eval_dataset"] == "router_val_binary1" and out["lora"]
    run, job = tmp_path / "w" / "run", tmp_path / "w" / "job"
    assert (run / "llamafactory" / "router_train_binary1.json").exists() and (run / "outcomes_val.jsonl").exists()
    assert (job / "train.yaml").read_text() == (PROJECT / "configs" / "train" / "sweep" / "b1-l64-lr5e5-e5.yaml").read_text()
    select = json.loads((job / "select.json").read_text())
    assert select["labels"] == ["0", "1"] and select["first_token"] is True
    assert select["model"] == {"model_name_or_path": "Qwen/Qwen3.5-0.8B", "adapter_name_or_path": "/work/run/checkpoints/b1-l64-lr5e5-e5", "finetuning_type": "lora"}
    assert (job / "score.py").read_bytes() == (PROJECT / "tools" / "score.py").read_bytes()


def test_the_recipe_scores_its_lora_adapter_on_the_label_strings(tmp_path: Path) -> None:
    out = prepare(PROJECT / "configs" / "train" / "s-lora16.yaml", PROJECT / "data", PROJECT / "tools", tmp_path / "w")
    assert out["name"] == "s-lora16" and out["target"] == "strings" and out["lora"]
    score = json.loads((tmp_path / "w" / "job" / "score.json").read_text())
    assert score["model"] == {"model_name_or_path": "Qwen/Qwen3.5-0.8B", "adapter_name_or_path": "/work/run/checkpoints/s-lora16", "finetuning_type": "lora"}
    assert score["labels"] == ["0.00", "0.33", "0.67", "1.00"] and score["first_token"] is False


def test_a_full_fine_tune_scores_its_own_checkpoint(tmp_path: Path) -> None:
    prepare(PROJECT / "configs" / "train" / "sweep" / "base-1.yaml", PROJECT / "data", PROJECT / "tools", tmp_path / "w")
    score = json.loads((tmp_path / "w" / "job" / "score.json").read_text())
    assert score["model"] == {"model_name_or_path": "/work/run/checkpoints/base-1", "finetuning_type": "full"}
    assert score["labels"] == ["0.00", "0.33", "0.67", "1.00"] and score["first_token"] is False


def test_the_scores_are_joined_to_the_question_ids(tmp_path: Path) -> None:
    work = tmp_path / "w"
    lf = work / "run" / "llamafactory"
    lf.mkdir(parents=True)
    (lf / "dataset_info.json").write_text(json.dumps({"router_test": {"file_name": "router_test.json"}}))
    (work / "job").mkdir()
    (work / "job" / "score.json").write_text(json.dumps({"predict": [{"in": "/work/run/llamafactory/router_test.json", "out": "/work/job/test/scores.jsonl"}]}))
    for split, ids in (("val", ["v1", "v2"]), ("test", ["t1"])):
        (lf / f"router_{split}.json").write_text(json.dumps([{"id": i} for i in ids]))
        (work / "job" / split).mkdir(parents=True)
        (work / "job" / split / "scores.jsonl").write_text("".join(json.dumps({"index": n, "id": i, "score": 0.5}) + "\n" for n, i in enumerate(ids)))
    collect(work, "x")
    lines = [json.loads(line) for line in (work / "predictions" / "x.jsonl").read_text().splitlines()]
    assert [(r["id"], r["split"]) for r in lines] == [("v1", "val"), ("v2", "val"), ("t1", "test")]
    (work / "job" / "val" / "scores.jsonl").write_text(json.dumps({"index": 0, "id": "v2", "score": 0.5}) + "\n" + json.dumps({"index": 1, "id": "v1", "score": 0.5}) + "\n")
    with pytest.raises(CommandError):
        collect(work, "x")


def test_a_config_must_train_into_its_own_directory(tmp_path: Path) -> None:
    cfg = tmp_path / "other.yaml"
    shutil.copyfile(PROJECT / "configs" / "train" / "sweep" / "base-1.yaml", cfg)
    with pytest.raises(CommandError):
        prepare(cfg, PROJECT / "data", PROJECT / "tools", tmp_path / "w")


def test_a_link_to_a_sweep_config_stands_for_that_run(tmp_path: Path) -> None:
    out = prepare(PROJECT / "configs" / "train" / "best.yaml", PROJECT / "data", PROJECT / "tools", tmp_path / "w")
    best = (PROJECT / "configs" / "train" / "best.yaml").resolve().stem
    assert out["name"] == best
    select = json.loads((tmp_path / "w" / "job" / "select.json").read_text())
    assert select["output_dir"] == f"/work/run/checkpoints/{best}"


def test_on_the_smoke_set_only_its_questions_are_scored(tmp_path: Path) -> None:
    out = prepare(PROJECT / "configs" / "train" / "s-lora16.yaml", PROJECT / "data", PROJECT / "tools", tmp_path / "w", "router_test_50")
    assert out["test_set"] == "router_test_50"
    score = json.loads((tmp_path / "w" / "job" / "score.json").read_text())
    assert [p["in"] for p in score["predict"]] == ["/work/run/llamafactory/router_val.json", "/work/run/llamafactory/router_test_50.json"]


def test_a_work_directory_prepared_for_the_300_refuses_the_smoke_set(tmp_path: Path) -> None:
    prepare(PROJECT / "configs" / "train" / "s-lora16.yaml", PROJECT / "data", PROJECT / "tools", tmp_path / "w")
    with pytest.raises(CommandError, match="another test set"):
        collect(tmp_path / "w", "s-lora16", "router_test_50")


def test_the_smoke_report_matches_the_smoke_sets_committed_numbers_for_the_released_predictions(tmp_path: Path) -> None:
    work = tmp_path / "w"
    prepare(PROJECT / "configs" / "train" / "s-lora16.yaml", PROJECT / "data", PROJECT / "tools", work, "router_test_50")
    keep = {o["id"] for o in read_jsonl(PROJECT / "data" / "outcomes_val.jsonl")} | {o["id"] for o in read_jsonl(PROJECT / "data" / "outcomes_test_50.jsonl")}
    released = read_jsonl(PROJECT / "results" / "predictions" / "s-lora16" / "s-lora16.jsonl")
    write_jsonl(work / "predictions" / "s-lora16.jsonl", [{"id": r["id"], "score": r["score"]} for r in released if r["id"] in keep])
    checkpoint = tmp_path / "out"
    checkpoint.mkdir()
    shutil.copyfile(PROJECT / "results" / "predictions" / "s-lora16" / "selection.json", checkpoint / "selection.json")
    result = report(work, "s-lora16", PROJECT / "data", PROJECT / "results", checkpoint, "router_test_50")
    assert result["test_set"] == "router_test_50" and result["n"] == 50
    assert result["committed"] is not None and set(result["deviation"].values()) == {0}
    assert (work / "metrics" / "s-lora16.test_50.json").exists()
