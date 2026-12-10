"""Retraining one sweep config from scratch (reproduction level L1), around the LlamaFactory image.

`scripts/reproduce_train.sh <config>` calls these in turn:

- `prepare`: a work directory with `run/` (a copy of the dataset's LlamaFactory files and outcomes,
  plus the derived copies the config's `# router-lab:` header asks for) and `job/` (the config as
  the train YAML, the scorer, and the scorer's configs for checkpoint selection and prediction).
  The script then trains in the image with `run/` at /work/run and `job/` at /work/job, keeps the
  checkpoint with the best validation AUC (`score.py select`), and scores validation and test.
- `collect`: the scorer's output joined to the question ids, as `predictions/<name>.jsonl`.
- `report`: validation and test evaluation exactly as `reproduce_tables.sh` does it, against the
  committed row of `results/sweep.json` for the same run.

Each step takes the test set: `router_test` (the 300 questions) by default, or a subset such as
`router_test_50` (the smoke set of the lab manual's command-line route). Only that set is scored and
evaluated, and the committed numbers it is compared with are the same set's (`results/test_50.json`).
Validation, and so the threshold, is the same for every test set.

The base model is `Qwen/Qwen3.5-0.8B`, fetched by LlamaFactory's own download (HF_HOME, and
HF_ENDPOINT for a mirror, are passed to the container by the script).
"""

from __future__ import annotations

import io
import json
import re
import shutil
from pathlib import Path
from typing import Any

from .derive import derive, parse_header, target_labels
from .evaluate import evaluate
from .events import CommandError, Events
from .subset import DEFAULT_TEST_SET, outcomes_file, suffix, test_file
from .tables import MAX_ACC_DROP

BASE_MODEL = "Qwen/Qwen3.5-0.8B"
TEMPLATE = "qwen3_5"
CUTOFF = 2048
RUN, JOB = "/work/run", "/work/job"


def _value(text: str, key: str) -> str | None:
    m = re.search(rf"^{key}:\s*(\S+)", text, re.M)
    return m.group(1) if m else None


def _dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def prepare(config: Path, data: Path, tools: Path, work: Path, test_set: str = DEFAULT_TEST_SET) -> dict[str, Any]:
    # A link (configs/train/s-lora16.yaml, base-1.yaml, best.yaml) stands for the sweep file it points to, whose name the run has.
    config = config.resolve()
    test_json = test_file(data / "llamafactory", test_set)
    text = config.read_text(encoding="utf-8")
    head = parse_header(text)
    name = config.stem
    output_dir = _value(text, "output_dir")
    if output_dir != f"{RUN}/checkpoints/{name}" or _value(text, "dataset_dir") != f"{RUN}/llamafactory":
        raise CommandError("the config must train from /work/run/llamafactory into /work/run/checkpoints/<config name>")
    if work.exists():
        shutil.rmtree(work)
    run, job = work / "run", work / "job"
    shutil.copytree(data / "llamafactory", run / "llamafactory")
    for f in ("outcomes_val.jsonl", "outcomes_test.jsonl", "stats.json"):
        shutil.copyfile(data / f, run / f)
    derived = derive(run, head["target"], head["binary_cut"], head["balance"], head["balance_ratio"])
    for key, want in (("dataset", derived["train"]), ("eval_dataset", derived["val"])):
        got = _value(text, key)
        if got is not None and got != want:
            raise CommandError(f"the config's {key} is {got}, but its header derives {want}")
    job.mkdir(parents=True)
    (job / "train.yaml").write_text(text, encoding="utf-8")
    shutil.copyfile(tools / "score.py", job / "score.py")
    labels, values, first = target_labels(head["target"])
    lora = _value(text, "finetuning_type") == "lora"
    model = {"model_name_or_path": BASE_MODEL, "adapter_name_or_path": output_dir, "finetuning_type": "lora"} if lora else {"model_name_or_path": output_dir, "finetuning_type": "full"}
    common = {"model": model, "template": TEMPLATE, "cutoff_len": CUTOFF, "labels": labels, "values": values, "first_token": first}
    _dump(job / "select.json", {**common, "output_dir": output_dir, "val": f"{RUN}/llamafactory/router_val.json", "outcomes": f"{RUN}/outcomes_val.jsonl"})
    _dump(
        job / "score.json",
        {
            **common,
            "predict": [
                {"in": f"{RUN}/llamafactory/router_val.json", "out": f"{JOB}/val/scores.jsonl"},
                {"in": f"{RUN}/llamafactory/{test_json}", "out": f"{JOB}/test/scores.jsonl"},
            ],
        },
    )
    return {
        "name": name, "work": str(work), **head, "dataset": derived["train"], "eval_dataset": derived["val"], "train_rows": derived["rows"], "lora": lora,
        "test_set": test_set,
    }  # fmt: skip


def collect(work: Path, name: str, test_set: str = DEFAULT_TEST_SET) -> dict[str, Any]:
    """The scorer's output joined to the question ids: one {id, score, split, probs} per question."""
    lf = work / "run" / "llamafactory"
    test_json = test_file(lf, test_set)
    scored = json.loads((work / "job" / "score.json").read_text(encoding="utf-8"))["predict"]
    if not any(p["in"] == f"{RUN}/llamafactory/{test_json}" for p in scored):
        raise CommandError(f"{work} was prepared for another test set than {test_set}; evaluate {test_set} in a work directory of its own")
    out = []
    for split, file in (("val", "router_val.json"), ("test", test_json)):
        rows = json.loads((lf / file).read_text(encoding="utf-8"))
        scores = [json.loads(line) for line in (work / "job" / split / "scores.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(scores) != len(rows):
            raise CommandError(f"{split}: {len(scores)} scores for {len(rows)} rows")
        for i, (row, s) in enumerate(zip(rows, scores)):
            if s.get("index", i) != i or (s.get("id") is not None and s["id"] != row["id"]):
                raise CommandError(f"{split}: score {i} belongs to {s.get('id')}, not {row['id']}")
            out.append({"id": row["id"], "score": s["score"], "split": split, "probs": s.get("probs")})
    path = work / "predictions" / f"{name}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in out), encoding="utf-8")
    return {"predictions": str(path), "rows": len(out)}


def _view(work: Path, data: Path, folder: str, test_outcomes: str) -> Path:
    """A copy of the dataset's outcomes whose "test" outcomes are the given file's."""
    view = work / folder
    view.mkdir(exist_ok=True)
    for f, src in (("outcomes_test.jsonl", test_outcomes), ("outcomes_val.jsonl", "outcomes_val.jsonl"), ("stats.json", "stats.json")):
        shutil.copyfile(data / src, view / f)
    return view


def report(work: Path, name: str, data: Path, results: Path, checkpoint: Path | None = None, test_set: str = DEFAULT_TEST_SET) -> dict[str, Any]:
    """The rerun's validation and test numbers beside the committed ones for the same run and test set."""
    quiet = Events("evaluate", out=io.StringIO(), err=io.StringIO())
    predictions = work / "predictions" / f"{name}.jsonl"
    tag = suffix(test_set)
    evaluate(_view(work, data, "valview", "outcomes_val.jsonl"), predictions, work / "metrics" / f"{name}.val.json", 0.5, "val", MAX_ACC_DROP, None, 0, quiet)
    test_run = data if test_set == DEFAULT_TEST_SET else _view(work, data, "testview", outcomes_file(test_set))
    evaluate(test_run, predictions, work / "metrics" / f"{name}.{tag}.json", 0.5, "val", MAX_ACC_DROP, None, 0, quiet)
    val = json.loads((work / "metrics" / f"{name}.val.json").read_text(encoding="utf-8"))
    test = json.loads((work / "metrics" / f"{name}.{tag}.json").read_text(encoding="utf-8"))
    selection = json.loads(((checkpoint or work / "run" / "checkpoints" / name) / "selection.json").read_text(encoding="utf-8"))
    rerun = {
        "kept_step": (selection.get("kept") or {}).get("step"),
        "val_auc": val["auc"],
        "val_threshold": val["threshold"],
        "test_auc": test["auc"],
        "test_accuracy": test["policies"]["routed"]["accuracy"],
        "test_delta_pt": round(test["accuracy_delta_vs_strong"] * 100, 1),
        "test_savings_pct": test["savings_pct"],
        "test_strong_share": test["strong_share"],
    }
    # The committed numbers on the same test set: the sweep table for the 300, results/<test_50>.json for a subset.
    table, key = (results / "sweep.json", "rows") if test_set == DEFAULT_TEST_SET else (results / f"{tag}.json", "runs")
    rows = json.loads(table.read_text(encoding="utf-8"))[key] if table.exists() else []
    committed = next((r for r in rows if r["run"] == name), None)
    deviation = None
    if committed:
        deviation = {k: round(rerun[k] - committed[k], 4) for k in rerun if isinstance(rerun[k], (int, float)) and isinstance(committed.get(k), (int, float))}
    result = {
        "run": name, "test_set": test_set, "n": test["n"], "rerun": rerun,
        "committed": {k: committed.get(k) for k in rerun} if committed else None, "deviation": deviation,
    }  # fmt: skip
    _dump(work / "report.json", result)
    return result
