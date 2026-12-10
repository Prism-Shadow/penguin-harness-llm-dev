"""The committed training configs are what the sweep ran, ready for LlamaFactory as they are.

- Each names its target in its header, fetches the base model by LlamaFactory's own download, and
  trains on exactly the datasets its header derives, into a directory named after the config.
- s-lora16.yaml (the lab's recipe), base-1.yaml (the full fine-tune, for comparison) and best.yaml
  are the sweep's own files, best.yaml the validation-AUC best.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

from router_lab.derive import derived_name, parse_header

PROJECT = Path(__file__).resolve().parents[1]
SWEEP = sorted((PROJECT / "configs" / "train" / "sweep").glob("*.yaml"))


def test_there_are_fourteen_sweep_configs() -> None:
    assert len(SWEEP) == 14


def test_every_config_is_plain_llamafactory_yaml_with_a_router_lab_header() -> None:
    for path in SWEEP:
        text = path.read_text()
        head = parse_header(text)
        cfg = yaml.safe_load(text)
        assert cfg["model_name_or_path"] == "Qwen/Qwen3.5-0.8B", path.name
        assert cfg["output_dir"] == f"/work/run/checkpoints/{path.stem}", path.name
        assert cfg["dataset_dir"] == "/work/run/llamafactory", path.name
        ratio = head["balance_ratio"] if head["balance"] == "oversample" else None
        assert cfg["dataset"] == derived_name("router_train", head["target"], head["binary_cut"], ratio), path.name
        val = derived_name("router_val", head["target"], head["binary_cut"], None)
        assert cfg["eval_dataset"] == val, path.name
        assert not re.search(r"/home/|/models/", text), path.name


def test_the_recipe_base_and_best_are_the_sweeps_own_files() -> None:
    train = PROJECT / "configs" / "train"
    assert (train / "s-lora16.yaml").resolve() == (train / "sweep" / "s-lora16.yaml").resolve()
    assert (train / "base-1.yaml").resolve() == (train / "sweep" / "base-1.yaml").resolve()
    best = json.loads((PROJECT / "results" / "sweep.json").read_text())["best_by_val_auc"]
    assert (train / "best.yaml").resolve() == (train / "sweep" / f"{best}.yaml").resolve()
