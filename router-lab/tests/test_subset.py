"""The smoke test set: a stratified subset of the fixed test set, drawn the same way every time.

- Drawing it again from the committed test set gives the committed files, byte for byte.
- Its difficulty-label mix, its strong-tier correctness and its source mix are the 300's rounded to
  50: every label, correctness, source and stratum holds the floor or the ceiling of its share.
- Its rows and outcomes are the full set's for its ids, in the full set's order.
- Another seed draws other questions from the same strata.
- When rounding the largest remainders up cannot meet both the row and the column quotas, units
  move between cells until it does.
"""

from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

from conftest import read_jsonl

from router_lab.cli import main
from router_lab.subset import allocate, pick, strata_rows

PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / "data"
FILES = ("llamafactory/router_test_50.json", "llamafactory/dataset_info.json", "outcomes_test_50.jsonl", "subset_test_50.json")
STRATA = ("difficulty", "strong", "source")


def _floor_or_ceil(subset: Counter[Any], full: Counter[Any], size: int, n: int) -> bool:
    return all(full[k] * size // n <= subset[k] <= -(-full[k] * size // n) for k in full) and sum(subset.values()) == size


def test_drawing_the_subset_again_gives_the_committed_files(tmp_path: Path) -> None:
    (tmp_path / "llamafactory").mkdir()
    shutil.copyfile(DATA / "llamafactory" / "router_test.json", tmp_path / "llamafactory" / "router_test.json")
    shutil.copyfile(DATA / "outcomes_test.jsonl", tmp_path / "outcomes_test.jsonl")
    info = json.loads((DATA / "llamafactory" / "dataset_info.json").read_text())
    before = {k: v for k, v in info.items() if k != "router_test_50"}
    (tmp_path / "llamafactory" / "dataset_info.json").write_text(json.dumps(before, indent=2, ensure_ascii=False) + "\n")
    for _ in range(2):
        assert main(["subset", "--run", str(tmp_path), "--size", "50", "--seed", "0"]) == 0
        for rel in FILES:
            assert (tmp_path / rel).read_bytes() == (DATA / rel).read_bytes(), rel


def test_the_subset_follows_the_mix_of_the_300() -> None:
    _, _, strata = strata_rows(DATA)
    record = json.loads((DATA / "subset_test_50.json").read_text())
    ids = set(record["ids"])
    assert len(ids) == record["size"] == 50 and record["seed"] == 0 and record["strata"] == list(STRATA)
    for key in STRATA:
        full = Counter(r[key] for r in strata)
        sub = Counter(r[key] for r in strata if r["id"] in ids)
        assert _floor_or_ceil(sub, full, 50, 300), key
        mix = record[{"difficulty": "label_mix", "strong": "strong_mix", "source": "source_mix"}[key]]
        assert {k: v["subset"] for k, v in mix.items()} == {k: sub[k] for k in sorted(full)}
    cells = Counter(tuple(r[k] for k in STRATA) for r in strata)
    assert _floor_or_ceil(Counter(tuple(r[k] for k in STRATA) for r in strata if r["id"] in ids), cells, 50, 300)


def test_the_rows_and_outcomes_are_the_full_sets_for_its_ids_in_order() -> None:
    ids = set(json.loads((DATA / "subset_test_50.json").read_text())["ids"])
    full_rows = json.loads((DATA / "llamafactory" / "router_test.json").read_text())
    assert json.loads((DATA / "llamafactory" / "router_test_50.json").read_text()) == [r for r in full_rows if r["id"] in ids]
    assert read_jsonl(DATA / "outcomes_test_50.jsonl") == [o for o in read_jsonl(DATA / "outcomes_test.jsonl") if o["id"] in ids]
    info = json.loads((DATA / "llamafactory" / "dataset_info.json").read_text())
    assert info["router_test_50"] == {**info["router_test"], "file_name": "router_test_50.json"}
    assert list(info)[:3] == ["router_train", "router_val", "router_test"]


def test_another_seed_draws_other_questions_from_the_same_strata() -> None:
    _, _, strata = strata_rows(DATA)
    by_id = {r["id"]: tuple(r[k] for k in STRATA) for r in strata}
    a, b = pick(strata, 50, 0), pick(strata, 50, 1)
    assert a != b and a == pick(strata, 50, 0)
    assert Counter(by_id[i] for i in a) == Counter(by_id[i] for i in b)


def test_units_move_between_cells_when_rounding_the_largest_remainders_up_cannot_meet_both_quotas() -> None:
    # Rows A, B, C and columns X, Y, Z. Every fractional share is one half, so the largest-remainder
    # pass rounds (A, X) up first; then B and Y are still short with no cell between them, and the
    # draw moves A's unit to (A, Y) so that (B, X) can take one.
    counts = {("A", "X"): 1, ("A", "Y"): 1, ("B", "X"): 1, ("B", "Y"): 2, ("C", "Z"): 1}
    assert allocate(counts, 3) == {("A", "X"): 0, ("A", "Y"): 1, ("B", "X"): 1, ("B", "Y"): 1, ("C", "Z"): 0}
