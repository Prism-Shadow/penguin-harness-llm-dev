"""`subset`: a smaller test set drawn from the fixed one, for smoke runs (the CLI route's 50 questions).

The draw uses the strata the full test set was drawn by, (difficulty label, strong-tier correctness,
source), with controlled rounding over a table whose rows are (label, correctness) and whose columns
are the sources:
- the row quotas and the source quotas are each the largest-remainder rounding of the full set's
  mix, computed in integers (ties go to the smaller key);
- every cell takes the floor or the ceiling of its proportional share, and together the cells meet
  both quotas, so the label mix, always-strong accuracy and the source mix follow the full set as
  closely as the size allows;
- within a cell the questions are taken in a seeded shuffle of their ids.

The rows keep the full set's order. A test set's files follow its name: `router_test_50` is
`llamafactory/router_test_50.json` (with its `dataset_info.json` entry), `outcomes_test_50.jsonl`,
and `subset_test_50.json`, the record of the draw (seed, strata, mixes, ids).
"""

from __future__ import annotations

import random
from collections import Counter, deque
from collections.abc import Hashable
from pathlib import Path
from typing import Any

from .events import CommandError, Events
from .files import read_json, read_jsonl, write_json, write_jsonl

DEFAULT_TEST_SET = "router_test"
STRATA = ("difficulty", "strong", "source")
ALLOCATION = (
    "controlled rounding over rows (difficulty, strong) and columns (source): row and source quotas by "
    "largest remainder of the full set's mix, each cell at the floor or ceiling of its proportional share; "
    "a seeded shuffle of the ids within each cell"
)

Cell = tuple[Any, Any]


def suffix(test_set: str) -> str:
    """`router_test_50` -> `test_50`: the part the outcomes and record files are named by."""
    if not test_set.startswith("router_test"):
        raise CommandError(f"not a test set name: {test_set!r} (router_test or router_test_<n>)")
    return test_set[len("router_") :]


def outcomes_file(test_set: str) -> str:
    return f"outcomes_{suffix(test_set)}.jsonl"


def test_file(lf: Path, test_set: str) -> str:
    """The test set's LlamaFactory file name, from the `dataset_info.json` beside it."""
    entry = read_json(lf / "dataset_info.json").get(test_set)
    if not entry:
        raise CommandError(f"{lf / 'dataset_info.json'} declares no {test_set}; make it with scripts/subset_test.sh")
    return str(entry["file_name"])


def quotas(total: int, counts: dict[Any, int]) -> dict[Any, int]:
    """Largest-remainder rounding of total x count / sum(counts), exact in integers; ties by key."""
    n = sum(counts.values())
    alloc = {k: c * total // n for k, c in counts.items()}
    for k in sorted(counts, key=lambda k: (-(counts[k] * total % n), k))[: total - sum(alloc.values())]:
        alloc[k] += 1
    return alloc


def allocate(counts: dict[Cell, int], size: int) -> dict[Cell, int]:
    """Per-cell sizes whose row and column sums are the largest-remainder quotas, each cell at the
    floor or ceiling of its share. Largest cell remainders go first; augmenting paths move units
    between cells when that greedy pass cannot meet both sums."""
    n = sum(counts.values())
    if not 0 < size <= n:
        raise CommandError(f"--size must be between 1 and {n}")
    alloc = {cell: c * size // n for cell, c in counts.items()}
    need: dict[tuple[int, Hashable], int] = {}
    for axis in (0, 1):
        margin: Counter[Any] = Counter()
        for cell, c in counts.items():
            margin[cell[axis]] += c
        for k, target in quotas(size, dict(margin)).items():
            need[(axis, k)] = target - sum(a for cell, a in alloc.items() if cell[axis] == k)
    # Only cells with a fractional share may round up.
    cells = sorted((cell for cell, c in counts.items() if c * size % n), key=lambda cell: (-(counts[cell] * size % n), cell))
    up: set[Cell] = set()
    for cell in cells:
        if need[(0, cell[0])] > 0 and need[(1, cell[1])] > 0:
            up.add(cell)
            need[(0, cell[0])] -= 1
            need[(1, cell[1])] -= 1
    while any(v > 0 for (axis, _), v in need.items() if axis == 0):
        if not _augment(cells, up, need):
            raise CommandError(f"no stratified allocation of {size} meets both the row and the source quotas")
    for cell in up:
        alloc[cell] += 1
    return alloc


def _augment(cells: list[Cell], up: set[Cell], need: dict[tuple[int, Hashable], int]) -> bool:
    """One augmenting path from a row still short to a column still short: round a cell up, round
    one already up in the same column down, round another in that row up, and so on."""
    starts = sorted(k for (axis, k), v in need.items() if axis == 0 and v > 0)
    prev: dict[tuple[int, Any], tuple[int, Any] | None] = {(0, k): None for k in starts}
    queue = deque((0, k) for k in starts)
    while queue:
        axis, key = node = queue.popleft()
        steps = [(1, c[1]) for c in cells if c[0] == key and c not in up] if axis == 0 else [(0, c[0]) for c in sorted(up) if c[1] == key]
        for nxt in steps:
            if nxt in prev:
                continue
            prev[nxt] = node
            if nxt[0] == 1 and need[nxt] > 0:
                end = nxt
                while (before := prev[end]) is not None:
                    up.symmetric_difference_update({(before[1], end[1]) if end[0] == 1 else (end[1], before[1])})
                    end = before
                need[end] -= 1
                need[nxt] -= 1
                return True
            queue.append(nxt)
    return False


def pick(rows: list[dict[str, Any]], size: int, seed: int) -> set[str]:
    """The ids of a stratified draw from rows of {id, difficulty, strong, source}."""
    groups: dict[Cell, list[str]] = {}
    for r in rows:
        groups.setdefault(((r["difficulty"], r["strong"]), r["source"]), []).append(r["id"])
    alloc = allocate({cell: len(ids) for cell, ids in groups.items()}, size)
    picked: set[str] = set()
    for cell in sorted(groups):
        (difficulty, strong), source = cell
        ids = sorted(groups[cell])
        random.Random(f"{seed}|{difficulty}|{strong}|{source}").shuffle(ids)
        picked.update(ids[: alloc[cell]])
    return picked


def strata_rows(run: Path, of: str = DEFAULT_TEST_SET) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """The full test set's LlamaFactory rows and outcomes, and per question its id and strata."""
    lf = run / "llamafactory"
    rows = read_json(lf / test_file(lf, of))
    outcomes = read_jsonl(run / outcomes_file(of))
    if [r["id"] for r in rows] != [o["id"] for o in outcomes]:
        raise CommandError(f"{of}: the LlamaFactory rows and the outcomes list different questions")
    return rows, outcomes, [
        {"id": r["id"], "difficulty": r["output"], "strong": "right" if o["strong"]["correct"] else "wrong", "source": o["source"]}
        for r, o in zip(rows, outcomes, strict=True)
    ]


def _mix(rows: list[dict[str, Any]], picked: set[str], *keys: str) -> Any:
    full = Counter(tuple(r[k] for k in keys) for r in rows)
    sub = Counter(tuple(r[k] for k in keys) for r in rows if r["id"] in picked)
    if len(keys) == 1:
        return {k[0]: {"population": full[k], "subset": sub[k]} for k in sorted(full)}
    return [{**dict(zip(keys, k, strict=True)), "population": full[k], "subset": sub[k]} for k in sorted(full)]


def _accuracy(outcomes: list[dict[str, Any]], tier: str) -> float:
    return round(sum(1 for o in outcomes if o[tier]["correct"]) / len(outcomes), 4)


def subset(run: Path, size: int, seed: int, of: str, name: str | None, events: Events) -> dict[str, Any]:
    name = name or f"{of}_{size}"
    if name == of:
        raise CommandError("the subset needs a name of its own")
    rows, outcomes, strata = strata_rows(run, of)
    picked = pick(strata, size, seed)
    sub_rows = [r for r in rows if r["id"] in picked]
    sub_outcomes = [o for o in outcomes if o["id"] in picked]
    lf = run / "llamafactory"
    info = read_json(lf / "dataset_info.json")
    write_json(lf / f"{name}.json", sub_rows)
    write_json(lf / "dataset_info.json", {**info, name: {**info[of], "file_name": f"{name}.json"}})
    write_jsonl(run / outcomes_file(name), sub_outcomes)
    record = {
        "name": name,
        "of": of,
        "population": len(rows),
        "size": len(sub_rows),
        "seed": seed,
        "strata": list(STRATA),
        "allocation": ALLOCATION,
        "label_mix": _mix(strata, picked, "difficulty"),
        "strong_mix": _mix(strata, picked, "strong"),
        "source_mix": _mix(strata, picked, "source"),
        "cells": _mix(strata, picked, *STRATA),
        "cheap_accuracy": {"population": _accuracy(outcomes, "cheap"), "subset": _accuracy(sub_outcomes, "cheap")},
        "strong_accuracy": {"population": _accuracy(outcomes, "strong"), "subset": _accuracy(sub_outcomes, "strong")},
        "files": {"llamafactory": f"llamafactory/{name}.json", "outcomes": outcomes_file(name)},
        "ids": sorted(picked),
    }
    write_json(run / f"subset_{suffix(name)}.json", record)
    events.progress("subset", done=len(sub_rows), total=len(sub_rows))
    return {
        "name": name,
        "size": len(sub_rows),
        "seed": seed,
        "strata": list(STRATA),
        **{mix: {k: v["subset"] for k, v in record[mix].items()} for mix in ("label_mix", "strong_mix", "source_mix")},
        "files": [record["files"]["llamafactory"], "llamafactory/dataset_info.json", record["files"]["outcomes"], f"subset_{suffix(name)}.json"],
    }
