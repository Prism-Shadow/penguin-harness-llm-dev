"""`label`: turn recorded answers into router labels, splits, LlamaFactory files, outcomes and stats.

- `difficulty = (hy4-flash samples wrong) / 3`, so 0, 0.33, 0.67 or 1.
- Correctness is re-graded from each recorded `final_answer` with the current graders.
- An item both models fail (hy4 wrong, flash 0/3) carries no routing signal: `excluded_reason:
  "both_wrong"`. It never enters train or val, but the test sample is drawn from every complete item,
  so test accuracy and cost stay honest.
- The test set is stratified by (source, flash correct count, hy4 correct); validation by (source,
  flash correct count) from what remains; the rest is train.
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .collect import largest_remainder
from .events import CommandError, Events
from .files import read_jsonl, write_json, write_jsonl
from .grade import grade
from .plan import FLASH, STRONG
from .prices import PRICES_READ_ON, PRICES_SOURCE
from .prompts import ROUTER_INSTRUCTION, format_difficulty, render_question
from .stats import build_stats

FLASH_SAMPLES = 3
GATE_MIN_ROUTING_SHARE = 0.25
GATE_MAX_FLASH_ALWAYS_SHARE = 0.65


def _difficulty(flash_correct: int) -> float:
    return round((FLASH_SAMPLES - flash_correct) / FLASH_SAMPLES, 2)


def item_records(candidates: list[dict[str, Any]], answers: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Per-candidate outcome records plus per-call grade details (for stats)."""
    by_key: dict[tuple[str, str, int], dict[str, Any]] = {}
    for a in answers:
        by_key[(a["id"], a["model"], a["sample"])] = a
    calls: list[dict[str, Any]] = []
    items: list[dict[str, Any]] = []
    for c in candidates:
        flash = [by_key.get((c["id"], FLASH, s)) for s in range(FLASH_SAMPLES)]
        strong = by_key.get((c["id"], STRONG, 0))
        rec: dict[str, Any] = {"candidate": c, "flash": flash, "strong": strong}
        graded: dict[tuple[str, int], bool] = {}
        for model, sample, a in [*((FLASH, s, f) for s, f in enumerate(flash)), (STRONG, 0, strong)]:
            if a is None:
                continue
            if a.get("finish_reason") == "error":
                status = "call_error"
                correct = False
            else:
                g = grade(c, a.get("final_answer"))
                status, correct = g.status, g.correct
            graded[(model, sample)] = correct
            calls.append({"source": c["source"], "model": model, "status": status, "correct": correct, "answer": a})
        rec["graded"] = graded
        if any(a is None for a in flash) or strong is None:
            rec["excluded_reason"] = "unanswered"
        elif any(a.get("finish_reason") == "error" for a in [*flash, strong]):
            rec["excluded_reason"] = "call_error"
        else:
            k = sum(1 for s in range(FLASH_SAMPLES) if graded[(FLASH, s)])
            rec["flash_correct"] = k
            rec["hy4_correct"] = graded[(STRONG, 0)]
            rec["difficulty"] = _difficulty(k)
            if k == 0 and not rec["hy4_correct"]:
                rec["excluded_reason"] = "both_wrong"
        items.append(rec)
    return items, {"calls": calls}


def stratified_pick(pool: list[dict[str, Any]], n: int, key: Any, seed: str) -> set[str]:
    """Pick n ids with proportional allocation over strata (largest remainder), seeded within strata."""
    groups: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for rec in pool:
        groups[key(rec)].append(rec)
    sizes = {k: len(v) for k, v in groups.items()}
    alloc = largest_remainder(min(n, len(pool)), {k: float(v) for k, v in sizes.items()}, sizes)
    picked: set[str] = set()
    for k in sorted(groups, key=repr):
        rows = sorted(groups[k], key=lambda r: r["candidate"]["id"])
        random.Random(f"{seed}|{k!r}").shuffle(rows)
        picked.update(r["candidate"]["id"] for r in rows[: alloc[k]])
    return picked


def assign_splits(items: list[dict[str, Any]], val_frac: float, test_size: int, seed: int) -> None:
    complete = [r for r in items if r.get("excluded_reason") not in ("unanswered", "call_error")]
    test_ids = stratified_pick(
        complete,
        test_size,
        lambda r: (r["candidate"]["source"], r["flash_correct"], r["hy4_correct"]),
        f"{seed}|test",
    )
    rest = [r for r in complete if r["candidate"]["id"] not in test_ids and "excluded_reason" not in r]
    n_val = int(round(val_frac * len(rest)))
    val_ids = stratified_pick(rest, n_val, lambda r: (r["candidate"]["source"], r["flash_correct"]), f"{seed}|val")
    for r in items:
        cid = r["candidate"]["id"]
        if cid in test_ids:
            r["split"] = "test"
        elif cid in val_ids:
            r["split"] = "val"
        elif "excluded_reason" not in r:
            r["split"] = "train"
        else:
            r["split"] = None


def labeled_row(r: dict[str, Any]) -> dict[str, Any]:
    c = r["candidate"]
    row: dict[str, Any] = {
        "id": c["id"],
        "source": c["source"],
        "flash_correct": r.get("flash_correct"),
        "hy4_correct": r.get("hy4_correct"),
        "difficulty": r.get("difficulty"),
        "split": r["split"],
    }
    if "excluded_reason" in r:
        row["excluded_reason"] = r["excluded_reason"]
    return row


def alpaca_row(r: dict[str, Any]) -> dict[str, Any]:
    c = r["candidate"]
    return {
        "id": c["id"],
        "instruction": ROUTER_INSTRUCTION,
        "input": render_question(c),
        "output": format_difficulty(r["difficulty"]),
    }


def outcome_row(r: dict[str, Any]) -> dict[str, Any]:
    first, strong = r["flash"][0], r["strong"]
    return {
        "id": r["candidate"]["id"],
        "source": r["candidate"]["source"],
        "flash": {"correct": r["graded"][(FLASH, 0)], "cost_cny": first["cost_cny"]},
        "hy4": {"correct": r["hy4_correct"], "cost_cny": strong["cost_cny"]},
    }


DATASET_INFO = {
    name: {
        "file_name": f"{name}.json",
        "columns": {"prompt": "instruction", "query": "input", "response": "output"},
    }
    for name in ("router_train", "router_val", "router_test")
}


def label(run: Path, val_frac: float, test_size: int, seed: int, events: Events) -> dict[str, Any]:
    if not 0 <= val_frac < 1:
        raise CommandError("--val-frac must be in [0, 1)")
    if test_size < 0:
        raise CommandError("--test-size must be >= 0")
    candidates = read_jsonl(run / "candidates.jsonl")
    if not candidates:
        raise CommandError("no candidates.jsonl in the run directory; run collect first", run=str(run))
    answers = read_jsonl(run / "answers.jsonl")
    events.progress("grade", done=0, total=len(answers))
    items, details = item_records(candidates, answers)
    events.progress("grade", done=len(answers), total=len(answers))
    assign_splits(items, val_frac, test_size, seed)

    write_jsonl(run / "labeled.jsonl", (labeled_row(r) for r in items))
    lf = run / "llamafactory"
    by_split = {s: [r for r in items if r["split"] == s] for s in ("train", "val", "test")}
    for split, rows in by_split.items():
        write_json(lf / f"router_{split}.json", [alpaca_row(r) for r in rows])
    write_json(lf / "dataset_info.json", DATASET_INFO)
    write_jsonl(run / "outcomes_test.jsonl", (outcome_row(r) for r in by_split["test"]))
    write_jsonl(run / "outcomes_val.jsonl", (outcome_row(r) for r in by_split["val"]))

    superseded = read_jsonl(run / "answers.superseded.jsonl")
    stats = build_stats(items, details["calls"], answers, candidates, superseded)
    stats["args"] = {"val_frac": val_frac, "test_size": test_size, "seed": seed}
    stats["prices"] = {"source": PRICES_SOURCE, "read_on": PRICES_READ_ON}
    stats["gates"]["thresholds"] = {
        "min_flash_wrong_hy4_right_share": GATE_MIN_ROUTING_SHARE,
        "max_flash_always_right_share": GATE_MAX_FLASH_ALWAYS_SHARE,
    }
    g = stats["gates"]
    g["pass"] = bool(
        g["complete"]
        and g["flash_wrong_hy4_right_share"] >= GATE_MIN_ROUTING_SHARE
        and g["flash_always_right_share"] <= GATE_MAX_FLASH_ALWAYS_SHARE
    )
    write_json(run / "stats.json", stats)
    return {
        "splits": {s: len(v) for s, v in by_split.items()},
        "excluded": dict(Counter(r["excluded_reason"] for r in items if "excluded_reason" in r)),
        "label_hist": stats["label_hist"],
        "gates": stats["gates"],
        "spend_cny": stats["spend_cny"],
        "projected_total_cny": stats["projection"]["projected_total_cny"],
        "stats": str(run / "stats.json"),
    }

