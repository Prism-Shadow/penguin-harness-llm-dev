"""`label`: turn recorded answers into router labels, splits, LlamaFactory files, outcomes and stats.

- The tiers come from the plan (`--plan`, else the run's `answer.json`, else the default
  `deepseek-flash@low:3,deepseek-flash@high:1`): the cheap tier first, the strong tier second. Only
  answers recorded under those (provider, model, mode) keys are read.
- `difficulty = (cheap-tier samples wrong) / 3`, so 0, 0.33, 0.67 or 1.
- Correctness is re-graded from each recorded `final_answer` with the current graders.
- An item both tiers fail (strong wrong, cheap 0/3) carries no routing signal: `excluded_reason:
  "both_wrong"`. It never enters train or val, but the test sample is drawn from every complete item,
  so test accuracy and cost stay honest.
- The test set is stratified by (source, cheap correct count, strong correct); validation by
  (source, cheap correct count) from what remains; the rest is train.
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .collect import largest_remainder
from .events import CommandError, Events
from .files import read_json, read_jsonl, write_json, write_jsonl
from .grade import grade
from .plan import CHEAP, CHEAP_SAMPLES, DEFAULT_PLAN, STRONG, PlanEntry, parse_plan, roles, row_key
from .prices import PRICES
from .prompts import ROUTER_INSTRUCTION, format_difficulty, render_question
from .stats import LABELS, build_stats

GATE_MIN_ROUTING_SHARE = 0.25
GATE_MAX_CHEAP_ALWAYS_SHARE = 0.65


def _difficulty(cheap_correct: int) -> float:
    return round((CHEAP_SAMPLES - cheap_correct) / CHEAP_SAMPLES, 2)


def item_records(
    candidates: list[dict[str, Any]], answers: list[dict[str, Any]], cheap: PlanEntry, strong: PlanEntry
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Per-candidate outcome records plus per-call grade details (for stats)."""
    by_key: dict[tuple[Any, ...], dict[str, Any]] = {}
    for a in answers:
        by_key[(a["id"], *row_key(a), a["sample"])] = a
    calls: list[dict[str, Any]] = []
    items: list[dict[str, Any]] = []
    for c in candidates:
        cheap_rows = [by_key.get((c["id"], *cheap.spec.key, s)) for s in range(CHEAP_SAMPLES)]
        strong_row = by_key.get((c["id"], *strong.spec.key, 0))
        rec: dict[str, Any] = {"candidate": c, "cheap": cheap_rows, "strong": strong_row}
        graded: dict[tuple[str, int], bool] = {}
        for tier, sample, a in [*((CHEAP, s, r) for s, r in enumerate(cheap_rows)), (STRONG, 0, strong_row)]:
            if a is None:
                continue
            if a.get("finish_reason") == "error":
                status = "call_error"
                correct = False
            else:
                g = grade(c, a.get("final_answer"))
                status, correct = g.status, g.correct
            graded[(tier, sample)] = correct
            calls.append({"source": c["source"], "tier": tier, "status": status, "correct": correct, "answer": a})
        rec["graded"] = graded
        if any(a is None for a in cheap_rows) or strong_row is None:
            rec["excluded_reason"] = "unanswered"
        elif any(a.get("finish_reason") == "error" for a in [*cheap_rows, strong_row]):
            rec["excluded_reason"] = "call_error"
        else:
            k = sum(1 for s in range(CHEAP_SAMPLES) if graded[(CHEAP, s)])
            rec["cheap_correct"] = k
            rec["strong_correct"] = graded[(STRONG, 0)]
            rec["difficulty"] = _difficulty(k)
            if k == 0 and not rec["strong_correct"]:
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
        lambda r: (r["candidate"]["source"], r["cheap_correct"], r["strong_correct"]),
        f"{seed}|test",
    )
    rest = [r for r in complete if r["candidate"]["id"] not in test_ids and "excluded_reason" not in r]
    n_val = int(round(val_frac * len(rest)))
    val_ids = stratified_pick(rest, n_val, lambda r: (r["candidate"]["source"], r["cheap_correct"]), f"{seed}|val")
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
        "cheap_correct": r.get("cheap_correct"),
        "strong_correct": r.get("strong_correct"),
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
    """Replay data at list prices: the cheap tier's first sample, and the strong tier."""
    first, strong = r["cheap"][0], r["strong"]
    return {
        "id": r["candidate"]["id"],
        "source": r["candidate"]["source"],
        "cheap": {"correct": r["graded"][(CHEAP, 0)], "cost_cny": first["cost_cny"]},
        "strong": {"correct": r["strong_correct"], "cost_cny": strong["cost_cny"]},
    }


DATASET_INFO = {
    name: {
        "file_name": f"{name}.json",
        "columns": {"prompt": "instruction", "query": "input", "response": "output"},
    }
    for name in ("router_train", "router_val", "router_test")
}


def label_plan(run: Path, plan_text: str | None) -> tuple[PlanEntry, PlanEntry]:
    if plan_text is None:
        settings = run / "answer.json"
        plan_text = read_json(settings).get("plan", DEFAULT_PLAN) if settings.exists() else DEFAULT_PLAN
    try:
        return roles(parse_plan(plan_text))
    except ValueError as e:
        raise CommandError(str(e)) from None


def tier_info(e: PlanEntry) -> dict[str, Any]:
    table = PRICES[e.model]
    return {
        "provider": e.provider,
        "model": e.model,
        "mode": e.mode,
        "spec": f"{e.provider}/{e.spec.spec}",
        "samples": e.samples,
        "prices": {"source": table.source, "read_on": table.read_on, "list_tariff": table.list_tariff},
    }


def label(run: Path, val_frac: float, test_size: int, seed: int, events: Events, plan_text: str | None = None) -> dict[str, Any]:
    if not 0 <= val_frac < 1:
        raise CommandError("--val-frac must be in [0, 1)")
    if test_size < 0:
        raise CommandError("--test-size must be >= 0")
    candidates = read_jsonl(run / "candidates.jsonl")
    if not candidates:
        raise CommandError("no candidates.jsonl in the run directory; run collect first", run=str(run))
    cheap, strong = label_plan(run, plan_text)
    answers = read_jsonl(run / "answers.jsonl")
    events.progress("grade", done=0, total=len(answers))
    items, details = item_records(candidates, answers, cheap, strong)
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
    archived = read_jsonl(run / "answers.archived.jsonl")
    stats = build_stats(items, details["calls"], answers, candidates, superseded, archived, {cheap.provider, strong.provider})
    stats["tiers"] = {CHEAP: tier_info(cheap), STRONG: tier_info(strong)}
    stats["label_hist_by_split"] = {
        split: {label: sum(1 for r in rows if format_difficulty(r["difficulty"]) == label) for label in LABELS}
        for split, rows in by_split.items()
    }
    stats["args"] = {"val_frac": val_frac, "test_size": test_size, "seed": seed}
    g = stats["gates"]
    g["thresholds"] = {
        "min_cheap_wrong_strong_right_share": GATE_MIN_ROUTING_SHARE,
        "max_cheap_always_right_share": GATE_MAX_CHEAP_ALWAYS_SHARE,
    }
    g["pass"] = bool(
        g["complete"]
        and g["cheap_wrong_strong_right_share"] >= GATE_MIN_ROUTING_SHARE
        and g["cheap_always_right_share"] <= GATE_MAX_CHEAP_ALWAYS_SHARE
    )
    write_json(run / "stats.json", stats)
    return {
        "splits": {s: len(v) for s, v in by_split.items()},
        "excluded": dict(Counter(r["excluded_reason"] for r in items if "excluded_reason" in r)),
        "label_hist": stats["label_hist"],
        "gates": stats["gates"],
        "spend_cny": stats["spend_cny"],
        "projection": stats["projection"],
        "stats": str(run / "stats.json"),
    }
