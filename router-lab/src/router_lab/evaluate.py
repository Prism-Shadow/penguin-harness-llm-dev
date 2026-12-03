"""`evaluate`: replay recorded outcomes under each routing policy; no model is called.

Policies on a split (test by default), over the plan's two tiers:
- all_cheap: the cheap tier's first sample (correctness and cost);
- all_strong: the strong tier;
- routed: `score > threshold` goes to the strong tier, the rest to the cheap tier;
- oracle: the cheap tier when its first sample is right, else the strong tier;
- random: the routed policy's strong share sent to the strong tier at random, averaged over 100
  seeded draws.
Costs are at list (peak) prices. Savings are always `cost(all_strong) - cost(policy)`. The router's
own inference cost is not counted. AUC treats "the cheap tier's first sample is wrong" as the
positive class. `--tune-on val` picks the threshold on validation outcomes only, among the distinct validation
scores, 0, 1 and the 0.05 grid: the lowest cost whose accuracy is at least all-strong's minus
`--max-acc-drop`, else the highest accuracy. Test is never used to tune. The reported test curve
(`sweep`) is evaluated at the distinct validation and test scores plus 0 and 1 (at most about 200,
by quantiles) and always at the 0.05 grid; grid rows carry `on_grid: true`.
"""

from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from .events import CommandError, Events
from .files import read_json, read_jsonl, write_json

GRID = [round(0.05 * i, 2) for i in range(21)]
MAX_CANDIDATES = 200
RANDOM_DRAWS = 100


def load_predictions(path: Path) -> dict[str, float]:
    if not path.exists():
        raise CommandError(f"no predictions file at {path}")
    scores: dict[str, float] = {}
    for row in read_jsonl(path):
        try:
            score = float(row["score"])
        except (KeyError, TypeError, ValueError):
            raise CommandError(f"a prediction row needs an id and a numeric score: {row!r}"[:300]) from None
        scores[str(row["id"])] = score
    return scores


def _aligned(outcomes: list[dict[str, Any]], scores: dict[str, float], split: str) -> list[float]:
    missing = [o["id"] for o in outcomes if o["id"] not in scores]
    if missing:
        raise CommandError(
            f"predictions lack {len(missing)} of {len(outcomes)} {split} ids",
            split=split,
            missing=len(missing),
            first_missing=missing[:5],
        )
    return [scores[o["id"]] for o in outcomes]


def _policy(outcomes: list[dict[str, Any]], to_strong: list[bool]) -> dict[str, Any]:
    n = len(outcomes)
    correct = cost = 0.0
    for o, strong in zip(outcomes, to_strong, strict=True):
        side = o["strong"] if strong else o["cheap"]
        correct += 1 if side["correct"] else 0
        cost += side["cost_cny"]
    return {"accuracy": correct / n if n else None, "cost_cny": cost, "strong_share": (sum(to_strong) / n) if n else None}


def _with_savings(p: dict[str, Any], strong: dict[str, Any]) -> dict[str, Any]:
    base = strong["cost_cny"]
    out = {
        "accuracy": _r(p["accuracy"]),
        "cost_cny": round(p["cost_cny"], 6),
        "strong_share": _r(p["strong_share"]),
        "savings_cny": round(base - p["cost_cny"], 6),
        "savings_pct": round(100 * (base - p["cost_cny"]) / base, 2) if base else None,
        "accuracy_delta_vs_strong": _r(p["accuracy"] - strong["accuracy"]) if p["accuracy"] is not None else None,
    }
    if "draws" in p:
        out["draws"] = p["draws"]
    return out


def _r(x: float | None) -> float | None:
    return round(x, 4) if x is not None else None


def auc(scores: list[float], positive: list[bool]) -> float | None:
    """Mann-Whitney AUC with average ranks for ties."""
    pos = sum(positive)
    neg = len(positive) - pos
    if pos == 0 or neg == 0:
        return None
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    rank_sum = sum(r for r, p in zip(ranks, positive, strict=True) if p)
    return round((rank_sum - pos * (pos + 1) / 2) / (pos * neg), 4)


def _random_policy(outcomes: list[dict[str, Any]], share_n: int, seed: int) -> dict[str, Any]:
    n = len(outcomes)
    acc = cost = 0.0
    for d in range(RANDOM_DRAWS):
        idx = set(random.Random(f"{seed}|random|{d}").sample(range(n), share_n)) if n else set()
        p = _policy(outcomes, [i in idx for i in range(n)])
        acc += p["accuracy"] or 0.0
        cost += p["cost_cny"]
    return {"accuracy": acc / RANDOM_DRAWS, "cost_cny": cost / RANDOM_DRAWS, "strong_share": share_n / n if n else None, "draws": RANDOM_DRAWS}


def candidate_thresholds(*score_lists: list[float], cap: int = MAX_CANDIDATES) -> list[float]:
    """The distinct scores plus 0 and 1, sorted; above `cap` values, evenly spaced quantiles of them.

    A `score > t` rule only changes at a score value, so these thresholds reach every distinct
    policy on the given scores (up to the cap).
    """
    values = sorted({float(x) for scores in score_lists for x in scores} | {0.0, 1.0})
    if len(values) > cap:
        picks = sorted({round(i * (len(values) - 1) / (cap - 1)) for i in range(cap)})
        values = [values[i] for i in picks]
    return values


def with_grid(thresholds: list[float]) -> list[float]:
    """Thresholds plus the fixed 0.05 grid, so curves stay comparable across runs."""
    return sorted(set(thresholds) | set(GRID))


def sweep(outcomes: list[dict[str, Any]], scores: list[float], thresholds: list[float]) -> list[dict[str, Any]]:
    strong = _policy(outcomes, [True] * len(outcomes))
    grid = set(GRID)
    rows = []
    for t in thresholds:
        p = _with_savings(_policy(outcomes, [s > t for s in scores]), strong)
        rows.append({"threshold": t, "on_grid": t in grid, **p})
    return rows


def split_metrics(
    outcomes: list[dict[str, Any]], scores: list[float], threshold: float, seed: int, curve: list[float]
) -> dict[str, Any]:
    n = len(outcomes)
    if n == 0:
        raise CommandError("no outcomes to evaluate")
    routed_mask = [s > threshold for s in scores]
    cheap = _policy(outcomes, [False] * n)
    strong = _policy(outcomes, [True] * n)
    routed = _policy(outcomes, routed_mask)
    oracle = _policy(outcomes, [not o["cheap"]["correct"] for o in outcomes])
    rand = _random_policy(outcomes, sum(routed_mask), seed)
    policies = {
        "all_cheap": _with_savings(cheap, strong),
        "all_strong": _with_savings(strong, strong),
        "routed": _with_savings(routed, strong),
        "oracle": _with_savings(oracle, strong),
        "random": _with_savings(rand, strong),
    }
    r = policies["routed"]
    return {
        "n": n,
        "threshold": threshold,
        "auc": auc(scores, [not o["cheap"]["correct"] for o in outcomes]),
        "savings_cny": r["savings_cny"],
        "savings_pct": r["savings_pct"],
        "accuracy_delta_vs_strong": r["accuracy_delta_vs_strong"],
        "strong_share": r["strong_share"],
        "policies": policies,
        "sweep": sweep(outcomes, scores, curve),
    }


def per_source(outcomes: list[dict[str, Any]], scores: list[float], threshold: float) -> dict[str, Any]:
    groups: dict[str, list[int]] = defaultdict(list)
    for i, o in enumerate(outcomes):
        groups[o.get("source", "unknown")].append(i)
    out = {}
    for src in sorted(groups):
        idx = groups[src]
        sub = [outcomes[i] for i in idx]
        sc = [scores[i] for i in idx]
        strong = _policy(sub, [True] * len(sub))
        out[src] = {
            "n": len(sub),
            "all_cheap": _with_savings(_policy(sub, [False] * len(sub)), strong),
            "all_strong": _with_savings(strong, strong),
            "routed": _with_savings(_policy(sub, [s > threshold for s in sc]), strong),
            "oracle": _with_savings(_policy(sub, [not o["cheap"]["correct"] for o in sub]), strong),
        }
    return out


def tune_threshold(outcomes: list[dict[str, Any]], scores: list[float], max_acc_drop: float) -> dict[str, Any]:
    """Pick a threshold from validation alone: its distinct scores, 0, 1 and the 0.05 grid."""
    rows = sweep(outcomes, scores, with_grid(candidate_thresholds(scores)))
    strong = _policy(outcomes, [True] * len(outcomes))
    floor = strong["accuracy"] - max_acc_drop
    ok = [r for r in rows if r["accuracy"] is not None and r["accuracy"] >= floor - 1e-12]
    if ok:
        chosen = min(ok, key=lambda r: (r["cost_cny"], -r["accuracy"], r["threshold"]))
        rule = "lowest cost with accuracy >= all-strong accuracy - max_acc_drop"
    else:
        chosen = max(rows, key=lambda r: (r["accuracy"], -r["cost_cny"], -r["threshold"]))
        rule = "no threshold kept accuracy; highest accuracy"
    return {
        "threshold": chosen["threshold"],
        "rule": rule,
        "candidates": len(rows),
        "candidates_from": "distinct val scores, 0, 1 and the 0.05 grid",
        "val_all_strong_accuracy": _r(strong["accuracy"]),
        "chosen": chosen,
        "sweep": rows,
    }


def evaluate(
    run: Path,
    predictions: Path,
    out: Path,
    threshold: float,
    tune_on: str | None,
    max_acc_drop: float,
    val_predictions: Path | None,
    seed: int,
    events: Events,
) -> dict[str, Any]:
    test = read_jsonl(run / "outcomes_test.jsonl")
    if not test:
        raise CommandError("no outcomes_test.jsonl in the run directory; run label first", run=str(run))
    scores = load_predictions(predictions)
    test_scores = _aligned(test, scores, "test")
    tuning = None
    threshold_from = "fixed"
    val = read_jsonl(run / "outcomes_val.jsonl")
    val_pool = load_predictions(val_predictions) if val_predictions else scores
    val_scores: list[float] = [val_pool[o["id"]] for o in val] if val and all(o["id"] in val_pool for o in val) else []
    if tune_on:
        if tune_on != "val":
            raise CommandError("--tune-on only accepts 'val'; the test set is never used for tuning")
        if not val:
            raise CommandError("no outcomes_val.jsonl to tune on; run label with --val-frac > 0")
        val_scores = _aligned(val, val_pool, "val")
        tuning = tune_threshold(val, val_scores, max_acc_drop)
        tuning = {"on": "val", "n": len(val), "max_acc_drop": max_acc_drop, **tuning}
        threshold = tuning["threshold"]
        threshold_from = "val"
    events.progress("evaluate", done=0, total=1)
    # The reported curve may add test scores as points; they never take part in tuning.
    curve = with_grid(candidate_thresholds(val_scores, test_scores))
    metrics = split_metrics(test, test_scores, threshold, seed, curve)
    result = {
        "name": predictions.stem,
        "predictions": str(predictions),
        "split": "test",
        "threshold_from": threshold_from,
        **metrics,
        "per_source": per_source(test, test_scores, threshold),
        "notes": {
            "cheap_outcome": "the cheap tier's first sample",
            "auc_positive": "the cheap tier's first sample is wrong",
            "costs": "list (peak) prices; off-peak halves both sides and leaves percentages unchanged",
            "router_cost": "not counted",
            "random_policy": f"same strong share as routed, mean of {RANDOM_DRAWS} seeded draws",
        },
    }
    if tuning is not None:
        result["tuning"] = tuning
    stats_path = run / "stats.json"
    if stats_path.exists():
        result["tiers"] = read_json(stats_path).get("tiers")
    write_json(out, result)
    events.progress("evaluate", done=1, total=1)
    p = result["policies"]
    return {
        "out": str(out),
        "threshold": threshold,
        "threshold_from": threshold_from,
        "n": metrics["n"],
        "auc": metrics["auc"],
        "savings_cny": metrics["savings_cny"],
        "savings_pct": metrics["savings_pct"],
        "accuracy_delta_vs_strong": metrics["accuracy_delta_vs_strong"],
        "strong_share": metrics["strong_share"],
        "accuracy": {k: p[k]["accuracy"] for k in p},
        "cost_cny": {k: p[k]["cost_cny"] for k in p},
    }
