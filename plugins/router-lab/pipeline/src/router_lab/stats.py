"""`stats.json`: per-source and per-model accuracy, the label histogram, spend, the data gates, and a
projection of the total spend once every candidate is answered."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Any

from .plan import FLASH, STRONG
from .prompts import format_difficulty

LABELS = [format_difficulty(v) for v in (0.0, 0.33, 0.67, 1.0)]


def _share(n: int, d: int) -> float | None:
    return round(n / d, 4) if d else None


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 2) if values else None


def model_block(calls: list[dict[str, Any]]) -> dict[str, Any]:
    answered = [c for c in calls if c["status"] != "call_error"]
    usage = [c["answer"]["usage"] for c in answered]
    status = Counter(c["status"] for c in calls)
    return {
        "calls": len(calls),
        "accuracy": _share(sum(1 for c in answered if c["correct"]), len(answered)),
        "missing_answer": status.get("missing", 0),
        "unparseable_answer": status.get("unparseable", 0),
        "call_errors": status.get("call_error", 0),
        "truncated": sum(1 for c in answered if c["answer"].get("finish_reason") == "length"),
        "truncation_rate": _share(sum(1 for c in answered if c["answer"].get("finish_reason") == "length"), len(answered)),
        "mean_prompt_tokens": _mean([u["prompt_tokens"] for u in usage]),
        "mean_completion_tokens": _mean([u["completion_tokens"] for u in usage]),
        "mean_reasoning_tokens": _mean([u.get("reasoning_tokens", 0) for u in usage]),
        "mean_latency_ms": _mean([c["answer"].get("latency_ms", 0) for c in answered]),
        "spend_cny": round(sum(c["answer"].get("cost_cny", 0.0) for c in calls), 6),
    }


def item_cost(rec: dict[str, Any]) -> float:
    return sum(a.get("cost_cny", 0.0) for a in [*rec["flash"], rec["strong"]] if a)


def source_block(items: list[dict[str, Any]], calls: list[dict[str, Any]]) -> dict[str, Any]:
    complete = [r for r in items if "flash_correct" in r]
    n = len(complete)
    ks = Counter(r["flash_correct"] for r in complete)
    hist = Counter(format_difficulty(r["difficulty"]) for r in complete)
    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in calls:
        by_model[c["model"]].append(c)
    costs = [item_cost(r) for r in complete]
    return {
        "candidates": len(items),
        "complete": n,
        "flash_first_acc": _share(sum(1 for r in complete if r["graded"][(FLASH, 0)]), n),
        "flash_mean_acc": _share(sum(r["flash_correct"] for r in complete), 3 * n),
        "flash_3of3": _share(ks.get(3, 0), n),
        "flash_0of3": _share(ks.get(0, 0), n),
        "flash_mixed": _share(ks.get(1, 0) + ks.get(2, 0), n),
        "hy4_acc": _share(sum(1 for r in complete if r["hy4_correct"]), n),
        "both_wrong": _share(sum(1 for r in complete if r.get("excluded_reason") == "both_wrong"), n),
        "flash_wrong_hy4_right": _share(sum(1 for r in complete if r["flash_correct"] < 3 and r["hy4_correct"]), n),
        "label_hist": {label: hist.get(label, 0) for label in LABELS},
        "splits": dict(Counter(r.get("split") or "unused" for r in items)),
        "spend_cny": round(sum(c["answer"].get("cost_cny", 0.0) for c in calls), 6),
        "mean_item_cost_cny": round(sum(costs) / len(costs), 6) if costs else None,
        "models": {m: model_block(by_model[m]) for m in (FLASH, STRONG) if by_model.get(m)},
    }


def gates(by_source: dict[str, dict[str, Any]], overall: dict[str, Any], counts: dict[str, int]) -> dict[str, Any]:
    """The plan's data gates, on the answered items and weighted to the full candidate mix."""
    total = sum(counts.values())
    weighted: dict[str, float | None] = {}
    for key in ("flash_wrong_hy4_right", "flash_3of3"):
        parts = [(counts[s], b[key]) for s, b in by_source.items() if b[key] is not None]
        wsum = sum(w for w, _ in parts)
        weighted[key] = round(sum(w * v for w, v in parts) / wsum, 4) if wsum and total else None
    return {
        "complete": overall["complete"],
        "flash_wrong_hy4_right_share": overall["flash_wrong_hy4_right"],
        "flash_always_right_share": overall["flash_3of3"],
        "mix_weighted": {
            "flash_wrong_hy4_right_share": weighted["flash_wrong_hy4_right"],
            "flash_always_right_share": weighted["flash_3of3"],
        },
    }


def projection(items: list[dict[str, Any]], by_source: dict[str, dict[str, Any]], spend: float, overall_mean: float | None) -> dict[str, Any]:
    remaining = 0.0
    pending = 0
    for r in items:
        if "flash_correct" in r or r.get("excluded_reason") == "call_error":
            continue
        pending += 1
        mean = by_source[r["candidate"]["source"]]["mean_item_cost_cny"] or overall_mean or 0.0
        remaining += max(0.0, mean - item_cost(r))
    return {
        "pending_items": pending,
        "projected_remaining_cny": round(remaining, 4),
        "projected_total_cny": round(spend + remaining, 4),
        "method": "recorded spend + per-source mean cost of a complete item for each pending candidate",
    }


def build_stats(
    items: list[dict[str, Any]],
    calls: list[dict[str, Any]],
    answers: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    superseded: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    by_source_items: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in items:
        by_source_items[r["candidate"]["source"]].append(r)
    by_source_calls: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in calls:
        by_source_calls[c["source"]].append(c)
    order = list(dict.fromkeys(c["source"] for c in candidates))
    by_source = {s: source_block(by_source_items[s], by_source_calls[s]) for s in order}
    overall = source_block(items, calls)
    superseded = superseded or []
    spend = round(sum(a.get("cost_cny", 0.0) for a in [*answers, *superseded]), 6)
    spend_by_model: Counter[str] = Counter()
    for a in [*answers, *superseded]:
        spend_by_model[a["model"]] += a.get("cost_cny", 0.0)
    counts = {s: len(by_source_items[s]) for s in order}
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "spend_cny": spend,
        "spend_by_model": {m: round(v, 6) for m, v in spend_by_model.items()},
        "calls_recorded": len(answers),
        "calls_superseded": len(superseded),
        "spend_superseded_cny": round(sum(a.get("cost_cny", 0.0) for a in superseded), 6),
        "candidates": len(candidates),
        "overall": overall,
        "by_source": by_source,
        "label_hist": overall["label_hist"],
        "splits": overall["splits"],
        "excluded": dict(Counter(r["excluded_reason"] for r in items if "excluded_reason" in r)),
        "gates": gates(by_source, overall, counts),
        "projection": projection(items, by_source, spend, overall["mean_item_cost_cny"]),
    }
