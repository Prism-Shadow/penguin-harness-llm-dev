"""`stats.json`: per-source and per-tier accuracy, tokens and truncation, the label histogram, spend,
the data gates, and a projection of the spend once every candidate is answered.

Costs come in two forms: `*_cny` at the list (peak) price, used for every reported figure, and
`*_paid_cny` at the tariff in force when each call ran, which is what the budget counts.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Any

from .plan import CHEAP, STRONG, row_key, row_provider
from .prompts import format_difficulty

LABELS = [format_difficulty(v) for v in (0.0, 0.33, 0.67, 1.0)]


def _share(n: int, d: int) -> float | None:
    return round(n / d, 4) if d else None


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 2) if values else None


def paid(a: dict[str, Any]) -> float:
    return float(a.get("cost_paid_cny", a.get("cost_cny", 0.0)))


def tier_block(calls: list[dict[str, Any]]) -> dict[str, Any]:
    answered = [c for c in calls if c["status"] != "call_error"]
    usage = [c["answer"]["usage"] for c in answered]
    status = Counter(c["status"] for c in calls)
    truncated = sum(1 for c in answered if c["answer"].get("finish_reason") == "length")
    return {
        "calls": len(calls),
        "accuracy": _share(sum(1 for c in answered if c["correct"]), len(answered)),
        "missing_answer": status.get("missing", 0),
        "unparseable_answer": status.get("unparseable", 0),
        "call_errors": status.get("call_error", 0),
        "truncated": truncated,
        "truncation_rate": _share(truncated, len(answered)),
        "mean_prompt_tokens": _mean([u["prompt_tokens"] for u in usage]),
        "mean_completion_tokens": _mean([u["completion_tokens"] for u in usage]),
        "mean_reasoning_tokens": _mean([u.get("reasoning_tokens", 0) for u in usage]),
        "mean_latency_ms": _mean([c["answer"].get("latency_ms", 0) for c in answered]),
        "mean_call_cost_cny": round(sum(c["answer"].get("cost_cny", 0.0) for c in calls) / len(calls), 6) if calls else None,
        "spend_cny": round(sum(c["answer"].get("cost_cny", 0.0) for c in calls), 6),
        "spend_paid_cny": round(sum(paid(c["answer"]) for c in calls), 6),
        "tariffs": dict(Counter(c["answer"].get("tariff", "flat") for c in calls)),
    }


def item_cost(rec: dict[str, Any], key: str = "cost_cny") -> float:
    rows = [a for a in [*rec["cheap"], rec["strong"]] if a]
    return sum(paid(a) if key == "cost_paid_cny" else a.get("cost_cny", 0.0) for a in rows)


def source_block(items: list[dict[str, Any]], calls: list[dict[str, Any]]) -> dict[str, Any]:
    complete = [r for r in items if "cheap_correct" in r]
    n = len(complete)
    ks = Counter(r["cheap_correct"] for r in complete)
    hist = Counter(format_difficulty(r["difficulty"]) for r in complete)
    by_tier: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in calls:
        by_tier[c["tier"]].append(c)
    list_costs = [item_cost(r) for r in complete]
    paid_costs = [item_cost(r, "cost_paid_cny") for r in complete]
    return {
        "candidates": len(items),
        "complete": n,
        "cheap_first_acc": _share(sum(1 for r in complete if r["graded"][(CHEAP, 0)]), n),
        "cheap_mean_acc": _share(sum(r["cheap_correct"] for r in complete), 3 * n),
        "cheap_3of3": _share(ks.get(3, 0), n),
        "cheap_0of3": _share(ks.get(0, 0), n),
        "cheap_mixed": _share(ks.get(1, 0) + ks.get(2, 0), n),
        "strong_acc": _share(sum(1 for r in complete if r["strong_correct"]), n),
        "both_wrong": _share(sum(1 for r in complete if r.get("excluded_reason") == "both_wrong"), n),
        "cheap_wrong_strong_right": _share(sum(1 for r in complete if r["cheap_correct"] < 3 and r["strong_correct"]), n),
        "strong_wrong_cheap_right": _share(sum(1 for r in complete if r["graded"][(CHEAP, 0)] and not r["strong_correct"]), n),
        "label_hist": {label: hist.get(label, 0) for label in LABELS},
        "splits": dict(Counter(r.get("split") or "unused" for r in items)),
        "spend_cny": round(sum(c["answer"].get("cost_cny", 0.0) for c in calls), 6),
        "spend_paid_cny": round(sum(paid(c["answer"]) for c in calls), 6),
        "mean_item_cost_cny": round(sum(list_costs) / n, 6) if n else None,
        "mean_item_cost_paid_cny": round(sum(paid_costs) / n, 6) if n else None,
        "tiers": {t: tier_block(by_tier[t]) for t in (CHEAP, STRONG) if by_tier.get(t)},
    }


def gates(by_source: dict[str, dict[str, Any]], overall: dict[str, Any], counts: dict[str, int]) -> dict[str, Any]:
    """The plan's data gates, on the answered items and weighted to the full candidate mix."""
    weighted: dict[str, float | None] = {}
    for key in ("cheap_wrong_strong_right", "cheap_3of3"):
        parts = [(counts[s], b[key]) for s, b in by_source.items() if b[key] is not None]
        wsum = sum(w for w, _ in parts)
        weighted[key] = round(sum(w * v for w, v in parts) / wsum, 4) if wsum else None
    return {
        "complete": overall["complete"],
        "cheap_wrong_strong_right_share": overall["cheap_wrong_strong_right"],
        "cheap_always_right_share": overall["cheap_3of3"],
        "mix_weighted": {
            "cheap_wrong_strong_right_share": weighted["cheap_wrong_strong_right"],
            "cheap_always_right_share": weighted["cheap_3of3"],
        },
    }


def projection(items: list[dict[str, Any]], by_source: dict[str, dict[str, Any]], overall: dict[str, Any], spent_paid: float, spent_list: float) -> dict[str, Any]:
    remaining_list = remaining_paid = 0.0
    pending = 0
    for r in items:
        if "cheap_correct" in r or r.get("excluded_reason") == "call_error":
            continue
        pending += 1
        b = by_source[r["candidate"]["source"]]
        mean_list = b["mean_item_cost_cny"] or overall["mean_item_cost_cny"] or 0.0
        mean_paid = b["mean_item_cost_paid_cny"] or overall["mean_item_cost_paid_cny"] or 0.0
        remaining_list += max(0.0, mean_list - item_cost(r))
        remaining_paid += max(0.0, mean_paid - item_cost(r, "cost_paid_cny"))
    return {
        "pending_items": pending,
        "projected_remaining_cny": round(remaining_list, 4),
        "projected_remaining_paid_cny": round(remaining_paid, 4),
        "projected_total_cny": round(spent_list + remaining_list, 4),
        "projected_total_paid_cny": round(spent_paid + remaining_paid, 4),
        "scope": "the plan's providers (archived and superseded calls included)",
        "method": "recorded spend + the per-source mean cost of a complete item for each pending candidate; "
        "paid figures assume the tariff mix seen so far",
    }


def build_stats(
    items: list[dict[str, Any]],
    calls: list[dict[str, Any]],
    answers: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    superseded: list[dict[str, Any]] | None = None,
    archived: list[dict[str, Any]] | None = None,
    plan_providers: set[str] | None = None,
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
    archived = archived or []
    every_call = [*answers, *superseded, *archived]
    by_provider: Counter[str] = Counter()
    by_key: Counter[str] = Counter()
    for a in every_call:
        by_provider[row_provider(a)] += paid(a)
        by_key["/".join(row_key(a))] += paid(a)
    in_plan = [a for a in every_call if plan_providers is None or row_provider(a) in plan_providers]
    plan_paid = sum(paid(a) for a in in_plan)
    plan_list = sum(a.get("cost_cny", 0.0) for a in in_plan)
    counts = {s: len(by_source_items[s]) for s in order}
    tiers = overall["tiers"]
    cheap_call = tiers.get(CHEAP, {}).get("mean_call_cost_cny")
    strong_call = tiers.get(STRONG, {}).get("mean_call_cost_cny")
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "spend_cny": round(sum(paid(a) for a in every_call), 6),
        "spend_by_provider_cny": {p: round(v, 6) for p, v in sorted(by_provider.items())},
        "spend_by_tier_key_cny": {k: round(v, 6) for k, v in sorted(by_key.items())},
        "spend_plan_providers_cny": round(plan_paid, 6),
        "spend_plan_providers_list_cny": round(plan_list, 6),
        "calls_recorded": len(answers),
        "calls_superseded": len(superseded),
        "calls_archived": len(archived),
        "candidates": len(candidates),
        "overall": overall,
        "by_source": by_source,
        "label_hist": overall["label_hist"],
        "splits": overall["splits"],
        "excluded": dict(Counter(r["excluded_reason"] for r in items if "excluded_reason" in r)),
        "strong_to_cheap_cost_ratio": round(strong_call / cheap_call, 3) if cheap_call and strong_call else None,
        "gates": gates(by_source, overall, counts),
        "projection": projection(items, by_source, overall, plan_paid, plan_list),
    }
