"""What `answer` would cost, without calling anything (`router-lab answer --dry-run`).

The plan's calls (each candidate times each tier's samples) are priced two ways:

- `worst_case_cny`: every call at the list price with no cache hits and the full `--max-tokens`
  completion, the bound the budget guard reserves against;
- `expected_cny`: each call at the mean recorded cost of the same model and mode in a reference
  answers file (by default the committed dataset's), the figure to plan around.

No key is read and no request is sent.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .answer import build_messages, estimate_prompt_tokens
from .events import CommandError
from .plan import parse_plan, row_mode
from .prices import PRICES_READ_ON, worst_case_cny


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def estimate(run: Path, plan_text: str, limit: int | None, max_tokens: int, reference: Path | None) -> dict[str, Any]:
    candidates = _read_jsonl(run / "candidates.jsonl")
    if not candidates:
        raise CommandError("no candidates.jsonl in the run directory; run collect first", run=str(run))
    if limit is not None:
        candidates = candidates[: max(0, limit)]
    try:
        plan = parse_plan(plan_text)
    except ValueError as e:
        raise CommandError(str(e)) from None
    prompts = [estimate_prompt_tokens(build_messages(c)) for c in candidates]
    recorded = _read_jsonl(reference) if reference is not None else []
    tiers = []
    worst = expected = 0.0
    expected_known = True
    for entry in plan:
        spec = entry.spec
        calls = len(candidates) * entry.samples
        tier_worst = sum(worst_case_cny(spec.model, p, max_tokens) for p in prompts) * entry.samples
        costs = [float(r["cost_cny"]) for r in recorded if r.get("model") == spec.model and row_mode(r) == spec.mode and isinstance(r.get("cost_cny"), (int, float))]
        mean = sum(costs) / len(costs) if costs else None
        tier_expected = None if mean is None else mean * calls
        if tier_expected is None:
            expected_known = False
        else:
            expected += tier_expected
        worst += tier_worst
        tiers.append(
            {
                "tier": f"{spec.provider}/{spec.spec}",
                "samples": entry.samples,
                "calls": calls,
                "worst_case_cny": round(tier_worst, 2),
                "mean_recorded_cny_per_call": None if mean is None else round(mean, 6),
                "expected_cny": None if tier_expected is None else round(tier_expected, 2),
            }
        )
    return {
        "dry_run": True,
        "candidates": len(candidates),
        "calls": sum(t["calls"] for t in tiers),
        "tiers": tiers,
        "worst_case_cny": round(worst, 2),
        "expected_cny": round(expected, 2) if expected_known else None,
        "reference": None if reference is None else str(reference),
        "prices_read_on": PRICES_READ_ON,
        "max_tokens": max_tokens,
    }
