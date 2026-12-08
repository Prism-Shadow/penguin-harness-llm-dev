"""The smoke test set's numbers (L0): every run recomputed on `router_test_50` from the released
predictions, and how much more a 50-question estimate varies than the 300-question one.

- Each run is evaluated on the subset as on the full test set: the threshold is tuned on validation
  (so it is the same threshold as for the 300) and the subset is read once.
- Bootstrap: 1,000 seeded resamples of the test questions, with replacement, at that threshold give
  95% percentile intervals for the accuracy difference to always-strong, the savings and the AUC,
  on the 300 and on the 50.
- Spread: the same measures on 20 other stratified 50-question draws (seeds 1-20, drawn as
  `subset` draws).

`tables` calls `rebuild`, which writes `results/test_50.json` and `results/test_50.md`; like the
other tables they are byte-identical on every rebuild.
"""

from __future__ import annotations

import io
import json
import random
import shutil
import tempfile
from pathlib import Path
from typing import Any

from .evaluate import auc, evaluate, load_predictions
from .events import Events
from .files import read_json, read_jsonl
from .subset import outcomes_file, pick, strata_rows, suffix
from .tables import BASELINE, MAX_ACC_DROP, _dump, _num, _pct, _policy_row

SMOKE_TEST_SET = "router_test_50"
BOOTSTRAP_DRAWS = 1000
OTHER_DRAWS = 20
MEASURES = ("delta_pt", "savings_pct", "auc")
MEASURE_LABELS = {"delta_pt": "Δ vs all-hy4 (pt)", "savings_pct": "Savings (%)", "auc": "AUC"}


def evaluate_subset(project: Path, name: str, test_set: str) -> dict[str, Any]:
    """A run's test metrics on the subset, with the threshold tuned on validation."""
    data = project / "data"
    predictions = project / "results" / "predictions" / name / f"{name}.jsonl"
    with tempfile.TemporaryDirectory(prefix="router-lab-subset-") as tmp:
        view = Path(tmp)
        shutil.copyfile(data / outcomes_file(test_set), view / "outcomes_test.jsonl")
        shutil.copyfile(data / "outcomes_val.jsonl", view / "outcomes_val.jsonl")
        shutil.copyfile(data / "stats.json", view / "stats.json")
        evaluate(view, predictions, view / "metrics.json", 0.5, "val", MAX_ACC_DROP, None, 0, Events("evaluate", out=io.StringIO(), err=io.StringIO()))
        return json.loads((view / "metrics.json").read_text(encoding="utf-8"))


def measures(outcomes: list[dict[str, Any]], scores: list[float], threshold: float, idx: list[int]) -> tuple[float, float, float | None]:
    """Δ accuracy vs always-strong (points), savings (%) and AUC of `score > threshold` on the questions idx."""
    strong_ok = routed_ok = 0
    strong_cost = routed_cost = 0.0
    for i in idx:
        o = outcomes[i]
        side = o["strong"] if scores[i] > threshold else o["cheap"]
        strong_ok += 1 if o["strong"]["correct"] else 0
        routed_ok += 1 if side["correct"] else 0
        strong_cost += o["strong"]["cost_cny"]
        routed_cost += side["cost_cny"]
    a = auc([scores[i] for i in idx], [not outcomes[i]["cheap"]["correct"] for i in idx])
    return 100 * (routed_ok - strong_ok) / len(idx), 100 * (strong_cost - routed_cost) / strong_cost, a


def _interval(values: list[float]) -> list[float]:
    v = sorted(values)
    return [v[round(0.025 * (len(v) - 1))], v[round(0.975 * (len(v) - 1))]]


def bootstrap(outcomes: list[dict[str, Any]], scores: list[float], threshold: float, seed: int = 0) -> dict[str, list[float]]:
    """95% percentile intervals of the measures over seeded resamples of the questions."""
    n = len(outcomes)
    draws = [measures(outcomes, scores, threshold, random.Random(f"{seed}|bootstrap|{b}").choices(range(n), k=n)) for b in range(BOOTSTRAP_DRAWS)]
    return {m: _interval([d[k] for d in draws if d[k] is not None]) for k, m in enumerate(MEASURES)}


def _rounded(m: str, x: float | None) -> float | None:
    return None if x is None else round(x, 4 if m == "auc" else 2)


def _point(metrics: dict[str, Any]) -> dict[str, float | None]:
    return {"delta_pt": round(metrics["accuracy_delta_vs_strong"] * 100, 1), "savings_pct": metrics["savings_pct"], "auc": metrics["auc"]}


def variance(project: Path, results: dict[str, dict[str, Any]], subset: dict[str, dict[str, Any]], routers: list[str]) -> dict[str, Any]:
    data = project / "data"
    _, full, strata = strata_rows(data)
    sub = read_jsonl(data / outcomes_file(SMOKE_TEST_SET))
    size = len(sub)
    draws = [pick(strata, size, seed) for seed in range(1, OTHER_DRAWS + 1)]
    others = [[i for i, o in enumerate(full) if o["id"] in ids] for ids in draws]
    rows = []
    for name in routers:
        scores = load_predictions(project / "results" / "predictions" / name / f"{name}.jsonl")
        threshold = results[name]["test"]["threshold"]
        full_scores, sub_scores = [scores[o["id"]] for o in full], [scores[o["id"]] for o in sub]
        full_ci, sub_ci = bootstrap(full, full_scores, threshold), bootstrap(sub, sub_scores, threshold)
        spread = [measures(full, full_scores, threshold, idx) for idx in others]
        full_point, sub_point = _point(results[name]["test"]), _point(subset[name])
        for k, m in enumerate(MEASURES):
            values = [s[k] for s in spread if s[k] is not None]
            rows.append(
                {
                    "run": name,
                    "measure": m,
                    "full": {"value": full_point[m], "interval": [_rounded(m, x) for x in full_ci[m]]},
                    "subset": {"value": sub_point[m], "interval": [_rounded(m, x) for x in sub_ci[m]]},
                    "other_draws": [_rounded(m, min(values)), _rounded(m, max(values))],
                }
            )
    ratios = [(r["subset"]["interval"][1] - r["subset"]["interval"][0]) / (r["full"]["interval"][1] - r["full"]["interval"][0]) for r in rows]
    return {
        "interval": "95% percentile bootstrap at the validation-tuned threshold",
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "other_draws": OTHER_DRAWS,
        "other_seeds": [1, OTHER_DRAWS],
        "width_ratio": round(sum(ratios) / len(ratios), 1),
        "rows": rows,
    }


def rebuild(project: Path, results: dict[str, dict[str, Any]], names: list[str], best: str) -> dict[str, Any]:
    """results/test_50.{json,md}: the main table, every run and the variance note on the smoke set."""
    record = read_json(project / "data" / f"subset_{suffix(SMOKE_TEST_SET)}.json")
    subset = {name: evaluate_subset(project, name, SMOKE_TEST_SET) for name in [*names, "labels"]}
    base = subset[BASELINE]
    table_rows = [
        _policy_row("All hy4-flash (no thinking)", base["policies"]["all_cheap"], None),
        _policy_row("All hy4 (thinking)", base["policies"]["all_strong"], None),
        _policy_row("Oracle (hy4-flash when its first sample is right)", base["policies"]["oracle"], None),
        _policy_row(f"Router {BASELINE}: strings target, full fine-tune", base["policies"]["routed"], base["auc"]),
        _policy_row(f"Router {best}: val-AUC best of the sweep", subset[best]["policies"]["routed"], subset[best]["auc"]),
        _policy_row("Ceiling: the labels as scores", subset["labels"]["policies"]["routed"], subset["labels"]["auc"]),
    ]
    runs = []
    for name in names:
        m = subset[name]
        selection = read_json(project / "results" / "predictions" / name / "selection.json")
        runs.append(
            {
                "run": name,
                "kept_step": (selection.get("kept") or {}).get("step"),
                "val_auc": results[name]["val"]["auc"],
                "val_threshold": results[name]["val"]["threshold"],
                "test_auc": m["auc"],
                "test_accuracy": m["policies"]["routed"]["accuracy"],
                "test_delta_pt": round(m["accuracy_delta_vs_strong"] * 100, 1),
                "test_savings_pct": m["savings_pct"],
                "test_strong_share": m["strong_share"],
            }
        )
    runs.sort(key=lambda r: (-(r["val_auc"] or 0), r["run"]))
    out = {
        "test_set": SMOKE_TEST_SET,
        "n": base["n"],
        "of": record["population"],
        "seed": record["seed"],
        "strata": record["strata"],
        "split": f"{SMOKE_TEST_SET} for reading, val for choosing",
        "max_acc_drop": MAX_ACC_DROP,
        "rows": table_rows,
        "runs": runs,
        "variance": variance(project, results, subset, [BASELINE, best]),
    }
    _dump(project / "results" / f"{suffix(SMOKE_TEST_SET)}.json", out)
    (project / "results" / f"{suffix(SMOKE_TEST_SET)}.md").write_text(smoke_md(out), encoding="utf-8")
    return out


def _signed(m: str, x: float) -> str:
    return f"{x:+.1f}" if m == "delta_pt" else f"{x:.1f}" if m == "savings_pct" else f"{x:.3f}"


def smoke_md(t: dict[str, Any]) -> str:
    v = t["variance"]
    lines = [
        f"Smoke set `{t['test_set']}`, n = {t['n']} of the {t['of']} test questions (seed {t['seed']}; stratified like the {t['of']}, "
        f"by difficulty label, hy4 correctness and source). Thresholds are tuned on validation, as for the {t['of']}.",
        "",
        "| Policy | Accuracy | Δ vs all-hy4 | Cost (CNY) | Savings | hy4 share | AUC |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in t["rows"]:
        lines.append(
            f"| {r['policy']} | {_pct(r['accuracy'])} | {r['delta_pt']:+.1f} pt | {r['cost_cny']:.3f} | {r['savings_pct']:.1f}% | {_pct(r['strong_share'])} | {_num(r['auc'])} |"
        )
    lines += [
        "",
        f"How much more 50 questions vary: {v['interval']} ({v['bootstrap_draws']:,} resamples) on the {t['of']} and on the {t['n']}, "
        f"and the range over {v['other_draws']} other stratified {t['n']}-question draws (seeds {v['other_seeds'][0]}–{v['other_seeds'][1]}). "
        f"The {t['n']}-question intervals are on average {v['width_ratio']:g} times as wide.",
        "",
        f"| Router | Measure | {t['of']} | 95% interval, {t['of']} | {t['n']} | 95% interval, {t['n']} | {v['other_draws']} other draws of {t['n']} |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in v["rows"]:
        m = r["measure"]
        f, s, o = r["full"], r["subset"], r["other_draws"]
        lines.append(
            f"| {r['run']} | {MEASURE_LABELS[m]} | {_signed(m, f['value'])} | {_signed(m, f['interval'][0])} to {_signed(m, f['interval'][1])} "
            f"| {_signed(m, s['value'])} | {_signed(m, s['interval'][0])} to {_signed(m, s['interval'][1])} | {_signed(m, o[0])} to {_signed(m, o[1])} |"
        )
    return "\n".join(lines) + "\n"
