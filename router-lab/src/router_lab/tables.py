"""The paper's tables and figure, rebuilt from the released predictions (reproduction level L0).

For every run under `results/predictions/<run>/<run>.jsonl` (each question's score on validation
and test), and the reference predictions `labels`, `one` and `zero`:

1. `evaluate` on validation: a copy of the dataset whose test outcomes are the validation outcomes,
   so the result is validation numbers only; the threshold is tuned on validation.
2. `evaluate` on test with the threshold tuned on validation, within `MAX_ACC_DROP` (1 point) of
   always-strong accuracy. Test is read once per run and never used to choose.

Then `results/main.{json,md}`, `results/sweep.{json,md}` and `results/figures/cost_accuracy.svg`,
and the same runs on the 50-question smoke set, `results/test_50.{json,md}` (`smoke.py`).
Everything is deterministic: run it twice, or on another machine, and the files are byte-identical.
Paths are written relative to the project directory, which is the working directory.
"""

from __future__ import annotations

import io
import json
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

from .derive import parse_header
from .evaluate import evaluate
from .events import Events

MAX_ACC_DROP = 0.01
REFERENCES = ("labels", "one", "zero")
# The lab's recipe (strings target, LoRA r16): the headline router, and the run whose policies give
# the rows that do not depend on the router (all hy4-flash, all hy4, oracle).
RECIPE = "s-lora16"
# The first router, a full fine-tune of the same target: a row for comparison, never the recipe.
FULL_FINE_TUNE = "base-1"


def _quiet() -> Events:
    return Events("evaluate", out=io.StringIO(), err=io.StringIO())


def _dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def runs(project: Path) -> list[str]:
    """The trained runs: every training config under configs/train/sweep/."""
    return sorted(p.stem for p in (project / "configs" / "train" / "sweep").glob("*.yaml"))


def evaluate_run(project: Path, name: str) -> dict[str, dict[str, Any]]:
    """Validation and test metrics of one run's predictions, written to results/metrics/."""
    data = Path("data")
    predictions = Path("results") / "predictions" / name / f"{name}.jsonl"
    out = {}
    with tempfile.TemporaryDirectory(prefix="router-lab-val-") as tmp:
        view = Path(tmp)
        # The validation view: its "test" outcomes are the validation outcomes.
        shutil.copyfile(project / data / "outcomes_val.jsonl", view / "outcomes_test.jsonl")
        shutil.copyfile(project / data / "outcomes_val.jsonl", view / "outcomes_val.jsonl")
        shutil.copyfile(project / data / "stats.json", view / "stats.json")
        val_out = Path("results") / "metrics" / f"{name}.val.json"
        evaluate(view, predictions, val_out, 0.5, "val", MAX_ACC_DROP, None, 0, _quiet())
        out["val"] = json.loads((project / val_out).read_text(encoding="utf-8"))
    test_out = Path("results") / "metrics" / f"{name}.test.json"
    evaluate(data, predictions, test_out, 0.5, "val", MAX_ACC_DROP, None, 0, _quiet())
    out["test"] = json.loads((project / test_out).read_text(encoding="utf-8"))
    return out


def reference_point(metrics: dict[str, Any]) -> dict[str, Any] | None:
    """For reference only, chosen on test: the cheapest threshold whose test accuracy reaches
    always-strong's. It shows what the scores could do, never what the router does."""
    strong = metrics["policies"]["all_strong"]["accuracy"]
    for row in sorted(metrics["sweep"], key=lambda r: -r["threshold"]):
        if row["accuracy"] is not None and row["accuracy"] >= strong - 1e-9:
            return {"threshold": row["threshold"], "accuracy": row["accuracy"], "savings_pct": row["savings_pct"]}
    return None


def config_summary(project: Path, name: str) -> dict[str, Any]:
    text = (project / "configs" / "train" / "sweep" / f"{name}.yaml").read_text(encoding="utf-8")
    head = parse_header(text)

    def value(key: str) -> str | None:
        m = re.search(rf"^{key}:\s*(\S+)", text, re.M)
        return m.group(1) if m else None

    method = value("finetuning_type")
    return {
        "target": head["target"] + (f">={head['binary_cut']}" if head["target"] == "binary" else ""),
        "method": f"LoRA r{value('lora_rank')}" if method == "lora" else "full",
        "learning_rate": value("learning_rate"),
        "epochs": value("num_train_epochs"),
        "balance": head["balance"],
    }


def _policy_row(label: str, p: dict[str, Any], auc: float | None) -> dict[str, Any]:
    return {
        "policy": label,
        "accuracy": p["accuracy"],
        "delta_pt": round(p["accuracy_delta_vs_strong"] * 100, 1),
        "cost_cny": round(p["cost_cny"], 3),
        "savings_pct": p["savings_pct"],
        "strong_share": p["strong_share"],
        "auc": auc,
    }


def policy_rows(metrics: dict[str, dict[str, Any]], best: str) -> list[dict[str, Any]]:
    """The main table's rows from each run's metrics on one test set (the 300 or the smoke set)."""
    recipe, full = metrics[RECIPE], metrics[FULL_FINE_TUNE]
    return [
        _policy_row("All hy4-flash (no thinking)", recipe["policies"]["all_cheap"], None),
        _policy_row("All hy4 (thinking)", recipe["policies"]["all_strong"], None),
        _policy_row("Oracle (hy4-flash when its first sample is right)", recipe["policies"]["oracle"], None),
        _policy_row(f"Router {RECIPE}: strings target, LoRA r16 (this lab's recipe)", recipe["policies"]["routed"], recipe["auc"]),
        _policy_row(f"Router {FULL_FINE_TUNE}: strings target, full fine-tune, for comparison", full["policies"]["routed"], full["auc"]),
        _policy_row(f"Router {best}: val-AUC best of the sweep", metrics[best]["policies"]["routed"], metrics[best]["auc"]),
        _policy_row("Ceiling: the labels as scores", metrics["labels"]["policies"]["routed"], metrics["labels"]["auc"]),
    ]


def main_table(results: dict[str, dict[str, Any]], best: str) -> dict[str, Any]:
    test = {name: r["test"] for name, r in results.items()}
    return {"split": "test", "n": test[RECIPE]["n"], "max_acc_drop": MAX_ACC_DROP, "rows": policy_rows(test, best)}


def sweep_table(project: Path, results: dict[str, dict[str, Any]], names: list[str]) -> dict[str, Any]:
    rows = []
    for name in names:
        val, test = results[name]["val"], results[name]["test"]
        selection = json.loads((project / "results" / "predictions" / name / "selection.json").read_text(encoding="utf-8"))
        rows.append(
            {
                "run": name,
                **config_summary(project, name),
                "kept_step": (selection.get("kept") or {}).get("step"),
                "val_auc": val["auc"],
                "val_threshold": val["threshold"],
                "test_auc": test["auc"],
                "test_accuracy": test["policies"]["routed"]["accuracy"],
                "test_delta_pt": round(test["accuracy_delta_vs_strong"] * 100, 1),
                "test_savings_pct": test["savings_pct"],
                "test_strong_share": test["strong_share"],
                "test_reference": reference_point(test),
            }
        )
    rows.sort(key=lambda r: (-(r["val_auc"] or 0), r["run"]))
    strong = results[RECIPE]["test"]["policies"]["all_strong"]["accuracy"]
    return {"split": "val for choosing, test read once", "max_acc_drop": MAX_ACC_DROP, "test_all_strong_accuracy": strong, "best_by_val_auc": rows[0]["run"], "rows": rows}


def _pct(x: float | None) -> str:
    return "–" if x is None else f"{x * 100:.1f}%"


def _num(x: float | None, digits: int = 3) -> str:
    return "–" if x is None else f"{x:.{digits}f}"


def main_md(t: dict[str, Any]) -> str:
    lines = [
        f"Test split, n = {t['n']}. A router's threshold is tuned on validation: the cheapest whose validation accuracy is within {t['max_acc_drop'] * 100:g} point of always hy4.",
        "",
        "| Policy | Accuracy | Δ vs all-hy4 | Cost (CNY) | Savings | hy4 share | AUC |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in t["rows"]:
        lines.append(
            f"| {r['policy']} | {_pct(r['accuracy'])} | {r['delta_pt']:+.1f} pt | {r['cost_cny']:.3f} | {r['savings_pct']:.1f}% | {_pct(r['strong_share'])} | {_num(r['auc'])} |"
        )
    return "\n".join(lines) + "\n"


def sweep_md(t: dict[str, Any]) -> str:
    lines = [
        f"Sorted by validation AUC. Test columns use the validation-tuned threshold; always hy4 scores {_pct(t['test_all_strong_accuracy'])} on test.",
        "",
        "| Run | Target | Method | LR | Epochs | Balance | Kept step | Val AUC | Val threshold | Test AUC | Test acc (Δ) | Test savings | hy4 share |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in t["rows"]:
        lines.append(
            f"| {r['run']} | {r['target']} | {r['method']} | {r['learning_rate']} | {r['epochs']} | {r['balance']} | {r['kept_step']} "
            f"| {_num(r['val_auc'])} | {_num(r['val_threshold'], 4)} | {_num(r['test_auc'])} | {_pct(r['test_accuracy'])} ({r['test_delta_pt']:+.1f} pt) "
            f"| {r['test_savings_pct']:.1f}% | {_pct(r['test_strong_share'])} |"
        )
    return "\n".join(lines) + "\n"


def figure_svg(results: dict[str, dict[str, Any]], best: str) -> str:
    """The test cost-accuracy plane: each router's threshold sweep as a line, the policies as marks."""
    W, H, L, R, T, B = 640, 400, 56, 200, 20, 48
    base = results[RECIPE]["test"]
    full, top = results[FULL_FINE_TUNE]["test"], results[best]["test"]
    curves = [(f"{RECIPE} (recipe, LoRA r16)", base, "#3b6fd4"), (f"{FULL_FINE_TUNE} (full, comparison)", full, "#8a8f98"), (f"{best} (val-AUC best)", top, "#1f9aa8")]
    points = [
        ("All hy4-flash", base["policies"]["all_cheap"], "#c0882f"),
        ("All hy4", base["policies"]["all_strong"], "#2f8f5a"),
        ("Oracle", base["policies"]["oracle"], "#b24a6a"),
        ("Labels as scores", results["labels"]["test"]["policies"]["routed"], "#6b4fb0"),
        (f"{RECIPE} at val threshold", base["policies"]["routed"], "#3b6fd4"),
        (f"{FULL_FINE_TUNE} at val threshold", full["policies"]["routed"], "#8a8f98"),
        (f"{best} at val threshold", top["policies"]["routed"], "#1f9aa8"),
    ]
    xs = [r["cost_cny"] for _, m, _ in curves for r in m["sweep"]] + [p["cost_cny"] for _, p, _ in points]
    ys = [r["accuracy"] for _, m, _ in curves for r in m["sweep"]] + [p["accuracy"] for _, p, _ in points]
    x_max = max(xs) * 1.05
    y_min, y_max = min(ys) - 0.02, max(ys) + 0.02

    def sx(v: float) -> float:
        return round(L + v / x_max * (W - L - R), 1)

    def sy(v: float) -> float:
        return round(T + (1 - (v - y_min) / (y_max - y_min)) * (H - T - B), 1)

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="sans-serif" font-size="11">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<line x1="{L}" y1="{H - B}" x2="{W - R}" y2="{H - B}" stroke="#444"/>',
        f'<line x1="{L}" y1="{T}" x2="{L}" y2="{H - B}" stroke="#444"/>',
        f'<text x="{(L + W - R) / 2}" y="{H - 12}" text-anchor="middle">Total test cost (CNY, n = {base["n"]})</text>',
        f'<text x="14" y="{(T + H - B) / 2}" text-anchor="middle" transform="rotate(-90 14 {(T + H - B) / 2})">Test accuracy</text>',
    ]
    for i in range(6):
        v = x_max * i / 5
        out.append(f'<text x="{sx(v)}" y="{H - B + 14}" text-anchor="middle">{v:.1f}</text>')
        a = y_min + (y_max - y_min) * i / 5
        out.append(f'<text x="{L - 6}" y="{sy(a) + 4}" text-anchor="end">{a * 100:.0f}%</text>')
    for label, m, color in curves:
        rows = sorted(m["sweep"], key=lambda r: r["cost_cny"])
        pts = " ".join(f"{sx(r['cost_cny'])},{sy(r['accuracy'])}" for r in rows)
        out.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="1.5"/>')
    ly = T + 8
    for label, _, color in curves:
        out.append(f'<line x1="{W - R + 12}" y1="{ly}" x2="{W - R + 30}" y2="{ly}" stroke="{color}" stroke-width="2"/>')
        out.append(f'<text x="{W - R + 36}" y="{ly + 4}">{label}</text>')
        ly += 18
    for label, p, color in points:
        x, y = sx(p["cost_cny"]), sy(p["accuracy"])
        out.append(f'<circle cx="{x}" cy="{y}" r="4" fill="{color}"/>')
        out.append(f'<circle cx="{W - R + 21}" cy="{ly}" r="4" fill="{color}"/>')
        out.append(f'<text x="{W - R + 36}" y="{ly + 4}">{label}</text>')
        ly += 18
    out.append("</svg>")
    return "\n".join(out) + "\n"


def rebuild(project: Path) -> dict[str, Any]:
    """Every metrics file, table and the figure, from results/predictions and data/."""
    names = runs(project)
    results = {name: evaluate_run(project, name) for name in [*names, *REFERENCES]}
    sweep = sweep_table(project, results, names)
    best = sweep["best_by_val_auc"]
    main = main_table(results, best)
    _dump(project / "results" / "main.json", main)
    (project / "results" / "main.md").write_text(main_md(main), encoding="utf-8")
    _dump(project / "results" / "sweep.json", sweep)
    (project / "results" / "sweep.md").write_text(sweep_md(sweep), encoding="utf-8")
    fig = project / "results" / "figures" / "cost_accuracy.svg"
    fig.parent.mkdir(parents=True, exist_ok=True)
    fig.write_text(figure_svg(results, best), encoding="utf-8")
    from .smoke import rebuild as rebuild_smoke  # imported here: smoke builds on this module

    rebuild_smoke(project, results, names, best)
    return {
        "runs": len(names), "best_by_val_auc": best,
        "files": [
            "results/main.json", "results/main.md", "results/sweep.json", "results/sweep.md", "results/figures/cost_accuracy.svg", "results/metrics/",
            "results/test_50.json", "results/test_50.md",
        ],
    }  # fmt: skip
