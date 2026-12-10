"""L0: the results are rebuilt from the released predictions, byte for byte, and the README quotes them.

- Rebuilding every metrics file, table and the figure in a copy of the project gives files
  identical to the committed ones.
- The README's main, sweep and smoke-set tables are the committed results tables, verbatim.
- The headline router is the lab's recipe, s-lora16, with the full fine-tune base-1 beside it for
  comparison, on the 300 and on the smoke set alike.
- The reference point on test is the cheapest threshold reaching always-strong accuracy.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

from router_lab.tables import FULL_FINE_TUNE, RECIPE, rebuild, reference_point

PROJECT = Path(__file__).resolve().parents[1]


def test_rebuilding_the_results_gives_the_committed_files(tmp_path: Path) -> None:
    for d in ("configs", "data"):
        shutil.copytree(PROJECT / d, tmp_path / d, symlinks=True)
    shutil.copytree(PROJECT / "results" / "predictions", tmp_path / "results" / "predictions")
    cwd = os.getcwd()
    try:
        os.chdir(tmp_path)
        rebuild(Path("."))
    finally:
        os.chdir(cwd)
    rebuilt = sorted(p.relative_to(tmp_path) for p in (tmp_path / "results").rglob("*") if p.is_file() and "predictions" not in p.parts)
    committed = sorted(p.relative_to(PROJECT) for p in (PROJECT / "results").rglob("*") if p.is_file() and "predictions" not in p.parts and "pilots" not in p.parts)
    assert rebuilt == committed
    for rel in rebuilt:
        assert (tmp_path / rel).read_bytes() == (PROJECT / rel).read_bytes(), rel


def test_the_readme_quotes_the_results_tables() -> None:
    readme = (PROJECT / "README.md").read_text()
    for table in ("main.md", "sweep.md", "test_50.md"):
        assert (PROJECT / "results" / table).read_text().strip() in readme, table


def test_the_headline_router_is_the_recipe_with_the_full_fine_tune_for_comparison() -> None:
    sweep = {r["run"]: r for r in json.loads((PROJECT / "results" / "sweep.json").read_text())["rows"]}
    smoke = json.loads((PROJECT / "results" / "test_50.json").read_text())
    smoke_runs = {r["run"]: r for r in smoke["runs"]}
    main = json.loads((PROJECT / "results" / "main.json").read_text())
    for table, runs in ((main, sweep), (smoke, smoke_runs)):
        routers = [r for r in table["rows"] if r["policy"].startswith("Router ")]
        recipe, full = routers[0], routers[1]
        assert recipe["policy"].startswith(f"Router {RECIPE}:") and "recipe" in recipe["policy"]
        assert full["policy"].startswith(f"Router {FULL_FINE_TUNE}:") and "for comparison" in full["policy"]
        for row, name in ((recipe, RECIPE), (full, FULL_FINE_TUNE)):
            assert (row["accuracy"], row["delta_pt"], row["savings_pct"], row["auc"]) == (
                runs[name]["test_accuracy"], runs[name]["test_delta_pt"], runs[name]["test_savings_pct"], runs[name]["test_auc"],
            ), (table.get("test_set", "test"), name)
    assert {r["run"] for r in smoke["variance"]["rows"]} >= {RECIPE, FULL_FINE_TUNE}


def test_the_reference_point_is_the_cheapest_threshold_reaching_always_strong() -> None:
    metrics = {
        "policies": {"all_strong": {"accuracy": 0.72}},
        "sweep": [
            {"threshold": 0.6, "accuracy": 0.65, "savings_pct": 80.0},
            {"threshold": 0.4, "accuracy": 0.72, "savings_pct": 60.0},
            {"threshold": 0.2, "accuracy": 0.73, "savings_pct": 20.0},
        ],
    }
    assert reference_point(metrics) == {"threshold": 0.4, "accuracy": 0.72, "savings_pct": 60.0}
    assert reference_point({"policies": {"all_strong": {"accuracy": 0.9}}, "sweep": metrics["sweep"]}) is None
