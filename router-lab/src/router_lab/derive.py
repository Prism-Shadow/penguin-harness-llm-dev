"""Training targets and the derived training copies a run trains on.

What the router is trained to answer (`target`), and how its answer becomes a score in [0, 1]:

- `strings`: the label string "0.00", "0.33", "0.67" or "1.00" (the share of the cheap tier's three
  samples that were wrong); the score is the expected value over the four strings by their
  full-sequence probabilities.
- `count`: one token, "0"-"3", the number of the three samples that were wrong; the score is
  sum p(k)·k/3 over the first answer token's probabilities restricted to those four tokens.
- `binary`: one token, "1" when at least `binary_cut` (1 or 2) of the three were wrong, else "0";
  the score is p("1") over the first answer token restricted to the two.

The labeled dataset always holds the strings. Another target trains on a copy of the training split
(and validates on a copy of the validation split) with each answer rewritten; `oversample` repeats
each label rarer than the most common one up to `ratio` of its count. The copies sit beside the
splits in the run's `llamafactory/` with their own dataset_info entries; the splits themselves and
the test split are never written. A training config names its target in a header line:

    # router-lab: target=binary binary_cut=1 balance=none balance_ratio=1
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from .events import CommandError

LABELS = ["0.00", "0.33", "0.67", "1.00"]
TARGETS = ("strings", "count", "binary")


def target_labels(target: str) -> tuple[list[str], list[float], bool]:
    """The target's answers, their values, and whether only the first answer token is scored."""
    if target == "count":
        return ["0", "1", "2", "3"], [0.0, 1 / 3, 2 / 3, 1.0], True
    if target == "binary":
        return ["0", "1"], [0.0, 1.0], True
    return list(LABELS), [float(x) for x in LABELS], False


def target_tag(target: str, binary_cut: int) -> str:
    """The name a target adds to a derived dataset: count, binary1, binary2; none for strings."""
    return "count" if target == "count" else f"binary{binary_cut}" if target == "binary" else ""


def map_answer(answer: Any, target: str, binary_cut: int = 1) -> str:
    """A labeled answer ("0.67") rewritten for the target ("2" for count, "1" for binary)."""
    text = str(answer if answer is not None else "").strip()
    if target == "strings":
        return text
    try:
        wrong = round(float(text) * 3)
    except ValueError:
        raise CommandError(f"not a label: {text}") from None
    if not 0 <= wrong <= 3:
        raise CommandError(f"not a label: {text}")
    return str(wrong) if target == "count" else ("1" if wrong >= binary_cut else "0")


def oversample(rows: list[dict[str, Any]], ratio: float) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """The rows, then for each label below the target its rows again in order, cycling, until it has
    ceil(ratio x the most common label's count); labels already there are as they were."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(str(row.get("output", "")), []).append(row)
    most = max((len(g) for g in groups.values()), default=0)
    # A hair under the product before rounding up, so 0.5 x 55 is 28 and 1 x 55 stays 55.
    target = 0 if most == 0 else math.ceil(ratio * most - 1e-9)
    out = list(rows)
    by_label = []
    for label in sorted(groups):
        group = groups[label]
        repeated = max(0, target - len(group))
        out.extend(group[i % len(group)] for i in range(repeated))
        by_label.append({"label": label, "rows": len(group), "repeated": repeated})
    return out, by_label, target


def derived_name(split: str, target: str, binary_cut: int, ratio: float | None) -> str:
    tag = target_tag(target, binary_cut)
    base = f"{split}_{tag}" if tag else split
    return base if ratio is None else f"{base}_oversample_r{round(ratio * 100)}"


def is_derived_name(key: str) -> bool:
    return re.search(r"(_count|_binary[12]|_oversample_r\d+)$", key) is not None


HEADER = re.compile(r"^#\s*router-lab:\s*(.*)$", re.M)


def parse_header(text: str) -> dict[str, Any]:
    """A training config's `# router-lab:` line as target, binary_cut, balance and balance_ratio."""
    m = HEADER.search(text)
    if not m:
        raise CommandError("the config has no '# router-lab:' header line")
    fields = dict(part.split("=", 1) for part in m.group(1).split())
    spec = {
        "target": fields.get("target", "strings"),
        "binary_cut": int(fields.get("binary_cut", 1)),
        "balance": fields.get("balance", "none"),
        "balance_ratio": float(fields.get("balance_ratio", 1)),
    }
    if spec["target"] not in TARGETS or spec["binary_cut"] not in (1, 2) or spec["balance"] not in ("none", "oversample"):
        raise CommandError(f"bad router-lab header: {m.group(1)}")
    return spec


def split_names(info: dict[str, Any]) -> dict[str, str | None]:
    keys = [k for k in info if not is_derived_name(k)]

    def find(needle: str) -> str | None:
        return next((k for k in keys if needle in k.lower()), None)

    train = find("train")
    if train is None:
        raise CommandError("dataset_info.json declares no train split")
    return {"train": train, "val": find("val"), "test": find("test")}


def _dump(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def derive(run: Path, target: str = "strings", binary_cut: int = 1, balance: str = "none", ratio: float = 1.0) -> dict[str, Any]:
    """Writes the copies a training config names into `run/llamafactory`, and says what they hold."""
    lf = run / "llamafactory"
    info_path = lf / "dataset_info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    names = split_names(info)
    over = ratio if balance == "oversample" else None
    if target == "strings" and over is None:
        return {"train": names["train"], "val": names["val"], "rows": None}

    def read(split: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        entry = info.get(split, {})
        rows = json.loads((lf / entry.get("file_name", f"{split}.json")).read_text(encoding="utf-8"))
        if not rows:
            raise CommandError(f"the run's split {split} could not be read")
        return entry, [{**row, "output": map_answer(row.get("output"), target, binary_cut)} for row in rows]

    entry, rows = read(names["train"])
    out, by_label, per_label = (rows, [], 0) if over is None else oversample(rows, over)
    train = derived_name(names["train"], target, binary_cut, over)
    nxt = {**info, train: {**entry, "file_name": f"{train}.json"}}
    _dump(lf / f"{train}.json", out)
    val = None
    if target != "strings" and names["val"] is not None:
        val = derived_name(names["val"], target, binary_cut, None)
        ventry, vrows = read(names["val"])
        _dump(lf / f"{val}.json", vrows)
        nxt[val] = {**ventry, "file_name": f"{val}.json"}
    _dump(info_path, nxt)
    return {"train": train, "val": val or names["val"], "rows": len(out), "by_label": by_label, "target_rows": per_label}
